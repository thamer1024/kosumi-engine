//! The wgpu device: WGSL compute shaders through Vulkan, DirectX 12 or Metal. It plays the
//! part of KataGo 1.18.1's OpenCL backend (`cpp/neuralnet/openclbackend.cpp`): one backend for
//! any GPU.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use super::super::backend::BackendError;
use super::{Buffer, ConvShape, Device, Kernel, Pools, Strided, err, im2col_conv};

/// A wgpu device, its compiled kernels and the work queued since the last read.
pub(crate) struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    /// Name and backend of the adapter, for logs.
    adapter_name: String,
    pipelines: Mutex<HashMap<&'static str, wgpu::ComputePipeline>>,
    pending: Mutex<Option<wgpu::CommandEncoder>>,
    /// Buffers in fp16 rather than f32 (`shader-f16`).
    half: bool,
    /// Whether the kernels keep wgpu's runtime checks ([`checked_shaders`]).
    checked: bool,
    /// Whether 3 × 3 convolutions run by Winograd ([`winograd`]).
    winograd: bool,
    /// Products of at most this many rows take the small tiles ([`small_tile_rows`]).
    small_tile_rows: u32,
    /// Whether products take `matmul_8x8.wgsl` ([`matmul_8x8`]).
    matmul_8x8: bool,
    /// Scratch buffers kept between evaluations.
    pools: Mutex<Pools>,
    /// The dispatches being recorded by [`Device::capture`], instead of queued.
    recording: Mutex<Option<Vec<Recorded>>>,
    /// The recorded graphs, by id, for [`Device::replay`].
    graphs: Mutex<HashMap<u64, Arc<Vec<Recorded>>>>,
    /// GPU times by kernel, with `KOSUMI_WGPU_PROFILE=1`.
    profiler: Option<Profiler>,
    /// The CPU's time in each step of an evaluation, when `KOSUMI_WGPU_PROFILE` is `cpu`.
    cpu_times: Option<Mutex<CpuTimes>>,
}

/// GPU times of the kernels, measured with timestamps around each dispatch, printed when the
/// device is dropped. Only passes of more than one dispatch are timed: the replays of recorded
/// evaluations, one pass each. Each timed pass is waited for, so wall times are not
/// meaningful then.
struct Profiler {
    /// Nanoseconds a timestamp tick lasts.
    period: f64,
    /// Per kernel: dispatches and nanoseconds.
    kernels: Mutex<BTreeMap<&'static str, (u64, f64)>>,
    /// Passes, and nanoseconds from the first timestamp of each to its last.
    passes: Mutex<(u64, f64)>,
}

/// The CPU's time in each step of an evaluation, in seconds, and the evaluations (reads).
#[derive(Default)]
struct CpuTimes {
    steps: BTreeMap<&'static str, f64>,
    reads: u64,
    /// When the last read ended, to time what the caller does until the next write.
    last_read: Option<std::time::Instant>,
}

impl CpuTimes {
    fn add(&mut self, step: &'static str, since: std::time::Instant) {
        *self.steps.entry(step).or_default() += since.elapsed().as_secs_f64();
    }
}

/// Most timestamps in one query set (wgpu's `QUERY_SET_MAX_QUERIES`).
const MAX_QUERIES: usize = 4096;

/// One recorded dispatch: everything made for it is kept, so a replay only encodes it.
struct Recorded {
    name: &'static str,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    workgroups: (u32, u32, u32),
}

/// The kernels, by name.
const KERNELS: &[(&str, &str)] = &[
    ("matmul", include_str!("matmul.wgsl")),
    ("matmul_small", include_str!("matmul_small.wgsl")),
    ("matmul_8x8", include_str!("matmul_8x8.wgsl")),
    ("im2col", include_str!("im2col.wgsl")),
    ("bn_act", include_str!("bn_act.wgsl")),
    ("add_nc_bias", include_str!("add_nc_bias.wgsl")),
    ("bias_act", include_str!("bias_act.wgsl")),
    ("pool", include_str!("pool.wgsl")),
    ("rmsnorm", include_str!("rmsnorm.wgsl")),
    ("rope", include_str!("rope.wgsl")),
    ("softmax", include_str!("softmax.wgsl")),
    ("swiglu", include_str!("swiglu.wgsl")),
    ("add_masked", include_str!("add_masked.wgsl")),
    ("winograd_in", include_str!("winograd_in.wgsl")),
    ("winograd_out", include_str!("winograd_out.wgsl")),
];

/// `activate`, put before the kernels that call it.
const ACTIVATIONS: &str = include_str!("act.wgsl");

/// `workgroup_reduce`, put before the kernels that call it.
const REDUCE: &str = include_str!("reduce.wgsl");

/// How a kernel's items map to workgroups.
enum Layout {
    /// 64 threads a workgroup along x alone, a thread per item.
    Threads64,
    /// 256 threads a workgroup, a thread per item, spread over y when x runs out.
    Threads256,
    /// A workgroup of 256 threads per item (row), spread over y when x runs out.
    RowGroups,
}

fn layout(kernel: Kernel) -> Layout {
    match kernel {
        Kernel::Pool => Layout::Threads64,
        Kernel::RmsNorm | Kernel::Softmax => Layout::RowGroups,
        _ => Layout::Threads256,
    }
}

/// `groups` workgroups over x, then y.
fn spread(groups: u32) -> (u32, u32, u32) {
    let groups = groups.max(1);
    let x = groups.min(65_535);
    (x, groups.div_ceil(x), 1)
}

/// Bytes of `f32`s, as the GPU takes them (little-endian on every target this runs on).
/// `values` as the buffer holds them: f32, or fp16 when `half`, padded to 4 bytes.
fn bytes_of(values: &[f32], half: bool) -> Vec<u8> {
    let mut bytes: Vec<u8> = if half {
        values
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
            .collect()
    } else {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    };
    bytes.resize(bytes.len().next_multiple_of(4), 0);
    bytes
}

/// Whether the kernels keep wgpu's runtime checks (bounds checks, loop bounding, checks of
/// integer division) and the zeroing of workgroup memory on `backend`. On Vulkan they are
/// left out: naga hands Vulkan its loops bounded and unoptimized, and on an RTX 4070 Ti the
/// nets ran 20 to 35% faster without them. DirectX 12 and Metal compile the shaders with an
/// optimizing compiler, and DirectX 12 ran 10 to 20% slower without them, so they are kept
/// there (DIFFERENCES.md). `KOSUMI_WGPU_CHECKS` set to `1` or `0` keeps or leaves them
/// out on any API, to look for a kernel's fault or to time them.
fn checked_shaders(backend: wgpu::Backend) -> bool {
    match std::env::var("KOSUMI_WGPU_CHECKS").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => backend != wgpu::Backend::Vulkan,
    }
}

/// Whether 3 × 3 convolutions run by Winograd F(4 × 4, 3 × 3), as KataGo's OpenCL backend
/// runs them, rather than as image patches and one matrix product. On a 19 × 19 board the
/// patches' product is 361 rows by 128 columns with a sum over 1152, few workgroups that each
/// loop long; Winograd makes it 36 products of 25 rows over 128 each, all in one dispatch
/// (DIFFERENCES.md). `KOSUMI_WGPU_WINOGRAD=0` turns it off, to compare.
fn winograd() -> bool {
    std::env::var("KOSUMI_WGPU_WINOGRAD").as_deref() != Ok("0")
}

/// Products of at most this many rows run on `matmul_small.wgsl`'s 32 × 32 tiles rather than
/// `matmul.wgsl`'s 64 × 64: `KOSUMI_WGPU_SMALL_TILE_ROWS`, 0 (never) by default until it is
/// measured on real GPUs.
fn small_tile_rows() -> u32 {
    std::env::var("KOSUMI_WGPU_SMALL_TILE_ROWS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0)
}

/// Whether products take `matmul_8x8.wgsl`, where each thread computes 8 × 8 values, rather
/// than `matmul.wgsl`'s 4 × 4: `KOSUMI_WGPU_MATMUL=8x8`, until it is measured on real GPUs.
fn matmul_8x8() -> bool {
    std::env::var("KOSUMI_WGPU_MATMUL").as_deref() == Ok("8x8")
}

/// Winograd F(4 × 4, 3 × 3)'s weight transform G (6 × 3), for the input transform B^T and
/// output transform A^T of `winograd_in.wgsl` and `winograd_out.wgsl` (Lavin and Gray, "Fast
/// Algorithms for Convolutional Neural Networks", 2016; KataGo's OpenCL backend uses the same
/// points 0, ±1, ±2).
const WINOGRAD_G: [[f64; 3]; 6] = [
    [1.0 / 4.0, 0.0, 0.0],
    [-1.0 / 6.0, -1.0 / 6.0, -1.0 / 6.0],
    [-1.0 / 6.0, 1.0 / 6.0, -1.0 / 6.0],
    [1.0 / 24.0, 1.0 / 12.0, 1.0 / 6.0],
    [1.0 / 24.0, -1.0 / 12.0, 1.0 / 6.0],
    [0.0, 0.0, 1.0],
];

/// 3 × 3 weights given as `(y x ic) × oc` as G g G^T for each input and output channel:
/// 36 matrices `ic × oc`, place `e = ey * 6 + ex` first.
fn winograd_weights(ic: usize, oc: usize, yxio: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0; 36 * ic * oc];
    let w =
        |y: usize, x: usize, i: usize, o: usize| f64::from(yxio[((y * 3 + x) * ic + i) * oc + o]);
    for i in 0..ic {
        for o in 0..oc {
            for (ey, gy) in WINOGRAD_G.iter().enumerate() {
                for (ex, gx) in WINOGRAD_G.iter().enumerate() {
                    let mut sum = 0.0;
                    for (y, gyv) in gy.iter().enumerate() {
                        for (x, gxv) in gx.iter().enumerate() {
                            sum += gyv * w(y, x, i, o) * gxv;
                        }
                    }
                    #[expect(clippy::cast_possible_truncation, reason = "weights are f32")]
                    {
                        out[((ey * 6 + ex) * ic + i) * oc + o] = sum as f32;
                    }
                }
            }
        }
    }
    out
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The wgpu buffer in `b`.
fn buf(b: &Buffer) -> &wgpu::Buffer {
    match b {
        Buffer::Wgpu(b) => b.as_ref(),
    }
}

/// PCI vendor id of NVIDIA.
const NVIDIA_VENDOR_ID: u32 = 0x10de;

/// The first high-performance adapter wgpu finds, on the API for the system. `WGPU_BACKEND`
/// (such as `dx12` or `vulkan`), wgpu's own setting, names the APIs to look in, except on
/// Apple's systems, which take Metal, the API of their GPUs. Otherwise Android takes Vulkan
/// first. Windows takes DirectX 12 first: wgpu would take Vulkan, which ran the human model 3
/// times slower on an RTX 4070 Ti, before the kernels were made for it; on an NVIDIA GPU it
/// takes Vulkan, which is now 10 to 20% faster there (DIFFERENCES.md). Elsewhere, wgpu's
/// own order.
fn choose_adapter() -> Result<wgpu::Adapter, BackendError> {
    let options = wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    };
    let request = |backends: Option<wgpu::Backends>| {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
        if let Some(b) = backends {
            desc.backends = b;
        }
        pollster::block_on(wgpu::Instance::new(desc).request_adapter(&options))
    };
    // wgpu's own `WGPU_ADAPTER_NAME` (as `wgpu::util::initialize_adapter_from_env`): the
    // first adapter whose name contains it, ignoring case, to measure a GPU that is not the
    // one chosen, such as a CPU's built-in GPU beside a graphics card.
    if let Ok(wanted) = std::env::var("WGPU_ADAPTER_NAME") {
        let wanted = wanted.to_lowercase();
        let desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
        let backends = desc.backends;
        let adapters = pollster::block_on(wgpu::Instance::new(desc).enumerate_adapters(backends));
        return adapters
            .into_iter()
            .find(|a| a.get_info().name.to_lowercase().contains(&wanted))
            .ok_or_else(|| BackendError(format!("no GPU adapter named like {wanted}")));
    }
    if cfg!(target_vendor = "apple") {
        return request(Some(wgpu::Backends::METAL)).map_err(err);
    }
    if std::env::var_os("WGPU_BACKEND").is_none() {
        if cfg!(target_os = "android") {
            if let Ok(a) = request(Some(wgpu::Backends::VULKAN)) {
                return Ok(a);
            }
        } else if cfg!(windows)
            && let Ok(dx12) = request(Some(wgpu::Backends::DX12))
        {
            if dx12.get_info().vendor == NVIDIA_VENDOR_ID
                && let Ok(vulkan) = request(Some(wgpu::Backends::VULKAN))
                && vulkan.get_info().vendor == NVIDIA_VENDOR_ID
            {
                return Ok(vulkan);
            }
            return Ok(dx12);
        }
    }
    request(None).map_err(err)
}

/// Refuses a system where the adapter is a program on the CPU, such as Mesa's llvmpipe or
/// Windows' Basic Render Driver, unless `WGPU_ADAPTER_NAME` asks for it. For
/// [`crate::nn::backend::BackendKind::Auto`]. With no adapter at all, the start that follows says so.
pub(crate) fn check_not_a_cpu() -> Result<(), BackendError> {
    if std::env::var_os("WGPU_ADAPTER_NAME").is_some() {
        return Ok(());
    }
    let info = choose_adapter()?.get_info();
    if info.device_type == wgpu::DeviceType::Cpu {
        return Err(BackendError(format!(
            "wgpu: the only GPU is a program on the CPU ({}), where the CPU backend is faster",
            info.name
        )));
    }
    Ok(())
}

impl Gpu {
    /// Opens the adapter [`choose_adapter`] picks, with buffers in fp16 when `half` and the adapter has `shader-f16` (in f32
    /// otherwise, as [`Self::is_half`] tells).
    ///
    /// # Errors
    ///
    /// No adapter or device could be had, or this is the iOS simulator.
    pub(crate) fn new(half: bool) -> Result<Self, BackendError> {
        // wgpu-hal 31.0.1 runs a render ICB probe when it opens a Metal device
        // (`icb_probe::supports_render_icb`), which the iOS simulator's Metal aborts on
        // (`MTLReportFailure` in `newIndirectCommandBufferWithDescriptor`), and
        // `STRICT_WEBGPU_COMPLIANCE`, which skips the probe, refuses the simulator's adapter.
        // So wgpu is not opened there (docs/ipad-app.md).
        if cfg!(target_abi = "sim") {
            return Err(BackendError(
                "wgpu is not used on the iOS simulator: wgpu-hal's render ICB probe aborts there"
                    .to_owned(),
            ));
        }
        let adapter = choose_adapter()?;
        let info = adapter.get_info();
        // The defaults, lowered to what the adapter has where it has less: the iOS simulator's
        // Metal has 15 inter-stage variables where the defaults ask 16, which no compute
        // kernel uses but which fails the whole request (docs/ipad-app.md).
        let mut limits = wgpu::Limits::default()
            .using_resolution(adapter.limits())
            .or_worse_values_from(&adapter.limits());
        // The net's largest buffers, such as im2col patches, are far above the defaults.
        limits.max_storage_buffer_binding_size = adapter.limits().max_storage_buffer_binding_size;
        limits.max_buffer_size = adapter.limits().max_buffer_size;
        let half = half && adapter.features().contains(wgpu::Features::SHADER_F16);
        let timestamps =
            wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES;
        let profile = std::env::var("KOSUMI_WGPU_PROFILE").as_deref() == Ok("1")
            && adapter.features().contains(timestamps);
        let mut features = wgpu::Features::empty();
        if half {
            features |= wgpu::Features::SHADER_F16;
        }
        if profile {
            features |= timestamps;
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("kosumi-engine"),
            required_features: features,
            required_limits: limits,
            ..Default::default()
        }))
        .map_err(err)?;
        let checked = checked_shaders(info.backend);
        let profiler = profile.then(|| Profiler {
            period: f64::from(queue.get_timestamp_period()),
            kernels: Mutex::default(),
            passes: Mutex::default(),
        });
        let cpu_times =
            (std::env::var("KOSUMI_WGPU_PROFILE").as_deref() == Ok("cpu")).then(Mutex::default);
        let gpu = Self {
            cpu_times,
            device,
            queue,
            adapter_name: format!(
                "{} ({:?}{}{})",
                info.name,
                info.backend,
                if half { ", fp16" } else { "" },
                if checked { "" } else { ", unchecked" },
            ),
            pipelines: Mutex::new(HashMap::new()),
            pending: Mutex::new(None),
            half,
            checked,
            // In fp16 the transformed values, up to 100 times the inputs, lose too much
            // (5% on the policy of b10c128); fp16 is taken only when asked (`useFP16`).
            winograd: winograd() && !half,
            small_tile_rows: small_tile_rows(),
            matmul_8x8: matmul_8x8(),
            pools: Mutex::default(),
            recording: Mutex::new(None),
            graphs: Mutex::new(HashMap::new()),
            profiler,
        };
        gpu.compile_all();
        Ok(gpu)
    }

    /// Compiles every kernel now, as KataGo's GPU backends do when they load a model, so that
    /// the first evaluation takes no longer than the others.
    fn compile_all(&self) {
        for name in [
            "matmul",
            "matmul_small",
            "matmul_8x8",
            "winograd_in",
            "winograd_out",
        ] {
            self.pipeline(name);
        }
        for k in Kernel::ALL {
            self.pipeline(k.name());
        }
    }

    fn pipeline(&self, name: &'static str) -> wgpu::ComputePipeline {
        let mut pipelines = self
            .pipelines
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        pipelines
            .entry(name)
            .or_insert_with(|| {
                let source = KERNELS
                    .iter()
                    .find(|(n, _)| *n == name)
                    .map(|(_, s)| *s)
                    .expect("a known kernel");
                // Buffers hold `T`; the kernels compute in f32.
                let prelude = if self.half {
                    "enable f16;\nalias T = f16;\n"
                } else {
                    "alias T = f32;\n"
                };
                let mut source = source.to_owned();
                if source.contains("activate(") && !source.contains("fn tip_activate") {
                    source = format!("{ACTIVATIONS}\n{source}");
                }
                if source.contains("workgroup_reduce(") {
                    source = format!("{REDUCE}\n{source}");
                }
                source = format!("{prelude}{source}");
                let descriptor = wgpu::ShaderModuleDescriptor {
                    label: Some(name),
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                };
                let module = if self.checked {
                    self.device.create_shader_module(descriptor)
                } else {
                    // SAFETY: every kernel guards its indices against the sizes it is given,
                    // the net sizes every buffer for the indices it binds it to, and every
                    // loop is bounded by its uniforms (DIFFERENCES.md). KataGo's OpenCL
                    // kernels, which these play the part of, run without checks too.
                    unsafe {
                        self.device.create_shader_module_trusted(
                            descriptor,
                            wgpu::ShaderRuntimeChecks::unchecked(),
                        )
                    }
                };
                self.device
                    .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some(name),
                        layout: None,
                        module: &module,
                        entry_point: Some("main"),
                        // Every kernel writes its workgroup memory before reading it, so
                        // wgpu need not fill it with zeros first.
                        compilation_options: wgpu::PipelineCompilationOptions {
                            zero_initialize_workgroup_memory: self.checked,
                            ..Default::default()
                        },
                        cache: None,
                    })
            })
            .clone()
    }

    /// Queues one kernel: `params` as its uniform at binding 0, `buffers` at bindings 1 on.
    fn dispatch(
        &self,
        name: &'static str,
        params: &[u32],
        buffers: &[&wgpu::Buffer],
        workgroups: (u32, u32, u32),
    ) {
        self.dispatch_labeled(name, name, params, buffers, workgroups);
    }

    /// [`Self::dispatch`], under `label` in the profile.
    fn dispatch_labeled(
        &self,
        name: &'static str,
        label: &'static str,
        params: &[u32],
        buffers: &[&wgpu::Buffer],
        workgroups: (u32, u32, u32),
    ) {
        let pipeline = self.pipeline(name);
        let uniform = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (params.len().max(4) * 4).next_multiple_of(16) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let words: Vec<u8> = params.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.queue.write_buffer(&uniform, 0, &words);
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: uniform.as_entire_binding(),
        }];
        for (i, b) in buffers.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry {
                binding: u32::try_from(i + 1).expect("few bindings"),
                resource: b.as_entire_binding(),
            });
        }
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let d = Recorded {
            name: label,
            pipeline,
            bind_group,
            workgroups,
        };
        if let Some(rec) = lock(&self.recording).as_mut() {
            rec.push(d);
            return;
        }
        self.encode(std::slice::from_ref(&d));
    }

    /// Queues `dispatches` in one compute pass; wgpu orders each after the writes before it.
    fn encode(&self, dispatches: &[Recorded]) {
        if let Some(profiler) = &self.profiler
            && dispatches.len() > 1
            && dispatches.len() * 2 <= MAX_QUERIES
        {
            self.encode_timed(dispatches, profiler);
            return;
        }
        let mut pending = lock(&self.pending);
        let encoder =
            pending.get_or_insert_with(|| self.device.create_command_encoder(&Default::default()));
        let mut pass = encoder.begin_compute_pass(&Default::default());
        for d in dispatches {
            pass.set_pipeline(&d.pipeline);
            pass.set_bind_group(0, &d.bind_group, &[]);
            pass.dispatch_workgroups(d.workgroups.0, d.workgroups.1, d.workgroups.2);
        }
    }

    /// [`Self::encode`] with a timestamp before and after each dispatch, then waits for the
    /// pass and adds its times to `profiler`.
    fn encode_timed(&self, dispatches: &[Recorded], profiler: &Profiler) {
        let n = u32::try_from(dispatches.len() * 2).expect("at most MAX_QUERIES");
        let queries = self.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: None,
            ty: wgpu::QueryType::Timestamp,
            count: n,
        });
        let bytes = u64::from(n) * 8;
        let resolved = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readable = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        {
            let mut pending = lock(&self.pending);
            let encoder = pending
                .get_or_insert_with(|| self.device.create_command_encoder(&Default::default()));
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                for (i, d) in (0_u32..).zip(dispatches) {
                    pass.write_timestamp(&queries, 2 * i);
                    pass.set_pipeline(&d.pipeline);
                    pass.set_bind_group(0, &d.bind_group, &[]);
                    pass.dispatch_workgroups(d.workgroups.0, d.workgroups.1, d.workgroups.2);
                    pass.write_timestamp(&queries, 2 * i + 1);
                }
            }
            encoder.resolve_query_set(&queries, 0..n, &resolved, 0);
            encoder.copy_buffer_to_buffer(&resolved, 0, &readable, 0, bytes);
        }
        self.flush();
        readable.map_async(wgpu::MapMode::Read, .., |_| {});
        if self
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .is_err()
        {
            return;
        }
        let Ok(view) = readable.get_mapped_range(..) else {
            return;
        };
        let ticks: Vec<u64> = view
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| u64::from_le_bytes(*b))
            .collect();
        #[expect(clippy::cast_precision_loss, reason = "tick differences are small")]
        let ns = |a: u64, b: u64| b.saturating_sub(a) as f64 * profiler.period;
        let mut kernels = lock(&profiler.kernels);
        for (d, t) in dispatches.iter().zip(ticks.as_chunks::<2>().0) {
            let e = kernels.entry(d.name).or_default();
            e.0 += 1;
            e.1 += ns(t[0], t[1]);
        }
        let mut passes = lock(&profiler.passes);
        passes.0 += 1;
        passes.1 += ns(ticks[0], ticks[ticks.len() - 1]);
    }

    /// Submits the queued work.
    fn flush(&self) {
        if let Some(encoder) = lock(&self.pending).take() {
            self.queue.submit([encoder.finish()]);
        }
    }

    /// A storage buffer of `n` zeros (at least one, since empty bindings are not allowed).
    /// Whether buffers hold fp16 (the device's name also says so).
    pub(crate) fn is_half(&self) -> bool {
        self.half
    }

    /// Bytes of `n` items, padded to 4.
    fn size_of(&self, n: usize) -> u64 {
        let item = if self.half { 2 } else { 4 };
        (n.max(1) * item).next_multiple_of(4) as u64
    }

    fn buffer(&self, n: usize) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: self.size_of(n),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }
}

impl Device for Gpu {
    fn backend_name(&self) -> &'static str {
        "wgpu"
    }

    fn device_name(&self) -> String {
        self.adapter_name.clone()
    }

    fn upload(&self, values: &[f32]) -> Result<Buffer, BackendError> {
        let buffer = self.buffer(values.len());
        self.queue
            .write_buffer(&buffer, 0, &bytes_of(values, self.half));
        Ok(Buffer::Wgpu(Arc::new(buffer)))
    }

    fn zeros(&self, n: usize) -> Result<Buffer, BackendError> {
        Ok(Buffer::Wgpu(Arc::new(self.buffer(n))))
    }

    fn scratch(&self, n: usize) -> Result<Buffer, BackendError> {
        let mut pools = self.pools.lock().unwrap_or_else(PoisonError::into_inner);
        pools.scratch(n.max(1), || self.zeros(n))
    }

    fn use_pool(&self, pool: Option<u64>) {
        self.pools
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .use_pool(pool);
    }

    fn write(&self, buffer: &Buffer, values: &[f32]) -> Result<(), BackendError> {
        let start = std::time::Instant::now();
        // The queue writes before the next submission's commands, so the queued work goes
        // first.
        self.flush();
        self.queue
            .write_buffer(buf(buffer), 0, &bytes_of(values, self.half));
        if let Some(t) = &self.cpu_times {
            let mut t = lock(t);
            if let Some(last) = t.last_read.take() {
                t.add("between evaluations", last);
            }
            t.add("write inputs", start);
        }
        Ok(())
    }

    fn conv_weights(&self, shape: ConvShape, yxio: &[f32]) -> Result<Buffer, BackendError> {
        if self.winograd && shape.ky == 3 && shape.kx == 3 {
            let (ic, oc) = (shape.ic as usize, shape.oc as usize);
            return self.upload(&winograd_weights(ic, oc, yxio));
        }
        self.upload(yxio)
    }

    fn conv(
        &self,
        s: ConvShape,
        input: &Buffer,
        weights: &Buffer,
        out: &Buffer,
        accumulate: bool,
    ) -> Result<(), BackendError> {
        if !(self.winograd && s.ky == 3 && s.kx == 3) {
            return im2col_conv(
                self,
                s,
                input,
                (weights, Strided::rows(s.oc)),
                out,
                accumulate,
            );
        }
        let (tiles_x, tiles_y) = (s.x_len.div_ceil(4), s.y_len.div_ceil(4));
        let tiles = s.batch * tiles_x * tiles_y;
        let v = self.scratch(36 * (tiles * s.ic) as usize)?;
        let items_in = tiles * s.ic;
        self.dispatch(
            "winograd_in",
            &[s.batch, s.y_len, s.x_len, s.ic, tiles_x, tiles_y, tiles, 0],
            &[buf(input), buf(&v)],
            spread(items_in.div_ceil(256)),
        );
        let m = self.scratch(36 * (tiles * s.oc) as usize)?;
        let st = |cols: u32, rows: u32| Strided {
            offset: 0,
            row_stride: cols,
            col_stride: 1,
            batch_stride: rows * cols,
        };
        self.matmul(
            (tiles, s.oc, s.ic, 36),
            (&v, st(s.ic, tiles)),
            (weights, st(s.oc, s.ic)),
            (&m, st(s.oc, tiles)),
            false,
        )?;
        let items_out = tiles * s.oc;
        self.dispatch(
            "winograd_out",
            &[
                s.batch,
                s.y_len,
                s.x_len,
                s.oc,
                tiles_x,
                tiles_y,
                tiles,
                u32::from(accumulate),
            ],
            &[buf(&m), buf(out)],
            spread(items_out.div_ceil(256)),
        );
        Ok(())
    }

    fn matmul(
        &self,
        (m, n, k, batch): (u32, u32, u32, u32),
        a: (&Buffer, Strided),
        b: (&Buffer, Strided),
        c: (&Buffer, Strided),
        accumulate: bool,
    ) -> Result<(), BackendError> {
        let s = |x: Strided| [x.offset, x.row_stride, x.col_stride, x.batch_stride];
        let mut params = vec![m, n, k, u32::from(accumulate)];
        params.extend(s(a.1));
        params.extend(s(b.1));
        params.extend(s(c.1));
        // The profile tells apart the products of Winograd (36 at once), the others done in
        // batches (attention), and those with few columns (the heads).
        let label = match (batch, n) {
            (36, _) => "matmul wino",
            (2.., _) => "matmul batch",
            (_, ..64) => "matmul n<64",
            _ => "matmul",
        };
        let (kernel, tile) = if m <= self.small_tile_rows {
            ("matmul_small", 32)
        } else if self.matmul_8x8 {
            ("matmul_8x8", 64)
        } else {
            ("matmul", 64)
        };
        self.dispatch_labeled(
            kernel,
            label,
            &params,
            &[buf(a.0), buf(b.0), buf(c.0)],
            (n.div_ceil(tile), m.div_ceil(tile), batch),
        );
        Ok(())
    }

    fn kernel(
        &self,
        kernel: Kernel,
        params: &[u32],
        buffers: &[&Buffer],
        items: u32,
    ) -> Result<(), BackendError> {
        let buffers: Vec<&wgpu::Buffer> = buffers.iter().map(|b| buf(b)).collect();
        let groups = match layout(kernel) {
            Layout::Threads64 => (items.div_ceil(64).max(1), 1, 1),
            Layout::Threads256 => spread(items.div_ceil(256)),
            Layout::RowGroups => spread(items),
        };
        self.dispatch(kernel.name(), params, &buffers, groups);
        Ok(())
    }

    /// The queue takes work from several threads, and a read waits for its own submission.
    fn reads_overlap(&self) -> bool {
        true
    }

    fn read(&self, buffer: &Buffer, n: usize) -> Result<Vec<f32>, BackendError> {
        Ok(self.read_many(&[(buffer, n)])?.pop().unwrap_or_default())
    }

    /// The buffers copied into one staging buffer, read with one wait.
    fn read_many(&self, reads: &[(&Buffer, usize)]) -> Result<Vec<Vec<f32>>, BackendError> {
        let start = std::time::Instant::now();
        let sizes: Vec<u64> = reads.iter().map(|&(_, n)| self.size_of(n)).collect();
        let total: u64 = sizes.iter().sum();
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: total.max(4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.flush();
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let mut at = 0;
        for (&(b, _), &size) in reads.iter().zip(&sizes) {
            encoder.copy_buffer_to_buffer(buf(b), 0, &staging, at, size);
            at += size;
        }
        let index = self.queue.submit([encoder.finish()]);
        let submitted = std::time::Instant::now();
        let (tx, rx) = std::sync::mpsc::channel();
        staging.map_async(wgpu::MapMode::Read, .., move |r| {
            // The receiver waits below, so the send cannot fail.
            let _ = tx.send(r);
        });
        // This submission only, not what another thread queued since.
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: index,
                timeout: None,
            })
            .map_err(err)?;
        rx.recv().map_err(err)?.map_err(err)?;
        let waited = std::time::Instant::now();
        let view = staging.get_mapped_range(..).map_err(err)?;
        let mut out = Vec::with_capacity(reads.len());
        let mut at = 0;
        for (&(_, n), &size) in reads.iter().zip(&sizes) {
            let bytes =
                &view[usize::try_from(at).map_err(err)?..][..usize::try_from(size).map_err(err)?];
            at += size;
            out.push(if self.half {
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .take(n)
                    .map(|b| half::f16::from_le_bytes(*b).to_f32())
                    .collect()
            } else {
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .take(n)
                    .map(|b| f32::from_le_bytes(*b))
                    .collect()
            });
        }
        if let Some(t) = &self.cpu_times {
            let mut t = lock(t);
            *t.steps.entry("submit").or_default() += (submitted - start).as_secs_f64();
            *t.steps.entry("wait for the GPU").or_default() += (waited - submitted).as_secs_f64();
            t.add("read outputs", waited);
            t.reads += 1;
            t.last_read = Some(std::time::Instant::now());
        }
        Ok(out)
    }

    fn capture(
        &self,
        graph: u64,
        run: &mut dyn FnMut() -> Result<(), BackendError>,
    ) -> Result<bool, BackendError> {
        // Queued work goes first, so that only `run`'s is recorded.
        self.flush();
        *lock(&self.recording) = Some(Vec::new());
        let result = run();
        let recorded = lock(&self.recording).take().unwrap_or_default();
        result?;
        lock(&self.graphs).insert(graph, Arc::new(recorded));
        Ok(true)
    }

    fn replay(&self, graph: u64) -> Result<(), BackendError> {
        let start = std::time::Instant::now();
        let recorded = lock(&self.graphs)
            .get(&graph)
            .cloned()
            .ok_or_else(|| err(format!("no graph {graph}")))?;
        self.encode(&recorded);
        if let Some(t) = &self.cpu_times {
            lock(t).add("encode kernels", start);
        }
        Ok(())
    }
}

impl Drop for Gpu {
    /// Notes the profile, if one was taken, for [`crate::take_messages`].
    fn drop(&mut self) {
        if let Some(t) = &self.cpu_times {
            let t = lock(t);
            #[expect(clippy::cast_precision_loss, reason = "counts far below 2^52")]
            let reads = t.reads.max(1) as f64;
            crate::messages::note(format!("wgpu CPU profile: {} evaluations", t.reads));
            for (step, seconds) in &t.steps {
                crate::messages::note(format!(
                    "  {step:<20} {:>8.1} us per evaluation",
                    seconds * 1e6 / reads
                ));
            }
        }
        let Some(p) = &self.profiler else {
            return;
        };
        let (passes, span) = *lock(&p.passes);
        let kernels = lock(&p.kernels);
        let busy: f64 = kernels.values().map(|v| v.1).sum();
        #[expect(clippy::cast_precision_loss, reason = "counts far below 2^52")]
        let per_pass = |ns: f64| ns / 1000.0 / passes.max(1) as f64;
        crate::messages::note(format!(
            "wgpu profile: {passes} evaluations timed, per evaluation {:.1} us from first to last timestamp, {:.1} us in kernels",
            per_pass(span),
            per_pass(busy)
        ));
        let mut rows: Vec<_> = kernels.iter().collect();
        rows.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
        for (name, (count, ns)) in rows {
            #[expect(clippy::cast_precision_loss, reason = "counts far below 2^52")]
            let each = ns / 1000.0 / (*count).max(1) as f64;
            crate::messages::note(format!(
                "  {name:<12} {:>8.1} us per evaluation {:>6} dispatches {:>8.2} us each",
                per_pass(*ns),
                count,
                each
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gpu() -> Option<Gpu> {
        Gpu::new(false)
            .inspect_err(|e| eprintln!("no GPU, not checked: {e}"))
            .ok()
    }

    #[test]
    fn winograd_convolution_matches_image_patches() {
        let Some(gpu) = gpu() else { return };
        // Odd sizes, so that tiles run off the board; two positions; accumulating.
        let s = ConvShape {
            batch: 2,
            y_len: 7,
            x_len: 9,
            ic: 5,
            oc: 6,
            ky: 3,
            kx: 3,
        };
        let n_in = (s.batch * s.y_len * s.x_len * s.ic) as usize;
        let n_out = (s.batch * s.y_len * s.x_len * s.oc) as usize;
        let wave = |seed: usize, n: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 7919 + seed * 104_729) % 2001) as f32 / 1000.0) - 1.0)
                .collect()
        };
        let (input, w, start) = (wave(1, n_in), wave(2, 9 * 5 * 6), wave(3, n_out));
        let bi = gpu.upload(&input).unwrap();
        let wino_w = gpu.conv_weights(s, &w).unwrap();
        let plain_w = gpu.upload(&w).unwrap();
        let wino = gpu.upload(&start).unwrap();
        let plain = gpu.upload(&start).unwrap();
        gpu.conv(s, &bi, &wino_w, &wino, true).unwrap();
        im2col_conv(&gpu, s, &bi, (&plain_w, Strided::rows(s.oc)), &plain, true).unwrap();
        let (a, b) = (
            gpu.read(&wino, n_out).unwrap(),
            gpu.read(&plain, n_out).unwrap(),
        );
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert!((x - y).abs() < 1e-4, "{i}: {x} {y}");
        }
    }

    #[test]
    fn matmul_8x8_matches_the_cpu() {
        if let Some(mut gpu) = gpu() {
            gpu.matmul_8x8 = true;
            super::super::device_tests::matmul_matches_the_cpu(&gpu);
            super::super::device_tests::matmul_with_transposed_strides_and_batches(&gpu);
        }
    }

    #[test]
    fn small_tiles_match_the_cpu() {
        if let Some(mut gpu) = gpu() {
            gpu.small_tile_rows = u32::MAX;
            super::super::device_tests::matmul_matches_the_cpu(&gpu);
            super::super::device_tests::matmul_with_transposed_strides_and_batches(&gpu);
        }
    }

    #[test]
    fn matmul_matches_the_cpu() {
        if let Some(gpu) = gpu() {
            super::super::device_tests::matmul_matches_the_cpu(&gpu);
        }
    }

    #[test]
    fn matmul_with_transposed_strides_and_batches() {
        if let Some(gpu) = gpu() {
            super::super::device_tests::matmul_with_transposed_strides_and_batches(&gpu);
        }
    }
}
