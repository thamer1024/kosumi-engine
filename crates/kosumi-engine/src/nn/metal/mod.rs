//! The Metal backend: Metal Fused (the `metal-fused` branch of a KataGo fork by the author of kosumi-engine,
//! `cpp/neuralnet/metalfused/`) in Rust, and KataGo's own Metal backend, its MPSGraph path
//! (`mps`). Metal Fused runs the whole net as one command buffer of fused kernels on fp16
//! padded NHWC buffers, with kernels for M1 and later (`simdgroup_matrix`) and for the GPU's
//! Neural Accelerators (TensorOps, M5 and A19). By default the GPU and the net pick one of both
//! (`default_choice`); `MF_ENGINE=measure` measures both and keeps the faster (`autoselect`).
//! Where neither runs, the evaluator falls back to wgpu, which runs on Metal too
//! (DIFFERENCES.md).
//!
//! Metal Fused's plan (`plan`, `encode`) is plain Rust; `device` runs it on Metal; `emu` runs
//! it on the CPU for the tests, where there is no Apple GPU. `coreml` runs a model compiled
//! ahead of time on the Neural Engine, for now only with `MF_ENGINE=ane`.

#![cfg_attr(
    not(target_vendor = "apple"),
    expect(dead_code, reason = "off Apple's systems only the tests run the plan")
)]

pub(crate) mod autoselect;
mod coreml;
mod mux;

pub(crate) use mux::{Device, GPU_DEVICE, NEURAL_ENGINE_DEVICE};
#[cfg(target_vendor = "apple")]
mod device;
#[cfg(test)]
mod emu;
mod encode;
#[cfg(any(target_vendor = "apple", test))]
mod gpuinfo;
mod kernels;
mod mps;
mod params;
mod plan;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::backend::{
    BackendError, BatchPolicy, ComputeContext, ComputeHandle, ContextParams, HandleParams,
    LoadedModel, ModelHeader, NetInput, NetOutput,
};
use super::desc::{Block, ModelDesc, ModelError};
use super::net_header::NetHeader;
use encode::{Buf, Cmd};
pub(crate) use mps::PadBatch;
use mps::{Float, MpsGraph};
use plan::{Choices, Options, Program, fb};

/// Where a plan's commands run: the Metal device, or the CPU emulator in the tests.
pub(crate) trait Exec {
    /// Writes `data` to the start of the f32 buffer `buf`.
    fn write(&mut self, buf: Buf, data: &[f32]);
    /// Reads the first `n` values of the f32 buffer `buf`.
    fn read(&mut self, buf: Buf, n: usize) -> Vec<f32>;
    /// Runs `cmds` and waits for them.
    ///
    /// # Errors
    ///
    /// The device failed.
    fn run(&mut self, cmds: &[Cmd]) -> Result<(), BackendError>;
}

/// Whether a block or any block inside it is a transformer block.
fn has_transformer(blocks: &[Block]) -> bool {
    blocks.iter().any(|b| match b {
        Block::TransformerAttention(_) | Block::TransformerFfn(_) => true,
        Block::NestedBottleneck(nb) => has_transformer(&nb.blocks),
        _ => false,
    })
}

/// Picks the kernels and plans `desc`.
///
/// # Errors
///
/// A kernel is missing or the net is not one Metal Fused runs.
fn build_program(
    desc: &ModelDesc,
    (nn_x, nn_y): (usize, usize),
    (caps, gpu_cores): (u32, u32),
    opts: &Options,
    available: &dyn Fn(&'static str) -> bool,
) -> Result<Program, String> {
    let choices = Choices::select(
        caps,
        gpu_cores,
        has_transformer(&desc.trunk.blocks),
        opts,
        available,
    )?;
    Program::new(desc, nn_x, nn_y, choices, opts)
}

impl Program {
    /// Runs a batch of up to the scratch's size on `exec`: the global bias on the CPU, the
    /// net in one go, and the outputs from NCHW to the evaluator's NHWC. Metal Fused `apply`
    /// and `copyOutputs`.
    ///
    /// # Errors
    ///
    /// The device failed.
    fn apply_on(
        &self,
        exec: &mut dyn Exec,
        input: &NetInput<'_>,
    ) -> Result<NetOutput, BackendError> {
        let b = input.batch;
        let (c, hw) = (self.in_c, self.nn_x * self.nn_y);
        if input.x_len != self.nn_x || input.y_len != self.nn_y {
            return Err(BackendError(format!(
                "Metal Fused was planned for {}x{}, not {}x{}",
                self.nn_x, self.nn_y, input.x_len, input.y_len
            )));
        }
        let mut nchw = vec![0.0; b * c * hw];
        for bi in 0..b {
            for pos in 0..hw {
                for ch in 0..c {
                    nchw[(bi * c + ch) * hw + pos] = input.spatial[(bi * hw + pos) * c + ch];
                }
            }
        }
        exec.write(Buf::Input, &nchw);
        if self.num_compact_blocks > 0 {
            let mask: Vec<f32> = (0..b * hw).map(|i| input.spatial[i * c]).collect();
            exec.write(Buf::MaskC, &mask);
        }
        let mut bias = vec![0.0; b * self.trunk_c];
        self.global_bias(input.global, input.meta, b, &mut bias);
        exec.write(Buf::Bias, &bias);
        exec.run(&self.encode(b))?;
        let pc = self.policy_c;
        let policy_nchw = exec.read(Buf::PolicyOut, b * pc * hw);
        let mut policy = vec![0.0; b * hw * pc];
        for bi in 0..b {
            for ch in 0..pc {
                for pos in 0..hw {
                    policy[(bi * hw + pos) * pc + ch] = policy_nchw[(bi * pc + ch) * hw + pos];
                }
            }
        }
        Ok(NetOutput {
            policy,
            policy_pass: exec.read(Buf::Float(fb::PASS), b * pc),
            value: exec.read(Buf::Float(fb::VALUE), b * 3),
            score_value: exec.read(Buf::Float(fb::SCORE), b * self.num_score_c),
            ownership: exec.read(Buf::OwnOut, b * hw),
        })
    }

    /// The largest batch whose scratch fits in `budget` bytes, at least 1 and at most `want`.
    fn batch_that_fits(&self, want: usize, budget: usize) -> usize {
        let mut b = want.max(1);
        while b > 1 && self.scratch_bytes(b) > budget {
            b /= 2;
        }
        b
    }
}

/// Appends `part` to `all`.
fn extend(all: &mut NetOutput, part: NetOutput) {
    all.policy.extend(part.policy);
    all.policy_pass.extend(part.policy_pass);
    all.value.extend(part.value);
    all.score_value.extend(part.score_value);
    all.ownership.extend(part.ownership);
}

/// Splits `input` into batches of at most `chunk` and runs each with `run`.
fn in_chunks(
    input: &NetInput<'_>,
    chunk: usize,
    mut run: impl FnMut(&NetInput<'_>) -> Result<NetOutput, BackendError>,
) -> Result<NetOutput, BackendError> {
    let hw = input.x_len * input.y_len;
    let spatial_c = input.spatial.len() / (input.batch * hw).max(1);
    let global_c = input.global.len() / input.batch.max(1);
    let meta_c = input.meta.map_or(0, |m| m.len() / input.batch.max(1));
    let mut all = NetOutput {
        policy: Vec::new(),
        policy_pass: Vec::new(),
        value: Vec::new(),
        score_value: Vec::new(),
        ownership: Vec::new(),
    };
    let mut start = 0;
    while start < input.batch {
        let n = chunk.min(input.batch - start);
        let part = NetInput {
            batch: n,
            spatial: &input.spatial[start * hw * spatial_c..(start + n) * hw * spatial_c],
            global: &input.global[start * global_c..(start + n) * global_c],
            meta: input.meta.map(|m| &m[start * meta_c..(start + n) * meta_c]),
            ..*input
        };
        extend(&mut all, run(&part)?);
        start += n;
    }
    Ok(all)
}

/// Another backend's context, whose device carries a note: why Metal Fused is not used, or how
/// it was chosen.
struct Fallback {
    inner: Arc<dyn ComputeContext>,
    note: String,
}

impl Fallback {
    /// `inner`, run because Metal Fused could not for `why`.
    fn new(inner: Arc<dyn ComputeContext>, why: &str) -> Self {
        Self::noted(inner, format!("Metal Fused not used: {why}"))
    }

    /// `inner` with `note` after its device.
    fn noted(inner: Arc<dyn ComputeContext>, note: String) -> Self {
        Self { inner, note }
    }
}

impl ComputeContext for Fallback {
    fn name(&self) -> &'static str {
        self.inner.name()
    }

    fn device(&self) -> String {
        format!("{} ({})", self.inner.device(), self.note)
    }

    fn batch_policy(&self) -> BatchPolicy {
        self.inner.batch_policy()
    }

    fn default_server_threads(&self) -> usize {
        self.inner.default_server_threads()
    }

    fn model_header(&self) -> &ModelHeader {
        self.inner.model_header()
    }

    fn create_handle(
        self: Arc<Self>,
        params: &HandleParams,
    ) -> Result<Box<dyn ComputeHandle>, BackendError> {
        Arc::clone(&self.inner).create_handle(params)
    }
}

/// A model to run on Metal, or where it cannot, on wgpu in f32 (on Metal on Apple's systems),
/// whose device names why (DIFFERENCES.md).
pub(crate) struct MetalModel<'a> {
    pub(crate) desc: &'a ModelDesc,
    /// Metal Fused may be used, which computes in fp16, and KataGo's net has its trunk in fp16.
    pub(crate) fp16: bool,
    /// Where the choice between Metal Fused and KataGo's net is saved.
    pub(crate) autoselect_path: PathBuf,
    /// Whether KataGo's net runs every batch at the max batch size (KataGo 1.19.0
    /// `metalPadBatch`).
    pub(crate) pad: PadBatch,
    /// Where the Neural Engine's net comes from, and the device of each server thread.
    pub(crate) neural_engine: NeuralEngineUse,
}

/// How a Metal net uses the Neural Engine.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct NeuralEngineUse {
    /// The folder of the models compiled for the Neural Engine (`coremlModelDir`), else
    /// `KOSUMI_COREML_DIR`'s.
    pub(crate) coreml_dir: Option<PathBuf>,
    /// The device of each server thread when the config names them (KataGo's
    /// `metalDeviceToUseThread<N>`); else the net is picked as [`metal_backend`] says.
    pub(crate) devices: Option<Vec<Device>>,
    /// The config names neither the server threads nor their devices, so a Mac with room may
    /// run the GPU's net beside the Neural Engine's ([`mux::mixes_here`]).
    pub(crate) mix_by_default: bool,
    /// The config's `metalUseFused` (not a KataGo key, written by a measurement): `Some(true)`
    /// for Metal Fused alone and `Some(false)` for KataGo's net alone, as `MF_ENGINE` `on`
    /// and `off`, which come first; `None` (`auto`, or no key) for [`metal_backend`]'s choice.
    pub(crate) use_fused: Option<bool>,
    /// The config's `requireMaxBoardSize`: every board fills the net, so KataGo's MPSGraph net
    /// is built without the mask's work and the Neural Engine runs the model converted without
    /// it where `coremlModelDir` holds one (`optimizeIdentityMask`). Metal Fused keeps the mask.
    pub(crate) exact_board: bool,
}

impl LoadedModel for MetalModel<'_> {
    fn desc(&self) -> &ModelDesc {
        self.desc
    }

    fn create_context(
        &self,
        params: &ContextParams,
    ) -> Result<Arc<dyn ComputeContext>, ModelError> {
        let (nn_x, nn_y) = (params.nn_x_len, params.nn_y_len);
        let path = self.autoselect_path.clone();
        let neural_engine = NeuralEngineUse {
            coreml_dir: self
                .neural_engine
                .coreml_dir
                .clone()
                .or_else(coreml::env_dir),
            devices: self.neural_engine.devices.clone(),
            mix_by_default: self.neural_engine.mix_by_default,
            use_fused: self.neural_engine.use_fused,
            exact_board: self.neural_engine.exact_board,
        };
        match metal_backend(
            self.desc,
            nn_x,
            nn_y,
            self.fp16,
            self.pad,
            path,
            neural_engine,
        ) {
            Ok(context) => Ok(context),
            Err(why) => {
                let wgpu = super::gpu::net::WgpuModel {
                    desc: self.desc,
                    fp16: false,
                };
                // Without wgpu either, why Metal Fused was not used goes with wgpu's error.
                let inner = wgpu
                    .create_context(params)
                    .map_err(|e| ModelError(format!("Metal Fused not used: {why}; {e}")))?;
                Ok(Arc::new(Fallback::new(inner, &why)))
            }
        }
    }
}

/// Measures Metal Fused against KataGo's net in `auto` on made-up positions while the engine
/// starts, and keeps the faster (`autoselect`).
///
/// # Errors
///
/// A net failed while being measured.
fn measure_at_start(
    auto: &Arc<autoselect::AutoSelect>,
    desc: &ModelDesc,
    nn_x: usize,
    nn_y: usize,
) -> Result<Arc<dyn ComputeContext>, String> {
    let input = autoselect::MeasureInput::new(desc, nn_x, nn_y);
    let d = auto
        .measure(&input.input())
        .map_err(|e| format!("measuring Metal Fused against MPSGraph failed: {}", e.0))?;
    let net = auto.chosen().ok_or("no Metal net was chosen")?;
    let note = format!(
        "chosen by measuring: Metal Fused {:.2} ms, MPSGraph {:.2} ms per position",
        d.fused_ms, d.stock_ms
    );
    Ok(Arc::new(Fallback::noted(net, note)))
}

/// KataGo's MPSGraph net for `desc`, but not on the iOS simulator: there MPSGraph throws an
/// Objective-C exception at the first evaluation (`MPSGraphDevice deviceWithMTLDevice:`, from
/// `MPSGraphTensorData initWithMTLBuffer:shape:dataType:`), which aborts the app and cannot be
/// caught, so the net falls back to wgpu instead (docs/ipad-app.md).
///
/// # Errors
///
/// It does not run here; why. `float` is what the trunk is computed in, and whether every board
/// fills the net.
fn stock_net(
    desc: &ModelDesc,
    nn_x: usize,
    nn_y: usize,
    pad: PadBatch,
    float: (Float, bool),
) -> Result<MpsGraph, String> {
    if cfg!(target_abi = "sim") {
        return Err("MPSGraph aborts on the iOS simulator".to_owned());
    }
    MpsGraph::new(desc, nn_x, nn_y, pad, float)
}

/// The GPU's net run by default, without measuring: KataGo's MPSGraph net, whatever the GPU
/// and the net (the user's decision, 2026-12-21). On two server threads it ran b10c128 about 1.9
/// times and the human net about 1.35 times as fast as Metal Fused on an M5, in less memory,
/// since its server threads run their batches at once (measured 2026-12-21). Until
/// then a convolutional net on a GPU with Neural Accelerators ran on Metal Fused, which remains
/// where MPSGraph cannot run, with `MF_ENGINE=on` and with `metalUseFused = true`.
fn default_choice() -> autoselect::Choice {
    autoselect::Choice::Stock
}

/// The note on the device of the net [`default_choice`] picked.
const DEFAULT_NOTE: &str = "MPSGraph by default; metalUseFused = true or MF_ENGINE=on runs \
                            Metal Fused, MF_ENGINE=measure measures both; a convolutional net \
                            compiled for Core ML in coremlModelDir runs on the Neural Engine";

/// Whether the Neural Engine runs a net by default: a convolutional one whose model compiled
/// for Core ML is at hand. KataGo's own converter keeps parts of a transformer in fp32, off the
/// Neural Engine, which then runs it very slowly (KataGo 1.19.0 `configs/analysis_example.cfg`).
fn prefers_neural_engine(transformer: bool, compiled: bool) -> bool {
    compiled && !transformer
}

/// The Metal net for `desc`, as Metal Fused's `MF_ENGINE` says: by default each server thread
/// on the device the config names ([`per_thread`]), or where it names none, the Neural Engine
/// where [`prefers_neural_engine`] says so, from the Core ML folder, with the GPU's beside it on
/// a Mac with room where the config leaves the server threads to it ([`beside_the_gpu`]), else
/// the GPU's net of
/// [`default_choice`]; `on` for Metal Fused alone, `off` for KataGo's alone, `measure` for the
/// faster of both, measured once and saved (`autoselect`), `ane` for the Neural Engine whatever
/// the net (`coreml`), else KataGo's net. With `useFP16 = false` it is KataGo's, in f32.
/// KataGo's net runs its batches padded to the max batch size if `pad` says so.
///
/// # Errors
///
/// Neither runs here; why, for the note of the wgpu that stands in.
fn metal_backend(
    desc: &ModelDesc,
    nn_x: usize,
    nn_y: usize,
    fp16: bool,
    pad: PadBatch,
    autoselect_path: PathBuf,
    neural_engine: NeuralEngineUse,
) -> Result<Arc<dyn ComputeContext>, String> {
    let coreml_dir = neural_engine.coreml_dir;
    let exact = neural_engine.exact_board;
    let mode = std::env::var("MF_ENGINE").unwrap_or_else(|_| fused_mode(neural_engine.use_fused));
    let float = if fp16 { Float::F16 } else { Float::F32 };
    let stock = |why: &str| stock_only(desc, nn_x, nn_y, (pad, float, exact), why);
    if !fp16 {
        return stock("useFP16 = false");
    }
    // Server threads on the Neural Engine beside the GPU's: `on` and `off` pick the GPU's net.
    if let Some(devices) = &neural_engine.devices
        && devices.contains(&Device::NeuralEngine)
        && matches!(mode.as_str(), "" | "on" | "off")
    {
        let to = (coreml_dir.as_deref(), devices.clone());
        return per_thread(desc, nn_x, nn_y, (pad, float, exact), to, &mode);
    }
    match mode.as_str() {
        "off" => stock("MF_ENGINE=off"),
        "on" => match MetalFused::new(desc, nn_x, nn_y) {
            Ok(fused) => Ok(Arc::new(fused)),
            Err(why) => stock(&why),
        },
        "measure" => measured(desc, nn_x, nn_y, (pad, float, exact), autoselect_path),
        "ane" => core_ml(desc, nn_x, nn_y, (pad, float, exact), coreml_dir.as_deref()),
        _ => {
            let transformer = has_transformer(&desc.trunk.blocks);
            let dir = coreml_dir.as_deref();
            if let Some(devices) = neural_engine.devices {
                return per_thread(desc, nn_x, nn_y, (pad, float, exact), (dir, devices), "");
            }
            let compiled =
                dir.is_some_and(|d| coreml::has_model(d, &desc.name, (nn_x, nn_y), exact));
            let not_used = match dir.filter(|_| prefers_neural_engine(transformer, compiled)) {
                Some(d) => match coreml::open(&NetHeader::from(desc), nn_x, nn_y, d, exact) {
                    Ok(net) if neural_engine.mix_by_default && mux::mixes_here() => {
                        return Ok(beside_the_gpu(desc, nn_x, nn_y, (pad, float, exact), net));
                    }
                    Ok(net) => return Ok(net),
                    Err(why) => Some(format!("Core ML not used: {why}")),
                },
                None => None,
            };
            gpu_by_default(desc, nn_x, nn_y, (pad, float, exact), not_used)
        }
    }
}

/// The Neural Engine's net of a model whose header alone is at hand (`net_header`), from the
/// Core ML folder. Nothing else runs it: the GPU's nets are built from the model's weights.
///
/// # Errors
///
/// The config names the GPU for a server thread, there is no Core ML folder, or the model
/// compiled for Core ML is not in it or does not load.
pub(crate) fn header_only(
    header: &NetHeader,
    nn_x: usize,
    nn_y: usize,
    neural_engine: &NeuralEngineUse,
) -> Result<Arc<dyn ComputeContext>, ModelError> {
    let name = &header.model.name;
    let no = |why: String| {
        ModelError(format!(
            "{name}: a net header runs on the Neural Engine alone, {why}; \
             start with the model file to run it elsewhere"
        ))
    };
    if let Some(devices) = &neural_engine.devices
        && devices.contains(&Device::Gpu)
    {
        return Err(no(
            "and the config names the GPU for a server thread".to_owned()
        ));
    }
    let dir = neural_engine.coreml_dir.clone().or_else(coreml::env_dir);
    let dir = dir.ok_or_else(|| {
        no("which needs the folder of models compiled for Core ML (coremlModelDir)".to_owned())
    })?;
    coreml::open(header, nn_x, nn_y, &dir, neural_engine.exact_board)
        .map_err(|why| no(format!("which did not start: {why}")))
}

/// The `MF_ENGINE` mode that `metalUseFused` stands for: `on`, `off`, or the default.
fn fused_mode(use_fused: Option<bool>) -> String {
    match use_fused {
        Some(true) => "on",
        Some(false) => "off",
        None => "",
    }
    .to_owned()
}

/// Each server thread on the device the config names (KataGo's `metalDeviceToUseThread<N>`):
/// the GPU's net, the Neural Engine's from `dir`, or both, each thread on its own
/// ([`mux::Mux`]). The GPU's net is Metal Fused with the mode `on`, KataGo's with `off`
/// (`MF_ENGINE`, or the config's `metalUseFused`), else that of [`default_choice`]. Where the Neural Engine's net cannot run, the GPU's alone, whose
/// device says why.
///
/// # Errors
///
/// No net runs here.
fn per_thread(
    desc: &ModelDesc,
    nn_x: usize,
    nn_y: usize,
    (pad, float, exact): (PadBatch, Float, bool),
    (dir, devices): (Option<&Path>, Vec<Device>),
    mode: &str,
) -> Result<Arc<dyn ComputeContext>, String> {
    let gpu_only = || match mode {
        "on" => match MetalFused::new(desc, nn_x, nn_y) {
            Ok(fused) => Ok(Arc::new(fused) as Arc<dyn ComputeContext>),
            Err(why) => stock_only(desc, nn_x, nn_y, (pad, float, exact), &why),
        },
        "off" => stock_only(
            desc,
            nn_x,
            nn_y,
            (pad, float, exact),
            "metalUseFused = false",
        ),
        _ => gpu_by_default(desc, nn_x, nn_y, (pad, float, exact), None),
    };
    if !devices.contains(&Device::NeuralEngine) {
        return gpu_only();
    }
    if !devices.contains(&Device::Gpu) {
        return core_ml(desc, nn_x, nn_y, (pad, float, exact), dir);
    }
    let gpu = gpu_only()?;
    let opened = dir
        .ok_or_else(|| "no folder of Core ML models (coremlModelDir, KOSUMI_COREML_DIR)".to_owned())
        .and_then(|d| coreml::open(&NetHeader::from(desc), nn_x, nn_y, d, exact));
    match opened {
        Ok(neural_engine) => Ok(Arc::new(mux::Mux::new(gpu, neural_engine, devices))),
        Err(why) => Ok(Arc::new(Fallback::noted(
            gpu,
            format!("Core ML not used: {why}"),
        ))),
    }
}

/// The Neural Engine's convolutional `net` with the GPU's beside it, each on the server threads
/// of [`mux::MIXED_BY_DEFAULT`], on a Mac with room for both; where the GPU's net does not run,
/// the Neural Engine's alone, whose device says why.
fn beside_the_gpu(
    desc: &ModelDesc,
    nn_x: usize,
    nn_y: usize,
    (pad, float, exact): (PadBatch, Float, bool),
    net: Arc<dyn ComputeContext>,
) -> Arc<dyn ComputeContext> {
    match gpu_by_default(desc, nn_x, nn_y, (pad, float, exact), None) {
        Ok(gpu) => Arc::new(mux::Mux::new(gpu, net, mux::MIXED_BY_DEFAULT.to_vec())),
        Err(why) => Arc::new(Fallback::noted(net, format!("GPU not mixed in: {why}"))),
    }
}

/// The GPU's net of [`default_choice`], its device noting why the Neural Engine was not used
/// if it was tried.
///
/// # Errors
///
/// Neither net runs here.
fn gpu_by_default(
    desc: &ModelDesc,
    nn_x: usize,
    nn_y: usize,
    (pad, float, exact): (PadBatch, Float, bool),
    not_used: Option<String>,
) -> Result<Arc<dyn ComputeContext>, String> {
    let note = not_used.map_or_else(
        || DEFAULT_NOTE.to_owned(),
        |n| format!("{DEFAULT_NOTE}; {n}"),
    );
    match default_choice() {
        autoselect::Choice::Stock => match stock_net(desc, nn_x, nn_y, pad, (float, exact)) {
            Ok(net) => Ok(Arc::new(Fallback::noted(Arc::new(net), note))),
            Err(e) => fused_only(desc, nn_x, nn_y, &e),
        },
        autoselect::Choice::Fused => match MetalFused::new(desc, nn_x, nn_y) {
            Ok(f) => Ok(Arc::new(Fallback::noted(Arc::new(f), note))),
            Err(why) => stock_only(desc, nn_x, nn_y, (pad, float, exact), &why),
        },
    }
}

/// `MF_ENGINE=ane`: the Neural Engine through Core ML, or where it cannot run, KataGo's net,
/// whose device says why.
///
/// # Errors
///
/// KataGo's net does not run here either.
fn core_ml(
    desc: &ModelDesc,
    nn_x: usize,
    nn_y: usize,
    (pad, float, exact): (PadBatch, Float, bool),
    dir: Option<&Path>,
) -> Result<Arc<dyn ComputeContext>, String> {
    let opened = dir
        .ok_or_else(|| "no folder of Core ML models (coremlModelDir, KOSUMI_COREML_DIR)".to_owned())
        .and_then(|d| coreml::open(&NetHeader::from(desc), nn_x, nn_y, d, exact));
    let why = match opened {
        Ok(net) => return Ok(net),
        Err(why) => format!("Core ML not used: {why}"),
    };
    match stock_net(desc, nn_x, nn_y, pad, (float, exact)) {
        Ok(stock) => Ok(Arc::new(Fallback::noted(Arc::new(stock), why))),
        Err(e) => Err(format!("{why}; KataGo's MPSGraph net not used: {e}")),
    }
}

/// KataGo's net alone, since Metal Fused is not used for `why`.
///
/// # Errors
///
/// KataGo's net does not run here either.
fn stock_only(
    desc: &ModelDesc,
    nn_x: usize,
    nn_y: usize,
    (pad, float, exact): (PadBatch, Float, bool),
    why: &str,
) -> Result<Arc<dyn ComputeContext>, String> {
    match stock_net(desc, nn_x, nn_y, pad, (float, exact)) {
        Ok(stock) => Ok(Arc::new(Fallback::new(Arc::new(stock), why))),
        Err(e) => Err(format!("{why}; KataGo's MPSGraph net not used: {e}")),
    }
}

/// Metal Fused alone, since KataGo's net does not run here, for `why`.
///
/// # Errors
///
/// Metal Fused does not run here either.
fn fused_only(
    desc: &ModelDesc,
    nn_x: usize,
    nn_y: usize,
    why: &str,
) -> Result<Arc<dyn ComputeContext>, String> {
    let note = format!("KataGo's MPSGraph net not used: {why}");
    match MetalFused::new(desc, nn_x, nn_y) {
        Ok(fused) => Ok(Arc::new(Fallback::noted(Arc::new(fused), note))),
        Err(e) => Err(format!("Metal Fused not used: {e}; {note}")),
    }
}

/// `MF_ENGINE=measure`: the faster of both nets, from the decision saved for this GPU, OS,
/// model and size, or measured now and saved (`autoselect`).
///
/// # Errors
///
/// Neither runs here.
fn measured(
    desc: &ModelDesc,
    nn_x: usize,
    nn_y: usize,
    (pad, float, exact): (PadBatch, Float, bool),
    path: PathBuf,
) -> Result<Arc<dyn ComputeContext>, String> {
    let fused = match MetalFused::new(desc, nn_x, nn_y) {
        Ok(f) => f,
        Err(why) => return stock_only(desc, nn_x, nn_y, (pad, float, exact), &why),
    };
    let key = fused.autoselect_key(desc, nn_x, nn_y);
    let saved = autoselect::load(&path, &key);
    let chosen_note = |d: autoselect::Decision| {
        format!(
            "chosen by measuring before: Metal Fused {:.2} ms, MPSGraph {:.2} ms per position",
            d.fused_ms, d.stock_ms
        )
    };
    if let Some(d) = saved
        && d.choice == autoselect::Choice::Fused
    {
        return Ok(Arc::new(Fallback::noted(Arc::new(fused), chosen_note(d))));
    }
    match (stock_net(desc, nn_x, nn_y, pad, (float, exact)), saved) {
        (Ok(stock), Some(d)) => Ok(Arc::new(Fallback::noted(Arc::new(stock), chosen_note(d)))),
        (Ok(stock), None) => {
            let auto = Arc::new(autoselect::AutoSelect::new(
                Arc::new(fused),
                Arc::new(stock),
                Some((path, key)),
            ));
            measure_at_start(&auto, desc, nn_x, nn_y)
        }
        (Err(e), _) => Ok(Arc::new(Fallback::noted(
            Arc::new(fused),
            format!("KataGo's MPSGraph net not used: {e}"),
        ))),
    }
}

#[cfg(target_vendor = "apple")]
pub(crate) use apple::MetalFused;

#[cfg(target_vendor = "apple")]
mod apple {
    use std::sync::Arc;

    use super::device::{Context, Runner, Scratch, Weights};
    use super::plan::{Options, Program};
    use super::{build_program, in_chunks};
    use crate::nn::backend::{
        BackendError, BatchPolicy, ComputeContext, ComputeHandle, HandleParams, ModelHeader,
        NetInput, NetOutput,
    };
    use crate::nn::desc::ModelDesc;

    /// The share of the GPU's working set the weights may take; above it, the net is left to
    /// wgpu. Each server thread's buffers may take a quarter of what is left.
    const WEIGHT_SHARE: f64 = 0.6;

    /// A model on Metal Fused.
    pub(crate) struct MetalFused {
        ctx: Context,
        prog: Program,
        weights: Weights,
        header: ModelHeader,
        /// The budget of one scratch set, in bytes.
        scratch_budget: usize,
        description: String,
    }

    impl MetalFused {
        /// Plans `desc` on the default GPU for a net of `nn_x × nn_y`.
        ///
        /// # Errors
        ///
        /// There is no Apple GPU Metal Fused runs on, the net is not one it plans, or the
        /// weights would not fit; the reason, for the fallback's note.
        pub(crate) fn new(desc: &ModelDesc, nn_x: usize, nn_y: usize) -> Result<Self, String> {
            let ctx = Context::new()?;
            let opts = Options::from_env();
            let available = |k: &'static str| ctx.pipeline(k).is_some();
            let prog = build_program(
                desc,
                (nn_x, nn_y),
                (ctx.caps(), ctx.info.gpu_cores),
                &opts,
                &available,
            )
            .map_err(|e| format!("{e}; {}", ctx.describe()))?;
            for k in prog.choices.all() {
                if !ctx.fits(k.name, k.simdgroups) {
                    return Err(format!(
                        "{} cannot run with {} simdgroups",
                        k.name, k.simdgroups
                    ));
                }
            }
            let budget = usize::try_from(ctx.working_set()).unwrap_or(usize::MAX);
            let weight_bytes = prog.weight_bytes();
            #[expect(clippy::cast_precision_loss, reason = "a rough share of memory")]
            let too_big = weight_bytes as f64 > budget as f64 * WEIGHT_SHARE;
            if too_big {
                return Err(format!(
                    "the weights ({} MB) do not fit the GPU's working set ({} MB)",
                    weight_bytes >> 20,
                    budget >> 20
                ));
            }
            let weights = ctx.upload(&prog).map_err(|e| e.0)?;
            let description = format!(
                "Metal Fused, {}, conv {} ({}), {} steps, weights {} MB",
                ctx.describe(),
                prog.choices.conv.name,
                prog.choices.conv.reason,
                prog.steps.len(),
                weight_bytes >> 20
            );
            Ok(Self {
                scratch_budget: (budget - weight_bytes) / 4,
                ctx,
                prog,
                weights,
                header: desc.into(),
                description,
            })
        }

        /// The key of the saved decision: the GPU, the OS, this Metal Fused, the model and
        /// the net's size. Metal Fused `autoKey`.
        pub(crate) fn autoselect_key(&self, desc: &ModelDesc, nn_x: usize, nn_y: usize) -> String {
            let os = objc2_foundation::NSProcessInfo::processInfo()
                .operatingSystemVersionString()
                .to_string();
            format!(
                "{} | {os} | {} | {} {} | {nn_x}x{nn_y}",
                self.ctx.info.device_name,
                super::autoselect::MF_VERSION,
                desc.name,
                desc.sha256
            )
        }
    }

    impl ComputeContext for MetalFused {
        fn name(&self) -> &'static str {
            "Metal"
        }

        fn device(&self) -> String {
            self.description.clone()
        }

        fn batch_policy(&self) -> BatchPolicy {
            BatchPolicy::Dynamic
        }

        fn model_header(&self) -> &ModelHeader {
            &self.header
        }

        fn create_handle(
            self: Arc<Self>,
            params: &HandleParams,
        ) -> Result<Box<dyn ComputeHandle>, BackendError> {
            let chunk = self
                .prog
                .batch_that_fits(params.max_batch_size, self.scratch_budget);
            Ok(Box::new(FusedHandle {
                scratch: self.ctx.scratch(&self.prog, chunk)?,
                net: self,
            }))
        }
    }

    /// One server thread's scratch buffers.
    struct FusedHandle {
        /// Holds batches of up to its `max_b`; larger ones are run in parts.
        scratch: Scratch,
        net: Arc<MetalFused>,
    }

    impl ComputeHandle for FusedHandle {
        /// Metal Fused computes in fp16.
        fn is_using_fp16(&self) -> bool {
            true
        }

        fn get_output(&mut self, input: &NetInput<'_>) -> Result<NetOutput, BackendError> {
            let net = &self.net;
            let chunk = self.scratch.max_b;
            let mut runner = Runner {
                ctx: &net.ctx,
                weights: &net.weights,
                scratch: &mut self.scratch,
            };
            in_chunks(input, chunk, |part| net.prog.apply_on(&mut runner, part))
        }
    }
}

/// Metal Fused on a non-Apple system: never there.
#[cfg(not(target_vendor = "apple"))]
pub(crate) struct MetalFused(std::convert::Infallible);

#[cfg(not(target_vendor = "apple"))]
impl MetalFused {
    /// # Errors
    ///
    /// Always: Metal is only on Apple's systems.
    pub(crate) fn new(desc: &ModelDesc, nn_x: usize, nn_y: usize) -> Result<Self, String> {
        let _ = (desc, nn_x, nn_y, build_program);
        Err("Metal is only on Apple's systems".to_owned())
    }

    fn autoselect_key(&self, _: &ModelDesc, _: usize, _: usize) -> String {
        match self.0 {}
    }
}

#[cfg(not(target_vendor = "apple"))]
impl ComputeContext for MetalFused {
    fn name(&self) -> &'static str {
        match self.0 {}
    }

    fn batch_policy(&self) -> BatchPolicy {
        match self.0 {}
    }

    fn model_header(&self) -> &ModelHeader {
        match self.0 {}
    }

    fn create_handle(
        self: Arc<Self>,
        _: &HandleParams,
    ) -> Result<Box<dyn ComputeHandle>, BackendError> {
        match self.0 {}
    }
}

#[cfg(test)]
mod tests;
