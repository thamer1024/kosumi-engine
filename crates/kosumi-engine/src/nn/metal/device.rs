//! The Metal side of Metal Fused: the device, the shaders built from source at startup, the
//! pipelines, the buffers, and running a plan's commands in one command buffer. Metal Fused
//! `mf_context.mm` and the running part of `mf_engine.mm`.
//!
//! Metal Fused loads `.metallib` files from beside the program; an iPad app has no such
//! place, so here the shaders are built into the library as text and compiled when the
//! backend starts (DIFFERENCES.md): the simdgroup tier as Metal 3.1, the tensorops tier as
//! Metal 4. A tier that does not compile (an older OS) is not used.

use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::Mutex;

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBarrierScope, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLGPUFamily, MTLLanguageVersion, MTLLibrary,
    MTLResourceOptions, MTLSize,
};

use super::Exec;
use super::encode::{Arg, Buf, Cmd, Grid};
use super::gpuinfo::{self, Families, GpuInfo};
use super::kernels::cap;
use super::plan::{HostBuf, Program};
use crate::nn::backend::BackendError;

type Device = ProtocolObject<dyn MTLDevice>;
type Library = ProtocolObject<dyn MTLLibrary>;
type Pipeline = ProtocolObject<dyn MTLComputePipelineState>;
type MBuffer = ProtocolObject<dyn MTLBuffer>;
type Queue = ProtocolObject<dyn MTLCommandQueue>;

/// `shaders/mf_kernels_common.h`.
const COMMON_H: &str = include_str!("shaders/mf_kernels_common.h");
/// `shaders/mf_simd_gemm.h`.
const SIMD_GEMM_H: &str = include_str!("shaders/mf_simd_gemm.h");
/// `shaders/mf_kernels_simdgroup.metal`.
const SIMDGROUP_METAL: &str = include_str!("shaders/mf_kernels_simdgroup.metal");
/// `shaders/mf_kernels_tensorops.metal`.
const TENSOROPS_METAL: &str = include_str!("shaders/mf_kernels_tensorops.metal");

/// `parts` as one source, with the includes of the shaders' own headers taken out (the
/// headers come first in `parts`; the system's `#include <...>` stay).
fn source(parts: &[&str]) -> String {
    parts
        .iter()
        .flat_map(|p| p.lines())
        .filter(|l| !l.trim_start().starts_with("#include \""))
        .collect::<Vec<_>>()
        .join("\n")
}

/// A shader tier: its name, the Metal version it needs, and its source.
fn tiers() -> [(&'static str, MTLLanguageVersion, String); 2] {
    [
        (
            "tensorops",
            MTLLanguageVersion::Version4_0,
            source(&[COMMON_H, TENSOROPS_METAL]),
        ),
        (
            "simdgroup",
            MTLLanguageVersion::Version3_1,
            source(&[COMMON_H, SIMD_GEMM_H, SIMDGROUP_METAL]),
        ),
    ]
}

/// A built tier.
struct Tier {
    name: &'static str,
    library: Option<Retained<Library>>,
    error: String,
}

/// The GPU, its shaders and pipelines. Metal Fused `MFContext`.
pub(crate) struct Context {
    device: Retained<Device>,
    queue: Retained<Queue>,
    tiers: Vec<Tier>,
    pipelines: Mutex<HashMap<&'static str, Option<Retained<Pipeline>>>>,
    pub info: GpuInfo,
}

// SAFETY: Metal's devices, queues, libraries and pipeline states may be used from any thread
// (Apple's "Metal Programming Guide", thread safety); the pipeline cache is under a lock.
unsafe impl Send for Context {}
// SAFETY: as for `Send`.
unsafe impl Sync for Context {}

fn ns_error(e: &objc2_foundation::NSError) -> String {
    e.localizedDescription().to_string()
}

impl Context {
    /// Opens the default GPU and builds the shader tiers.
    ///
    /// # Errors
    ///
    /// There is no Metal device.
    pub(crate) fn new() -> Result<Self, String> {
        autoreleasepool(|_| {
            let device = MTLCreateSystemDefaultDevice().ok_or("no Metal device")?;
            let families = Families {
                apple7: device.supportsFamily(MTLGPUFamily::Apple7),
                apple9: device.supportsFamily(MTLGPUFamily::Apple9),
                apple10: device.supportsFamily(MTLGPUFamily::Apple10),
            };
            let info = gpuinfo::detect(&device.name().to_string(), families);
            let queue = device.newCommandQueue().ok_or("no Metal command queue")?;
            let mut tiers = Vec::new();
            for (name, version, src) in self::tiers() {
                let options = MTLCompileOptions::new();
                options.setLanguageVersion(version);
                let (library, error) = match device
                    .newLibraryWithSource_options_error(&NSString::from_str(&src), Some(&options))
                {
                    Ok(l) => (Some(l), String::new()),
                    Err(e) => (None, ns_error(&e)),
                };
                tiers.push(Tier {
                    name,
                    library,
                    error,
                });
            }
            Ok(Self {
                device,
                queue,
                tiers,
                pipelines: Mutex::new(HashMap::new()),
                info,
            })
        })
    }

    /// Whether tier `name` built.
    fn has_tier(&self, name: &str) -> bool {
        self.tiers
            .iter()
            .any(|t| t.name == name && t.library.is_some())
    }

    /// What the GPU has. Metal Fused `mfDetectCaps`.
    pub(crate) fn caps(&self) -> u32 {
        let mut caps = 0;
        if self.info.simdgroup_matrix && self.has_tier("simdgroup") {
            caps |= cap::SIMDGROUP_MATRIX;
        }
        if self.has_tier("tensorops") {
            caps |= cap::TENSOROPS;
        }
        if self.info.neural_accelerators {
            caps |= cap::NEURAL_ACCELERATOR;
        }
        if self.info.dynamic_caching {
            caps |= cap::DYNAMIC_CACHING;
        }
        caps
    }

    /// The pipeline of a kernel, from the first tier that has it, built once (a failure too).
    /// Metal Fused `MFContext::pipeline`.
    pub(crate) fn pipeline(&self, kernel: &'static str) -> Option<Retained<Pipeline>> {
        let mut cache = self
            .pipelines
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(p) = cache.get(kernel) {
            return p.clone();
        }
        let pso = autoreleasepool(|_| {
            let name = NSString::from_str(kernel);
            self.tiers
                .iter()
                .filter_map(|t| t.library.as_ref())
                .find_map(|l| l.newFunctionWithName(&name))
                .and_then(|f| {
                    self.device
                        .newComputePipelineStateWithFunction_error(&f)
                        .ok()
                })
        });
        cache.insert(kernel, pso.clone());
        pso
    }

    /// Whether `kernel` runs with `simdgroups` simdgroups in a threadgroup.
    pub(crate) fn fits(&self, kernel: &'static str, simdgroups: u32) -> bool {
        self.pipeline(kernel).is_some_and(|p| {
            simdgroups == 0
                || p.maxTotalThreadsPerThreadgroup()
                    >= p.threadExecutionWidth() * simdgroups as usize
        })
    }

    /// The GPU and the tiers, for logs. Metal Fused `MFContext::describe`.
    pub(crate) fn describe(&self) -> String {
        let tiers: Vec<String> = self
            .tiers
            .iter()
            .map(|t| {
                if t.library.is_some() {
                    format!("{}=built", t.name)
                } else {
                    format!("{}=NOT built ({})", t.name, t.error)
                }
            })
            .collect();
        format!("GPU {}, shaders: {}", self.info, tiers.join(" "))
    }

    /// How much memory the GPU should use, in bytes.
    pub(crate) fn working_set(&self) -> u64 {
        self.device.recommendedMaxWorkingSetSize()
    }

    fn buffer(&self, bytes: usize) -> Result<Retained<MBuffer>, BackendError> {
        self.device
            .newBufferWithLength_options(bytes.max(4), MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| BackendError(format!("Metal could not allocate {bytes} bytes")))
    }

    /// The weights of `prog` on the GPU (an empty one as `None`).
    pub(crate) fn upload(&self, prog: &Program) -> Result<Weights, BackendError> {
        let mut bufs = Vec::with_capacity(prog.weights.len());
        for w in &prog.weights {
            let (ptr, bytes) = match w {
                HostBuf::Half(v) => (v.as_ptr().cast::<u8>(), v.len() * 2),
                HostBuf::Float(v) => (v.as_ptr().cast::<u8>(), v.len() * 4),
            };
            if bytes == 0 {
                bufs.push(None);
                continue;
            }
            let b = self.buffer(bytes)?;
            // SAFETY: the buffer is new, shared with the CPU and at least `bytes` long; `ptr`
            // points to `bytes` bytes of the weights.
            unsafe {
                std::ptr::copy_nonoverlapping(ptr, b.contents().as_ptr().cast::<u8>(), bytes);
            }
            bufs.push(Some(b));
        }
        Ok(Weights(bufs))
    }

    /// The buffers to run batches of up to `max_b`, zeroed (the guard rows and spare channels
    /// stay zero, Metal Fused `init`).
    pub(crate) fn scratch(&self, prog: &Program, max_b: usize) -> Result<Scratch, BackendError> {
        let mut bufs = HashMap::new();
        for (b, n, half) in prog.scratch_buffers(max_b) {
            let bytes = n * if half { 2 } else { 4 };
            let m = self.buffer(bytes)?;
            // SAFETY: the buffer is shared with the CPU and at least `bytes` long.
            unsafe { std::ptr::write_bytes(m.contents().as_ptr().cast::<u8>(), 0, bytes) };
            bufs.insert(b, m);
        }
        Ok(Scratch { bufs, max_b })
    }
}

/// The weights on the GPU, shared by every server thread.
pub(crate) struct Weights(Vec<Option<Retained<MBuffer>>>);

// SAFETY: the weights are only read by the GPU after they are written at startup.
unsafe impl Send for Weights {}
// SAFETY: as for `Send`.
unsafe impl Sync for Weights {}

/// One server thread's buffers.
pub(crate) struct Scratch {
    bufs: HashMap<Buf, Retained<MBuffer>>,
    /// The largest batch they hold.
    pub max_b: usize,
}

// SAFETY: a scratch set is used by one thread at a time (taken out of a locked pool).
unsafe impl Send for Scratch {}

/// A scratch set with the context and weights, to run commands.
pub(crate) struct Runner<'a> {
    pub ctx: &'a Context,
    pub weights: &'a Weights,
    pub scratch: &'a mut Scratch,
}

impl Runner<'_> {
    fn mbuf(&self, b: Buf) -> Option<&MBuffer> {
        match b {
            Buf::Weight(i) => self.weights.0[i].as_deref(),
            _ => self.scratch.bufs.get(&b).map(|r| &**r),
        }
    }
}

fn size(v: [usize; 3]) -> MTLSize {
    MTLSize {
        width: v[0],
        height: v[1],
        depth: v[2],
    }
}

impl Exec for Runner<'_> {
    fn write(&mut self, buf: Buf, data: &[f32]) {
        let m = &self.scratch.bufs[&buf];
        assert!(m.length() >= size_of_val(data), "write fits its buffer");
        // SAFETY: the buffer is shared with the CPU, no command is running on it, and it holds
        // `data` (checked above).
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                m.contents().as_ptr().cast::<f32>(),
                data.len(),
            );
        }
    }

    fn read(&mut self, buf: Buf, n: usize) -> Vec<f32> {
        let m = &self.scratch.bufs[&buf];
        assert!(m.length() >= n * 4, "read fits its buffer");
        let mut out = vec![0.0; n];
        // SAFETY: as in `write`.
        unsafe {
            std::ptr::copy_nonoverlapping(m.contents().as_ptr().cast::<f32>(), out.as_mut_ptr(), n);
        }
        out
    }

    fn run(&mut self, cmds: &[Cmd]) -> Result<(), BackendError> {
        autoreleasepool(|_| {
            let cb = self
                .ctx
                .queue
                .commandBuffer()
                .ok_or_else(|| BackendError("no Metal command buffer".to_owned()))?;
            let enc = cb
                .computeCommandEncoder()
                .ok_or_else(|| BackendError("no Metal compute encoder".to_owned()))?;
            for c in cmds {
                let d = match c {
                    Cmd::Barrier => {
                        enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                        continue;
                    }
                    Cmd::Dispatch(d) => d,
                };
                let pso = self
                    .ctx
                    .pipeline(d.kernel)
                    .ok_or_else(|| BackendError(format!("no pipeline for {}", d.kernel)))?;
                enc.setComputePipelineState(&pso);
                for (n, a) in &d.args {
                    match a {
                        Arg::Buf(b) => {
                            let m = self.mbuf(*b);
                            // SAFETY: the buffer outlives the command buffer, which is waited
                            // on below.
                            unsafe { enc.setBuffer_offset_atIndex(m, 0, *n as usize) };
                        }
                        Arg::Bytes(p) => {
                            let bytes = p.as_bytes();
                            let ptr = NonNull::from(bytes).cast::<c_void>();
                            // SAFETY: Metal copies the bytes before this returns.
                            unsafe { enc.setBytes_length_atIndex(ptr, bytes.len(), *n as usize) };
                        }
                    }
                }
                match d.grid {
                    Grid::Threads { size: s, group } => {
                        enc.dispatchThreads_threadsPerThreadgroup(size(s), size(group));
                    }
                    Grid::Simd { count, simdgroups } => {
                        let t = pso.threadExecutionWidth() * simdgroups;
                        enc.dispatchThreadgroups_threadsPerThreadgroup(
                            size(count),
                            size([t, 1, 1]),
                        );
                    }
                    Grid::Groups { count, threads } => {
                        enc.dispatchThreadgroups_threadsPerThreadgroup(
                            size(count),
                            size([threads, 1, 1]),
                        );
                    }
                }
            }
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            if cb.status() == MTLCommandBufferStatus::Error {
                let why = cb
                    .error()
                    .map_or_else(|| "unknown".to_owned(), |e| ns_error(&e));
                return Err(BackendError(format!("Metal GPU error: {why}")));
            }
            Ok(())
        })
    }
}
