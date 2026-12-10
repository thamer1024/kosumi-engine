//! The Metal backend: Metal Fused (the `metal-fused` branch of a KataGo fork by the author of kosumi-engine,
//! `cpp/neuralnet/metalfused/`) in Rust, and KataGo's own Metal backend, its MPSGraph path
//! (`mps`). Metal Fused runs the whole net as one command buffer of fused kernels on fp16
//! padded NHWC buffers, with kernels for M1 and later (`simdgroup_matrix`) and for the GPU's
//! Neural Accelerators (TensorOps, M5 and A19). By default the first evaluations measure it
//! against KataGo's MPSGraph net and keep the faster (`autoselect`); where neither runs, the
//! evaluator falls back to wgpu, which runs on Metal too (DIFFERENCES.md).
//!
//! Metal Fused's plan (`plan`, `encode`) is plain Rust; `device` runs it on Metal; `emu` runs
//! it on the CPU for the tests, where there is no Apple GPU.

#![cfg_attr(
    not(target_vendor = "apple"),
    expect(dead_code, reason = "off Apple's systems only the tests run the plan")
)]

pub(crate) mod autoselect;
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

use std::path::PathBuf;
use std::sync::Arc;

use super::backend::{Backend, BackendError, NetInput, NetOutput};
use super::desc::{Block, ModelDesc};
use encode::{Buf, Cmd};
use mps::MpsGraph;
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

/// Another backend, whose device carries a note: why Metal Fused is not used, or how it
/// was chosen.
pub(crate) struct Fallback {
    inner: Arc<dyn Backend>,
    note: String,
}

impl Fallback {
    /// `inner`, run because Metal Fused could not for `why`.
    pub(crate) fn new(inner: Arc<dyn Backend>, why: &str) -> Self {
        Self::noted(inner, format!("Metal Fused not used: {why}"))
    }

    /// `inner` with `note` after its device.
    fn noted(inner: Arc<dyn Backend>, note: String) -> Self {
        Self { inner, note }
    }
}

impl Backend for Fallback {
    fn name(&self) -> &'static str {
        self.inner.name()
    }

    fn device(&self) -> String {
        format!("{} ({})", self.inner.device(), self.note)
    }

    fn batch_policy(&self) -> super::backend::BatchPolicy {
        self.inner.batch_policy()
    }

    fn prepare(&self, max_batch_size: usize) -> Result<(), BackendError> {
        self.inner.prepare(max_batch_size)
    }

    fn apply(&self, input: &NetInput<'_>) -> Result<NetOutput, BackendError> {
        self.inner.apply(input)
    }
}

/// The Metal net for `desc`: Metal Fused, KataGo's MPSGraph net, or the faster of both
/// (`autoselect`), as Metal Fused's `MF_ENGINE` says (`auto` by default, `on` for Metal Fused
/// alone, `off` for KataGo's alone). With `useFP16 = false` it is KataGo's, which is f32.
///
/// # Errors
///
/// Neither runs here; why, for the note of the wgpu that stands in.
pub(crate) fn metal_backend(
    desc: &ModelDesc,
    nn_x: usize,
    nn_y: usize,
    fp16: bool,
    autoselect_path: PathBuf,
) -> Result<Arc<dyn Backend>, String> {
    let mode = std::env::var("MF_ENGINE").unwrap_or_default();
    let fused = if !fp16 {
        Err("useFP16 = false".to_owned())
    } else if mode == "off" {
        Err("MF_ENGINE=off".to_owned())
    } else {
        MetalFused::new(desc, nn_x, nn_y)
    };
    let fused = match fused {
        Ok(f) => f,
        Err(why) => {
            return match MpsGraph::new(desc, nn_x, nn_y) {
                Ok(stock) => Ok(Arc::new(Fallback::new(Arc::new(stock), &why))),
                Err(e) => Err(format!("{why}; KataGo's MPSGraph net not used: {e}")),
            };
        }
    };
    if mode == "on" {
        return Ok(Arc::new(fused));
    }
    let path = autoselect_path;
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
    match (MpsGraph::new(desc, nn_x, nn_y), saved) {
        (Ok(stock), Some(d)) => Ok(Arc::new(Fallback::noted(Arc::new(stock), chosen_note(d)))),
        (Ok(stock), None) => Ok(Arc::new(autoselect::AutoSelect::new(
            Arc::new(fused),
            Arc::new(stock),
            Some((path, key)),
        ))),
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
    use std::sync::{Mutex, PoisonError};

    use super::device::{Context, Runner, Scratch, Weights};
    use super::plan::{Options, Program};
    use super::{build_program, in_chunks};
    use crate::nn::backend::{Backend, BackendError, BatchPolicy, NetInput, NetOutput};
    use crate::nn::desc::ModelDesc;

    /// The share of the GPU's working set the weights may take; above it, the net is left to
    /// wgpu. Each server thread's buffers may take a quarter of what is left.
    const WEIGHT_SHARE: f64 = 0.6;

    /// A model on Metal Fused.
    pub(crate) struct MetalFused {
        ctx: Context,
        prog: Program,
        weights: Weights,
        /// Idle scratch sets, one taken by each running batch.
        pool: Mutex<Vec<Scratch>>,
        /// The batch one scratch set holds.
        chunk: Mutex<usize>,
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
                pool: Mutex::new(Vec::new()),
                chunk: Mutex::new(1),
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

        fn run_chunk(&self, input: &NetInput<'_>) -> Result<NetOutput, BackendError> {
            let taken = self
                .pool
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .pop();
            let mut scratch = match taken {
                Some(s) if s.max_b >= input.batch => s,
                _ => self.ctx.scratch(&self.prog, input.batch)?,
            };
            let out = self.prog.apply_on(
                &mut Runner {
                    ctx: &self.ctx,
                    weights: &self.weights,
                    scratch: &mut scratch,
                },
                input,
            );
            self.pool
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(scratch);
            out
        }
    }

    impl Backend for MetalFused {
        fn name(&self) -> &'static str {
            "Metal"
        }

        fn device(&self) -> String {
            self.description.clone()
        }

        fn batch_policy(&self) -> BatchPolicy {
            BatchPolicy::Dynamic
        }

        fn prepare(&self, max_batch_size: usize) -> Result<(), BackendError> {
            let chunk = self
                .prog
                .batch_that_fits(max_batch_size, self.scratch_budget);
            *self.chunk.lock().unwrap_or_else(PoisonError::into_inner) = chunk;
            let s = self.ctx.scratch(&self.prog, chunk)?;
            self.pool
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(s);
            Ok(())
        }

        fn apply(&self, input: &NetInput<'_>) -> Result<NetOutput, BackendError> {
            let chunk = {
                let mut c = self.chunk.lock().unwrap_or_else(PoisonError::into_inner);
                if *c < input.batch {
                    *c = self.prog.batch_that_fits(input.batch, self.scratch_budget);
                }
                *c
            };
            in_chunks(input, chunk, |part| self.run_chunk(part))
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
impl Backend for MetalFused {
    fn name(&self) -> &'static str {
        match self.0 {}
    }

    fn batch_policy(&self) -> super::backend::BatchPolicy {
        match self.0 {}
    }

    fn apply(&self, _: &NetInput<'_>) -> Result<NetOutput, BackendError> {
        match self.0 {}
    }
}

#[cfg(test)]
mod tests;
