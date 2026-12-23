//! CUDA graphs of the net's runs, one for each batch size. KataGo 1.19.0
//! `cudaandrocmbackend.inc` `ForwardGraphCache` and `runForwardMaybeGraph`.
//!
//! The graph of a batch size is recorded the second time that size is run and replayed from then
//! on. The first run does one-time work, such as allocating the scratch buffers, that must not be
//! recorded.

use std::sync::{Arc, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard, TryLockError};

use cudarc::driver::{CudaGraph, CudaStream, result as drv, sys};

use super::layers::ScratchBuffers;
use crate::nn::backend::{BackendError, LogSink, err};

type Result<T> = std::result::Result<T, BackendError>;

/// How often recording a batch size is tried. `MAX_CAPTURE_ATTEMPTS`.
const MAX_CAPTURE_ATTEMPTS: u32 = 3;
/// Larger batches always run directly: a graph saves the time to launch each kernel, which is
/// little for them, and holds about 4 MiB of GPU memory. `MAX_CAPTURED_BATCH_SIZE`.
pub(super) const MAX_CAPTURED_BATCH_SIZE: usize = 128;
/// No batch size is recorded while the GPU has less free memory than this, which later
/// allocations may need. `MIN_FREE_BYTES_TO_CAPTURE`.
const MIN_FREE_BYTES_TO_CAPTURE: usize = 1 << 30;
/// The locks of [`capture_lock`], as many as KataGo's `cudaGraphCaptureMutex`.
const CAPTURE_LOCKS: usize = 64;

/// Whether graphs are used when `cudaUseCudaGraphs` is `auto`: not on compute capability 8.6 (RTX
/// 30 series), where KataGo found that replays can rarely fail with an illegal memory access
/// when another process uses the GPU too. `cudaGraphsOnByDefault`.
pub(super) fn on_by_default(capability: (i32, i32)) -> bool {
    capability != (8, 6)
}

/// The lock of a GPU that a recording holds shared and the release of a compute handle holds
/// exclusively. Destroying cuBLAS synchronizes the whole GPU, which can crash the process while
/// another handle on it records. `cudaGraphCaptureMutex`.
fn capture_lock(gpu: usize) -> &'static RwLock<()> {
    static LOCKS: [RwLock<()>; CAPTURE_LOCKS] = [const { RwLock::new(()) }; CAPTURE_LOCKS];
    &LOCKS[gpu % CAPTURE_LOCKS]
}

/// Waits until no handle on the GPU records, and keeps any from it until the guard is dropped.
pub(super) fn exclude_captures(gpu: usize) -> RwLockWriteGuard<'static, ()> {
    capture_lock(gpu)
        .write()
        .unwrap_or_else(PoisonError::into_inner)
}

/// The shared lock to record with, or `None` while a handle is being released.
fn try_capture(gpu: usize) -> Option<RwLockReadGuard<'static, ()>> {
    match capture_lock(gpu).try_read() {
        Ok(guard) => Some(guard),
        Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(TryLockError::WouldBlock) => None,
    }
}

/// How one batch size runs.
#[derive(Default)]
struct BatchRuns {
    /// The recorded run.
    graph: Option<CudaGraph>,
    /// Whether it ran directly before, so that the next run may be recorded.
    ran: bool,
    /// The recordings that failed.
    failed: u32,
}

/// The graphs of one compute handle.
pub(super) struct ForwardGraphs {
    /// By batch size, from 1; empty when graphs are not used.
    runs: Vec<BatchRuns>,
    /// The GPU, for its [`capture_lock`].
    gpu: usize,
    log: LogSink,
    logged_low_memory: bool,
}

impl ForwardGraphs {
    /// No graphs: every run is direct.
    pub(super) fn disabled(log: LogSink) -> Self {
        Self::new(0, 0, log)
    }

    /// Graphs for the batch sizes up to `max_batch_size`.
    pub(super) fn new(max_batch_size: usize, gpu: usize, log: LogSink) -> Self {
        let sizes = max_batch_size.min(MAX_CAPTURED_BATCH_SIZE);
        Self {
            runs: (0..sizes).map(|_| BatchRuns::default()).collect(),
            gpu,
            log,
            logged_low_memory: false,
        }
    }

    /// The largest batch size that may be recorded, 0 when graphs are not used.
    pub(super) fn max_batch_size(&self) -> usize {
        self.runs.len()
    }

    /// Whether the batch size has its graph.
    #[cfg(test)]
    pub(super) fn is_recorded(&self, batch: usize) -> bool {
        self.runs
            .get(batch - 1)
            .is_some_and(|runs| runs.graph.is_some())
    }

    /// Runs `forward`, which launches the whole run of the net for `batch` on `stream`, or
    /// replays its graph. `forward` must do the same each time it is called with one batch size.
    /// A warmup run counts as the first run and is never recorded.
    pub(super) fn run(
        &mut self,
        stream: &Arc<CudaStream>,
        scratch: &ScratchBuffers,
        batch: usize,
        is_warmup: bool,
        forward: impl Fn() -> Result<()>,
    ) -> Result<()> {
        let Some(runs) = self.runs.get_mut(batch - 1) else {
            return forward();
        };
        if let Some(graph) = &runs.graph
            && !is_warmup
        {
            return graph.launch().map_err(err);
        }
        if is_warmup || !runs.ran || runs.failed >= MAX_CAPTURE_ATTEMPTS {
            runs.ran = true;
            return forward();
        }
        // While another handle is being released, record on a later run instead.
        let Some(_capturing) = try_capture(self.gpu) else {
            return forward();
        };
        if !drv::mem_get_info().is_ok_and(|(free, _)| free >= MIN_FREE_BYTES_TO_CAPTURE) {
            runs.failed = MAX_CAPTURE_ATTEMPTS;
            if !self.logged_low_memory {
                self.logged_low_memory = true;
                (self.log)(
                    "Cuda backend: less than 1 GiB of GPU memory was free, so some batch sizes will run without a CUDA graph",
                );
            }
            return forward();
        }
        match record(stream, scratch, &forward) {
            Ok(graph) => {
                runs.graph = Some(graph);
                Ok(())
            }
            Err(why) => {
                runs.failed += 1;
                let next = if runs.failed >= MAX_CAPTURE_ATTEMPTS {
                    "this batch size will run uncaptured from now on"
                } else {
                    "running this batch uncaptured and retrying the capture later"
                };
                (self.log)(&format!(
                    "Cuda backend: CUDA graph capture failed for batch size {batch} ({why}), {next}",
                    why = why.0
                ));
                forward()
            }
        }
    }
}

/// Records `forward` as a graph and launches it once. After an error, nothing has run.
fn record(
    stream: &Arc<CudaStream>,
    scratch: &ScratchBuffers,
    forward: impl Fn() -> Result<()>,
) -> Result<CudaGraph> {
    // Thread-local, where KataGo's is relaxed: other threads' CUDA calls do not spoil either.
    let mode = sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL;
    stream.begin_capture(mode).map_err(err)?;
    scratch.set_recording(true);
    let ran = forward();
    scratch.set_recording(false);
    let graph = stream.end_capture(sys::CUgraphInstantiate_flags(0));
    ran?;
    let graph = graph
        .map_err(err)?
        .ok_or_else(|| err("CUDA: an empty graph"))?;
    graph.launch().map_err(err)?;
    Ok(graph)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graphs_are_off_by_default_on_the_rtx_30_series_only() {
        assert!(on_by_default((7, 5)));
        assert!(on_by_default((8, 0)));
        assert!(!on_by_default((8, 6)));
        assert!(on_by_default((8, 9)));
    }

    #[test]
    fn releasing_a_handle_keeps_others_from_recording() {
        // A GPU number no other test uses.
        let gpu = 41;
        let recording = try_capture(gpu).expect("free");
        assert!(try_capture(gpu).is_some(), "two handles may record at once");
        assert!(capture_lock(gpu).try_write().is_err());
        drop(recording);
        let releasing = exclude_captures(gpu);
        assert!(try_capture(gpu).is_none());
        assert!(try_capture(gpu + 1).is_some(), "another GPU");
        drop(releasing);
        assert!(try_capture(gpu).is_some());
    }

    #[test]
    fn only_batches_up_to_the_limit_are_recorded() {
        let log: LogSink = std::sync::Arc::new(|_: &str| {});
        let sizes = |max| ForwardGraphs::new(max, 0, log.clone()).max_batch_size();
        assert_eq!(sizes(8), 8);
        assert_eq!(sizes(MAX_CAPTURED_BATCH_SIZE), MAX_CAPTURED_BATCH_SIZE);
        assert_eq!(sizes(MAX_CAPTURED_BATCH_SIZE + 1), MAX_CAPTURED_BATCH_SIZE);
        assert_eq!(ForwardGraphs::disabled(log).max_batch_size(), 0);
    }
}
