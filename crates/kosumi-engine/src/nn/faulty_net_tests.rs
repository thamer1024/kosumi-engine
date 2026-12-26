//! A net for tests whose runs go wrong, for what the threads above it do then.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::backend::{
    BackendError, BatchPolicy, ComputeContext, ComputeHandle, HandleParams, ModelHeader, NetInput,
    NetOutput, SharedHandle,
};
use super::eval::NNEvaluator;

/// How one run of the net goes.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Run {
    /// Every output 0.
    Well,
    /// The backend panics, on the server thread.
    Panics,
    /// The outputs are empty, on which the search thread that reads them panics.
    GivesNothing,
}

struct FaultyNet {
    header: ModelHeader,
    /// How the run of this number goes, counted from 0, the warmup.
    how: fn(usize) -> Run,
    runs: AtomicUsize,
}

/// An evaluator for 9x9 whose net runs as `how` says of each run, counted from 0, the warmup.
pub(crate) fn evaluator_9x9(how: fn(usize) -> Run) -> NNEvaluator {
    let net = FaultyNet {
        header: ModelHeader::made_up(),
        how,
        runs: AtomicUsize::new(0),
    };
    NNEvaluator::on_context(Arc::new(net), 9, 9)
}

impl FaultyNet {
    fn run(&self, input: &NetInput<'_>) -> Result<NetOutput, BackendError> {
        let n = match (self.how)(self.runs.fetch_add(1, Ordering::SeqCst)) {
            Run::Well => input.batch,
            Run::Panics => panic!("the device is gone"),
            Run::GivesNothing => 0,
        };
        let area = input.x_len * input.y_len;
        Ok(NetOutput {
            policy: vec![0.0; n * area * 2],
            policy_pass: vec![0.0; n * 2],
            value: vec![0.0; n * 3],
            score_value: vec![0.0; n * 4],
            ownership: vec![0.0; n * area],
        })
    }
}

impl ComputeContext for FaultyNet {
    fn name(&self) -> &'static str {
        "faulty"
    }
    fn batch_policy(&self) -> BatchPolicy {
        BatchPolicy::Dynamic
    }
    fn model_header(&self) -> &ModelHeader {
        &self.header
    }
    fn create_handle(
        self: Arc<Self>,
        _: &HandleParams,
    ) -> Result<Box<dyn ComputeHandle>, BackendError> {
        Ok(Box::new(SharedHandle::new(self, Self::run, false)))
    }
}
