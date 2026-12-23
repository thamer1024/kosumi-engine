//! Running every batch of the MPSGraph net at one size: KataGo 1.19.0's `metalPadBatch`
//! (`cpp/neuralnet/metalbackend.cpp` `MetalProcess::getMetalOutput` and
//! `NeuralNet::getBatchPolicy`, lightvector/KataGo#1270). MPSGraph builds an executable the first time it runs at each input shape,
//! which stalls every search thread waiting on the GPU, and a search's batch sizes vary from
//! call to call.

use crate::nn::backend::BatchPolicy;
#[cfg(any(target_vendor = "apple", test))]
use crate::nn::backend::{BackendError, ComputeHandle, NetInput, NetOutput};

/// Whether the MPSGraph net runs every batch at the max batch size. KataGo 1.19.0
/// `metalPadBatch`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PadBatch {
    /// Every batch runs at the max batch size, the rows past the batch copying its first.
    Fixed,
    /// Each batch runs at its own size, as in KataGo 1.18.1.
    Dynamic,
}

impl PadBatch {
    /// The batch policy that goes with it. KataGo 1.19.0 `NeuralNet::getBatchPolicy` of the
    /// Metal backend: a fixed shape is sized to about half the concurrent evaluations
    /// (`Setup::computeFixedShapeMaxBatchSize`), so that the padding stays cheap.
    pub(crate) fn batch_policy(self) -> BatchPolicy {
        match self {
            Self::Fixed => BatchPolicy::FixedShape,
            Self::Dynamic => BatchPolicy::Dynamic,
        }
    }
}

#[cfg(any(target_vendor = "apple", test))]
/// A handle that runs every batch of `inner` at `rows` positions and keeps the outputs of the
/// batch's own. The padding rows copy row 0 rather than being zeros, as KataGo's do: an all-zero
/// row has an empty mask, which the mask-weighted pooling divides by.
pub(crate) struct PaddedHandle {
    inner: Box<dyn ComputeHandle>,
    rows: usize,
}

#[cfg(any(target_vendor = "apple", test))]
impl PaddedHandle {
    /// `inner`, run at `rows` positions a batch.
    pub(crate) fn new(inner: Box<dyn ComputeHandle>, rows: usize) -> Self {
        Self { inner, rows }
    }
}

#[cfg(any(target_vendor = "apple", test))]
impl ComputeHandle for PaddedHandle {
    fn is_using_fp16(&self) -> bool {
        self.inner.is_using_fp16()
    }

    fn get_output(&mut self, input: &NetInput<'_>) -> Result<NetOutput, BackendError> {
        let (batch, rows) = (input.batch, self.rows);
        if batch == 0 || batch >= rows {
            return self.inner.get_output(input);
        }
        let spatial = pad(input.spatial, batch, rows);
        let global = pad(input.global, batch, rows);
        let meta = input.meta.map(|m| pad(m, batch, rows));
        let padded = NetInput {
            batch: rows,
            x_len: input.x_len,
            y_len: input.y_len,
            spatial: &spatial,
            global: &global,
            meta: meta.as_deref(),
        };
        let out = self.inner.get_output(&padded)?;
        Ok(NetOutput {
            policy: first_rows(out.policy, rows, batch),
            policy_pass: first_rows(out.policy_pass, rows, batch),
            value: first_rows(out.value, rows, batch),
            score_value: first_rows(out.score_value, rows, batch),
            ownership: first_rows(out.ownership, rows, batch),
        })
    }
}

#[cfg(any(target_vendor = "apple", test))]
/// `data`, `batch` rows of equal length, followed by copies of its first row up to `rows` rows.
fn pad(data: &[f32], batch: usize, rows: usize) -> Vec<f32> {
    let row = data.len() / batch;
    let mut out = Vec::with_capacity(row * rows);
    out.extend_from_slice(data);
    for _ in batch..rows {
        out.extend_from_slice(&data[..row]);
    }
    out
}

#[cfg(any(target_vendor = "apple", test))]
/// The first `batch` of the `rows` rows of equal length of `data`.
fn first_rows(mut data: Vec<f32>, rows: usize, batch: usize) -> Vec<f32> {
    data.truncate(data.len() / rows * batch);
    data
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;

    use super::*;

    /// One batch an [`Echo`] ran.
    struct Ran {
        batch: usize,
        spatial: Vec<f32>,
        meta: Option<Vec<f32>>,
    }

    /// A net whose outputs are, for each row, the row's first spatial, global and metadata
    /// values, and which records the batches it ran.
    #[derive(Default)]
    struct Echo {
        ran: Rc<RefCell<Vec<Ran>>>,
    }

    impl ComputeHandle for Echo {
        fn is_using_fp16(&self) -> bool {
            false
        }

        fn get_output(&mut self, input: &NetInput<'_>) -> Result<NetOutput, BackendError> {
            let b = input.batch;
            let firsts = |data: &[f32]| {
                let row = data.len() / b;
                (0..b).map(|i| data[i * row]).collect::<Vec<f32>>()
            };
            self.ran.borrow_mut().push(Ran {
                batch: b,
                spatial: input.spatial.to_vec(),
                meta: input.meta.map(<[f32]>::to_vec),
            });
            Ok(NetOutput {
                policy: firsts(input.spatial),
                policy_pass: firsts(input.global),
                value: input.meta.map(firsts).unwrap_or_default(),
                score_value: vec![0.0; b * 2],
                ownership: vec![1.0; b * 3],
            })
        }
    }

    fn input<'a>(
        batch: usize,
        spatial: &'a [f32],
        global: &'a [f32],
        meta: Option<&'a [f32]>,
    ) -> NetInput<'a> {
        NetInput {
            batch,
            x_len: 1,
            y_len: 1,
            spatial,
            global,
            meta,
        }
    }

    #[test]
    fn a_short_batch_runs_padded_with_copies_of_its_first_row() {
        let echo = Echo::default();
        let ran = Rc::clone(&echo.ran);
        let mut handle = PaddedHandle::new(Box::new(echo), 4);
        let spatial = [1.0, 1.5, 2.0, 2.5];
        let meta = [7.0, 8.0];
        let out = handle
            .get_output(&input(2, &spatial, &[10.0, 20.0], Some(&meta)))
            .unwrap();
        let ran = ran.borrow();
        assert_eq!(ran.len(), 1);
        assert_eq!(ran[0].batch, 4);
        assert_eq!(ran[0].spatial, [1.0, 1.5, 2.0, 2.5, 1.0, 1.5, 1.0, 1.5]);
        assert_eq!(ran[0].meta.as_deref(), Some(&[7.0, 8.0, 7.0, 7.0][..]));
        // Only the batch's own rows come back.
        assert_eq!(out.policy, [1.0, 2.0]);
        assert_eq!(out.policy_pass, [10.0, 20.0]);
        assert_eq!(out.value, [7.0, 8.0]);
        assert_eq!(out.score_value.len(), 2 * 2);
        assert_eq!(out.ownership.len(), 2 * 3);
    }

    #[test]
    fn a_full_batch_runs_as_it_is_and_no_metadata_stays_none() {
        let echo = Echo::default();
        let ran = Rc::clone(&echo.ran);
        let mut handle = PaddedHandle::new(Box::new(echo), 2);
        let out = handle
            .get_output(&input(2, &[3.0, 4.0], &[5.0, 6.0], None))
            .unwrap();
        assert_eq!(ran.borrow()[0].batch, 2);
        assert_eq!(ran.borrow()[0].meta, None);
        assert_eq!(out.policy, [3.0, 4.0]);
        // A single position below the size is padded too, without metadata.
        let echo = Echo::default();
        let ran = Rc::clone(&echo.ran);
        let mut handle = PaddedHandle::new(Box::new(echo), 3);
        let out = handle.get_output(&input(1, &[9.0], &[1.0], None)).unwrap();
        assert_eq!(ran.borrow()[0].batch, 3);
        assert_eq!(ran.borrow()[0].meta, None);
        assert_eq!(out.policy, [9.0]);
        assert!(out.value.is_empty());
    }

    #[test]
    fn the_policy_follows_the_padding() {
        assert_eq!(PadBatch::Fixed.batch_policy(), BatchPolicy::FixedShape);
        assert_eq!(PadBatch::Dynamic.batch_policy(), BatchPolicy::Dynamic);
    }
}
