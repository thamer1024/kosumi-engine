//! The batch sizes the MPSGraph net can run. MPSGraph tensors are limited to about 4 GB each on
//! some macOS versions, and some tensors stay in f32 even when the trunk is in f16. KataGo 1.19.0
//! `metalbackend.cpp` `NeuralNet::createComputeHandle`.

use crate::nn::backend::BackendError;
use crate::nn::desc::ModelDesc;
use crate::nn::tensor_limits::{
    MAX_ELEMENTS_4GB_BUFFERS, Projections, check_max_batch_size_fits, max_attention_heads,
    max_channels_per_position,
};

/// The sizes of a net that limit its batches.
#[derive(Debug, Clone, Copy)]
pub(super) struct BatchLimits {
    positions: i64,
    /// Of the widest tensor. The graph computes Q, K and V with one multiplication and both
    /// halves of SwiGLU with another.
    channels: i32,
    heads: i32,
}

impl BatchLimits {
    /// The sizes of `desc` on `nn_x × nn_y` boards.
    pub(super) fn new(desc: &ModelDesc, nn_x: usize, nn_y: usize) -> Self {
        Self {
            positions: i64::try_from(nn_x * nn_y).unwrap_or(i64::MAX),
            channels: max_channels_per_position(desc, Projections::Fused),
            heads: max_attention_heads(desc),
        }
    }

    /// Refuses a `max_batch_size` whose tensors would be too large.
    ///
    /// # Errors
    ///
    /// They would be, with the largest batch size that is not.
    pub(super) fn check(&self, max_batch_size: usize) -> Result<(), BackendError> {
        let (channels, heads) = (self.channels, self.heads);
        check_max_batch_size_fits(
            "Metal",
            &format!("its widest activation tensor, with {channels} values per board position,"),
            max_batch_size,
            self.positions * i64::from(channels),
            MAX_ELEMENTS_4GB_BUFFERS,
        )?;
        check_max_batch_size_fits(
            "Metal",
            &format!(
                "its attention scores, with {heads} heads over every pair of board positions,"
            ),
            max_batch_size,
            i64::from(heads) * self.positions * self.positions,
            MAX_ELEMENTS_4GB_BUFFERS,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_batch_fits_up_to_the_larger_tensors_limit() {
        // 2^30 - 2^28 elements at 4 heads over 361 × 361 pairs: 1544 rows.
        let net = BatchLimits {
            positions: 361,
            channels: 1152,
            heads: 4,
        };
        assert!(net.check(1544).is_ok());
        let e = net.check(1545).unwrap_err().0;
        assert!(e.contains("at most 1544 is supported"), "{e}");
        assert!(e.contains("attention scores, with 4 heads"), "{e}");
        // Without attention, the widest tensor decides: 1936 rows.
        let conv = BatchLimits { heads: 0, ..net };
        assert!(conv.check(1936).is_ok());
        let e = conv.check(1937).unwrap_err().0;
        assert!(e.contains("with 1152 values per board position"), "{e}");
    }
}
