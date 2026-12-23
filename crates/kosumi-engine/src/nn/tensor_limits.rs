//! Limits on the elements of a single tensor, which the GPU backends check when a net is loaded
//! and before they launch some kernels. KataGo 1.19.0 `cpp/neuralnet/tensorlimits.h`, with the
//! functions of `desc.cpp` `ModelDesc` that use them.

use super::backend::BackendError;
use super::desc::{Block, ConvLayerDesc, ModelDesc};

/// The most elements of a tensor indexed with 32-bit ints. It stays 2^24 below 2^31, so that a
/// flat thread index running up to a block or a grid-stride step past the count before its bounds
/// test cannot overflow. `TensorLimits::MAX_ELEMENTS_INT32_INDEXED`.
#[cfg(any(feature = "cuda", feature = "opencl", feature = "tensorrt"))]
pub(crate) const MAX_ELEMENTS_INT32_INDEXED: i64 = (1 << 31) - (1 << 24);

/// The most elements of a tensor in a library that may limit a buffer to 4 GB: 3 GB at 4 bytes
/// each, since the exact limit and which tensors it keeps in f32 are unknown.
/// `TensorLimits::MAX_ELEMENTS_4GB_BUFFERS`.
#[cfg(all(feature = "metal", any(target_vendor = "apple", test)))]
pub(crate) const MAX_ELEMENTS_4GB_BUFFERS: i64 = (1 << 30) - (1 << 28);

/// How a backend lays out the projections of a transformer block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Projections {
    /// Each in a tensor of its own.
    #[cfg(any(feature = "cuda", feature = "opencl", feature = "tensorrt"))]
    Separate,
    /// Q, K and V in one tensor, and both halves of SwiGLU in another.
    #[cfg(all(feature = "metal", any(target_vendor = "apple", test)))]
    Fused,
}

impl Projections {
    /// The channels of tensors of `widths` as laid out.
    fn widest(self, widths: &[i32]) -> i32 {
        match self {
            #[cfg(any(feature = "cuda", feature = "opencl", feature = "tensorrt"))]
            Self::Separate => widths.iter().copied().max().unwrap_or(0),
            #[cfg(all(feature = "metal", any(target_vendor = "apple", test)))]
            Self::Fused => widths.iter().sum(),
        }
    }
}

/// Calls `f` on each convolution of the blocks. `iterConvLayers`.
pub(crate) fn for_each_block_conv(blocks: &[Block], f: &mut dyn FnMut(&ConvLayerDesc)) {
    for block in blocks {
        match block {
            Block::Ordinary(b) => {
                f(&b.regular_conv);
                f(&b.final_conv);
            }
            Block::GlobalPooling(b) => {
                f(&b.regular_conv);
                f(&b.gpool_conv);
                f(&b.final_conv);
            }
            Block::NestedBottleneck(b) => {
                f(&b.pre_conv);
                for_each_block_conv(&b.blocks, f);
                f(&b.post_conv);
            }
            Block::TransformerAttention(_) | Block::TransformerFfn(_) => {}
        }
    }
}

/// The most channels a transformer block among `blocks` holds for each position, 0 with none.
fn max_transformer_channels(blocks: &[Block], projections: Projections) -> i32 {
    let of_block = |block: &Block| match block {
        Block::NestedBottleneck(b) => max_transformer_channels(&b.blocks, projections),
        Block::TransformerAttention(a) => [
            projections.widest(&[
                a.q_proj.out_channels,
                a.k_proj.out_channels,
                a.v_proj.out_channels,
            ]),
            a.out_proj.in_channels,
            a.num_heads * a.q_head_dim.max(a.v_head_dim),
        ]
        .into_iter()
        .max()
        .unwrap_or(0),
        Block::TransformerFfn(b) if b.linear_gate.is_some() => b
            .num_channels
            .max(projections.widest(&[b.ffn_channels, b.ffn_channels])),
        Block::TransformerFfn(b) => b.num_channels.max(b.ffn_channels),
        Block::Ordinary(_) | Block::GlobalPooling(_) => 0,
    };
    blocks.iter().map(of_block).max().unwrap_or(0)
}

/// The most heads of an attention block among `blocks`, 0 with none.
#[cfg(all(feature = "metal", any(target_vendor = "apple", test)))]
fn max_heads(blocks: &[Block]) -> i32 {
    let of_block = |block: &Block| match block {
        Block::NestedBottleneck(b) => max_heads(&b.blocks),
        Block::TransformerAttention(a) => a.num_heads,
        Block::TransformerFfn(_) | Block::Ordinary(_) | Block::GlobalPooling(_) => 0,
    };
    blocks.iter().map(of_block).max().unwrap_or(0)
}

/// `ModelDesc::maxAttentionHeads`.
#[cfg(all(feature = "metal", any(target_vendor = "apple", test)))]
pub(crate) fn max_attention_heads(desc: &ModelDesc) -> i32 {
    max_heads(&desc.trunk.blocks)
}

/// The most channels that any activation tensor of the net holds for each board position, with
/// the transformer blocks' projections laid out as `projections`.
/// `ModelDesc::maxChannelsPerPosition`.
pub(crate) fn max_channels_per_position(desc: &ModelDesc, projections: Projections) -> i32 {
    let mut most = desc
        .trunk
        .trunk_num_channels
        .max(max_transformer_channels(&desc.trunk.blocks, projections));
    let mut conv = |c: &ConvLayerDesc| most = most.max(c.in_channels).max(c.out_channels);
    conv(&desc.trunk.initial_conv);
    for_each_block_conv(&desc.trunk.blocks, &mut conv);
    conv(&desc.policy_head.p1_conv);
    conv(&desc.policy_head.g1_conv);
    conv(&desc.policy_head.p2_conv);
    conv(&desc.value_head.v1_conv);
    conv(&desc.value_head.v_ownership_conv);
    most
}

/// Refuses a `max_batch_size` whose tensor of `elts_per_batch_row` elements for each position of
/// the batch has over `max_elements`. `ModelDesc::checkMaxBatchSizeFits`.
///
/// # Errors
///
/// The tensor does not fit, with the largest batch size that does.
pub(crate) fn check_max_batch_size_fits(
    backend_name: &str,
    tensor_description: &str,
    max_batch_size: usize,
    elts_per_batch_row: i64,
    max_elements: i64,
) -> Result<(), BackendError> {
    let batch = i64::try_from(max_batch_size).unwrap_or(i64::MAX);
    if elts_per_batch_row <= 0 || batch.saturating_mul(elts_per_batch_row) <= max_elements {
        return Ok(());
    }
    let largest = max_elements / elts_per_batch_row;
    Err(BackendError(format!(
        "{backend_name} backend: nnMaxBatchSize is {max_batch_size}, but at most {largest} is supported for this neural net at this board size ({tensor_description} would exceed {max_elements} elements). Lower nnMaxBatchSize."
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_sizes_fit_up_to_the_limit() {
        let check = |batch| check_max_batch_size_fits("CUDA", "the tensor", batch, 10, 100);
        assert!(check(10).is_ok());
        let e = check(11).unwrap_err().0;
        assert!(e.contains("nnMaxBatchSize is 11, but at most 10 is"), "{e}");
        assert!(check(usize::MAX).is_err());
        assert!(check_max_batch_size_fits("CUDA", "nothing", 11, 0, 100).is_ok());
    }

    #[test]
    fn the_widest_tensor_of_the_models() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../reference/model");
        let load = |name: &str| ModelDesc::load(&root.join(name)).unwrap();
        let b10 = load("kata1-b10c128-s1141046784-d204142634.txt.gz");
        let tf3 = load("kata1-tf3-b11c768-s11003M-d5973M-7gres.bin.gz");
        #[cfg(any(feature = "cuda", feature = "opencl", feature = "tensorrt"))]
        {
            assert_eq!(max_channels_per_position(&b10, Projections::Separate), 128);
            // The hidden channels of its FFN, over the 768 of the trunk.
            assert_eq!(max_channels_per_position(&tf3, Projections::Separate), 1152);
        }
        #[cfg(feature = "metal")]
        {
            assert_eq!(max_channels_per_position(&b10, Projections::Fused), 128);
            // Both halves of its SwiGLU, or Q, K and V.
            assert_eq!(max_channels_per_position(&tf3, Projections::Fused), 2304);
            assert_eq!(max_attention_heads(&b10), 0);
            assert!(max_attention_heads(&tf3) > 0);
        }
    }

    #[cfg(any(feature = "cuda", feature = "opencl", feature = "tensorrt"))]
    #[test]
    fn transformer_blocks_count_in_nested_blocks_too() {
        let name = "kata1-tf3-b11c768-s11003M-d5973M-7gres.bin.gz";
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../reference/model");
        let desc = ModelDesc::load(&root.join(name)).unwrap();
        let blocks = &desc.trunk.blocks;
        assert!(
            blocks
                .iter()
                .any(|b| matches!(b, Block::NestedBottleneck(_)))
        );
        let mut ffn_channels = 0;
        for block in blocks {
            if let Block::NestedBottleneck(nested) = block {
                for inner in &nested.blocks {
                    if let Block::TransformerFfn(ffn) = inner {
                        ffn_channels = ffn_channels.max(ffn.ffn_channels);
                    }
                }
            }
        }
        assert!(ffn_channels > 0);
        assert!(max_transformer_channels(blocks, Projections::Separate) >= ffn_channels);
    }
}
