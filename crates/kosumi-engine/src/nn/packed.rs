//! Weight matrices held packed for the CPU kernels, in 32 or 16 bits.

use std::cell::RefCell;

use half::slice::HalfFloatSliceExt;

use super::aligned::AlignedBuf;
use super::cpu_kernels::{self, Isa, Output, Sizes};

/// How the weights of the convolutions and matrix multiplies are held. The computation is
/// in 32-bit floats either way. KataGo's Eigen backend has only 32-bit floats; its GPU
/// backends' `useFP16` also computes in 16 bits (`DIFFERENCES.md`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WeightPrecision {
    /// 32-bit floats, as in the model file.
    #[default]
    F32,
    /// 16-bit floats, half the memory, widened to 32 bits for each multiply.
    F16,
}

/// The packed values, in the precision they are held in.
enum Weights {
    F32(AlignedBuf),
    F16(Vec<half::f16>),
}

thread_local! {
    /// Room to widen one 16-bit matrix into, reused between layers on each thread.
    static WIDENED: RefCell<AlignedBuf> = RefCell::new(AlignedBuf::default());
}

/// Matrices of the same size, packed one after another. KataGo 1.19.0
/// `cpp/neuralnet/eigenkernels.h` `PackedMatrix`, and the `winogradKernel` of `ConvLayer`.
pub(super) struct PackedMatrices {
    isa: Isa,
    in_channels: usize,
    out_channels: usize,
    /// The length of one packed matrix.
    len: usize,
    weights: Weights,
}

impl PackedMatrices {
    /// Packs `count` matrices whose elements are `weight(matrix, ic, oc)`.
    pub(super) fn new(
        (count, in_channels, out_channels): (usize, usize, usize),
        precision: WeightPrecision,
        weight: impl Fn(usize, usize, usize) -> f32,
    ) -> Self {
        let isa = Isa::detect();
        let len = cpu_kernels::packed_len(isa, in_channels, out_channels);
        let pack = |i: usize, packed: &mut [f32]| {
            cpu_kernels::pack(isa, in_channels, out_channels, packed, |ic, oc| {
                weight(i, ic, oc)
            });
        };
        let weights = match precision {
            WeightPrecision::F32 => {
                let mut all = AlignedBuf::zeroed(count * len);
                for i in 0..count {
                    pack(i, &mut all[i * len..][..len]);
                }
                Weights::F32(all)
            }
            WeightPrecision::F16 => {
                let mut one = AlignedBuf::zeroed(len);
                let mut all = vec![half::f16::ZERO; count * len];
                for i in 0..count {
                    pack(i, &mut one);
                    all[i * len..][..len].convert_from_f32_slice(&one);
                }
                Weights::F16(all)
            }
        };
        Self {
            isa,
            in_channels,
            out_channels,
            len,
            weights,
        }
    }

    /// Multiplies `rows` dense rows by matrix `i`. KataGo `PackedMatrix::apply`.
    pub(super) fn apply(
        &self,
        i: usize,
        rows: usize,
        input: &[f32],
        out: &mut [f32],
        output: Output,
    ) {
        let sizes = Sizes {
            rows,
            in_channels: self.in_channels,
            out_channels: self.out_channels,
        };
        let span = i * self.len..(i + 1) * self.len;
        let mut multiply = |packed: &[f32]| {
            cpu_kernels::multiply(
                self.isa,
                sizes,
                (input, self.in_channels),
                packed,
                (out, self.out_channels),
                output,
            );
        };
        match &self.weights {
            Weights::F32(all) => multiply(&all[span]),
            Weights::F16(all) => WIDENED.with_borrow_mut(|buf| {
                buf.grow(self.len);
                let wide = &mut buf[..self.len];
                all[span].convert_to_f32_slice(wide);
                multiply(wide);
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values that 16 bits hold exactly, so that both precisions give the same answer.
    #[test]
    fn both_precisions_multiply_by_the_matrix_asked_for() {
        let weight = |m: usize, i: usize, o: usize| (m * 100 + i * 10 + o) as f32;
        for precision in [WeightPrecision::F32, WeightPrecision::F16] {
            let matrices = PackedMatrices::new((3, 2, 3), precision, weight);
            let mut out = vec![1.0; 6];
            matrices.apply(1, 2, &[1.0, 0.0, 0.0, 2.0], &mut out, Output::Replace);
            assert_eq!(out, [100.0, 101.0, 102.0, 220.0, 222.0, 224.0]);
            matrices.apply(2, 1, &[1.0, 0.0], &mut out, Output::Add);
            assert_eq!(out, [300.0, 302.0, 304.0, 220.0, 222.0, 224.0]);
        }
    }
}
