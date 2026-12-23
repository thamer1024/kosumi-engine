//! Convolutions on the CPU.
//!
//! KataGo 1.19.0 `cpp/neuralnet/eigenbackend.cpp` `ConvLayer`: Winograd tiles for 3×3 and 5×5,
//! a matrix multiply for 1×1, and one over image patches for other sizes.

use super::super::cpu_kernels::{
    Conv3, Conv5, Isa, LARGEST_OUT_AREA, TILE, TILE_AREA, TileConv, winograd_input_tile,
    winograd_output_tile,
};
use super::super::desc::{ConvLayerDesc, ModelError};
use super::{Dims, LayerOptions, Output, PackedMatrices, SizedBuf};

/// A convolution with zero padding. KataGo `ConvLayer`.
pub(super) struct ConvLayer {
    conv_y_size: usize,
    conv_x_size: usize,
    in_channels: usize,
    pub(super) out_channels: usize,
    kernel: Kernel,
}

/// The weights of a convolution, in the form its computation takes.
enum Kernel {
    /// One matrix from a position's channels. KataGo `pointwiseKernel`.
    Pointwise(PackedMatrices),
    /// One matrix from an image patch, ordered y, x, channel. KataGo `imagePatchKernel`.
    Patches(PackedMatrices),
    /// For 3×3 and 5×5: a matrix for each point of the transformed tile. KataGo
    /// `winogradKernel`.
    Winograd(PackedMatrices),
}

/// KataGo `transform3x3_6` in `ConvLayer::ConvLayer`: the weight transform of a 3×3
/// convolution into 6×6 tiles, on one row or column.
fn transform3x3_6(a: &mut [f32; TILE]) {
    let (z0, z1, z2) = (a[0], a[1], a[2]);
    let (d0, d1, d2) = (f64::from(z0), f64::from(z1), f64::from(z2));
    a[0] = 0.25 * z0;
    a[1] = ((1.0 / 6.0) * f64::from(-z0 - z1 - z2)) as f32;
    a[2] = ((1.0 / 6.0) * f64::from(-z0 + z1 - z2)) as f32;
    a[3] = ((1.0 / 24.0) * (d0 + 2.0 * d1 + 4.0 * d2)) as f32;
    a[4] = ((1.0 / 24.0) * (d0 - 2.0 * d1 + 4.0 * d2)) as f32;
    a[5] = z2;
}

/// KataGo `transform5x5_6` in `ConvLayer::ConvLayer`: the same for a 5×5 convolution.
fn transform5x5_6(a: &mut [f32; TILE]) {
    let (z0, z1, z2, z3, z4) = (a[0], a[1], a[2], a[3], a[4]);
    let [d0, d1, d2, d3, d4] = [z0, z1, z2, z3, z4].map(f64::from);
    a[0] = 0.25 * z0;
    a[1] = ((1.0 / 6.0) * f64::from(-z0 - z1 - z2 - z3 - z4)) as f32;
    a[2] = ((1.0 / 6.0) * f64::from(-z0 + z1 - z2 + z3 - z4)) as f32;
    a[3] = ((1.0 / 24.0) * (d0 + 2.0 * d1 + 4.0 * d2 + 8.0 * d3 + 16.0 * d4)) as f32;
    a[4] = ((1.0 / 24.0) * (d0 - 2.0 * d1 + 4.0 * d2 - 8.0 * d3 + 16.0 * d4)) as f32;
    a[5] = z4;
}

/// The Winograd-transformed weights of a 3×3 or 5×5 convolution, ordered tile point, in
/// channel, out channel. KataGo `ConvLayer::ConvLayer`.
fn winograd_weights(desc: &ConvLayerDesc) -> Vec<f32> {
    let size = desc.conv_x_size as usize;
    let (ics, ocs) = (desc.in_channels as usize, desc.out_channels as usize);
    let transform = if size == 3 {
        transform3x3_6
    } else {
        transform5x5_6
    };
    let mut trans = vec![0.0; TILE_AREA * ics * ocs];
    for (i, weights) in desc.weights.chunks_exact(size * size).enumerate() {
        let (oc, ic) = (i / ics, i % ics);
        let mut tmp = [[0.0f32; TILE]; TILE];
        for (row, w) in tmp.iter_mut().zip(weights.chunks_exact(size)) {
            row[..size].copy_from_slice(w);
            transform(row);
        }
        for x in 0..TILE {
            let mut col = tmp.map(|row| row[x]);
            transform(&mut col);
            for (row, v) in tmp.iter_mut().zip(col) {
                row[x] = v;
            }
        }
        for (point, &v) in tmp.as_flattened().iter().enumerate() {
            trans[(point * ics + ic) * ocs + oc] = v;
        }
    }
    trans
}

/// The index of `(x, y)` on board `n`, or `None` off the board.
fn position(d: Dims, n: usize, y: isize, x: isize) -> Option<usize> {
    let y = usize::try_from(y).ok().filter(|&y| y < d.y_len)?;
    let x = usize::try_from(x).ok().filter(|&x| x < d.x_len)?;
    Some((n * d.y_len + y) * d.x_len + x)
}

impl ConvLayer {
    #[cfg(test)]
    pub(super) fn new(desc: &ConvLayerDesc) -> Result<Self, ModelError> {
        Self::with(
            desc,
            LayerOptions {
                precision: super::WeightPrecision::F32,
                winograd: true,
            },
        )
    }

    /// KataGo `ConvLayer::ConvLayer`, or without Winograd tiles when `p.winograd` is false.
    pub(super) fn with(desc: &ConvLayerDesc, p: LayerOptions) -> Result<Self, ModelError> {
        if desc.dilation_x != 1 || desc.dilation_y != 1 {
            return Err(ModelError(
                "Eigen backend: Encountered convolution dilation factors other than 1, not supported".to_owned(),
            ));
        }
        let (ys, xs) = (desc.conv_y_size as usize, desc.conv_x_size as usize);
        let (ics, ocs) = (desc.in_channels as usize, desc.out_channels as usize);
        let kernel = match (ys, xs) {
            (1, 1) => Kernel::Pointwise(PackedMatrices::new(
                (1, ics, ocs),
                p.precision,
                |_, ic, oc| desc.weights[oc * ics + ic],
            )),
            (3, 3) | (5, 5) if p.winograd => {
                let trans = winograd_weights(desc);
                Kernel::Winograd(PackedMatrices::new(
                    (TILE_AREA, ics, ocs),
                    p.precision,
                    |point, ic, oc| trans[(point * ics + ic) * ocs + oc],
                ))
            }
            _ => Kernel::Patches(PackedMatrices::new(
                (1, ys * xs * ics, ocs),
                p.precision,
                |_, i, oc| desc.weights[(oc * ics + i % ics) * ys * xs + i / ics],
            )),
        };
        Ok(Self {
            conv_y_size: ys,
            conv_x_size: xs,
            in_channels: ics,
            out_channels: ocs,
            kernel,
        })
    }

    /// KataGo `ConvLayer::apply`.
    pub(super) fn apply(&self, d: Dims, input: &[f32], out: &mut [f32], output: Output) {
        match &self.kernel {
            Kernel::Pointwise(w) => w.apply(0, d.rows(), input, out, output),
            Kernel::Patches(w) => self.apply_patches(d, w, input, out, output),
            Kernel::Winograd(w) if self.conv_x_size == 5 => {
                self.apply_winograd::<Conv5>(d, w, input, out, output);
            }
            Kernel::Winograd(w) => self.apply_winograd::<Conv3>(d, w, input, out, output),
        }
    }

    /// KataGo `ConvLayer::applyWinograd`: 6×6 input tiles, and one matrix multiply for each
    /// of their points.
    fn apply_winograd<C: TileConv>(
        &self,
        d: Dims,
        kernel: &PackedMatrices,
        input: &[f32],
        out: &mut [f32],
        output: Output,
    ) {
        let isa = Isa::detect();
        let (ic, oc) = (self.in_channels, self.out_channels);
        let offset = (self.conv_x_size / 2) as isize;
        let (tiles_y, tiles_x) = (d.y_len.div_ceil(C::OUT), d.x_len.div_ceil(C::OUT));
        let tiles = d.batch * tiles_y * tiles_x;
        // The board and the first position of each tile's output.
        let corner = |tile: usize| {
            let (n, in_board) = (tile / (tiles_y * tiles_x), tile % (tiles_y * tiles_x));
            let (y, x) = (in_board / tiles_x * C::OUT, in_board % tiles_x * C::OUT);
            (n, y as isize, x as isize)
        };
        let (in_stride, out_stride) = (tiles * ic, tiles * oc);
        let mut trans_in = SizedBuf::new(TILE_AREA * in_stride);
        let mut trans_out = SizedBuf::new(TILE_AREA * out_stride);
        let mut zeros = SizedBuf::new(ic);
        zeros.fill(0.0);
        for tile in 0..tiles {
            let (n, y, x) = corner(tile);
            let src: [&[f32]; TILE_AREA] = std::array::from_fn(|i| {
                let (dy, dx) = ((i / TILE) as isize, (i % TILE) as isize);
                position(d, n, y + dy - offset, x + dx - offset)
                    .map_or(&zeros[..], |at| &input[at * ic..][..ic])
            });
            winograd_input_tile(isa, &src, &mut trans_in[tile * ic..], in_stride);
        }
        for point in 0..TILE_AREA {
            kernel.apply(
                point,
                tiles,
                &trans_in[point * in_stride..][..in_stride],
                &mut trans_out[point * out_stride..][..out_stride],
                Output::Replace,
            );
        }
        for tile in 0..tiles {
            let (n, y, x) = corner(tile);
            let places: [Option<usize>; LARGEST_OUT_AREA] = std::array::from_fn(|i| {
                let (dy, dx) = (i / C::OUT, i % C::OUT);
                // A 5×5 convolution's tile has fewer points than there is room for.
                (dy < C::OUT)
                    .then(|| position(d, n, y + dy as isize, x + dx as isize))
                    .flatten()
                    .map(|at| at * oc)
            });
            let src = &trans_out[tile * oc..];
            winograd_output_tile::<C>(isa, oc, (src, out_stride), out, &places, output);
        }
    }

    /// KataGo `ConvLayer::apply` for other sizes: one matrix multiply over image patches.
    fn apply_patches(
        &self,
        d: Dims,
        w: &PackedMatrices,
        input: &[f32],
        out: &mut [f32],
        output: Output,
    ) {
        let ic = self.in_channels;
        let (ry, rx) = (
            (self.conv_y_size / 2) as isize,
            (self.conv_x_size / 2) as isize,
        );
        let patch_len = self.conv_y_size * self.conv_x_size * ic;
        let mut patches = SizedBuf::new(d.rows() * patch_len);
        for (row, patch) in patches.chunks_exact_mut(patch_len).enumerate() {
            let (n, at) = (row / d.area(), row % d.area());
            let (y, x) = ((at / d.x_len) as isize - ry, (at % d.x_len) as isize - rx);
            for (i, point) in patch.chunks_exact_mut(ic).enumerate() {
                let (dy, dx) = (i / self.conv_x_size, i % self.conv_x_size);
                match position(d, n, y + dy as isize, x + dx as isize) {
                    Some(at) => point.copy_from_slice(&input[at * ic..][..ic]),
                    // The reused buffer holds old values.
                    None => point.fill(0.0),
                }
            }
        }
        w.apply(0, d.rows(), &patches, out, output);
    }
}
