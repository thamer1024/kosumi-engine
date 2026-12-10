//! One forward pass of the net on the CPU, in 32-bit floats.
//!
//! Follows KataGo 1.18.1 `cpp/neuralnet/eigenbackend.cpp`: the same layers in the same order,
//! with every tensor laid out NHWC (`[batch][y][x][channel]`), which is the memory order of
//! KataGo's column-major `(channel, x, y, batch)` tensors. 3×3 and 5×5 convolutions use
//! KataGo's Winograd tiles; other sizes one matrix multiply over image patches, as KataGo's
//! `extract_image_patches`. The matrix multiplies are the `gemm` crate's, not Eigen's.

use std::cell::RefCell;
use std::collections::HashMap;

use super::desc::{
    Activation, ActivationLayerDesc, BatchNormLayerDesc, Block, ConvLayerDesc, MatBiasLayerDesc,
    MatMulLayerDesc, ModelDesc, ModelError, PolicyHeadDesc, SgfMetadataEncoderDesc, TrunkDesc,
    TrunkTip, ValueHeadDesc,
};

use super::backend::{Backend, BackendError, BatchPolicy, NetInput, NetOutput};

#[path = "transformer.rs"]
pub(crate) mod transformer;

use transformer::{AttentionBlock, FfnBlock, RmsNorm};

/// `dst = lhs × rhs` (or `dst += lhs × rhs` when `accumulate`), all row-major: `lhs` is
/// `m × k`, `rhs` is `k × n` and `dst` is `m × n`.
fn mat_mul(
    m: usize,
    n: usize,
    k: usize,
    lhs: &[f32],
    rhs: &[f32],
    dst: &mut [f32],
    accumulate: bool,
) {
    assert!(
        lhs.len() >= m * k && rhs.len() >= k * n && dst.len() >= m * n,
        "matrix sizes"
    );
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        if !accumulate {
            dst[..m * n].fill(0.0);
        }
        return;
    }
    let (rs_dst, rs_lhs, rs_rhs) = (n as isize, k as isize, n as isize);
    // SAFETY: the assert above keeps every element `gemm` touches, row `i < m` at `i * rs` and
    // column `j` at `j * 1`, inside the slices; `dst` does not alias `lhs` or `rhs` because it is
    // borrowed mutably.
    unsafe {
        gemm::gemm(
            m,
            n,
            k,
            dst.as_mut_ptr(),
            1,
            rs_dst,
            accumulate,
            lhs.as_ptr(),
            1,
            rs_lhs,
            rhs.as_ptr(),
            1,
            rs_rhs,
            1.0,
            1.0,
            false,
            false,
            false,
            gemm::Parallelism::None,
        );
    }
}

thread_local! {
    /// The scratch buffers of the thread that runs the net, by length. KataGo
    /// `SimpleAllocator` in `ScratchBuffers`, one per `ComputeHandle`; here one per thread,
    /// since the evaluations run on the threads that ask for them.
    static SCRATCH: RefCell<HashMap<usize, Vec<Vec<f32>>>> = RefCell::new(HashMap::new());
}

/// A scratch buffer taken from this thread's [`SCRATCH`] and put back when dropped. KataGo
/// `SizedBuf` (`cpp/core/simpleallocator.h`): reused buffers keep their old contents, so
/// whoever takes one writes all of it.
struct SizedBuf {
    buf: Vec<f32>,
}

impl SizedBuf {
    /// KataGo `SizedBuf::SizedBuf`.
    fn new(size: usize) -> Self {
        let buf = SCRATCH
            .with(|s| s.borrow_mut().get_mut(&size).and_then(Vec::pop))
            .unwrap_or_else(|| vec![0.0; size]);
        Self { buf }
    }
}

impl Drop for SizedBuf {
    /// KataGo `SizedBuf::~SizedBuf`.
    fn drop(&mut self) {
        let buf = std::mem::take(&mut self.buf);
        // At thread exit the pool may be gone already; the buffer is then just freed.
        let _ = SCRATCH.try_with(|s| s.borrow_mut().entry(buf.len()).or_default().push(buf));
    }
}

impl std::ops::Deref for SizedBuf {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        &self.buf
    }
}

impl std::ops::DerefMut for SizedBuf {
    fn deref_mut(&mut self) -> &mut [f32] {
        &mut self.buf
    }
}

/// The board size the net runs at and the batch size.
#[derive(Debug, Clone, Copy)]
struct Dims {
    batch: usize,
    x_len: usize,
    y_len: usize,
}

impl Dims {
    fn area(self) -> usize {
        self.x_len * self.y_len
    }
    fn rows(self) -> usize {
        self.batch * self.area()
    }
}

/// The board mask, channel 0 of the spatial input, and its sum per batch row.
struct Mask {
    mask: Vec<f32>,
    sum: Vec<f32>,
}

/// KataGo `ActivationLayer`, applied to one value.
fn activate(x: f32, activation: Activation) -> f32 {
    match activation {
        Activation::Identity => x,
        Activation::Relu => x.max(0.0),
        Activation::Mish => mish(x),
        Activation::Silu => silu(x),
        Activation::MishScale8 => mish(8.0 * x) / 8.0,
    }
}

/// Mish, `x tanh(ln(1 + e^x))`. KataGo's Eigen backend computes it as written, with Eigen's
/// vectorized `exp`, `log1p` and `tanh`; here `tanh(ln(1 + e^x))` is `n / (n + 2)` with
/// `n = e^x (e^x + 2)`, the same value from one [`exp_approx`], so that a loop of it is
/// vectorized (DIFFERENCES.md). `x` is capped at 20 as KataGo caps it, where the factor is 1.
fn mish(x: f32) -> f32 {
    let e = exp_approx(x.min(20.0));
    let n = e * (e + 2.0);
    x * (n / (n + 2.0))
}

/// SiLU, `x / (1 + e^-x)`. KataGo `ActivationLayer`, with [`exp_approx`] as in [`mish`].
fn silu(x: f32) -> f32 {
    x / (exp_approx(-x) + 1.0)
}

/// `e^x` in plain arithmetic, so that loops of it are vectorized where `f32::exp` is a call
/// per value (as `mul_add` would be without FMA in the target). Eigen 3.4 `pexp_float` (`GenericPacketMathFunctions.h`), which KataGo's Eigen
/// backend uses: `x = m ln 2 + r`, Cephes' polynomial for `e^r`, scaled by `2^m`. Inputs are
/// clamped to [-87, 88], where `2^m` stays a normal float; `e^-87` is about 1.6e-38.
fn exp_approx(x: f32) -> f32 {
    const LN2_HI: f32 = 0.693_359_4;
    const LN2_LO: f32 = -2.121_944_4e-4;
    const P: [f32; 6] = [
        1.987_569_1e-4,
        1.398_199_9e-3,
        8.333_452e-3,
        4.166_579_6e-2,
        1.666_666_5e-1,
        // Cephes' 5.0000001201e-1, which is 0.5 in 32 bits.
        0.5,
    ];
    // Adding 1.5 × 2^23 rounds to an integer, which then sits in the low bits.
    const ROUND: f32 = 12_582_912.0;
    let x = x.clamp(-87.0, 88.0);
    let shifted = x * std::f32::consts::LOG2_E + ROUND;
    let m = shifted - ROUND;
    let r = (x - m * LN2_HI) - m * LN2_LO;
    let y = P[1..].iter().fold(P[0], |y, &p| y * r + p);
    let y = y * (r * r) + r + 1.0;
    #[expect(
        clippy::cast_sign_loss,
        reason = "m + 127 is in 1..=254 after the clamp"
    )]
    let scale = f32::from_bits(
        ((shifted.to_bits().wrapping_sub(ROUND.to_bits()) as i32 + 127) as u32) << 23,
    );
    y * scale
}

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

/// How the CPU net holds its weights and computes its convolutions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LayerOptions {
    /// The precision the weights are held in.
    pub(crate) precision: WeightPrecision,
    /// Computes 3×3 and 5×5 convolutions with KataGo's Winograd tiles (faster, the 3×3
    /// weights four times the size), or else with image patches (`eigenUseWinograd`,
    /// DIFFERENCES.md).
    pub(crate) winograd: bool,
}

/// A layer's weights, in the precision they are held in.
enum Weights {
    F32(Vec<f32>),
    F16(Vec<half::f16>),
}

thread_local! {
    /// Room to widen 16-bit weights into, reused between layers on each thread.
    static WIDENED: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

impl Weights {
    fn new(weights: Vec<f32>, p: WeightPrecision) -> Self {
        match p {
            WeightPrecision::F32 => Self::F32(weights),
            WeightPrecision::F16 => {
                Self::F16(weights.iter().map(|&w| half::f16::from_f32(w)).collect())
            }
        }
    }

    /// Calls `f` with the weights as 32-bit floats.
    fn with_f32<R>(&self, f: impl FnOnce(&[f32]) -> R) -> R {
        match self {
            Self::F32(w) => f(w),
            Self::F16(w) => WIDENED.with(|cell| {
                // Taken out of the cell, so that a call inside `f` finds it empty and does
                // not borrow it twice.
                let mut buf = cell.take();
                buf.clear();
                buf.extend(w.iter().map(|x| x.to_f32()));
                let result = f(&buf);
                cell.replace(buf);
                result
            }),
        }
    }
}

/// The side of KataGo's Winograd input tiles. KataGo 1.18.1 `eigenbackend.cpp`
/// `ConvLayer`, `inTileXSize` and `inTileYSize`.
const IN_TILE: usize = 6;
/// The points of one input tile.
const IN_TILE_AREA: usize = IN_TILE * IN_TILE;

/// A convolution with zero padding. KataGo `ConvLayer`.
struct ConvLayer {
    conv_y_size: usize,
    conv_x_size: usize,
    in_channels: usize,
    out_channels: usize,
    kernel: ConvKernel,
}

/// The weights of a convolution, in the form its computation takes.
enum ConvKernel {
    /// Ordered y, x, in channel, out channel: a `(y x ic) × oc` matrix. KataGo
    /// `imagePatchKernel`.
    Patches(Weights),
    /// For 3×3 and 5×5: the Winograd-transformed weights, ordered tile point, in channel, out
    /// channel: 36 `ic × oc` matrices. KataGo `winogradKernel`.
    Winograd(Weights),
}

/// KataGo `transform3x3_6` in `ConvLayer::ConvLayer`: the weight transform of a 3×3
/// convolution into 6×6 tiles, on one row or column.
fn transform3x3_6(a: &mut [f32; IN_TILE]) {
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
fn transform5x5_6(a: &mut [f32; IN_TILE]) {
    let (z0, z1, z2, z3, z4) = (a[0], a[1], a[2], a[3], a[4]);
    let [d0, d1, d2, d3, d4] = [z0, z1, z2, z3, z4].map(f64::from);
    a[0] = 0.25 * z0;
    a[1] = ((1.0 / 6.0) * f64::from(-z0 - z1 - z2 - z3 - z4)) as f32;
    a[2] = ((1.0 / 6.0) * f64::from(-z0 + z1 - z2 + z3 - z4)) as f32;
    a[3] = ((1.0 / 24.0) * (d0 + 2.0 * d1 + 4.0 * d2 + 8.0 * d3 + 16.0 * d4)) as f32;
    a[4] = ((1.0 / 24.0) * (d0 - 2.0 * d1 + 4.0 * d2 - 8.0 * d3 + 16.0 * d4)) as f32;
    a[5] = z4;
}

/// Six disjoint channel vectors of a tile: the `channels`-long pieces `first`,
/// `first + step`, ... of `tile`.
fn six_rows(tile: &mut [f32], channels: usize, first: usize, step: usize) -> [&mut [f32]; IN_TILE] {
    let mut rows = tile.chunks_exact_mut(channels).skip(first).step_by(step);
    std::array::from_fn(|_| rows.next().expect("six rows in a tile"))
}

/// KataGo `ConvLayer::apply`'s input transform of six points, for every channel.
fn winograd_in(t: [&mut [f32]; IN_TILE]) {
    let [t0, t1, t2, t3, t4, t5] = t;
    for (((((t0, t1), t2), t3), t4), t5) in t0
        .iter_mut()
        .zip(t1.iter_mut())
        .zip(t2.iter_mut())
        .zip(t3.iter_mut())
        .zip(t4.iter_mut())
        .zip(t5.iter_mut())
    {
        let (z0, z1, z2, z3, z4, z5) = (*t0, *t1, *t2, *t3, *t4, *t5);
        *t0 = 4.0 * z0 - 5.0 * z2 + z4;
        *t1 = -4.0 * z1 - 4.0 * z2 + z3 + z4;
        *t2 = 4.0 * z1 - 4.0 * z2 - z3 + z4;
        *t3 = -2.0 * z1 - z2 + 2.0 * z3 + z4;
        *t4 = 2.0 * z1 - z2 - 2.0 * z3 + z4;
        *t5 = 4.0 * z1 - 5.0 * z3 + z5;
    }
}

/// KataGo `ConvLayer::apply`'s output transform of six points into `out_tile` (4 for 3×3, 2
/// for 5×5), for every channel.
fn winograd_out(t: [&mut [f32]; IN_TILE], out_tile: usize) {
    let [t0, t1, t2, t3, t4, t5] = t;
    for (((((t0, t1), t2), t3), t4), t5) in t0
        .iter_mut()
        .zip(t1.iter_mut())
        .zip(t2.iter_mut())
        .zip(t3.iter_mut())
        .zip(t4.iter_mut())
        .zip(t5.iter())
    {
        let (z0, z1, z2, z3, z4, z5) = (*t0, *t1, *t2, *t3, *t4, *t5);
        *t0 = z0 + z1 + z2 + z3 + z4;
        if out_tile == 2 {
            *t1 = (z1 - z2) + 2.0 * (z3 - z4) + z5;
        } else {
            *t1 = (z1 - z2) + 2.0 * (z3 - z4);
            *t2 = (z1 + z2) + 4.0 * (z3 + z4);
            *t3 = (z1 - z2) + 8.0 * (z3 - z4) + z5;
        }
    }
}

impl ConvLayer {
    #[cfg(test)]
    fn new(desc: &ConvLayerDesc) -> Result<Self, ModelError> {
        Self::with(
            desc,
            LayerOptions {
                precision: WeightPrecision::F32,
                winograd: true,
            },
        )
    }

    /// KataGo `ConvLayer::ConvLayer`, or with image patches for every size when
    /// `p.winograd` is false.
    fn with(desc: &ConvLayerDesc, p: LayerOptions) -> Result<Self, ModelError> {
        if desc.dilation_x != 1 || desc.dilation_y != 1 {
            return Err(ModelError(
                "Eigen backend: Encountered convolution dilation factors other than 1, not supported".to_owned(),
            ));
        }
        let (ys, xs) = (desc.conv_y_size as usize, desc.conv_x_size as usize);
        let (ics, ocs) = (desc.in_channels as usize, desc.out_channels as usize);
        let at = |oc: usize, ic: usize, y: usize, x: usize| {
            desc.weights[((oc * ics + ic) * ys + y) * xs + x]
        };
        if p.winograd && ((xs, ys) == (3, 3) || (xs, ys) == (5, 5)) {
            let transform = if xs == 3 {
                transform3x3_6
            } else {
                transform5x5_6
            };
            let mut trans = vec![0.0; IN_TILE_AREA * ics * ocs];
            for oc in 0..ocs {
                for ic in 0..ics {
                    let mut tmp = [[0.0f32; IN_TILE]; IN_TILE];
                    for (y, row) in tmp.iter_mut().enumerate().take(ys) {
                        for (x, v) in row.iter_mut().enumerate().take(xs) {
                            *v = at(oc, ic, y, x);
                        }
                    }
                    for row in tmp.iter_mut().take(ys) {
                        transform(row);
                    }
                    for x in 0..IN_TILE {
                        let mut col = tmp.map(|row| row[x]);
                        transform(&mut col);
                        for (row, v) in tmp.iter_mut().zip(col) {
                            row[x] = v;
                        }
                    }
                    for (y, row) in tmp.iter().enumerate() {
                        for (x, &v) in row.iter().enumerate() {
                            trans[((y * IN_TILE + x) * ics + ic) * ocs + oc] = v;
                        }
                    }
                }
            }
            return Ok(Self {
                conv_y_size: ys,
                conv_x_size: xs,
                in_channels: ics,
                out_channels: ocs,
                kernel: ConvKernel::Winograd(Weights::new(trans, p.precision)),
            });
        }
        let mut weights = vec![0.0; desc.weights.len()];
        for oc in 0..ocs {
            for ic in 0..ics {
                for y in 0..ys {
                    for x in 0..xs {
                        weights[((y * xs + x) * ics + ic) * ocs + oc] = at(oc, ic, y, x);
                    }
                }
            }
        }
        Ok(Self {
            conv_y_size: ys,
            conv_x_size: xs,
            in_channels: ics,
            out_channels: ocs,
            kernel: ConvKernel::Patches(Weights::new(weights, p.precision)),
        })
    }

    /// KataGo `ConvLayer::apply`.
    fn apply(&self, d: Dims, input: &[f32], output: &mut [f32], accumulate: bool) {
        match &self.kernel {
            ConvKernel::Winograd(w) => {
                w.with_f32(|w| self.apply_winograd(d, w, input, output, accumulate));
            }
            ConvKernel::Patches(w) => {
                w.with_f32(|w| self.apply_patches(d, w, input, output, accumulate));
            }
        }
    }

    /// KataGo `ConvLayer::apply` for 3×3 and 5×5: Winograd F(4×4, 3×3) or F(2×2, 5×5) on
    /// 6×6 input tiles, one matrix multiply per tile point.
    fn apply_winograd(
        &self,
        d: Dims,
        kernel: &[f32],
        input: &[f32],
        output: &mut [f32],
        accumulate: bool,
    ) {
        let (ic, oc) = (self.in_channels, self.out_channels);
        let five = self.conv_x_size == 5;
        let out_tile = if five { 2 } else { 4 };
        let offset: isize = if five { -2 } else { -1 };
        let tiles_x = d.x_len.div_ceil(out_tile);
        let tiles_y = d.y_len.div_ceil(out_tile);
        let tiles = d.batch * tiles_y * tiles_x;
        let mut tile = SizedBuf::new(IN_TILE_AREA * ic.max(oc));
        let mut trans_in = SizedBuf::new(IN_TILE_AREA * tiles * ic);
        let mut trans_out = SizedBuf::new(IN_TILE_AREA * tiles * oc);
        let tile_indices = (0..d.batch)
            .flat_map(|n| (0..tiles_y).flat_map(move |ty| (0..tiles_x).map(move |tx| (n, ty, tx))));
        for (b, (n, ty, tx)) in tile_indices.clone().enumerate() {
            for dy in 0..IN_TILE {
                for dx in 0..IN_TILE {
                    let x = (tx * out_tile + dx) as isize + offset;
                    let y = (ty * out_tile + dy) as isize + offset;
                    let dst = &mut tile[(dy * IN_TILE + dx) * ic..][..ic];
                    if x < 0 || y < 0 || x >= d.x_len as isize || y >= d.y_len as isize {
                        dst.fill(0.0);
                    } else {
                        let src = ((n * d.y_len + y as usize) * d.x_len + x as usize) * ic;
                        dst.copy_from_slice(&input[src..src + ic]);
                    }
                }
            }
            for sub_y in 0..IN_TILE {
                winograd_in(six_rows(&mut tile, ic, sub_y * IN_TILE, 1));
            }
            for sub_x in 0..IN_TILE {
                winograd_in(six_rows(&mut tile, ic, sub_x, IN_TILE));
            }
            for sub in 0..IN_TILE_AREA {
                trans_in[(sub * tiles + b) * ic..][..ic].copy_from_slice(&tile[sub * ic..][..ic]);
            }
        }
        for sub in 0..IN_TILE_AREA {
            mat_mul(
                tiles,
                oc,
                ic,
                &trans_in[sub * tiles * ic..][..tiles * ic],
                &kernel[sub * ic * oc..][..ic * oc],
                &mut trans_out[sub * tiles * oc..][..tiles * oc],
                false,
            );
        }
        for (b, (n, ty, tx)) in tile_indices.enumerate() {
            for sub in 0..IN_TILE_AREA {
                tile[sub * oc..][..oc].copy_from_slice(&trans_out[(sub * tiles + b) * oc..][..oc]);
            }
            for sub_y in 0..IN_TILE {
                winograd_out(six_rows(&mut tile, oc, sub_y * IN_TILE, 1), out_tile);
            }
            for sub_x in 0..out_tile {
                winograd_out(six_rows(&mut tile, oc, sub_x, IN_TILE), out_tile);
            }
            for dy in 0..out_tile {
                for dx in 0..out_tile {
                    let (x, y) = (tx * out_tile + dx, ty * out_tile + dy);
                    if x >= d.x_len || y >= d.y_len {
                        continue;
                    }
                    let src = &tile[(dy * IN_TILE + dx) * oc..][..oc];
                    let dst = &mut output[((n * d.y_len + y) * d.x_len + x) * oc..][..oc];
                    if accumulate {
                        for (o, s) in dst.iter_mut().zip(src) {
                            *o += s;
                        }
                    } else {
                        dst.copy_from_slice(src);
                    }
                }
            }
        }
    }

    /// KataGo `ConvLayer::apply` for other sizes: one matrix multiply over image patches.
    fn apply_patches(
        &self,
        d: Dims,
        w: &[f32],
        input: &[f32],
        output: &mut [f32],
        accumulate: bool,
    ) {
        let rows = d.rows();
        if self.conv_x_size == 1 && self.conv_y_size == 1 {
            mat_mul(
                rows,
                self.out_channels,
                self.in_channels,
                input,
                w,
                output,
                accumulate,
            );
            return;
        }
        let ic = self.in_channels;
        let patch_len = self.conv_y_size * self.conv_x_size * ic;
        let (ry, rx) = (
            (self.conv_y_size / 2) as isize,
            (self.conv_x_size / 2) as isize,
        );
        let mut patches = SizedBuf::new(rows * patch_len);
        for (row, patch) in patches.chunks_exact_mut(patch_len).enumerate() {
            let n = row / d.area();
            let (y, x) = (
                (row % d.area() / d.x_len) as isize,
                (row % d.x_len) as isize,
            );
            for dy in 0..self.conv_y_size as isize {
                let sy = y + dy - ry;
                for dx in 0..self.conv_x_size as isize {
                    let sx = x + dx - rx;
                    let dst = (dy as usize * self.conv_x_size + dx as usize) * ic;
                    // The reused buffer holds old values: the padding is written as zeros.
                    if sy < 0 || sy >= d.y_len as isize || sx < 0 || sx >= d.x_len as isize {
                        patch[dst..dst + ic].fill(0.0);
                        continue;
                    }
                    let src = ((n * d.y_len + sy as usize) * d.x_len + sx as usize) * ic;
                    patch[dst..dst + ic].copy_from_slice(&input[src..src + ic]);
                }
            }
        }
        mat_mul(
            rows,
            self.out_channels,
            patch_len,
            &patches,
            w,
            output,
            accumulate,
        );
    }
}

/// A batch norm with its activation, zero off the board. KataGo `BatchNormLayer`.
struct BatchNormLayer {
    scale: Vec<f32>,
    bias: Vec<f32>,
    activation: Activation,
}

impl BatchNormLayer {
    fn new(desc: &BatchNormLayerDesc, act: &ActivationLayerDesc) -> Self {
        Self {
            scale: desc.merged_scale.clone(),
            bias: desc.merged_bias.clone(),
            activation: act.activation,
        }
    }

    fn apply(&self, mask: &Mask, input: &[f32], output: &mut [f32]) {
        // One loop for each activation, so that each is vectorized.
        match self.activation {
            Activation::Identity => self.apply_with(mask, input, output, |x| x),
            Activation::Relu => self.apply_with(mask, input, output, |x| x.max(0.0)),
            Activation::Mish => self.apply_with(mask, input, output, mish),
            Activation::Silu => self.apply_with(mask, input, output, silu),
            Activation::MishScale8 => {
                self.apply_with(mask, input, output, |x| mish(8.0 * x) / 8.0);
            }
        }
    }

    fn apply_with(&self, mask: &Mask, input: &[f32], output: &mut [f32], act: impl Fn(f32) -> f32) {
        let c = self.scale.len();
        for ((out, inp), &m) in output
            .chunks_exact_mut(c)
            .zip(input.chunks_exact(c))
            .zip(&mask.mask)
        {
            if m == 1.0 {
                for (((o, &x), &s), &b) in out.iter_mut().zip(inp).zip(&self.scale).zip(&self.bias)
                {
                    *o = act(x * s + b);
                }
            } else {
                out.fill(0.0);
            }
        }
    }
}

/// KataGo `MatMulLayer`: `out[n] = in[n] × weights`.
struct MatMulLayer {
    in_channels: usize,
    out_channels: usize,
    /// `in × out`, as in the model file.
    weights: Weights,
}

impl MatMulLayer {
    #[cfg(test)]
    fn new(desc: &MatMulLayerDesc) -> Self {
        Self::with(desc, WeightPrecision::F32)
    }

    fn with(desc: &MatMulLayerDesc, p: WeightPrecision) -> Self {
        Self {
            in_channels: desc.in_channels as usize,
            out_channels: desc.out_channels as usize,
            weights: Weights::new(desc.weights.clone(), p),
        }
    }

    fn apply(&self, batch: usize, input: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0; batch * self.out_channels];
        self.weights.with_f32(|w| {
            mat_mul(
                batch,
                self.out_channels,
                self.in_channels,
                input,
                w,
                &mut out,
                false,
            );
        });
        out
    }
}

/// KataGo `MatBiasLayer`.
fn add_bias(desc: &MatBiasLayerDesc, values: &mut [f32]) {
    for row in values.chunks_exact_mut(desc.weights.len()) {
        row.iter_mut().zip(&desc.weights).for_each(|(v, b)| *v += b);
    }
}

fn activate_all(act: &ActivationLayerDesc, values: &mut [f32]) {
    values
        .iter_mut()
        .for_each(|v| *v = activate(*v, act.activation));
}

/// Adds one bias per batch row and channel to every position. KataGo `addNCBiasInplace`.
fn add_nc_bias(d: Dims, values: &mut [f32], bias: &[f32]) {
    let c = bias.len() / d.batch;
    for (n, rows) in values.chunks_exact_mut(d.area() * c).enumerate() {
        let b = &bias[n * c..(n + 1) * c];
        for row in rows.chunks_exact_mut(c) {
            row.iter_mut().zip(b).for_each(|(v, b)| *v += b);
        }
    }
}

/// Mean, scaled mean and max over the board of each channel. KataGo `poolRowsGPool`.
fn pool_rows_gpool(d: Dims, mask: &Mask, input: &[f32]) -> Vec<f32> {
    let c = input.len() / d.rows();
    let mut out = vec![0.0; d.batch * c * 3];
    for n in 0..d.batch {
        let o = &mut out[n * 3 * c..(n + 1) * 3 * c];
        for ch in 0..c {
            let (mut s, mut m) = (0.0f32, -1.0f32);
            for pos in 0..d.area() {
                let x = input[(n * d.area() + pos) * c + ch];
                s += x;
                // Off the board the input is 0, so x + mask - 1 is -1 there, below any activation.
                m = m.max(x + (mask.mask[n * d.area() + pos] - 1.0));
            }
            let div = mask.sum[n];
            let mean = s / div;
            o[ch] = mean;
            o[ch + c] = mean * (div.sqrt() - 14.0) * 0.1;
            o[ch + 2 * c] = m;
        }
    }
    out
}

/// Mean and two scaled means of each channel. KataGo `poolRowsValueHead`.
fn pool_rows_value_head(d: Dims, mask: &Mask, input: &[f32]) -> Vec<f32> {
    let c = input.len() / d.rows();
    let mut out = vec![0.0; d.batch * c * 3];
    for n in 0..d.batch {
        let o = &mut out[n * 3 * c..(n + 1) * 3 * c];
        for ch in 0..c {
            let mut s = 0.0f32;
            for pos in 0..d.area() {
                s += input[(n * d.area() + pos) * c + ch];
            }
            let div = mask.sum[n];
            let sqrt_div = div.sqrt();
            let mean = s / div;
            o[ch] = mean;
            o[ch + c] = mean * (sqrt_div - 14.0) * 0.1;
            o[ch + 2 * c] = mean * ((sqrt_div - 14.0) * (sqrt_div - 14.0) * 0.01 - 0.1);
        }
    }
    out
}

/// A batch norm and activation followed by a convolution. KataGo `NormActConv`.
struct NormActConv {
    norm: BatchNormLayer,
    conv: ConvLayer,
}

impl NormActConv {
    fn new(
        bn: &BatchNormLayerDesc,
        act: &ActivationLayerDesc,
        conv: &ConvLayerDesc,
        p: LayerOptions,
    ) -> Result<Self, ModelError> {
        Ok(Self {
            norm: BatchNormLayer::new(bn, act),
            conv: ConvLayer::with(conv, p)?,
        })
    }

    /// Applies the norm to `input` and the convolution to the result, into `output`.
    fn apply(&self, d: Dims, mask: &Mask, input: &[f32], output: &mut [f32], accumulate: bool) {
        let mut normed = SizedBuf::new(input.len());
        self.norm.apply(mask, input, &mut normed);
        self.conv.apply(d, &normed, output, accumulate);
    }
}

/// KataGo `GlobalPoolingResidualBlock`.
struct GlobalPoolingBlock {
    pre_bn: BatchNormLayer,
    regular_conv: ConvLayer,
    gpool_conv: ConvLayer,
    gpool_bn: BatchNormLayer,
    gpool_to_bias_mul: MatMulLayer,
    norm_act_conv2: NormActConv,
}

/// A block of the trunk, ready to run. KataGo `ResidualBlockIntf` and its kinds.
enum ResidualBlock {
    Ordinary(NormActConv, NormActConv),
    GlobalPooling(Box<GlobalPoolingBlock>),
    NestedBottleneck(NormActConv, Vec<ResidualBlock>, NormActConv),
    TransformerAttention(Box<AttentionBlock>),
    TransformerFfn(Box<FfnBlock>),
}

impl ResidualBlock {
    fn new(block: &Block, p: LayerOptions) -> Result<Self, ModelError> {
        Ok(match block {
            Block::Ordinary(b) => Self::Ordinary(
                NormActConv::new(&b.pre_bn, &b.pre_activation, &b.regular_conv, p)?,
                NormActConv::new(&b.mid_bn, &b.mid_activation, &b.final_conv, p)?,
            ),
            Block::GlobalPooling(b) => Self::GlobalPooling(Box::new(GlobalPoolingBlock {
                pre_bn: BatchNormLayer::new(&b.pre_bn, &b.pre_activation),
                regular_conv: ConvLayer::with(&b.regular_conv, p)?,
                gpool_conv: ConvLayer::with(&b.gpool_conv, p)?,
                gpool_bn: BatchNormLayer::new(&b.gpool_bn, &b.gpool_activation),
                gpool_to_bias_mul: MatMulLayer::with(&b.gpool_to_bias_mul, p.precision),
                norm_act_conv2: NormActConv::new(&b.mid_bn, &b.mid_activation, &b.final_conv, p)?,
            })),
            Block::NestedBottleneck(b) => Self::NestedBottleneck(
                NormActConv::new(&b.pre_bn, &b.pre_activation, &b.pre_conv, p)?,
                b.blocks
                    .iter()
                    .map(|b| Self::new(b, p))
                    .collect::<Result<_, _>>()?,
                NormActConv::new(&b.post_bn, &b.post_activation, &b.post_conv, p)?,
            ),
            Block::TransformerAttention(b) => {
                Self::TransformerAttention(Box::new(AttentionBlock::new(b, p.precision)))
            }
            Block::TransformerFfn(b) => {
                Self::TransformerFfn(Box::new(FfnBlock::new(b, p.precision)?))
            }
        })
    }

    /// Adds the block's output to `trunk`.
    fn apply(&self, d: Dims, mask: &Mask, trunk: &mut [f32]) {
        match self {
            Self::Ordinary(first, second) => {
                let mut mid = SizedBuf::new(d.rows() * first.conv.out_channels);
                first.apply(d, mask, trunk, &mut mid, false);
                second.apply(d, mask, &mid, trunk, true);
            }
            Self::GlobalPooling(b) => {
                let mut normed = SizedBuf::new(trunk.len());
                b.pre_bn.apply(mask, trunk, &mut normed);
                let mut regular = SizedBuf::new(d.rows() * b.regular_conv.out_channels);
                b.regular_conv.apply(d, &normed, &mut regular, false);
                let mut gpool = SizedBuf::new(d.rows() * b.gpool_conv.out_channels);
                b.gpool_conv.apply(d, &normed, &mut gpool, false);
                let mut gpool2 = SizedBuf::new(gpool.len());
                b.gpool_bn.apply(mask, &gpool, &mut gpool2);
                let pooled = pool_rows_gpool(d, mask, &gpool2);
                let bias = b.gpool_to_bias_mul.apply(d.batch, &pooled);
                add_nc_bias(d, &mut regular, &bias);
                b.norm_act_conv2.apply(d, mask, &regular, trunk, true);
            }
            Self::NestedBottleneck(first, blocks, last) => {
                let mut mid = SizedBuf::new(d.rows() * first.conv.out_channels);
                first.apply(d, mask, trunk, &mut mid, false);
                blocks
                    .iter()
                    .for_each(|block| block.apply(d, mask, &mut mid));
                last.apply(d, mask, &mid, trunk, true);
            }
            Self::TransformerAttention(b) => b.apply(d, mask, trunk),
            Self::TransformerFfn(b) => b.apply(d, mask, trunk),
        }
    }
}

/// KataGo `SGFMetadataEncoder`.
struct MetadataEncoder {
    desc: SgfMetadataEncoderDesc,
    mul1: MatMulLayer,
    mul2: MatMulLayer,
    mul3: MatMulLayer,
}

impl MetadataEncoder {
    fn apply(&self, batch: usize, input: &[f32]) -> Vec<f32> {
        let mut x = self.mul1.apply(batch, input);
        add_bias(&self.desc.bias1, &mut x);
        activate_all(&self.desc.act1, &mut x);
        let mut x = self.mul2.apply(batch, &x);
        add_bias(&self.desc.bias2, &mut x);
        activate_all(&self.desc.act2, &mut x);
        self.mul3.apply(batch, &x)
    }
}

/// KataGo `Trunk`.
struct Trunk {
    initial_conv: ConvLayer,
    initial_mat_mul: MatMulLayer,
    metadata_encoder: Option<MetadataEncoder>,
    blocks: Vec<ResidualBlock>,
    tip: Tip,
}

/// The norm at the trunk's tip, with its activation.
enum Tip {
    BatchNorm(BatchNormLayer),
    RmsNorm(RmsNorm),
}

impl Trunk {
    fn new(desc: &TrunkDesc, p: LayerOptions) -> Result<Self, ModelError> {
        Ok(Self {
            initial_conv: ConvLayer::with(&desc.initial_conv, p)?,
            initial_mat_mul: MatMulLayer::with(&desc.initial_mat_mul, p.precision),
            metadata_encoder: desc.sgf_metadata_encoder.as_ref().map(|e| MetadataEncoder {
                desc: e.clone(),
                mul1: MatMulLayer::with(&e.mul1, p.precision),
                mul2: MatMulLayer::with(&e.mul2, p.precision),
                mul3: MatMulLayer::with(&e.mul3, p.precision),
            }),
            blocks: desc
                .blocks
                .iter()
                .map(|b| ResidualBlock::new(b, p))
                .collect::<Result<_, _>>()?,
            tip: match &desc.trunk_tip {
                TrunkTip::BatchNorm(bn) => {
                    Tip::BatchNorm(BatchNormLayer::new(bn, &desc.trunk_tip_activation))
                }
                TrunkTip::RmsNorm(norm) => {
                    Tip::RmsNorm(RmsNorm::new(norm, desc.trunk_tip_activation.activation))
                }
            },
        })
    }

    fn apply(&self, d: Dims, mask: &Mask, input: &NetInput<'_>) -> Vec<f32> {
        let c = self.initial_conv.out_channels;
        let mut trunk = vec![0.0; d.rows() * c];
        self.initial_conv.apply(d, input.spatial, &mut trunk, false);
        let global_bias = self.initial_mat_mul.apply(d.batch, input.global);
        add_nc_bias(d, &mut trunk, &global_bias);
        if let (Some(encoder), Some(meta)) = (&self.metadata_encoder, input.meta) {
            add_nc_bias(d, &mut trunk, &encoder.apply(d.batch, meta));
        }
        self.blocks
            .iter()
            .for_each(|block| block.apply(d, mask, &mut trunk));
        let mut out = vec![0.0; trunk.len()];
        match &self.tip {
            Tip::BatchNorm(bn) => bn.apply(mask, &trunk, &mut out),
            Tip::RmsNorm(norm) => norm.apply(d, mask, &trunk, &mut out),
        }
        out
    }
}

/// KataGo `PolicyHead`.
struct PolicyHead {
    desc: PolicyHeadDesc,
    p1_conv: ConvLayer,
    g1_conv: ConvLayer,
    g1_bn: BatchNormLayer,
    gpool_to_bias_mul: MatMulLayer,
    p1_bn: BatchNormLayer,
    p2_conv: ConvLayer,
    gpool_to_pass_mul: MatMulLayer,
    gpool_to_pass_mul2: Option<MatMulLayer>,
}

impl PolicyHead {
    fn new(desc: &PolicyHeadDesc, p: LayerOptions) -> Result<Self, ModelError> {
        Ok(Self {
            desc: desc.clone(),
            p1_conv: ConvLayer::with(&desc.p1_conv, p)?,
            g1_conv: ConvLayer::with(&desc.g1_conv, p)?,
            g1_bn: BatchNormLayer::new(&desc.g1_bn, &desc.g1_activation),
            gpool_to_bias_mul: MatMulLayer::with(&desc.gpool_to_bias_mul, p.precision),
            p1_bn: BatchNormLayer::new(&desc.p1_bn, &desc.p1_activation),
            p2_conv: ConvLayer::with(&desc.p2_conv, p)?,
            gpool_to_pass_mul: MatMulLayer::with(&desc.gpool_to_pass_mul, p.precision),
            gpool_to_pass_mul2: desc
                .gpool_to_pass_mul2
                .as_ref()
                .map(|m| MatMulLayer::with(m, p.precision)),
        })
    }

    /// The spatial policy logits and the pass logits.
    fn apply(&self, d: Dims, mask: &Mask, trunk: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let mut p1 = SizedBuf::new(d.rows() * self.p1_conv.out_channels);
        self.p1_conv.apply(d, trunk, &mut p1, false);
        let mut g1 = SizedBuf::new(d.rows() * self.g1_conv.out_channels);
        self.g1_conv.apply(d, trunk, &mut g1, false);
        let mut g1_normed = SizedBuf::new(g1.len());
        self.g1_bn.apply(mask, &g1, &mut g1_normed);
        let g1_concat = pool_rows_gpool(d, mask, &g1_normed);
        let g1_bias = self.gpool_to_bias_mul.apply(d.batch, &g1_concat);
        add_nc_bias(d, &mut p1, &g1_bias);
        let mut p1_normed = SizedBuf::new(p1.len());
        self.p1_bn.apply(mask, &p1, &mut p1_normed);
        let mut policy = vec![0.0; d.rows() * self.p2_conv.out_channels];
        self.p2_conv.apply(d, &p1_normed, &mut policy, false);

        let mut pass = self.gpool_to_pass_mul.apply(d.batch, &g1_concat);
        if let (Some(bias), Some(act), Some(mul2)) = (
            &self.desc.gpool_to_pass_bias,
            &self.desc.pass_activation,
            &self.gpool_to_pass_mul2,
        ) {
            add_bias(bias, &mut pass);
            activate_all(act, &mut pass);
            pass = mul2.apply(d.batch, &pass);
        }
        (policy, pass)
    }
}

/// KataGo `ValueHead`.
struct ValueHead {
    desc: ValueHeadDesc,
    v1_conv: ConvLayer,
    v1_bn: BatchNormLayer,
    v2_mul: MatMulLayer,
    v3_mul: MatMulLayer,
    sv3_mul: MatMulLayer,
    ownership_conv: ConvLayer,
}

impl ValueHead {
    fn new(desc: &ValueHeadDesc, p: LayerOptions) -> Result<Self, ModelError> {
        Ok(Self {
            desc: desc.clone(),
            v1_conv: ConvLayer::with(&desc.v1_conv, p)?,
            v1_bn: BatchNormLayer::new(&desc.v1_bn, &desc.v1_activation),
            v2_mul: MatMulLayer::with(&desc.v2_mul, p.precision),
            v3_mul: MatMulLayer::with(&desc.v3_mul, p.precision),
            sv3_mul: MatMulLayer::with(&desc.sv3_mul, p.precision),
            ownership_conv: ConvLayer::with(&desc.v_ownership_conv, p)?,
        })
    }

    /// The value logits, the score values and the ownership.
    fn apply(&self, d: Dims, mask: &Mask, trunk: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut v1 = SizedBuf::new(d.rows() * self.v1_conv.out_channels);
        self.v1_conv.apply(d, trunk, &mut v1, false);
        let mut v1_normed = SizedBuf::new(v1.len());
        self.v1_bn.apply(mask, &v1, &mut v1_normed);
        let v1_mean = pool_rows_value_head(d, mask, &v1_normed);
        let mut v2 = self.v2_mul.apply(d.batch, &v1_mean);
        add_bias(&self.desc.v2_bias, &mut v2);
        activate_all(&self.desc.v2_activation, &mut v2);
        let mut value = self.v3_mul.apply(d.batch, &v2);
        add_bias(&self.desc.v3_bias, &mut value);
        let mut score_value = self.sv3_mul.apply(d.batch, &v2);
        add_bias(&self.desc.sv3_bias, &mut score_value);
        let mut ownership = vec![0.0; d.rows() * self.ownership_conv.out_channels];
        self.ownership_conv
            .apply(d, &v1_normed, &mut ownership, false);
        (value, score_value, ownership)
    }
}

/// A model ready to evaluate. KataGo `Model` in `eigenbackend.cpp`.
pub(crate) struct Network {
    trunk: Trunk,
    policy_head: PolicyHead,
    value_head: ValueHead,
}

impl Network {
    /// Prepares the layers of a loaded model.
    pub(crate) fn new(desc: &ModelDesc, p: WeightPrecision) -> Result<Self, ModelError> {
        Self::with_options(
            desc,
            LayerOptions {
                precision: p,
                winograd: true,
            },
        )
    }

    /// Prepares the layers of a loaded model, choosing how convolutions are computed.
    pub(crate) fn with_options(desc: &ModelDesc, p: LayerOptions) -> Result<Self, ModelError> {
        Ok(Self {
            trunk: Trunk::new(&desc.trunk, p)?,
            policy_head: PolicyHead::new(&desc.policy_head, p)?,
            value_head: ValueHead::new(&desc.value_head, p)?,
        })
    }

    /// Runs the net on a batch. KataGo `Model::apply`.
    pub(crate) fn apply(&self, input: &NetInput<'_>) -> NetOutput {
        let d = Dims {
            batch: input.batch,
            x_len: input.x_len,
            y_len: input.y_len,
        };
        let num_spatial = input.spatial.len() / d.rows();
        let mask: Vec<f32> = input.spatial.iter().step_by(num_spatial).copied().collect();
        let sum = mask
            .chunks_exact(d.area())
            .map(|m| m.iter().sum())
            .collect();
        let mask = Mask { mask, sum };
        let trunk = self.trunk.apply(d, &mask, input);
        let (policy, policy_pass) = self.policy_head.apply(d, &mask, &trunk);
        let (value, score_value, ownership) = self.value_head.apply(d, &mask, &trunk);
        NetOutput {
            policy,
            policy_pass,
            value,
            score_value,
            ownership,
        }
    }
}

/// The CPU backend: each evaluation runs on the thread that asks for it. KataGo's Eigen
/// backend.
impl Backend for Network {
    fn name(&self) -> &'static str {
        "CPU"
    }

    fn batch_policy(&self) -> BatchPolicy {
        BatchPolicy::CpuLocal
    }

    fn apply(&self, input: &NetInput<'_>) -> Result<NetOutput, BackendError> {
        Ok(Network::apply(self, input))
    }
}

#[cfg(test)]
#[path = "compute_tests.rs"]
mod tests;
