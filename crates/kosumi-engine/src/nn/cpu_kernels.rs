//! Vectorized kernels for the CPU backend.
//!
//! KataGo 1.19.0 `cpp/neuralnet/eigenkernels.h`. Matrices and images are dense with channels
//! contiguous: a row is one spatial position (or batch element, or Winograd tile) with all of
//! its channels next to each other.
//!
//! Each kernel is written once over [`Simd`] and compiled for every instruction set by
//! [`per_isa`]. The safe functions check the sizes before they run one.

#[cfg(target_arch = "x86_64")]
use super::cpu_simd::Avx2;
pub(super) use super::cpu_simd::Isa;
use super::cpu_simd::{Baseline, Simd};

/// Defines `NAME(isa, ...)`, which runs `GENERIC::<S, ...>` compiled for `isa`. It is as
/// unsafe as `GENERIC`; `isa` itself shows that the processor has the instructions.
macro_rules! per_isa {
    ($name:ident $(<$g:ident: $bound:ident>)? ($($a:ident: $t:ty),* $(,)?) = $generic:ident) => {
        unsafe fn $name $(<$g: $bound>)? (isa: Isa, $($a: $t),*) {
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx2,fma")]
            unsafe fn avx2 $(<$g: $bound>)? ($($a: $t),*) {
                unsafe { $generic::<Avx2 $(, $g)?>($($a),*) }
            }
            match isa {
                Isa::Baseline => unsafe { $generic::<Baseline $(, $g)?>($($a),*) },
                #[cfg(target_arch = "x86_64")]
                Isa::Avx2(_) => unsafe { avx2 $(::<$g>)? ($($a),*) },
            }
        }
    };
}

/// Runs `STEP::<S, ...>(i, ...)` for as many whole vectors as fit in `0..n`, then with one
/// value at a time for the rest. KataGo `forEachPacket`.
macro_rules! for_each_vector {
    ($s:ident, $n:expr, $step:ident $(<$g:ident>)? ($($a:expr),*)) => {{
        let n: usize = $n;
        let mut i = 0;
        while i + $s::LANES <= n {
            $step::<$s $(, $g)?>(i, $($a),*);
            i += $s::LANES;
        }
        while i < n {
            $step::<$s::Tail $(, $g)?>(i, $($a),*);
            i += 1;
        }
    }};
}

// Matrix multiplication ------------------------------------------------------------------
//
// out[row][oc] = Σ in[row][ic] × weights[ic][oc]. The weights are packed beforehand into
// panels of `nr` output channels; the rows need no packing, since the kernel only broadcasts
// single values from them.

/// The most input channels in one pass, so that a panel stays within the L1 cache. KataGo
/// `GEMM_MAX_KC`.
const MAX_KC: usize = 256;
/// The largest [`Simd::MR`] and twice the largest [`Simd::LANES`], for buffers on the stack.
const LARGEST_MR: usize = 8;
const LARGEST_NR: usize = 16;

/// KataGo `gemmBlockSize`.
fn block_size(in_channels: usize) -> usize {
    in_channels
        .div_ceil(in_channels.div_ceil(MAX_KC).max(1))
        .max(1)
}

/// The length of a packed `in_channels × out_channels` matrix. KataGo `gemmPackedSize`.
pub(super) fn packed_len(isa: Isa, in_channels: usize, out_channels: usize) -> usize {
    in_channels * out_channels.next_multiple_of(isa.nr())
}

/// Packs the matrix whose element is `weight(ic, oc)`. KataGo `gemmPack`.
pub(super) fn pack(
    isa: Isa,
    in_channels: usize,
    out_channels: usize,
    packed: &mut [f32],
    weight: impl Fn(usize, usize) -> f32,
) {
    let nr = isa.nr();
    assert_eq!(packed.len(), packed_len(isa, in_channels, out_channels));
    let mut rows = packed.chunks_exact_mut(nr);
    for ic_start in (0..in_channels).step_by(block_size(in_channels)) {
        let ics = ic_start..(ic_start + block_size(in_channels)).min(in_channels);
        for oc_start in (0..out_channels).step_by(nr) {
            for (ic, row) in ics.clone().zip(&mut rows) {
                for (r, v) in row.iter_mut().enumerate() {
                    let oc = oc_start + r;
                    *v = if oc < out_channels {
                        weight(ic, oc)
                    } else {
                        0.0
                    };
                }
            }
        }
    }
}

/// [`pack`] for `weight(ic, oc) = src[ic * stride + oc]`, fast enough for a matrix computed
/// in every evaluation. KataGo `gemmPackRows`.
pub(super) fn pack_rows(
    isa: Isa,
    in_channels: usize,
    out_channels: usize,
    packed: &mut [f32],
    src: &[f32],
    stride: usize,
) {
    let nr = isa.nr();
    assert_eq!(packed.len(), packed_len(isa, in_channels, out_channels));
    let mut rows = packed.chunks_exact_mut(nr);
    for ic_start in (0..in_channels).step_by(block_size(in_channels)) {
        let ics = ic_start..(ic_start + block_size(in_channels)).min(in_channels);
        for oc_start in (0..out_channels).step_by(nr) {
            let channels = nr.min(out_channels - oc_start);
            for (ic, row) in ics.clone().zip(&mut rows) {
                row[..channels].copy_from_slice(&src[ic * stride + oc_start..][..channels]);
                row[channels..].fill(0.0);
            }
        }
    }
}

/// [`pack`] for `weight(ic, oc) = src[oc * stride + ic]`. KataGo `gemmPackTransposed`.
pub(super) fn pack_transposed(
    isa: Isa,
    in_channels: usize,
    out_channels: usize,
    packed: &mut [f32],
    src: &[f32],
    stride: usize,
) {
    let nr = isa.nr();
    assert_eq!(packed.len(), packed_len(isa, in_channels, out_channels));
    let mut rest = packed;
    for ic_start in (0..in_channels).step_by(block_size(in_channels)) {
        let kc = block_size(in_channels).min(in_channels - ic_start);
        for oc_start in (0..out_channels).step_by(nr) {
            let (panel, after) = rest.split_at_mut(kc * nr);
            rest = after;
            for r in 0..nr {
                let column = panel[r..].iter_mut().step_by(nr);
                if oc_start + r < out_channels {
                    let s = &src[(oc_start + r) * stride + ic_start..][..kc];
                    column.zip(s).for_each(|(v, &s)| *v = s);
                } else {
                    column.for_each(|v| *v = 0.0);
                }
            }
        }
    }
}

/// Rows of a matrix at a fixed distance from each other. KataGo's `in, inStride` pairs.
#[derive(Clone, Copy)]
struct Rows<P> {
    start: P,
    stride: usize,
}

/// Where the kernel reads ahead, so that the next panel is there when it is needed.
#[derive(Clone, Copy)]
struct Ahead {
    start: *const u8,
    /// In bytes, since a step is often less than a value.
    step: usize,
}

/// Multiplies `ROWS` rows by one panel into `2 * S::LANES` channels. KataGo `gemmKernel`.
#[inline(always)]
unsafe fn kernel<S: Simd, const ROWS: usize>(
    kc: usize,
    input: Rows<*const f32>,
    panel: *const f32,
    out: Rows<*mut f32>,
    accumulate: bool,
    ahead: Ahead,
) {
    unsafe {
        let mut a = [S::splat(0.0); ROWS];
        let mut b = [S::splat(0.0); ROWS];
        // Each row's address worked out once, so that the loop has no arithmetic for it. The
        // compiler must not see how they relate, or it works them out from each other again.
        let mut rows = [input.start; ROWS];
        for (r, row) in rows.iter_mut().enumerate() {
            *row = input.start.add(r * input.stride);
        }
        let rows = std::hint::black_box(rows);
        let mut p = panel;
        let mut fetch = ahead.start;
        for k in 0..kc {
            let w0 = S::load(p);
            let w1 = S::load(p.add(S::LANES));
            for r in 0..ROWS {
                let x = S::splat(*rows[r].add(k));
                a[r] = S::mul_add(x, w0, a[r]);
                b[r] = S::mul_add(x, w1, b[r]);
            }
            S::prefetch(fetch);
            fetch = fetch.wrapping_add(ahead.step);
            p = p.add(2 * S::LANES);
        }
        for r in 0..ROWS {
            let o = out.start.add(r * out.stride);
            let o1 = o.add(S::LANES);
            if accumulate {
                a[r] = S::add(a[r], S::load(o));
                b[r] = S::add(b[r], S::load(o1));
            }
            S::store(o, a[r]);
            S::store(o1, b[r]);
        }
    }
}

/// [`kernel`] for a number of rows known when it runs. KataGo `getGemmKernel`.
#[inline(always)]
unsafe fn kernel_of<S: Simd>(
    rows: usize,
    kc: usize,
    input: Rows<*const f32>,
    panel: *const f32,
    out: Rows<*mut f32>,
    accumulate: bool,
    ahead: Ahead,
) {
    unsafe {
        match rows {
            1 => kernel::<S, 1>(kc, input, panel, out, accumulate, ahead),
            2 => kernel::<S, 2>(kc, input, panel, out, accumulate, ahead),
            3 => kernel::<S, 3>(kc, input, panel, out, accumulate, ahead),
            4 => kernel::<S, 4>(kc, input, panel, out, accumulate, ahead),
            5 => kernel::<S, 5>(kc, input, panel, out, accumulate, ahead),
            6 => kernel::<S, 6>(kc, input, panel, out, accumulate, ahead),
            // Rows come at most `MR` at a time, so the rest is for 32 registers only.
            _ if S::MR < 7 => std::hint::unreachable_unchecked(),
            7 => kernel::<S, 7>(kc, input, panel, out, accumulate, ahead),
            _ => kernel::<S, LARGEST_MR>(kc, input, panel, out, accumulate, ahead),
        }
    }
}

/// Multiplies all the rows by one panel into its `channels` channels. KataGo `gemmPanel`.
#[inline(always)]
unsafe fn multiply_panel<S: Simd>(
    (rows, kc, channels): (usize, usize, usize),
    input: Rows<*const f32>,
    panel: *const f32,
    out: Rows<*mut f32>,
    accumulate: bool,
) {
    let nr = 2 * S::LANES;
    // Even groups, so that none has too few rows to be efficient.
    let groups = rows.div_ceil(S::MR);
    // Fetching the next panel is spread over the whole time spent on this one.
    let step = (nr * size_of::<f32>()).div_ceil(groups);
    let mut start = 0;
    for g in 0..groups {
        let ahead = Ahead {
            start: panel
                .wrapping_add(kc * nr)
                .cast::<u8>()
                .wrapping_add(g * kc * step),
            step,
        };
        let end = rows * (g + 1) / groups;
        let count = end - start;
        unsafe {
            let group_in = Rows {
                start: input.start.add(start * input.stride),
                ..input
            };
            let group_out = Rows {
                start: out.start.add(start * out.stride),
                ..out
            };
            if channels == nr {
                kernel_of::<S>(count, kc, group_in, panel, group_out, accumulate, ahead);
            } else {
                let mut tmp = [0.0f32; LARGEST_MR * LARGEST_NR];
                let whole = Rows {
                    start: tmp.as_mut_ptr(),
                    stride: nr,
                };
                kernel_of::<S>(count, kc, group_in, panel, whole, false, ahead);
                for r in 0..count {
                    for c in 0..channels {
                        let o = group_out.start.add(r * out.stride + c);
                        let before = if accumulate { *o } else { 0.0 };
                        *o = tmp[r * nr + c] + before;
                    }
                }
            }
        }
        start = end;
    }
}

/// KataGo `gemm`.
#[inline(always)]
unsafe fn multiply_generic<S: Simd>(
    (rows, in_channels, out_channels): (usize, usize, usize),
    input: Rows<*const f32>,
    packed: *const f32,
    out: Rows<*mut f32>,
    accumulate: bool,
) {
    let nr = 2 * S::LANES;
    let block = block_size(in_channels);
    let mut panel = packed;
    let mut ic_start = 0;
    while ic_start < in_channels {
        let kc = block.min(in_channels - ic_start);
        let mut oc_start = 0;
        while oc_start < out_channels {
            let channels = nr.min(out_channels - oc_start);
            unsafe {
                multiply_panel::<S>(
                    (rows, kc, channels),
                    Rows {
                        start: input.start.add(ic_start),
                        ..input
                    },
                    panel,
                    Rows {
                        start: out.start.add(oc_start),
                        ..out
                    },
                    accumulate || ic_start > 0,
                );
                panel = panel.add(kc * nr);
            }
            oc_start += nr;
        }
        ic_start += block;
    }
}

per_isa!(multiply_isa(
    sizes: (usize, usize, usize),
    input: Rows<*const f32>,
    packed: *const f32,
    out: Rows<*mut f32>,
    accumulate: bool,
) = multiply_generic);

/// The sizes of a matrix multiply.
#[derive(Debug, Clone, Copy)]
pub(super) struct Sizes {
    pub(super) rows: usize,
    pub(super) in_channels: usize,
    pub(super) out_channels: usize,
}

/// Whether a multiply replaces its output or adds to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Output {
    Replace,
    Add,
}

/// The length that holds `rows` rows of `width` values, `stride` apart.
fn span(rows: usize, stride: usize, width: usize) -> usize {
    (rows - 1)
        .checked_mul(stride)
        .and_then(|v| v.checked_add(width))
        .expect("a length that fits in memory")
}

/// Multiplies rows `in_stride` apart by a packed matrix, into rows `out_stride` apart.
pub(super) fn multiply(
    isa: Isa,
    s: Sizes,
    (input, in_stride): (&[f32], usize),
    packed: &[f32],
    (out, out_stride): (&mut [f32], usize),
    output: Output,
) {
    if s.rows == 0 || s.out_channels == 0 {
        return;
    }
    assert!(s.in_channels > 0 && s.in_channels <= in_stride && s.out_channels <= out_stride);
    assert!(input.len() >= span(s.rows, in_stride, s.in_channels));
    assert!(out.len() >= span(s.rows, out_stride, s.out_channels));
    assert_eq!(packed.len(), packed_len(isa, s.in_channels, s.out_channels));
    // SAFETY: the asserts keep every row inside its slice and the panels inside `packed`,
    // whose panels are as wide as `isa` reads them; `out` is borrowed mutably, so nothing
    // aliases it.
    unsafe {
        multiply_isa(
            isa,
            (s.rows, s.in_channels, s.out_channels),
            Rows {
                start: input.as_ptr(),
                stride: in_stride,
            },
            packed.as_ptr(),
            Rows {
                start: out.as_mut_ptr(),
                stride: out_stride,
            },
            output == Output::Add,
        );
    }
}

// Winograd -------------------------------------------------------------------------------
//
// F(4×4, 3×3) and F(2×2, 5×5), which share the 6×6 input tiles and the input transform.

/// The side of the input tiles. KataGo `WINO_TILE`.
pub(super) const TILE: usize = 6;
/// The points of one input tile. KataGo `WINO_TILE_SQ`.
pub(super) const TILE_AREA: usize = TILE * TILE;
/// The points of the larger output tile, of 3×3 convolutions.
pub(super) const LARGEST_OUT_AREA: usize = 16;

/// KataGo `winogradInput1D`.
#[inline(always)]
unsafe fn input_1d<S: Simd>(z: [S::V; TILE]) -> [S::V; TILE] {
    unsafe {
        let (c4, cm4, cm5) = (S::splat(4.0), S::splat(-4.0), S::splat(-5.0));
        let a = S::mul_add(cm4, z[2], z[4]);
        let b = S::mul_add(cm4, z[1], z[3]);
        let c = S::sub(z[4], z[2]);
        let d = S::sub(z[3], z[1]);
        let d2 = S::add(d, d);
        [
            S::mul_add(c4, z[0], S::mul_add(cm5, z[2], z[4])),
            S::add(a, b),
            S::sub(a, b),
            S::add(c, d2),
            S::sub(c, d2),
            S::mul_add(c4, z[1], S::mul_add(cm5, z[3], z[5])),
        ]
    }
}

/// KataGo `winogradInputTile`.
#[inline(always)]
unsafe fn input_tile_step<S: Simd>(
    c: usize,
    src: &[*const f32; TILE_AREA],
    dst: *mut f32,
    dst_stride: usize,
) {
    unsafe {
        let mut tmp = [[S::splat(0.0); TILE]; TILE];
        for (y, row) in tmp.iter_mut().enumerate() {
            let mut z = [S::splat(0.0); TILE];
            for (x, v) in z.iter_mut().enumerate() {
                *v = S::load(src[y * TILE + x].add(c));
            }
            *row = input_1d::<S>(z);
        }
        for x in 0..TILE {
            let z = [
                tmp[0][x], tmp[1][x], tmp[2][x], tmp[3][x], tmp[4][x], tmp[5][x],
            ];
            for (y, v) in input_1d::<S>(z).into_iter().enumerate() {
                S::store(dst.add((y * TILE + x) * dst_stride + c), v);
            }
        }
    }
}

#[inline(always)]
unsafe fn input_tile_generic<S: Simd>(
    channels: usize,
    src: &[*const f32; TILE_AREA],
    dst: *mut f32,
    dst_stride: usize,
) {
    unsafe { for_each_vector!(S, channels, input_tile_step(src, dst, dst_stride)) }
}

per_isa!(input_tile_isa(
    channels: usize,
    src: &[*const f32; TILE_AREA],
    dst: *mut f32,
    dst_stride: usize,
) = input_tile_generic);

/// Transforms one input tile: `src` is the channels of each of its points, and each
/// transformed point goes to `dst`, `dst_stride` apart.
pub(super) fn winograd_input_tile(
    isa: Isa,
    src: &[&[f32]; TILE_AREA],
    dst: &mut [f32],
    dst_stride: usize,
) {
    let channels = src[0].len();
    assert!(src.iter().all(|s| s.len() == channels));
    assert!(dst.len() >= span(TILE_AREA, dst_stride, channels));
    let src = src.map(<[f32]>::as_ptr);
    // SAFETY: the asserts keep every read and write inside the slices.
    unsafe { input_tile_isa(isa, channels, &src, dst.as_mut_ptr(), dst_stride) }
}

/// A convolution size with Winograd tiles, whose output tile has `OUT` points a side.
/// KataGo `winogradOutput1D`'s `CONV_SIZE`.
pub(super) trait TileConv {
    const OUT: usize;
    /// The transform of one row or column; only the first `OUT` values count.
    ///
    /// # Safety
    ///
    /// As [`Simd`]'s functions.
    unsafe fn output_1d<S: Simd>(z: [S::V; TILE]) -> [S::V; 4];
}

/// 3×3 convolutions, 4 outputs a side.
pub(super) struct Conv3;
/// 5×5 convolutions, 2 outputs a side.
pub(super) struct Conv5;

impl TileConv for Conv3 {
    const OUT: usize = 4;
    #[inline(always)]
    unsafe fn output_1d<S: Simd>(z: [S::V; TILE]) -> [S::V; 4] {
        unsafe {
            let (a, b) = (S::add(z[1], z[2]), S::sub(z[1], z[2]));
            let (c, d) = (S::add(z[3], z[4]), S::sub(z[3], z[4]));
            [
                S::add(S::add(z[0], a), c),
                S::mul_add(S::splat(2.0), d, b),
                S::mul_add(S::splat(4.0), c, a),
                S::add(S::mul_add(S::splat(8.0), d, b), z[5]),
            ]
        }
    }
}

impl TileConv for Conv5 {
    const OUT: usize = 2;
    #[inline(always)]
    unsafe fn output_1d<S: Simd>(z: [S::V; TILE]) -> [S::V; 4] {
        unsafe {
            let (a, b) = (S::add(z[1], z[2]), S::sub(z[1], z[2]));
            let (c, d) = (S::add(z[3], z[4]), S::sub(z[3], z[4]));
            let unused = S::splat(0.0);
            [
                S::add(S::add(z[0], a), c),
                S::add(S::mul_add(S::splat(2.0), d, b), z[5]),
                unused,
                unused,
            ]
        }
    }
}

/// KataGo `winogradOutputTile`. `dst` holds null for points off the board.
#[inline(always)]
unsafe fn output_tile_step<S: Simd, C: TileConv>(
    c: usize,
    src: *const f32,
    src_stride: usize,
    dst: &[*mut f32; LARGEST_OUT_AREA],
    accumulate: bool,
) {
    unsafe {
        let mut tmp = [[S::splat(0.0); TILE]; 4];
        for x in 0..TILE {
            let mut z = [S::splat(0.0); TILE];
            for (y, v) in z.iter_mut().enumerate() {
                *v = S::load(src.add((y * TILE + x) * src_stride + c));
            }
            let t = C::output_1d::<S>(z);
            for (row, v) in tmp.iter_mut().zip(t) {
                row[x] = v;
            }
        }
        for y in 0..C::OUT {
            let t = C::output_1d::<S>(tmp[y]);
            for x in 0..C::OUT {
                let d = dst[y * C::OUT + x];
                if !d.is_null() {
                    let d = d.add(c);
                    let v = if accumulate {
                        S::add(S::load(d), t[x])
                    } else {
                        t[x]
                    };
                    S::store(d, v);
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn output_tile_generic<S: Simd, C: TileConv>(
    channels: usize,
    src: *const f32,
    src_stride: usize,
    dst: &[*mut f32; LARGEST_OUT_AREA],
    accumulate: bool,
) {
    unsafe {
        if accumulate {
            for_each_vector!(S, channels, output_tile_step<C>(src, src_stride, dst, true));
        } else {
            for_each_vector!(S, channels, output_tile_step<C>(src, src_stride, dst, false));
        }
    }
}

per_isa!(output_tile_isa<C: TileConv>(
    channels: usize,
    src: *const f32,
    src_stride: usize,
    dst: &[*mut f32; LARGEST_OUT_AREA],
    accumulate: bool,
) = output_tile_generic);

/// Transforms one output tile: the points in `src` are `src_stride` apart, and those of the
/// output go to `channels` values from their place in `out`, or nowhere if off the board.
pub(super) fn winograd_output_tile<C: TileConv>(
    isa: Isa,
    channels: usize,
    (src, src_stride): (&[f32], usize),
    out: &mut [f32],
    places: &[Option<usize>; LARGEST_OUT_AREA],
    output: Output,
) {
    assert!(src.len() >= span(TILE_AREA, src_stride, channels));
    let base = out.as_mut_ptr();
    let dst = places.map(|place| {
        place.map_or(std::ptr::null_mut(), |at| {
            assert!(out.len() >= channels && at <= out.len() - channels);
            // SAFETY: inside `out`, as just checked.
            unsafe { base.add(at) }
        })
    });
    // SAFETY: the asserts keep every read and write inside the slices.
    unsafe {
        output_tile_isa::<C>(
            isa,
            channels,
            src.as_ptr(),
            src_stride,
            &dst,
            output == Output::Add,
        );
    }
}

// Activations ----------------------------------------------------------------------------

/// `e^x` to a relative error of about 2e-7, with `x` clamped to [-87, 88]. KataGo `fastExp`.
#[inline(always)]
unsafe fn fast_exp<S: Simd>(x: S::V) -> S::V {
    // Cody and Waite's ln 2 in two parts, and 1 / ln 2.
    const LN2_HI: f32 = 0.693_359_4;
    const LN2_LO: f32 = -2.121_944_4e-4;
    // Adding 1.5 × 2^23 rounds to an integer and leaves it in the low bits; 127 is the
    // exponent's bias.
    const MAGIC: f32 = 12_582_912.0 + 127.0;
    const P: [f32; 5] = [
        4.189_793e-2,
        1.666_763_6e-1,
        4.999_915e-1,
        9.999_997e-1,
        1.0,
    ];
    unsafe {
        let x = S::max(S::min(x, S::splat(88.0)), S::splat(-87.0));
        let magic = S::splat(MAGIC);
        let t = S::mul_add(x, S::splat(std::f32::consts::LOG2_E), magic);
        let n = S::sub(t, magic);
        let pow2n = S::shift_into_exponent(t);
        let r = S::mul_add(n, S::splat(-LN2_LO), S::mul_add(n, S::splat(-LN2_HI), x));
        let mut y = S::splat(8.290_311e-3);
        for p in P {
            y = S::mul_add(y, r, S::splat(p));
        }
        S::mul(y, pow2n)
    }
}

/// An activation function. KataGo `ActIdentity` and the others.
pub(super) trait Act {
    /// # Safety
    ///
    /// As [`Simd`]'s functions.
    unsafe fn apply<S: Simd>(x: S::V) -> S::V;
}

pub(super) struct Identity;
pub(super) struct Relu;
pub(super) struct Mish;
pub(super) struct Silu;
/// Mish of 8 times the value, over 8. KataGo's Eigen backend refuses it; it is for models
/// scaled for fp16.
pub(super) struct MishScale8;

impl Act for Identity {
    #[inline(always)]
    unsafe fn apply<S: Simd>(x: S::V) -> S::V {
        x
    }
}

impl Act for Relu {
    #[inline(always)]
    unsafe fn apply<S: Simd>(x: S::V) -> S::V {
        unsafe { S::max(x, S::splat(0.0)) }
    }
}

impl Act for Mish {
    /// `x tanh(ln(1 + e^x))`, where the tanh is `y / (y + 2)` with `y = e^x (e^x + 2)`, so as
    /// not to lose precision for negative `x`.
    #[inline(always)]
    unsafe fn apply<S: Simd>(x: S::V) -> S::V {
        unsafe {
            let two = S::splat(2.0);
            let e = fast_exp::<S>(S::min(x, S::splat(20.0)));
            let y = S::mul(e, S::add(e, two));
            // Divided first, since x × y overflows for a very large x.
            S::mul(x, S::div(y, S::add(y, two)))
        }
    }
}

impl Act for Silu {
    #[inline(always)]
    unsafe fn apply<S: Simd>(x: S::V) -> S::V {
        unsafe {
            let e = fast_exp::<S>(S::sub(S::splat(0.0), x));
            S::div(x, S::add(S::splat(1.0), e))
        }
    }
}

impl Act for MishScale8 {
    #[inline(always)]
    unsafe fn apply<S: Simd>(x: S::V) -> S::V {
        unsafe {
            let y = Mish::apply::<S>(S::mul(S::splat(8.0), x));
            S::mul(y, S::splat(0.125))
        }
    }
}

#[inline(always)]
unsafe fn activate_step<S: Simd, A: Act>(i: usize, x: *mut f32) {
    unsafe { S::store(x.add(i), A::apply::<S>(S::load(x.add(i)))) }
}

#[inline(always)]
unsafe fn activate_generic<S: Simd, A: Act>(n: usize, x: *mut f32) {
    unsafe { for_each_vector!(S, n, activate_step<A>(x)) }
}

per_isa!(activate_isa<A: Act>(n: usize, x: *mut f32) = activate_generic);

/// `x = act(x)`.
pub(super) fn activate<A: Act>(isa: Isa, x: &mut [f32]) {
    // SAFETY: reads and writes `x.len()` values of `x`.
    unsafe { activate_isa::<A>(isa, x.len(), x.as_mut_ptr()) }
}

/// The scale and bias of each channel, and a factor for a whole row.
#[derive(Clone, Copy)]
struct ScaleBias {
    factor: f32,
    scale: *const f32,
    bias: *const f32,
}

/// `out = act(in * scale + bias)`. KataGo `scaleBiasActivateRow`.
#[inline(always)]
unsafe fn norm_step<S: Simd, A: Act>(c: usize, input: *const f32, n: ScaleBias, out: *mut f32) {
    unsafe {
        let (scale, bias) = (S::load(n.scale.add(c)), S::load(n.bias.add(c)));
        let x = S::mul_add(S::load(input.add(c)), scale, bias);
        S::store(out.add(c), A::apply::<S>(x));
    }
}

/// `out = act(in * factor * scale + bias)`. KataGo `multScaleBiasActivateRow`.
#[inline(always)]
unsafe fn factor_norm_step<S: Simd, A: Act>(
    c: usize,
    input: *const f32,
    n: ScaleBias,
    out: *mut f32,
) {
    unsafe {
        let (scale, bias) = (S::load(n.scale.add(c)), S::load(n.bias.add(c)));
        let x = S::mul(S::load(input.add(c)), S::splat(n.factor));
        S::store(out.add(c), A::apply::<S>(S::mul_add(x, scale, bias)));
    }
}

#[inline(always)]
unsafe fn norm_row_generic<S: Simd, A: Act>(
    channels: usize,
    input: *const f32,
    n: ScaleBias,
    out: *mut f32,
) {
    unsafe { for_each_vector!(S, channels, norm_step<A>(input, n, out)) }
}

#[inline(always)]
unsafe fn factor_norm_row_generic<S: Simd, A: Act>(
    channels: usize,
    input: *const f32,
    n: ScaleBias,
    out: *mut f32,
) {
    unsafe { for_each_vector!(S, channels, factor_norm_step<A>(input, n, out)) }
}

per_isa!(norm_row_isa<A: Act>(
    channels: usize,
    input: *const f32,
    n: ScaleBias,
    out: *mut f32,
) = norm_row_generic);
per_isa!(factor_norm_row_isa<A: Act>(
    channels: usize,
    input: *const f32,
    n: ScaleBias,
    out: *mut f32,
) = factor_norm_row_generic);

/// `out = act(in * scale + bias)` for one row.
pub(super) fn norm_row<A: Act>(
    isa: Isa,
    input: &[f32],
    scale: &[f32],
    bias: &[f32],
    out: &mut [f32],
) {
    let channels = out.len();
    assert!(input.len() == channels && scale.len() == channels && bias.len() == channels);
    let n = ScaleBias {
        factor: 1.0,
        scale: scale.as_ptr(),
        bias: bias.as_ptr(),
    };
    // SAFETY: every slice has `channels` values.
    unsafe { norm_row_isa::<A>(isa, channels, input.as_ptr(), n, out.as_mut_ptr()) }
}

/// `out = act(in * factor * scale + bias)` for one row.
pub(super) fn factor_norm_row<A: Act>(
    isa: Isa,
    input: &[f32],
    factor: f32,
    (scale, bias): (&[f32], &[f32]),
    out: &mut [f32],
) {
    let channels = out.len();
    assert!(input.len() == channels && scale.len() == channels && bias.len() == channels);
    let n = ScaleBias {
        factor,
        scale: scale.as_ptr(),
        bias: bias.as_ptr(),
    };
    // SAFETY: every slice has `channels` values.
    unsafe { factor_norm_row_isa::<A>(isa, channels, input.as_ptr(), n, out.as_mut_ptr()) }
}

// Pooling --------------------------------------------------------------------------------

#[inline(always)]
unsafe fn pool_step<S: Simd>(
    c: usize,
    row: *const f32,
    mask_shift: f32,
    sum: *mut f32,
    max: *mut f32,
) {
    unsafe {
        let v = S::load(row.add(c));
        let (sum, max) = (sum.add(c), max.add(c));
        S::store(sum, S::add(S::load(sum), v));
        let shifted = S::add(v, S::splat(mask_shift));
        S::store(max, S::max(S::load(max), shifted));
    }
}

#[inline(always)]
unsafe fn pool_row_generic<S: Simd>(
    channels: usize,
    row: *const f32,
    mask_shift: f32,
    sum: *mut f32,
    max: *mut f32,
) {
    unsafe { for_each_vector!(S, channels, pool_step(row, mask_shift, sum, max)) }
}

per_isa!(pool_row_isa(
    channels: usize,
    row: *const f32,
    mask_shift: f32,
    sum: *mut f32,
    max: *mut f32,
) = pool_row_generic);

/// Adds a row to `sum`, and takes the maximum of `row + mask_shift` into `max`. The loop of
/// KataGo `poolRowsGPool`.
pub(super) fn pool_row(isa: Isa, row: &[f32], mask_shift: f32, sum: &mut [f32], max: &mut [f32]) {
    assert!(sum.len() == row.len() && max.len() == row.len());
    // SAFETY: every slice has `row.len()` values.
    unsafe {
        pool_row_isa(
            isa,
            row.len(),
            row.as_ptr(),
            mask_shift,
            sum.as_mut_ptr(),
            max.as_mut_ptr(),
        );
    }
}

// Normalization and attention ------------------------------------------------------------

/// KataGo `sumOfSquares`.
#[inline(always)]
unsafe fn sum_of_squares_generic<S: Simd>(n: usize, x: *const f32, out: &mut f32) {
    unsafe {
        let (mut s0, mut s1) = (S::splat(0.0), S::splat(0.0));
        let mut i = 0;
        while i + 2 * S::LANES <= n {
            let (x0, x1) = (S::load(x.add(i)), S::load(x.add(i + S::LANES)));
            s0 = S::mul_add(x0, x0, s0);
            s1 = S::mul_add(x1, x1, s1);
            i += 2 * S::LANES;
        }
        let mut sum = S::sum(S::add(s0, s1));
        while i < n {
            sum += *x.add(i) * *x.add(i);
            i += 1;
        }
        *out = sum;
    }
}

per_isa!(sum_of_squares_isa(n: usize, x: *const f32, out: &mut f32) = sum_of_squares_generic);

/// The sum of the squares.
pub(super) fn sum_of_squares(isa: Isa, x: &[f32]) -> f32 {
    let mut sum = 0.0;
    // SAFETY: reads `x.len()` values of `x`.
    unsafe { sum_of_squares_isa(isa, x.len(), x.as_ptr(), &mut sum) };
    sum
}

/// KataGo `rotatePairs`.
#[inline(always)]
unsafe fn rotate_step<S: Simd>(
    i: usize,
    first: *mut f32,
    second: *mut f32,
    cos: *const f32,
    sin: *const f32,
) {
    unsafe {
        let (first, second) = (first.add(i), second.add(i));
        let (x0, x1) = (S::load(first), S::load(second));
        let (cos, sin) = (S::load(cos.add(i)), S::load(sin.add(i)));
        S::store(first, S::sub(S::mul(x0, cos), S::mul(x1, sin)));
        S::store(second, S::mul_add(x0, sin, S::mul(x1, cos)));
    }
}

#[inline(always)]
unsafe fn rotate_generic<S: Simd>(
    pairs: usize,
    first: *mut f32,
    second: *mut f32,
    cos: *const f32,
    sin: *const f32,
) {
    unsafe { for_each_vector!(S, pairs, rotate_step(first, second, cos, sin)) }
}

per_isa!(rotate_isa(
    pairs: usize,
    first: *mut f32,
    second: *mut f32,
    cos: *const f32,
    sin: *const f32,
) = rotate_generic);

/// Rotates each pair `(x[i], x[cos.len() + i])` by the angle with this cos and sin.
pub(super) fn rotate_pairs(isa: Isa, x: &mut [f32], cos: &[f32], sin: &[f32]) {
    let pairs = cos.len();
    assert_eq!(sin.len(), pairs);
    let (first, second) = x[..2 * pairs].split_at_mut(pairs);
    // SAFETY: the four slices have `pairs` values, and the two halves are disjoint.
    unsafe {
        rotate_isa(
            isa,
            pairs,
            first.as_mut_ptr(),
            second.as_mut_ptr(),
            cos.as_ptr(),
            sin.as_ptr(),
        );
    }
}

/// KataGo `maskedSoftmaxRow`.
#[inline(always)]
unsafe fn softmax_generic<S: Simd>(
    n: usize,
    scores: *mut f32,
    scale: f32,
    mask: *const f32,
    mask_bias: *const f32,
) {
    unsafe {
        let mut max = S::splat(-1e30);
        for i in (0..n).step_by(S::LANES) {
            let v = S::add(S::load(scores.add(i)), S::load(mask_bias.add(i)));
            max = S::max(max, v);
        }
        let max = S::splat(S::largest(max));
        let (scale, zero) = (S::splat(scale), S::splat(0.0));
        let mut sum = zero;
        for i in (0..n).step_by(S::LANES) {
            // At most 0 already but for masked entries, which can exceed the maximum.
            // `min` gives its first argument if that is NaN, so NaN scores still show.
            let v = S::mul(S::sub(S::load(scores.add(i)), max), scale);
            let e = S::mul(fast_exp::<S>(S::min(v, zero)), S::load(mask.add(i)));
            S::store(scores.add(i), e);
            sum = S::add(sum, e);
        }
        let inverse = S::splat(1.0 / S::sum(sum));
        for i in (0..n).step_by(S::LANES) {
            S::store(scores.add(i), S::mul(S::load(scores.add(i)), inverse));
        }
    }
}

per_isa!(softmax_isa(
    n: usize,
    scores: *mut f32,
    scale: f32,
    mask: *const f32,
    mask_bias: *const f32,
) = softmax_generic);

/// Replaces `scores` with the softmax of `scores * scale` over the entries where `mask` is 1,
/// and 0 where it is 0. `mask_bias` is 0 where the mask is 1 and hugely negative elsewhere.
/// The length is a multiple of [`Isa::nr`], filled up with mask 0.
pub(super) fn masked_softmax(
    isa: Isa,
    scores: &mut [f32],
    scale: f32,
    mask: &[f32],
    mask_bias: &[f32],
) {
    let n = scores.len();
    assert!(n.is_multiple_of(isa.nr()) && mask.len() == n && mask_bias.len() == n);
    // SAFETY: the slices have `n` values, whole vectors of `isa`.
    unsafe {
        softmax_isa(
            isa,
            n,
            scores.as_mut_ptr(),
            scale,
            mask.as_ptr(),
            mask_bias.as_ptr(),
        );
    }
}

#[inline(always)]
unsafe fn silu_gate_step<S: Simd>(i: usize, a: *mut f32, gate: *const f32) {
    unsafe {
        let v = Silu::apply::<S>(S::load(a.add(i)));
        S::store(a.add(i), S::mul(v, S::load(gate.add(i))));
    }
}

/// KataGo `siluGate`.
#[inline(always)]
unsafe fn silu_gate_generic<S: Simd>(n: usize, a: *mut f32, gate: *const f32) {
    unsafe { for_each_vector!(S, n, silu_gate_step(a, gate)) }
}

per_isa!(silu_gate_isa(n: usize, a: *mut f32, gate: *const f32) = silu_gate_generic);

/// `a = silu(a) * gate`.
pub(super) fn silu_gate(isa: Isa, a: &mut [f32], gate: &[f32]) {
    assert_eq!(a.len(), gate.len());
    // SAFETY: both slices have `a.len()` values.
    unsafe { silu_gate_isa(isa, a.len(), a.as_mut_ptr(), gate.as_ptr()) }
}

#[cfg(test)]
#[path = "cpu_kernels_tests.rs"]
mod tests;
