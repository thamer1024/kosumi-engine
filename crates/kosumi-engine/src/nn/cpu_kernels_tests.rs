//! Every kernel on every instruction set this processor has, against plain loops.

use super::*;

/// Small deterministic values in [-1, 1).
fn values(seed: usize, n: usize) -> Vec<f32> {
    let value = |i: usize| ((i * 7919 + seed * 104_729) % 2003) as f32 / 1001.5 - 1.0;
    (0..n).map(value).collect()
}

fn assert_close(label: &str, got: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(got.len(), expected.len(), "{label}");
    for (i, (g, e)) in got.iter().zip(expected).enumerate() {
        let allowed = tolerance * e.abs().max(1.0);
        assert!((g - e).abs() <= allowed, "{label} {i}: {g} {e}");
    }
}

/// Sizes around the panel width, the rows of a kernel and the block of input channels, with
/// rows further apart than they are wide.
#[test]
fn multiplies_match_a_plain_loop() {
    for isa in Isa::all() {
        for (rows, ic, oc) in [
            (1, 1, 1),
            (2, 3, 8),
            (5, 7, 16),
            (6, 8, 17),
            (7, 5, 31),
            (8, 4, 33),
            (9, 256, 7),
            (13, 257, 20),
            (25, 600, 16),
        ] {
            let (in_stride, out_stride) = (ic + 3, oc + 2);
            let input = values(1, rows * in_stride);
            let weights = values(2, ic * oc);
            let before = values(3, rows * out_stride);
            let mut packed = vec![0.0; packed_len(isa, ic, oc)];
            pack(isa, ic, oc, &mut packed, |i, o| weights[i * oc + o]);
            for output in [Output::Replace, Output::Add] {
                let mut expected = before.clone();
                for r in 0..rows {
                    for o in 0..oc {
                        let sum: f32 = (0..ic)
                            .map(|i| input[r * in_stride + i] * weights[i * oc + o])
                            .sum();
                        let at = r * out_stride + o;
                        expected[at] = match output {
                            Output::Replace => sum,
                            Output::Add => before[at] + sum,
                        };
                    }
                }
                let mut out = before.clone();
                multiply(
                    isa,
                    Sizes {
                        rows,
                        in_channels: ic,
                        out_channels: oc,
                    },
                    (&input, in_stride),
                    &packed,
                    (&mut out, out_stride),
                    output,
                );
                let label = format!("{isa:?} {rows} {ic} {oc} {output:?}");
                assert_close(&label, &out, &expected, 2e-5);
            }
        }
    }
}

#[test]
fn the_fast_packings_are_the_general_one() {
    for isa in Isa::all() {
        for (ic, oc) in [(1, 1), (5, 16), (300, 17), (513, 40)] {
            let stride = ic.max(oc) + 2;
            let src = values(4, stride * stride);
            let len = packed_len(isa, ic, oc);
            let (mut general, mut fast) = (vec![9.0; len], vec![8.0; len]);
            pack(isa, ic, oc, &mut general, |i, o| src[i * stride + o]);
            pack_rows(isa, ic, oc, &mut fast, &src, stride);
            assert_eq!(general, fast, "{isa:?} rows {ic} {oc}");
            pack(isa, ic, oc, &mut general, |i, o| src[o * stride + i]);
            pack_transposed(isa, ic, oc, &mut fast, &src, stride);
            assert_eq!(general, fast, "{isa:?} transposed {ic} {oc}");
        }
    }
}

/// The activation as KataGo defines it, in 64 bits.
fn exact(name: &str, x: f64) -> f64 {
    let mish = |x: f64| x * (if x < 20.0 { x.exp().ln_1p() } else { x }).tanh();
    match name {
        "identity" => x,
        "relu" => x.max(0.0),
        "mish" => mish(x),
        "silu" => x / (1.0 + (-x).exp()),
        "mish8" => mish(8.0 * x) / 8.0,
        _ => unreachable!(),
    }
}

fn activated<A: Act>(isa: Isa, x: &[f32]) -> Vec<f32> {
    let mut out = x.to_vec();
    activate::<A>(isa, &mut out);
    out
}

#[test]
fn activations_match_their_definitions() {
    // One more than whole vectors, so that the last value goes one at a time.
    let x: Vec<f32> = (-60_000..=60_000).map(|i| i as f32 * 1e-3).collect();
    for isa in Isa::all() {
        for (name, got) in [
            ("identity", activated::<Identity>(isa, &x)),
            ("relu", activated::<Relu>(isa, &x)),
            ("mish", activated::<Mish>(isa, &x)),
            ("silu", activated::<Silu>(isa, &x)),
            ("mish8", activated::<MishScale8>(isa, &x)),
        ] {
            for (&x, &got) in x.iter().zip(&got) {
                let expected = exact(name, f64::from(x));
                let error = (f64::from(got) - expected).abs();
                assert!(
                    error <= 1e-6 * expected.abs().max(1.0),
                    "{isa:?} {name}({x}) = {got}, not {expected}"
                );
            }
        }
    }
}

#[test]
fn activations_stay_finite_far_out() {
    for isa in Isa::all() {
        let x = vec![1e30, -1e30, 1000.0, -1000.0, 88.5, -88.5, 1e30, -1e30, 1e30];
        for out in [activated::<Mish>(isa, &x), activated::<Silu>(isa, &x)] {
            assert!(out.iter().all(|v| v.is_finite()), "{isa:?} {out:?}");
            assert_eq!((out[0], out[2]), (1e30, 1000.0), "{isa:?}");
            assert!(out[3].abs() < 1e-30, "{isa:?} {}", out[3]);
        }
    }
}

#[test]
fn rows_are_scaled_and_shifted() {
    for isa in Isa::all() {
        for n in [1, 7, 8, 21] {
            let (x, scale, bias) = (values(1, n), values(2, n), values(3, n));
            let expected: Vec<f32> = (0..n)
                .map(|i| (x[i] * 0.5 * scale[i] + bias[i]).max(0.0))
                .collect();
            let mut out = vec![9.0; n];
            factor_norm_row::<Relu>(isa, &x, 0.5, (&scale, &bias), &mut out);
            assert_close(&format!("{isa:?} {n}"), &out, &expected, 1e-6);
            let half: Vec<f32> = x.iter().map(|v| v * 0.5).collect();
            norm_row::<Relu>(isa, &half, &scale, &bias, &mut out);
            assert_close(&format!("{isa:?} {n}"), &out, &expected, 1e-6);
            let squares: f32 = x.iter().map(|v| v * v).sum();
            assert_close("squares", &[sum_of_squares(isa, &x)], &[squares], 1e-6);
        }
    }
}

#[test]
fn pooling_sums_and_takes_the_masked_maximum() {
    for isa in Isa::all() {
        let n = 11;
        let row = values(5, n);
        let (mut sum, mut max) = (vec![1.0; n], vec![-1.0; n]);
        pool_row(isa, &row, 0.0, &mut sum, &mut max);
        pool_row(isa, &vec![0.0; n], -1.0, &mut sum, &mut max);
        for i in 0..n {
            assert_eq!(sum[i], 1.0 + row[i], "{isa:?}");
            assert_eq!(max[i], row[i].max(-1.0), "{isa:?}");
        }
    }
}

#[test]
fn pairs_turn_by_their_angles() {
    for isa in Isa::all() {
        let pairs = 13;
        let angles = values(6, pairs);
        let (cos, sin): (Vec<f32>, Vec<f32>) = angles.iter().map(|a| (a.cos(), a.sin())).unzip();
        let x = values(7, 2 * pairs + 1);
        let mut got = x.clone();
        rotate_pairs(isa, &mut got, &cos, &sin);
        let mut expected = x.clone();
        for i in 0..pairs {
            let (x0, x1) = (x[i], x[pairs + i]);
            expected[i] = x0 * cos[i] - x1 * sin[i];
            expected[pairs + i] = x0 * sin[i] + x1 * cos[i];
        }
        assert_close(&format!("{isa:?}"), &got, &expected, 1e-6);
    }
}

/// Masked entries get 0 even when their scores are the largest by far.
#[test]
fn softmax_is_over_the_entries_of_the_mask() {
    for isa in Isa::all() {
        let n = 3 * isa.nr();
        let mut scores = values(8, n);
        scores[2] = 1e6;
        let mask: Vec<f32> = (0..n).map(|i| if i % 3 == 2 { 0.0 } else { 1.0 }).collect();
        let bias: Vec<f32> = mask.iter().map(|m| (m - 1.0) * 1e30).collect();
        let e: Vec<f32> = scores
            .iter()
            .zip(&mask)
            .map(|(s, m)| if *m == 0.0 { 0.0 } else { (s * 0.7).exp() })
            .collect();
        let total: f32 = e.iter().sum();
        let expected: Vec<f32> = e.iter().map(|e| e / total).collect();
        masked_softmax(isa, &mut scores, 0.7, &mask, &bias);
        assert_close(&format!("{isa:?}"), &scores, &expected, 1e-6);
        assert_eq!(scores[2], 0.0);
    }
}

#[test]
fn silu_gates() {
    for isa in Isa::all() {
        let (a, gate) = (values(9, 19), values(10, 19));
        let mut got = a.clone();
        silu_gate(isa, &mut got, &gate);
        let expected: Vec<f32> = a
            .iter()
            .zip(&gate)
            .map(|(a, g)| a / (1.0 + (-a).exp()) * g)
            .collect();
        assert_close(&format!("{isa:?}"), &got, &expected, 1e-6);
    }
}

/// The transform of one row or column of an input tile, as a matrix.
const INPUT_MATRIX: [[f32; TILE]; TILE] = [
    [4.0, 0.0, -5.0, 0.0, 1.0, 0.0],
    [0.0, -4.0, -4.0, 1.0, 1.0, 0.0],
    [0.0, 4.0, -4.0, -1.0, 1.0, 0.0],
    [0.0, -2.0, -1.0, 2.0, 1.0, 0.0],
    [0.0, 2.0, -1.0, -2.0, 1.0, 0.0],
    [0.0, 4.0, 0.0, -5.0, 0.0, 1.0],
];
/// The same of an output tile of 3×3 convolutions.
const OUTPUT_MATRIX_3: [[f32; TILE]; 4] = [
    [1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
    [0.0, 1.0, -1.0, 2.0, -2.0, 0.0],
    [0.0, 1.0, 1.0, 4.0, 4.0, 0.0],
    [0.0, 1.0, -1.0, 8.0, -8.0, 1.0],
];
/// And of 5×5 ones.
const OUTPUT_MATRIX_5: [[f32; TILE]; 2] = [
    [1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
    [0.0, 1.0, -1.0, 2.0, -2.0, 1.0],
];

/// Element `(y, x)` of `m × tile × mᵀ`.
fn both_sides(m: &[[f32; TILE]], tile: impl Fn(usize) -> f32, y: usize, x: usize) -> f32 {
    (0..TILE_AREA)
        .map(|i| m[y][i / TILE] * tile(i) * m[x][i % TILE])
        .sum()
}

#[test]
fn input_tiles_are_transformed_on_both_sides() {
    for isa in Isa::all() {
        for channels in [1, 8, 21] {
            let stride = channels + 3;
            let input = values(11, TILE_AREA * channels);
            let src = std::array::from_fn(|i| &input[i * channels..][..channels]);
            let mut got = vec![7.0; TILE_AREA * stride];
            winograd_input_tile(isa, &src, &mut got, stride);
            let mut expected = vec![7.0; TILE_AREA * stride];
            for i in 0..TILE_AREA {
                for c in 0..channels {
                    let tile = |j: usize| input[j * channels + c];
                    expected[i * stride + c] = both_sides(&INPUT_MATRIX, tile, i / TILE, i % TILE);
                }
            }
            assert_close(&format!("{isa:?} {channels}"), &got, &expected, 1e-5);
        }
    }
}

fn check_output_tile<C: TileConv>(matrix: &[[f32; TILE]]) {
    for isa in Isa::all() {
        for (channels, output) in [(1, Output::Replace), (8, Output::Add), (21, Output::Add)] {
            let stride = channels + 3;
            let src = values(12, TILE_AREA * stride);
            // The second point is off the board, and nothing may be written for it.
            let places = std::array::from_fn(|i| {
                (i != 1 && i < C::OUT * C::OUT).then_some(i * (channels + 1))
            });
            let before = values(13, LARGEST_OUT_AREA * (channels + 1));
            let mut got = before.clone();
            winograd_output_tile::<C>(isa, channels, (&src, stride), &mut got, &places, output);
            let mut expected = before;
            for (i, at) in places.iter().enumerate() {
                let Some(at) = at else { continue };
                for c in 0..channels {
                    let tile = |j: usize| src[j * stride + c];
                    let v = both_sides(matrix, tile, i / C::OUT, i % C::OUT);
                    let start = match output {
                        Output::Replace => 0.0,
                        Output::Add => expected[at + c],
                    };
                    expected[at + c] = start + v;
                }
            }
            let label = format!("{isa:?} {channels} {output:?}");
            assert_close(&label, &got, &expected, 1e-5);
        }
    }
}

#[test]
fn output_tiles_are_transformed_on_both_sides() {
    check_output_tile::<Conv3>(&OUTPUT_MATRIX_3);
    check_output_tile::<Conv5>(&OUTPUT_MATRIX_5);
}

#[test]
#[should_panic(expected = "a length that fits in memory")]
fn a_stride_that_overflows_is_refused() {
    let isa = Isa::detect();
    let sizes = Sizes {
        rows: 3,
        in_channels: 1,
        out_channels: 1,
    };
    let packed = vec![0.0; packed_len(isa, 1, 1)];
    let stride = usize::MAX / 2 + 1;
    multiply(
        isa,
        sizes,
        (&[1.0], stride),
        &packed,
        (&mut [0.0], 1),
        Output::Replace,
    );
}
