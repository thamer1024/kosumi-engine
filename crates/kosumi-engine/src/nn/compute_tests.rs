//! The layer tests of KataGo 1.18.1 `cpp/tests/testnn.cpp`, with the same inputs and expected
//! values, given there in NCHW.

use super::*;

fn nchw_to_nhwc(v: &[f32], n: usize, c: usize, y: usize, x: usize) -> Vec<f32> {
    let mut out = vec![0.0; v.len()];
    for ni in 0..n {
        for ci in 0..c {
            for yi in 0..y {
                for xi in 0..x {
                    out[((ni * y + yi) * x + xi) * c + ci] = v[((ni * c + ci) * y + yi) * x + xi];
                }
            }
        }
    }
    out
}

/// KataGo `approxEqual` for 32-bit floats.
fn assert_approx_eq(label: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        let tolerance = 1e-4 * e.abs().max(1.0);
        assert!(
            (a - e).abs() <= tolerance,
            "{label}: index {i}: {a} != {e}\nactual {actual:?}"
        );
    }
}

fn mask_of(d: Dims, mask: &[f32]) -> Mask {
    Mask {
        mask: mask.to_vec(),
        sum: mask
            .chunks_exact(d.area())
            .map(|m| m.iter().sum())
            .collect(),
    }
}

fn conv_desc(y: i32, x: i32, ic: i32, oc: i32, weights: &[f32]) -> ConvLayerDesc {
    ConvLayerDesc {
        name: "conv".to_owned(),
        conv_y_size: y,
        conv_x_size: x,
        in_channels: ic,
        out_channels: oc,
        dilation_y: 1,
        dilation_x: 1,
        weights: weights.to_vec(),
    }
}

fn bn_desc(mean: &[f32], variance: &[f32], scale: &[f32], bias: &[f32]) -> BatchNormLayerDesc {
    let mut bn = BatchNormLayerDesc {
        name: "bn".to_owned(),
        num_channels: mean.len() as i32,
        epsilon: 0.1,
        has_scale: true,
        has_bias: true,
        mean: mean.to_vec(),
        variance: variance.to_vec(),
        scale: scale.to_vec(),
        bias: bias.to_vec(),
        merged_scale: Vec::new(),
        merged_bias: Vec::new(),
    };
    bn.compute_merged();
    bn
}

fn act(activation: Activation) -> ActivationLayerDesc {
    ActivationLayerDesc {
        name: "act".to_owned(),
        activation,
    }
}

const RELU: Activation = Activation::Relu;

#[rustfmt::skip]
const CONV_INPUT: [f32; 48] = [
    5.0,5.0,4.0,4.0, 5.0,5.0,4.0,4.0, 1.0,1.0,8.0,8.0,
    0.0,1.0,2.0,3.0, 3.0,4.0,5.0,6.0, 8.0,7.0,6.0,5.0,
    0.0,1.0,0.0,2.0, 3.0,0.0,4.0,0.0, 0.0,5.0,0.0,6.0,
    1.0,0.0,0.0,2.0, 0.0,2.0,2.0,0.0, 0.0,2.0,2.0,0.0,
];

fn check_conv(label: &str, desc: &ConvLayerDesc, expected_nchw: &[f32]) {
    let d = Dims {
        batch: 2,
        x_len: 4,
        y_len: 3,
    };
    let input = nchw_to_nhwc(&CONV_INPUT, 2, 2, 3, 4);
    let oc = desc.out_channels as usize;
    for winograd in [true, false] {
        let layer = ConvLayer::with(
            desc,
            LayerOptions {
                precision: WeightPrecision::F32,
                winograd,
            },
        )
        .unwrap();
        let mut out = vec![0.0; d.rows() * oc];
        layer.apply(d, &input, &mut out, false);
        assert_approx_eq(label, &out, &nchw_to_nhwc(expected_nchw, 2, oc, 3, 4));
    }
}

/// KataGo's Winograd tiles and image patches give the same convolution, adding to the
/// output or not, on a board that does not fill whole tiles.
#[test]
fn winograd_matches_image_patches() {
    let d = Dims {
        batch: 2,
        x_len: 9,
        y_len: 7,
    };
    let value = |i: usize, salt: usize| ((i * 37 + salt * 11) % 17) as f32 / 8.0 - 1.0;
    for (size, ic, oc) in [(3, 5, 6), (5, 4, 3)] {
        let n_weights = oc * ic * size * size;
        let weights: Vec<f32> = (0..n_weights).map(|i| value(i, 1)).collect();
        let size_i = i32::try_from(size).unwrap();
        let desc = conv_desc(
            size_i,
            size_i,
            i32::try_from(ic).unwrap(),
            i32::try_from(oc).unwrap(),
            &weights,
        );
        let input: Vec<f32> = (0..d.rows() * ic).map(|i| value(i, 2)).collect();
        let start: Vec<f32> = (0..d.rows() * oc).map(|i| value(i, 3)).collect();
        let run = |winograd: bool, accumulate: bool| {
            let layer = ConvLayer::with(
                &desc,
                LayerOptions {
                    precision: WeightPrecision::F32,
                    winograd,
                },
            )
            .unwrap();
            let mut out = start.clone();
            layer.apply(d, &input, &mut out, accumulate);
            out
        };
        for accumulate in [false, true] {
            assert_approx_eq(
                &format!("{size}x{size}, accumulate {accumulate}"),
                &run(true, accumulate),
                &run(false, accumulate),
            );
        }
    }
}

#[test]
#[rustfmt::skip]
fn conv_1x1() {
    let desc = conv_desc(1, 1, 2, 3, &[0.0, 1.0, 1.0, -1.0, 10.0, 0.1]);
    check_conv("1x1 convolution", &desc, &[
        0.0, 1.0, 2.0, 3.0, 3.0, 4.0, 5.0, 6.0, 8.0, 7.0, 6.0, 5.0,
        5.0, 4.0, 2.0, 1.0, 2.0, 1.0, -1.0, -2.0, -7.0, -6.0, 2.0, 3.0,
        50.0, 50.1, 40.2, 40.3, 50.3, 50.4, 40.5, 40.6, 10.8, 10.7, 80.6, 80.5,
        1.0, 0.0, 0.0, 2.0, 0.0, 2.0, 2.0, 0.0, 0.0, 2.0, 2.0, 0.0,
        -1.0, 1.0, 0.0, 0.0, 3.0, -2.0, 2.0, 0.0, 0.0, 3.0, -2.0, 6.0,
        0.1, 10.0, 0.0, 20.2, 30.0, 0.2, 40.2, 0.0, 0.0, 50.2, 0.2, 60.0,
    ]);
}

#[test]
#[rustfmt::skip]
fn conv_3x3() {
    let desc = conv_desc(3, 3, 2, 3, &[
        1.0,0.0,0.0, 0.0,0.0,0.0, 0.0,0.0,0.0,
        0.0,0.0,0.0, 0.0,0.0,0.0, 0.0,0.0,0.0,
        0.0,0.0,0.0, 0.0,0.0,1.0, 0.0,1.0,0.0,
        0.0,0.0,0.0, 0.0,-1.0,0.0, 0.0,0.0,0.0,
        0.0,0.0,0.0, 0.0,1.0,0.0, 0.0,0.0,0.0,
        0.0,0.0,0.0, 0.0,0.0,0.0, 0.0,0.0,2.0,
    ]);
    check_conv("3x3 convolution", &desc, &[
        0.0,0.0,0.0,0.0, 0.0,5.0,5.0,4.0, 0.0,5.0,5.0,4.0,
        10.0,8.0,6.0,1.0, 3.0,1.0,7.0,2.0, -7.0,1.0,2.0,-5.0,
        13.0,15.0,16.0,4.0, 19.0,17.0,14.0,4.0, 1.0,1.0,8.0,8.0,
        0.0,0.0,0.0,0.0, 0.0,0.0,1.0,0.0, 0.0,3.0,0.0,4.0,
        3.0,0.0,6.0,-2.0, 0.0,7.0,-2.0,6.0, 5.0,-2.0,4.0,0.0,
        4.0,5.0,0.0,2.0, 7.0,4.0,4.0,0.0, 0.0,5.0,0.0,6.0,
    ]);
}

#[test]
#[rustfmt::skip]
fn conv_5x5() {
    let desc = conv_desc(5, 5, 2, 2, &[
        0.0,0.0,0.0,0.0,1.0, 0.0,0.0,0.0,1.0,0.0, 0.0,0.0,1.0,0.0,0.0, 0.0,0.0,0.0,0.0,0.0, 0.0,0.0,0.0,0.0,0.0,
        0.0,0.0,0.0,0.0,0.0, 0.0,0.0,0.0,0.0,0.0, 0.0,0.0,1.0,0.0,0.0, 0.0,1.0,0.0,0.0,0.0, 1.0,0.0,0.0,0.0,0.0,
        0.0,0.0,0.0,0.0,0.0, 0.0,0.0,0.0,0.0,0.0, 0.0,0.0,0.0,0.0,0.0, 0.0,0.0,0.0,0.0,0.0, 0.0,0.0,0.0,0.0,2.0,
        0.0,0.0,0.0,0.0,0.0, 0.0,0.0,1.0,0.0,0.0, 2.0,0.0,0.0,0.0,0.0, 0.0,0.0,0.0,0.0,0.0, 0.0,0.0,0.0,0.0,0.0,
    ]);
    check_conv("5x5 convolution", &desc, &[
        5.0,9.0,18.0,19.0, 13.0,21.0,20.0,16.0, 18.0,16.0,18.0,13.0,
        16.0,16.0,0.0,2.0, 0.0,1.0,8.0,11.0, 3.0,4.0,21.0,20.0,
        1.0,1.0,2.0,8.0, 4.0,2.0,10.0,2.0, 0.0,13.0,2.0,6.0,
        0.0,12.0,2.0,0.0, 1.0,0.0,0.0,6.0, 0.0,2.0,2.0,4.0,
    ]);
}

#[rustfmt::skip]
const BN_INPUT: [f32; 40] = [
    5.0,5.0,4.0,4.0,9.0, 1.0,1.0,8.0,8.0,9.0,
    0.0,1.0,2.0,3.0,4.0, 8.0,7.0,6.0,5.0,4.0,
    3.0,0.0,4.0,0.0,5.0, 0.0,5.0,0.0,6.0,0.0,
    1.0,0.0,0.0,2.0,1.0, 0.0,2.0,2.0,0.0,2.0,
];

fn check_bn(label: &str, desc: &BatchNormLayerDesc, mask: &[f32], expected_nchw: &[f32]) {
    let d = Dims {
        batch: 2,
        x_len: 5,
        y_len: 2,
    };
    let layer = BatchNormLayer::new(desc, &act(Activation::Identity));
    let mut out = vec![0.0; 40];
    layer.apply(
        &mask_of(d, mask),
        &nchw_to_nhwc(&BN_INPUT, 2, 2, 2, 5),
        &mut out,
    );
    assert_approx_eq(label, &out, &nchw_to_nhwc(expected_nchw, 2, 2, 2, 5));
}

#[test]
#[rustfmt::skip]
fn batch_norm() {
    let desc = bn_desc(&[0.0, 2.0], &[3.9, 0.15], &[0.1, 1.0], &[10.0, 0.0]);
    check_bn("Batch norm", &desc, &[1.0; 20], &[
        10.25,10.25,10.2,10.2,10.45, 10.05,10.05,10.4,10.4,10.45,
        -4.0,-2.0,0.0,2.0,4.0, 12.0,10.0,8.0,6.0,4.0,
        10.15,10.00,10.20,10.00,10.25, 10.00,10.25,10.00,10.30,10.00,
        -2.0,-4.0,-4.0,0.0,-2.0, -4.0,0.0,0.0,-4.0,0.0,
    ]);
}

#[test]
#[rustfmt::skip]
fn batch_norm_with_mask() {
    let mut desc = bn_desc(&[0.0, 2.0], &[3.9, 0.15], &[1.0, 1.0], &[10.0, 0.0]);
    desc.has_scale = false;
    let mask = [
        1.0,1.0,1.0,0.0,0.0, 1.0,1.0,1.0,0.0,0.0,
        1.0,1.0,1.0,1.0,1.0, 0.0,0.0,0.0,0.0,0.0,
    ];
    check_bn("Batch norm with mask", &desc, &mask, &[
        12.5,12.5,12.0,0.0,0.0, 10.5,10.5,14.0,0.0,0.0,
        -4.0,-2.0,0.0,0.0,0.0, 12.0,10.0,8.0,0.0,0.0,
        11.5,10.0,12.0,10.0,12.5, 0.0,0.0,0.0,0.0,0.0,
        -2.0,-4.0,-4.0,0.0,-2.0, 0.0,0.0,0.0,0.0,0.0,
    ]);
}

#[test]
#[rustfmt::skip]
fn residual_block() {
    let d = Dims { batch: 2, x_len: 4, y_len: 3 };
    let mut trunk = vec![
        1.0,0.0,0.0,0.0, 0.0,2.0,2.0,0.0, 0.0,0.0,0.0,1.0,
        0.0,0.0,0.0,0.0, 0.0,3.0,-5.0,0.0, 1.0,1.0,1.0,1.0,
    ];
    let mask = mask_of(d, &[
        1.0,1.0,0.0,1.0, 1.0,1.0,1.0,1.0, 1.0,1.0,0.0,1.0,
        1.0,1.0,1.0,1.0, 1.0,1.0,1.0,0.0, 1.0,1.0,1.0,1.0,
    ]);
    let block = ResidualBlock::Ordinary(
        NormActConv {
            norm: BatchNormLayer::new(&bn_desc(&[0.0], &[0.9], &[2.0], &[0.0]), &act(RELU)),
            conv: ConvLayer::new(&conv_desc(3, 3, 1, 2, &[
                0.0,1.0,0.0, 0.0,0.0,0.0, 0.0,0.0,0.0,
                0.0,0.0,0.0, 0.0,0.0,0.0, 0.0,1.0,0.0,
            ])).unwrap(),
        },
        NormActConv {
            norm: BatchNormLayer::new(&bn_desc(&[3.0, 0.0], &[0.9, 0.9], &[1.0, 1.0], &[0.0, 0.0]), &act(RELU)),
            conv: ConvLayer::new(&conv_desc(1, 1, 2, 1, &[1.0, 1.0])).unwrap(),
        },
    );
    block.apply(d, &mask, &mut trunk);
    assert_approx_eq("Basic residual block", &trunk, &[
        1.0,4.0,0.0,0.0, 0.0,2.0,2.0,2.0, 0.0,1.0,0.0,1.0,
        0.0,6.0,0.0,0.0, 2.0,5.0,-3.0,0.0, 1.0,4.0,1.0,1.0,
    ]);
}

#[test]
#[rustfmt::skip]
fn global_pooling_residual_block() {
    let d = Dims { batch: 2, x_len: 4, y_len: 3 };
    let mut trunk = vec![
        1.0,2.0,0.0,0.0, 0.0,3.0,4.0,0.0, 0.0,0.0,5.0,0.0,
        0.0,0.0,0.0,0.0, 0.0,5.0,-3.0,0.0, 0.0,-1.0,1.0,1.0,
    ];
    let mask_values = [
        1.0,1.0,1.0,0.0, 1.0,1.0,1.0,0.0, 1.0,1.0,1.0,0.0,
        0.0,0.0,0.0,0.0, 0.0,1.0,1.0,1.0, 0.0,1.0,1.0,1.0,
    ];
    let mask = mask_of(d, &mask_values);
    let block = ResidualBlock::GlobalPooling(Box::new(GlobalPoolingBlock {
        pre_bn: BatchNormLayer::new(&bn_desc(&[0.0], &[0.9], &[1.0], &[0.0]), &act(RELU)),
        regular_conv: ConvLayer::new(&conv_desc(1, 1, 1, 1, &[2.0])).unwrap(),
        gpool_conv: ConvLayer::new(&conv_desc(3, 3, 1, 2, &[
            0.0,0.0,0.0, 0.0,0.0,1.0, 0.0,0.0,0.0,
            0.0,0.0,0.0, 1.0,0.0,0.0, 0.0,0.0,0.0,
        ])).unwrap(),
        gpool_bn: BatchNormLayer::new(&bn_desc(&[0.0, 0.0], &[0.9, 0.9], &[1.0, 1.0], &[0.0, -2.0]), &act(RELU)),
        gpool_to_bias_mul: MatMulLayer::new(&MatMulLayerDesc {
            name: "gpoolToBiasMul".to_owned(),
            in_channels: 6,
            out_channels: 1,
            weights: vec![36.0, 36.0, 18.0, 18.0, 1.0, 1.0],
        }),
        norm_act_conv2: NormActConv {
            norm: BatchNormLayer::new(&bn_desc(&[0.0], &[0.9], &[1.0], &[0.0]), &act(RELU)),
            conv: ConvLayer::new(&conv_desc(1, 1, 1, 1, &[1.0])).unwrap(),
        },
    }));
    block.apply(d, &mask, &mut trunk);
    let mut expected = vec![
        3.0,6.0,0.0,0.0, 0.0,9.0,12.0,0.0, 0.0,0.0,15.0,0.0,
        0.0,0.0,0.0,0.0, 0.0,15.0,-3.0,0.0, 0.0,-1.0,3.0,3.0,
    ];
    let sqrt6 = 6.0f64.sqrt();
    for (i, e) in expected.iter_mut().enumerate() {
        let bias = if i < 12 {
            56.0 + 28.0 * (-11.0) * 0.1 + 5.0 + 4.0 + 2.0 * (-11.0) * 0.1 + 1.0
        } else {
            12.0 + 6.0 * (sqrt6 - 14.0) * 0.1 + 1.0 + 18.0 + 9.0 * (sqrt6 - 14.0) * 0.1 + 3.0
        };
        *e = (*e + bias as f32) * mask_values[i];
    }
    assert_approx_eq("Global pooling residual block", &trunk, &expected);
}

/// `exp_approx` is within a few ulps of `f32::exp` over its range, and `mish` and `silu`
/// within 1e-6 (relative, or absolute near 0) of the formulas KataGo writes.
#[test]
fn approximate_exp_and_activations_match_the_exact_ones() {
    let mut worst_exp = 0.0_f64;
    let (mut worst_mish, mut worst_silu) = (0.0_f32, 0.0_f32);
    for i in -200_000..=200_000 {
        #[expect(clippy::cast_precision_loss, reason = "small integers")]
        let x = i as f32 * 1e-3;
        if (-87.0..=88.0).contains(&x) {
            let exact = f64::from(x).exp();
            worst_exp = worst_exp.max((f64::from(exp_approx(x)) - exact).abs() / exact);
        }
        let exact_mish = x * ((x.min(20.0)).exp().ln_1p() + (x.max(20.0) - 20.0)).tanh();
        worst_mish = worst_mish.max((mish(x) - exact_mish).abs() / exact_mish.abs().max(1.0));
        let exact_silu = x / ((-x).exp() + 1.0);
        worst_silu = worst_silu.max((silu(x) - exact_silu).abs() / exact_silu.abs().max(1.0));
    }
    assert!(worst_exp < 5e-7, "exp {worst_exp:e}");
    assert!(worst_mish < 1e-6, "mish {worst_mish:e}");
    assert!(worst_silu < 1e-6, "silu {worst_silu:e}");
    assert_eq!(exp_approx(-1000.0), exp_approx(-87.0));
    assert!(exp_approx(1000.0).is_finite());
    assert_eq!(mish(1000.0), 1000.0);
    assert!(mish(-1000.0).abs() < 1e-30);
}
