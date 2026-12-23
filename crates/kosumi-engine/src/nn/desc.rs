//! Reading KataGo model files (`.txt.gz`, `.bin.gz`, `.txt`, `.bin`) into a description of the
//! net's layers and weights.
//!
//! KataGo 1.18.1 `cpp/neuralnet/desc.h` and `desc.cpp`. Weights are laid out as KataGo lays them
//! out after loading, and `transformToReduceActivations` is applied as KataGo applies it on load,
//! so that the evaluation sees the same numbers.

use sha2::Digest;
use std::fmt;
use std::io::Read;
use std::path::Path;

/// Newest model format version KataGo 1.19.0 reads. KataGo
/// `NNModelVersion::latestModelVersionImplemented`.
pub const LATEST_MODEL_VERSION: i32 = 17;

/// Input channels of the SGF metadata encoder, version 1. KataGo
/// `NNModelVersion::getNumInputMetaChannels`, `SGFMetadata::METADATA_INPUT_NUM_CHANNELS`.
pub const METADATA_INPUT_NUM_CHANNELS: i32 = 192;

/// A model file that could not be read, with KataGo's message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelError(pub String);

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ModelError {}

type Result<T> = std::result::Result<T, ModelError>;

/// The largest filter side, channel count and attention head count or size taken from a model
/// file, far above any real model, so that the sizes computed from a malformed file do not
/// overflow. KataGo 1.19.0 `cpp/neuralnet/desc.cpp` `MAX_CONV_SIZE`, `MAX_LAYER_CHANNELS` and
/// `MAX_ATTENTION_HEADS_OR_DIM`.
const MAX_CONV_SIZE: i32 = 1024;
/// See [`MAX_CONV_SIZE`].
const MAX_LAYER_CHANNELS: i32 = 1 << 20;
/// See [`MAX_CONV_SIZE`].
const MAX_ATTENTION_HEADS_OR_DIM: i32 = 4096;

/// The product of `dims`, positive and within the limits above, if a layer may have that many
/// weights: the backends index them with 32 bits.
fn weight_count(dims: &[i32]) -> Option<usize> {
    dims.iter()
        .try_fold(1i32, |n, &d| n.checked_mul(d))
        .and_then(|n| usize::try_from(n).ok())
}

fn err<T>(message: impl Into<String>) -> Result<T> {
    Err(ModelError(message.into()))
}

/// Reads the model text as C++ `istream >>` does, and KataGo's float blocks.
struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
    binary_floats: bool,
}

impl Reader<'_> {
    /// The next whitespace-separated token, as `istream >> std::string`.
    fn token(&mut self) -> Option<&str> {
        while self.pos < self.data.len() && self.data[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
        let start = self.pos;
        while self.pos < self.data.len() && !self.data[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
        if start == self.pos {
            return None;
        }
        std::str::from_utf8(&self.data[start..self.pos]).ok()
    }

    fn string(&mut self, fail_message: impl FnOnce() -> String) -> Result<String> {
        match self.token() {
            Some(t) => Ok(t.to_owned()),
            None => err(fail_message()),
        }
    }

    fn int(&mut self, fail_message: impl FnOnce() -> String) -> Result<i32> {
        match self.token().and_then(|t| t.parse().ok()) {
            Some(x) => Ok(x),
            None => err(fail_message()),
        }
    }

    fn float(&mut self, fail_message: impl FnOnce() -> String) -> Result<f32> {
        match self.token().and_then(|t| t.parse().ok()) {
            Some(x) => Ok(x),
            None => err(fail_message()),
        }
    }

    fn f64(&mut self, fail_message: impl FnOnce() -> String) -> Result<f64> {
        match self.token().and_then(|t| t.parse().ok()) {
            Some(x) => Ok(x),
            None => err(fail_message()),
        }
    }

    /// A C++ `bool`, written `0` or `1`.
    fn bool(&mut self, fail_message: impl FnOnce() -> String) -> Result<bool> {
        match self.token() {
            Some("0") => Ok(false),
            Some("1") => Ok(true),
            _ => err(fail_message()),
        }
    }

    /// Reads `n` weights. KataGo `readFloats`.
    fn floats(&mut self, n: usize, name: &str) -> Result<Vec<f32>> {
        // A malformed file may ask for more weights than it has bytes.
        let mut buf = Vec::with_capacity(n.min(self.data.len()));
        if self.binary_floats {
            self.binary_header(name)?;
            let bytes = self.data.get(self.pos..self.pos + 4 * n).ok_or_else(|| {
                ModelError(format!(
                    "{name}: did not find the expected number of floats in binary float block"
                ))
            })?;
            self.pos += 4 * n;
            buf.extend(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b)),
            );
        } else {
            for _ in 0..n {
                let x = self.token().and_then(|t| t.parse::<f32>().ok()).ok_or_else(|| {
                    ModelError(format!(
                        "{name}: could not read float weights. Invalid model - perhaps you are trying to load a .bin.gz model as a .txt.gz model?"
                    ))
                })?;
                buf.push(x);
            }
        }
        for x in &mut buf {
            if !x.is_finite() {
                return err(format!(
                    "{name}: Nan or infinite neural net weight or parameter"
                ));
            }
            // Too small to matter, and very slow to compute with on a CPU (KataGo 1.19.0).
            if x.is_subnormal() {
                *x = 0.0;
            }
        }
        Ok(buf)
    }

    /// Skips to `@BIN@`, which starts a block of little-endian 32-bit floats.
    fn binary_header(&mut self, name: &str) -> Result<()> {
        let mut chars_before_at = 0;
        loop {
            let Some(&c) = self.data.get(self.pos) else {
                return err(format!(
                    "{name}: could not read float weights. Invalid model - perhaps you are trying to load a .txt.gz model as a .bin.gz model?"
                ));
            };
            self.pos += 1;
            if c == b'@' {
                break;
            }
            chars_before_at += 1;
            if chars_before_at > 100 {
                return err(format!(
                    "{name}: could not read float weights. Invalid model - perhaps you are trying to load a .txt.gz model as a .bin.gz model?"
                ));
            }
        }
        if self.data.get(self.pos..self.pos + 4) != Some(b"BIN@") {
            return err(format!(
                "{name}: did not find expected header for binary float block"
            ));
        }
        self.pos += 4;
        Ok(())
    }
}

/// A convolution. Weights are ordered out channel, in channel, y, x. KataGo `ConvLayerDesc`.
#[derive(Debug, Clone, PartialEq)]
pub struct ConvLayerDesc {
    pub name: String,
    pub conv_y_size: i32,
    pub conv_x_size: i32,
    pub in_channels: i32,
    pub out_channels: i32,
    pub dilation_y: i32,
    pub dilation_x: i32,
    pub weights: Vec<f32>,
}

impl ConvLayerDesc {
    fn read(r: &mut Reader<'_>) -> Result<Self> {
        let name = r.token().unwrap_or_default().to_owned();
        let fail = || format!("{name}: convlayer failed to parse sizes and channels and dilations");
        let conv_y_size = r.int(fail)?;
        let conv_x_size = r.int(fail)?;
        let in_channels = r.int(fail)?;
        let out_channels = r.int(fail)?;
        let dilation_y = r.int(fail)?;
        let dilation_x = r.int(fail)?;
        if conv_x_size <= 0 || conv_y_size <= 0 {
            return err(format!("{name}: convolution filter sizes must be positive"));
        }
        if in_channels <= 0 || out_channels <= 0 {
            return err(format!(
                "{name}: number of in and out channels must be positive"
            ));
        }
        if dilation_x <= 0 || dilation_y <= 0 {
            return err(format!("{name}: dilation factors must be positive"));
        }
        if conv_x_size % 2 != 1 || conv_y_size % 2 != 1 {
            return err(format!(
                "{name}: convolution filter sizes must be odd, found even sizes"
            ));
        }
        if conv_y_size > MAX_CONV_SIZE || conv_x_size > MAX_CONV_SIZE {
            return err(format!("{name}: convolution filter size too large"));
        }
        if in_channels > MAX_LAYER_CHANNELS || out_channels > MAX_LAYER_CHANNELS {
            return err(format!("{name}: number of in or out channels too large"));
        }
        let Some(num_weights) =
            weight_count(&[conv_y_size, conv_x_size, in_channels, out_channels])
        else {
            return err(format!("{name}: too many convolution weights"));
        };
        let (ys, xs, ics, ocs) = (
            conv_y_size as usize,
            conv_x_size as usize,
            in_channels as usize,
            out_channels as usize,
        );
        // The file orders weights y, x, ic, oc.
        let floats = r.floats(num_weights, &name)?;
        let mut weights = vec![0.0; floats.len()];
        let mut idx = 0;
        for y in 0..ys {
            for x in 0..xs {
                for ic in 0..ics {
                    for oc in 0..ocs {
                        weights[oc * ys * xs * ics + ic * ys * xs + y * xs + x] = floats[idx];
                        idx += 1;
                    }
                }
            }
        }
        Ok(Self {
            name,
            conv_y_size,
            conv_x_size,
            in_channels,
            out_channels,
            dilation_y,
            dilation_x,
            weights,
        })
    }

    /// KataGo `ConvLayerDesc::scaleOutputChannels`.
    fn scale_output_channels(&mut self, scaling: &[f32]) {
        let per_oc = self.weights.len() / scaling.len();
        for (chunk, &s) in self.weights.chunks_exact_mut(per_oc).zip(scaling) {
            chunk.iter_mut().for_each(|w| *w *= s);
        }
    }
}

/// A batch norm, kept as the merged scale and bias that the evaluation uses. KataGo
/// `BatchNormLayerDesc`.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchNormLayerDesc {
    pub name: String,
    pub num_channels: i32,
    pub epsilon: f32,
    pub has_scale: bool,
    pub has_bias: bool,
    pub mean: Vec<f32>,
    pub variance: Vec<f32>,
    pub scale: Vec<f32>,
    pub bias: Vec<f32>,
    pub merged_scale: Vec<f32>,
    pub merged_bias: Vec<f32>,
}

/// KataGo's epsilon after folding factors out of a batch norm, `(float)(1e-20)`.
const FOLDED_EPSILON: f32 = 1e-20;

impl BatchNormLayerDesc {
    fn read(r: &mut Reader<'_>) -> Result<Self> {
        let name = r.token().unwrap_or_default().to_owned();
        let fail = || {
            format!(
                "{name}: bnlayer failed to parse num channels and epsilon and hasScale and hasBias"
            )
        };
        let num_channels = r.int(fail)?;
        let epsilon = r.float(fail)?;
        let has_scale = r.bool(fail)?;
        let has_bias = r.bool(fail)?;
        if num_channels < 1 {
            return err(format!("{name}: numChannels ({num_channels}) < 1"));
        }
        if epsilon <= 0.0 || !epsilon.is_finite() {
            return err(format!(
                "{name}: epsilon ({epsilon}) is not positive and finite"
            ));
        }
        let n = num_channels as usize;
        let mean = r.floats(n, &name)?;
        let variance = r.floats(n, &name)?;
        let scale = if has_scale {
            r.floats(n, &name)?
        } else {
            vec![1.0; n]
        };
        let bias = if has_bias {
            r.floats(n, &name)?
        } else {
            vec![0.0; n]
        };
        let mut bn = Self {
            name,
            num_channels,
            epsilon,
            has_scale,
            has_bias,
            mean,
            variance,
            scale,
            bias,
            merged_scale: Vec::new(),
            merged_bias: Vec::new(),
        };
        bn.compute_merged();
        Ok(bn)
    }

    /// KataGo `BatchNormLayerDesc::computeMerged`.
    pub(super) fn compute_merged(&mut self) {
        let n = self.num_channels as usize;
        self.merged_scale = (0..n)
            .map(|c| self.scale[c] / (self.variance[c] + self.epsilon).sqrt())
            .collect();
        self.merged_bias = (0..n)
            .map(|c| self.bias[c] - self.merged_scale[c] * self.mean[c])
            .collect();
    }

    /// Resets the raw parameters to match the merged ones after folding.
    fn reset_raw_to_merged(&mut self, c: usize) {
        self.mean[c] = 0.0;
        self.variance[c] = 1.0 - self.epsilon;
        self.scale[c] = self.merged_scale[c];
        self.bias[c] = self.merged_bias[c];
    }

    /// KataGo `BatchNormLayerDesc::scaleInputChannels`.
    fn scale_input_channels(&mut self, scaling: &[f32]) {
        self.epsilon = FOLDED_EPSILON;
        for c in 0..self.num_channels as usize {
            self.merged_scale[c] *= scaling[c];
            self.reset_raw_to_merged(c);
        }
    }

    /// Takes out the scale factors below 1 in magnitude, to be applied earlier.
    /// KataGo `BatchNormLayerDesc::extractChannelFactorsAbsLtOne`.
    fn extract_channel_factors_abs_lt_one(&mut self) -> Vec<f32> {
        self.epsilon = FOLDED_EPSILON;
        let mut factors = vec![1.0; self.num_channels as usize];
        for (c, factor) in factors.iter_mut().enumerate() {
            if self.merged_scale[c].abs() < 1.0 {
                *factor = self.merged_scale[c];
                self.merged_scale[c] = 1.0;
            }
            self.reset_raw_to_merged(c);
        }
        factors
    }

    /// KataGo `BatchNormLayerDesc::extractChannelFactorsAbsLtOneWithInverses`.
    fn extract_channel_factors_abs_lt_one_with_inverses(&mut self) -> (Vec<f32>, Vec<f32>) {
        self.epsilon = FOLDED_EPSILON;
        let n = self.num_channels as usize;
        let (mut factors, mut inverses) = (vec![1.0; n], vec![1.0; n]);
        for c in 0..n {
            let s = self.merged_scale[c];
            if s.abs() < 0.5 {
                factors[c] = 0.5;
                inverses[c] = 2.0;
                self.merged_scale[c] *= 2.0;
            } else if s.abs() < 1.0 {
                factors[c] = s;
                inverses[c] = 1.0 / s;
                self.merged_scale[c] = 1.0;
            }
            self.reset_raw_to_merged(c);
        }
        (factors, inverses)
    }
}

/// An activation function. KataGo `ACTIVATION_*` in `activations.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    /// No change.
    Identity,
    /// `max(x, 0)`.
    Relu,
    /// `x * tanh(softplus(x))`.
    Mish,
    /// `x * sigmoid(x)`.
    Silu,
    /// `x * tanh(softplus(8x))`: Mish after scale 8 (`ACTIVATION_MISH_SCALE8`), never in a
    /// model file.
    MishScale8,
}

/// KataGo `ActivationLayerDesc`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActivationLayerDesc {
    pub name: String,
    pub activation: Activation,
}

impl ActivationLayerDesc {
    fn read(r: &mut Reader<'_>, model_version: i32) -> Result<Self> {
        let name = r.token().unwrap_or_default().to_owned();
        let activation = if model_version >= 11 {
            match r.token().unwrap_or_default() {
                "ACTIVATION_IDENTITY" => Activation::Identity,
                "ACTIVATION_RELU" => Activation::Relu,
                "ACTIVATION_MISH" => Activation::Mish,
                "ACTIVATION_SILU" => Activation::Silu,
                kind => return err(format!("{name}: unknown activation {kind}")),
            }
        } else {
            Activation::Relu
        };
        Ok(Self { name, activation })
    }
}

/// A matrix multiply. Weights are ordered in channel, out channel. KataGo `MatMulLayerDesc`.
#[derive(Debug, Clone, PartialEq)]
pub struct MatMulLayerDesc {
    pub name: String,
    pub in_channels: i32,
    pub out_channels: i32,
    pub weights: Vec<f32>,
}

impl MatMulLayerDesc {
    fn read(r: &mut Reader<'_>) -> Result<Self> {
        let name = r.token().unwrap_or_default().to_owned();
        let fail = || format!("{name}: matmullayer failed to parse num channels");
        let in_channels = r.int(fail)?;
        let out_channels = r.int(fail)?;
        if in_channels <= 0 || out_channels <= 0 {
            return err(format!(
                "{name}: number of in and out channels must be positive"
            ));
        }
        if in_channels > MAX_LAYER_CHANNELS || out_channels > MAX_LAYER_CHANNELS {
            return err(format!("{name}: number of in or out channels too large"));
        }
        let Some(num_weights) = weight_count(&[in_channels, out_channels]) else {
            return err(format!("{name}: too many matmul weights"));
        };
        let weights = r.floats(num_weights, &name)?;
        Ok(Self {
            name,
            in_channels,
            out_channels,
            weights,
        })
    }

    /// KataGo `MatMulLayerDesc::scaleOutputChannels`.
    fn scale_output_channels(&mut self, scaling: &[f32]) {
        for row in self.weights.chunks_exact_mut(scaling.len()) {
            row.iter_mut().zip(scaling).for_each(|(w, s)| *w *= s);
        }
    }
}

/// A bias added to each channel. KataGo `MatBiasLayerDesc`.
#[derive(Debug, Clone, PartialEq)]
pub struct MatBiasLayerDesc {
    pub name: String,
    pub num_channels: i32,
    pub weights: Vec<f32>,
}

impl MatBiasLayerDesc {
    fn read(r: &mut Reader<'_>) -> Result<Self> {
        let name = r.token().unwrap_or_default().to_owned();
        let num_channels =
            r.int(|| format!("{name}: matbiaslayer failed to parse num channels"))?;
        if num_channels <= 0 {
            return err(format!("{name}: number of channels must be positive"));
        }
        let weights = r.floats(num_channels as usize, &name)?;
        Ok(Self {
            name,
            num_channels,
            weights,
        })
    }
}

fn check_eq(name: &str, what_a: &str, a: i32, what_b: &str, b: i32) -> Result<()> {
    if a == b {
        Ok(())
    } else {
        err(format!("{name}: {what_a} ({a}) != {what_b} ({b})"))
    }
}

/// KataGo `ResidualBlockDesc`.
#[derive(Debug, Clone, PartialEq)]
pub struct ResidualBlockDesc {
    pub name: String,
    pub pre_bn: BatchNormLayerDesc,
    pub pre_activation: ActivationLayerDesc,
    pub regular_conv: ConvLayerDesc,
    pub mid_bn: BatchNormLayerDesc,
    pub mid_activation: ActivationLayerDesc,
    pub final_conv: ConvLayerDesc,
}

impl ResidualBlockDesc {
    fn read(r: &mut Reader<'_>, version: i32) -> Result<Self> {
        let name = r.string(|| ": res block failed to parse name".to_owned())?;
        let b = Self {
            pre_bn: BatchNormLayerDesc::read(r)?,
            pre_activation: ActivationLayerDesc::read(r, version)?,
            regular_conv: ConvLayerDesc::read(r)?,
            mid_bn: BatchNormLayerDesc::read(r)?,
            mid_activation: ActivationLayerDesc::read(r, version)?,
            final_conv: ConvLayerDesc::read(r)?,
            name,
        };
        let n = &b.name;
        check_eq(
            n,
            "preBN.numChannels",
            b.pre_bn.num_channels,
            "regularConv.inChannels",
            b.regular_conv.in_channels,
        )?;
        check_eq(
            n,
            "midBN.numChannels",
            b.mid_bn.num_channels,
            "regularConv.outChannels",
            b.regular_conv.out_channels,
        )?;
        check_eq(
            n,
            "midBN.numChannels",
            b.mid_bn.num_channels,
            "finalConv.inChannels",
            b.final_conv.in_channels,
        )?;
        Ok(b)
    }

    /// KataGo `ResidualBlockDesc::transformToReduceActivations`.
    fn transform_to_reduce_activations(&mut self) {
        let factors = self.mid_bn.extract_channel_factors_abs_lt_one();
        self.regular_conv.scale_output_channels(&factors);
    }
}

/// A residual block that also pools globally. KataGo `GlobalPoolingResidualBlockDesc`.
#[derive(Debug, Clone, PartialEq)]
pub struct GlobalPoolingResidualBlockDesc {
    pub name: String,
    pub model_version: i32,
    pub pre_bn: BatchNormLayerDesc,
    pub pre_activation: ActivationLayerDesc,
    pub regular_conv: ConvLayerDesc,
    pub gpool_conv: ConvLayerDesc,
    pub gpool_bn: BatchNormLayerDesc,
    pub gpool_activation: ActivationLayerDesc,
    pub gpool_to_bias_mul: MatMulLayerDesc,
    pub mid_bn: BatchNormLayerDesc,
    pub mid_activation: ActivationLayerDesc,
    pub final_conv: ConvLayerDesc,
}

impl GlobalPoolingResidualBlockDesc {
    fn read(r: &mut Reader<'_>, version: i32) -> Result<Self> {
        let name = r.string(|| ": gpool res block failed to parse name".to_owned())?;
        let b = Self {
            model_version: version,
            pre_bn: BatchNormLayerDesc::read(r)?,
            pre_activation: ActivationLayerDesc::read(r, version)?,
            regular_conv: ConvLayerDesc::read(r)?,
            gpool_conv: ConvLayerDesc::read(r)?,
            gpool_bn: BatchNormLayerDesc::read(r)?,
            gpool_activation: ActivationLayerDesc::read(r, version)?,
            gpool_to_bias_mul: MatMulLayerDesc::read(r)?,
            mid_bn: BatchNormLayerDesc::read(r)?,
            mid_activation: ActivationLayerDesc::read(r, version)?,
            final_conv: ConvLayerDesc::read(r)?,
            name,
        };
        let n = &b.name;
        check_eq(
            n,
            "preBN.numChannels",
            b.pre_bn.num_channels,
            "regularConv.inChannels",
            b.regular_conv.in_channels,
        )?;
        check_eq(
            n,
            "preBN.numChannels",
            b.pre_bn.num_channels,
            "gpoolConv.inChannels",
            b.gpool_conv.in_channels,
        )?;
        check_eq(
            n,
            "gpoolBN.numChannels",
            b.gpool_bn.num_channels,
            "gpoolConv.outChannels",
            b.gpool_conv.out_channels,
        )?;
        check_eq(
            n,
            "gpoolBN.numChannels * 3",
            b.gpool_bn.num_channels * 3,
            "gpoolToBiasMul.inChannels",
            b.gpool_to_bias_mul.in_channels,
        )?;
        check_eq(
            n,
            "midBN.numChannels",
            b.mid_bn.num_channels,
            "regularConv.outChannels",
            b.regular_conv.out_channels,
        )?;
        check_eq(
            n,
            "midBN.numChannels",
            b.mid_bn.num_channels,
            "gpoolToBiasMul.outChannels",
            b.gpool_to_bias_mul.out_channels,
        )?;
        check_eq(
            n,
            "midBN.numChannels",
            b.mid_bn.num_channels,
            "finalConv.inChannels",
            b.final_conv.in_channels,
        )?;
        Ok(b)
    }

    /// KataGo `GlobalPoolingResidualBlockDesc::transformToReduceActivations`.
    fn transform_to_reduce_activations(&mut self) {
        let factors = self.mid_bn.extract_channel_factors_abs_lt_one();
        self.regular_conv.scale_output_channels(&factors);
        self.gpool_to_bias_mul.scale_output_channels(&factors);
        let factors = self.gpool_bn.extract_channel_factors_abs_lt_one();
        self.gpool_conv.scale_output_channels(&factors);
    }
}

/// The RMSNorm inside transformer blocks: a weight, no bias. KataGo 1.18.1
/// `cpp/neuralnet/desc.cpp` `TransformerRMSNormDesc`.
#[derive(Debug, Clone, PartialEq)]
pub struct TransformerRmsNormDesc {
    pub name: String,
    pub num_channels: i32,
    pub epsilon: f32,
    pub weight: Vec<f32>,
}

impl TransformerRmsNormDesc {
    fn read(r: &mut Reader<'_>) -> Result<Self> {
        let name = r.token().unwrap_or_default().to_owned();
        let fail = || format!("{name}: transformer rmsnorm failed to parse parameters");
        let num_channels = r.int(fail)?;
        let epsilon = r.float(fail)?;
        if num_channels < 1 {
            return err(format!(
                "{name}: transformer rmsnorm numChannels ({num_channels}) < 1"
            ));
        }
        if epsilon.is_nan() || epsilon <= 0.0 || epsilon > 1.0 {
            return err(format!(
                "{name}: transformer rmsnorm epsilon ({}) is not positive or is too large",
                f64::from(epsilon)
            ));
        }
        let weight = r.floats(num_channels as usize, &name)?;
        Ok(Self {
            name,
            num_channels,
            epsilon,
            weight,
        })
    }
}

/// The RMSNorm at a trunk's tip, with a scale and a bias. KataGo 1.18.1
/// `cpp/neuralnet/desc.cpp` `RMSNormLayerDesc`.
#[derive(Debug, Clone, PartialEq)]
pub struct RmsNormLayerDesc {
    pub name: String,
    pub num_channels: i32,
    pub epsilon: f32,
    /// Whether to normalize over all channels and positions together, not each position.
    pub spatial: bool,
    pub gamma: Vec<f32>,
    pub beta: Vec<f32>,
}

impl RmsNormLayerDesc {
    fn read(r: &mut Reader<'_>) -> Result<Self> {
        let name = r.token().unwrap_or_default().to_owned();
        let fail = || format!("{name}: rmsnorm layer failed to parse parameters");
        let num_channels = r.int(fail)?;
        let epsilon = r.float(fail)?;
        let spatial = r.int(fail)? != 0;
        let cgroup_size = r.int(fail)?;
        if epsilon.is_nan() || epsilon <= 0.0 || epsilon > 1.0 {
            return err(format!(
                "{name}: rmsnorm epsilon ({}) is not positive or is too large",
                f64::from(epsilon)
            ));
        }
        if num_channels < 1 {
            return err(format!("{name}: rmsnorm numChannels ({num_channels}) < 1"));
        }
        if cgroup_size != 0 {
            return err(format!(
                "{name}: rmsnorm cgroupSize ({cgroup_size}) != 0, grouped spatial RMSNorm is not supported"
            ));
        }
        let gamma = r.floats(num_channels as usize, &name)?;
        let beta = r.floats(num_channels as usize, &name)?;
        Ok(Self {
            name,
            num_channels,
            epsilon,
            spatial,
            gamma,
            beta,
        })
    }
}

/// How an attention block rotates queries and keys by position.
#[derive(Debug, Clone, PartialEq)]
pub enum Rope {
    /// No rotation.
    None,
    /// Learned frequencies, `(numKVHeads, numPairs, 2)` for x and y.
    Learnable(Vec<f32>),
    /// Fixed frequencies from `theta`.
    Fixed(f32),
}

/// A self-attention block over the board's positions. KataGo 1.18.1
/// `cpp/neuralnet/desc.cpp` `TransformerAttentionDesc`.
#[derive(Debug, Clone, PartialEq)]
pub struct TransformerAttentionDesc {
    pub name: String,
    pub num_heads: i32,
    pub num_kv_heads: i32,
    pub q_head_dim: i32,
    pub v_head_dim: i32,
    pub rope: Rope,
    pub pre_ln: TransformerRmsNormDesc,
    pub q_proj: MatMulLayerDesc,
    pub k_proj: MatMulLayerDesc,
    pub v_proj: MatMulLayerDesc,
    pub out_proj: MatMulLayerDesc,
}

impl TransformerAttentionDesc {
    fn read(r: &mut Reader<'_>) -> Result<Self> {
        let name = r.string(|| ": transformer attention block failed to parse name".to_owned())?;
        let fail = || format!("{name}: transformer attention block failed to parse header");
        let num_heads = r.int(fail)?;
        let num_kv_heads = r.int(fail)?;
        let q_head_dim = r.int(fail)?;
        let v_head_dim = r.int(fail)?;
        let use_rope = r.int(fail)? != 0;
        let learnable_rope = r.int(fail)? != 0;
        if num_heads < 1 || num_kv_heads < 1 {
            return err(format!(
                "{name}: transformer attention numHeads and numKVHeads must be positive"
            ));
        }
        if num_heads % num_kv_heads != 0 {
            return err(format!("{name}: numHeads must be divisible by numKVHeads"));
        }
        if q_head_dim < 1 || v_head_dim < 1 {
            return err(format!("{name}: head dims must be positive"));
        }
        if [num_heads, num_kv_heads, q_head_dim, v_head_dim]
            .iter()
            .any(|&n| n > MAX_ATTENTION_HEADS_OR_DIM)
        {
            return err(format!(
                "{name}: transformer attention head count or head dim too large"
            ));
        }
        if use_rope && q_head_dim % 2 != 0 {
            return err(format!(
                "{name}: qHeadDim ({q_head_dim}) must be even when RoPE is used"
            ));
        }
        let pre_ln = TransformerRmsNormDesc::read(r)?;
        let q_proj = MatMulLayerDesc::read(r)?;
        let k_proj = MatMulLayerDesc::read(r)?;
        let v_proj = MatMulLayerDesc::read(r)?;
        let out_proj = MatMulLayerDesc::read(r)?;
        for (what, actual, expect_what, expected) in [
            (
                "qProj.outChannels",
                q_proj.out_channels,
                "numHeads*qHeadDim",
                num_heads * q_head_dim,
            ),
            (
                "kProj.outChannels",
                k_proj.out_channels,
                "numKVHeads*qHeadDim",
                num_kv_heads * q_head_dim,
            ),
            (
                "vProj.outChannels",
                v_proj.out_channels,
                "numKVHeads*vHeadDim",
                num_kv_heads * v_head_dim,
            ),
            (
                "outProj.inChannels",
                out_proj.in_channels,
                "numHeads*vHeadDim",
                num_heads * v_head_dim,
            ),
            // The block's inputs and output all have the trunk's channels.
            (
                "preLN.numChannels",
                pre_ln.num_channels,
                "qProj.inChannels",
                q_proj.in_channels,
            ),
            (
                "kProj.inChannels",
                k_proj.in_channels,
                "qProj.inChannels",
                q_proj.in_channels,
            ),
            (
                "vProj.inChannels",
                v_proj.in_channels,
                "qProj.inChannels",
                q_proj.in_channels,
            ),
            (
                "outProj.outChannels",
                out_proj.out_channels,
                "qProj.inChannels",
                q_proj.in_channels,
            ),
        ] {
            if actual != expected {
                return err(format!(
                    "{name}: {what} ({actual}) != {expect_what} ({expected})"
                ));
            }
        }
        let rope = match (use_rope, learnable_rope) {
            (false, _) => Rope::None,
            (true, true) => {
                let fail = || format!("{name}: failed to parse learnable rope freq header");
                let _freqs_name = r.string(fail)?;
                let rope_num_kv_heads = r.int(fail)?;
                let rope_num_pairs = r.int(fail)?;
                let dim2 = r.int(fail)?;
                if rope_num_kv_heads != num_kv_heads {
                    return err(format!(
                        "{name}: ropeNumKVHeads ({rope_num_kv_heads}) != numKVHeads ({num_kv_heads})"
                    ));
                }
                if rope_num_pairs != q_head_dim / 2 {
                    return err(format!(
                        "{name}: ropeNumPairs ({rope_num_pairs}) != qHeadDim/2 ({})",
                        q_head_dim / 2
                    ));
                }
                if dim2 != 2 {
                    return err(format!("{name}: rope freq dim2 must be 2"));
                }
                Rope::Learnable(
                    r.floats(num_kv_heads as usize * rope_num_pairs as usize * 2, &name)?,
                )
            }
            (true, false) => {
                let fail = || format!("{name}: failed to parse rope theta");
                let _theta_name = r.string(fail)?;
                let theta = r.float(fail)?;
                if !theta.is_finite() || theta <= 0.0 {
                    return err(format!("{name}: rope theta must be positive and finite"));
                }
                Rope::Fixed(theta)
            }
        };
        Ok(Self {
            name,
            num_heads,
            num_kv_heads,
            q_head_dim,
            v_head_dim,
            rope,
            pre_ln,
            q_proj,
            k_proj,
            v_proj,
            out_proj,
        })
    }
}

/// A position-wise feed-forward block, with an optional SwiGLU gate. KataGo 1.18.1
/// `cpp/neuralnet/desc.cpp` `TransformerFFNDesc`.
#[derive(Debug, Clone, PartialEq)]
pub struct TransformerFfnDesc {
    pub name: String,
    pub num_channels: i32,
    pub ffn_channels: i32,
    pub pre_ln: TransformerRmsNormDesc,
    pub linear1: MatMulLayerDesc,
    /// `Some` for SwiGLU.
    pub linear_gate: Option<MatMulLayerDesc>,
    pub linear2: MatMulLayerDesc,
}

impl TransformerFfnDesc {
    fn read(r: &mut Reader<'_>) -> Result<Self> {
        let name = r.string(|| ": transformer ffn block failed to parse name".to_owned())?;
        let fail = || format!("{name}: transformer ffn block failed to parse header");
        let num_channels = r.int(fail)?;
        let ffn_channels = r.int(fail)?;
        let use_swiglu = r.int(fail)? != 0;
        if num_channels < 1 || ffn_channels < 1 {
            return err(format!("{name}: transformer ffn channels must be positive"));
        }
        let pre_ln = TransformerRmsNormDesc::read(r)?;
        let linear1 = MatMulLayerDesc::read(r)?;
        let linear_gate = if use_swiglu {
            Some(MatMulLayerDesc::read(r)?)
        } else {
            None
        };
        let linear2 = MatMulLayerDesc::read(r)?;
        let mut checks = vec![
            (
                "preLN.numChannels",
                pre_ln.num_channels,
                "numChannels",
                num_channels,
            ),
            (
                "linear1.inChannels",
                linear1.in_channels,
                "numChannels",
                num_channels,
            ),
            (
                "linear1.outChannels",
                linear1.out_channels,
                "ffnChannels",
                ffn_channels,
            ),
        ];
        if let Some(g) = &linear_gate {
            checks.push((
                "linearGate.inChannels",
                g.in_channels,
                "numChannels",
                num_channels,
            ));
            checks.push((
                "linearGate.outChannels",
                g.out_channels,
                "ffnChannels",
                ffn_channels,
            ));
        }
        checks.push((
            "linear2.inChannels",
            linear2.in_channels,
            "ffnChannels",
            ffn_channels,
        ));
        checks.push((
            "linear2.outChannels",
            linear2.out_channels,
            "numChannels",
            num_channels,
        ));
        for (what, actual, expect_what, expected) in checks {
            if actual != expected {
                return err(format!(
                    "{name}: {what} ({actual}) != {expect_what} ({expected})"
                ));
            }
        }
        Ok(Self {
            name,
            num_channels,
            ffn_channels,
            pre_ln,
            linear1,
            linear_gate,
            linear2,
        })
    }
}

/// A block of the trunk. KataGo's `*_BLOCK_KIND` and the block descriptions.
#[derive(Debug, Clone, PartialEq)]
pub enum Block {
    /// `ordinary_block`.
    Ordinary(Box<ResidualBlockDesc>),
    /// `gpool_block`.
    GlobalPooling(Box<GlobalPoolingResidualBlockDesc>),
    /// `nested_bottleneck_block`.
    NestedBottleneck(Box<NestedBottleneckResidualBlockDesc>),
    /// `transformer_attention_block`.
    TransformerAttention(Box<TransformerAttentionDesc>),
    /// `transformer_ffn_block`.
    TransformerFfn(Box<TransformerFfnDesc>),
}

impl Block {
    /// The batch norm at the block's input and the convolution at its output; `None` for
    /// transformer blocks.
    fn ends_mut(&mut self) -> Option<(&mut BatchNormLayerDesc, &mut ConvLayerDesc)> {
        match self {
            Self::Ordinary(b) => Some((&mut b.pre_bn, &mut b.final_conv)),
            Self::GlobalPooling(b) => Some((&mut b.pre_bn, &mut b.final_conv)),
            Self::NestedBottleneck(b) => Some((&mut b.pre_bn, &mut b.post_conv)),
            Self::TransformerAttention(_) | Self::TransformerFfn(_) => None,
        }
    }

    fn is_transformer(&self) -> bool {
        matches!(
            self,
            Self::TransformerAttention(_) | Self::TransformerFfn(_)
        )
    }

    /// Whether `blocks` holds a transformer block, inside nested bottlenecks too. KataGo 1.18.1
    /// `cpp/neuralnet/desc.cpp` `blocksContainTransformerRecursive`.
    #[cfg(feature = "cuda")]
    pub(crate) fn contain_transformer_recursive(blocks: &[Self]) -> bool {
        blocks.iter().any(|b| match b {
            Self::NestedBottleneck(n) => Self::contain_transformer_recursive(&n.blocks),
            b => b.is_transformer(),
        })
    }

    fn transform_to_reduce_activations(&mut self) {
        match self {
            Self::Ordinary(b) => b.transform_to_reduce_activations(),
            Self::GlobalPooling(b) => b.transform_to_reduce_activations(),
            Self::NestedBottleneck(b) => b.transform_to_reduce_activations(),
            // KataGo: no internal optimization needed for transformer blocks.
            Self::TransformerAttention(_) | Self::TransformerFfn(_) => {}
        }
    }
}

/// KataGo `parseResidualBlockStack`.
fn read_block_stack(
    r: &mut Reader<'_>,
    version: i32,
    name: &str,
    num_blocks: i32,
    trunk_num_channels: i32,
) -> Result<Vec<Block>> {
    let mut blocks = Vec::new();
    for _ in 0..num_blocks {
        let kind = r.string(|| format!("{name}: failed to parse block kind"))?;
        let block = match kind.as_str() {
            "ordinary_block" => Block::Ordinary(Box::new(ResidualBlockDesc::read(r, version)?)),
            "gpool_block" => {
                Block::GlobalPooling(Box::new(GlobalPoolingResidualBlockDesc::read(r, version)?))
            }
            "nested_bottleneck_block" => Block::NestedBottleneck(Box::new(
                NestedBottleneckResidualBlockDesc::read(r, version)?,
            )),
            "transformer_attention_block" => {
                Block::TransformerAttention(Box::new(TransformerAttentionDesc::read(r)?))
            }
            "transformer_ffn_block" => {
                Block::TransformerFfn(Box::new(TransformerFfnDesc::read(r)?))
            }
            _ => return err(format!("{name}: found unknown block kind: {kind}")),
        };
        let (block_name, ins, outs) = match &block {
            Block::Ordinary(b) => (
                &b.name,
                ("preBN.numChannels", b.pre_bn.num_channels),
                ("finalConv.outChannels", b.final_conv.out_channels),
            ),
            Block::GlobalPooling(b) => (
                &b.name,
                ("preBN.numChannels", b.pre_bn.num_channels),
                ("finalConv.outChannels", b.final_conv.out_channels),
            ),
            Block::NestedBottleneck(b) => (
                &b.name,
                ("preBN.numChannels", b.pre_bn.num_channels),
                ("postConv.outChannels", b.post_conv.out_channels),
            ),
            Block::TransformerAttention(b) => (
                &b.name,
                ("qProj.inChannels", b.q_proj.in_channels),
                ("outProj.outChannels", b.out_proj.out_channels),
            ),
            Block::TransformerFfn(b) => (
                &b.name,
                ("numChannels", b.num_channels),
                ("numChannels", b.num_channels),
            ),
        };
        for (what, channels) in [ins, outs] {
            if channels != trunk_num_channels {
                return err(format!(
                    "{name}: {block_name} {what} ({channels}) != trunkNumChannels ({trunk_num_channels})"
                ));
            }
        }
        blocks.push(block);
    }
    Ok(blocks)
}

/// Pushes the per-channel factors of `bn` into the layers around a stack of blocks: the
/// convolution or matmuls that feed the stack get the factors, each block's input batch norm
/// gets their inverses and each block's output convolution the factors again.
fn fold_channel_factors(blocks: &mut [Block], factors: &[f32], inverses: &[f32]) {
    for (pre_bn, out_conv) in blocks.iter_mut().filter_map(Block::ends_mut) {
        pre_bn.scale_input_channels(inverses);
        out_conv.scale_output_channels(factors);
    }
}

/// A bottleneck around a stack of inner blocks. KataGo `NestedBottleneckResidualBlockDesc`.
#[derive(Debug, Clone, PartialEq)]
pub struct NestedBottleneckResidualBlockDesc {
    pub name: String,
    pub num_blocks: i32,
    pub pre_bn: BatchNormLayerDesc,
    pub pre_activation: ActivationLayerDesc,
    pub pre_conv: ConvLayerDesc,
    pub blocks: Vec<Block>,
    pub post_bn: BatchNormLayerDesc,
    pub post_activation: ActivationLayerDesc,
    pub post_conv: ConvLayerDesc,
}

impl NestedBottleneckResidualBlockDesc {
    fn read(r: &mut Reader<'_>, version: i32) -> Result<Self> {
        let name = r.string(|| ": res block failed to parse name".to_owned())?;
        let num_blocks =
            r.int(|| format!("{name}: nested bottleneck res block failed to parse num blocks"))?;
        if num_blocks < 1 {
            return err(format!(
                "{name}: nested bottleneck res block num blocks must be positive"
            ));
        }
        let pre_bn = BatchNormLayerDesc::read(r)?;
        let pre_activation = ActivationLayerDesc::read(r, version)?;
        let pre_conv = ConvLayerDesc::read(r)?;
        let blocks = read_block_stack(r, version, &name, num_blocks, pre_conv.out_channels)?;
        let b = Self {
            num_blocks,
            pre_bn,
            pre_activation,
            pre_conv,
            blocks,
            post_bn: BatchNormLayerDesc::read(r)?,
            post_activation: ActivationLayerDesc::read(r, version)?,
            post_conv: ConvLayerDesc::read(r)?,
            name,
        };
        let n = &b.name;
        check_eq(
            n,
            "preBN.numChannels",
            b.pre_bn.num_channels,
            "preConv.inChannels",
            b.pre_conv.in_channels,
        )?;
        check_eq(
            n,
            "postBN.numChannels",
            b.post_bn.num_channels,
            "preConv.outChannels",
            b.pre_conv.out_channels,
        )?;
        check_eq(
            n,
            "postBN.numChannels",
            b.post_bn.num_channels,
            "postConv.inChannels",
            b.post_conv.in_channels,
        )?;
        Ok(b)
    }

    /// KataGo `NestedBottleneckResidualBlockDesc::transformToReduceActivations`.
    /// KataGo `NestedBottleneckResidualBlockDesc::transformToReduceActivations`: the
    /// per-channel scaling is skipped when a block inside is a transformer block, since
    /// RMSNorm is not invariant to it.
    fn transform_to_reduce_activations(&mut self) {
        if !self.blocks.iter().any(Block::is_transformer) {
            let (factors, inverses) = self
                .post_bn
                .extract_channel_factors_abs_lt_one_with_inverses();
            self.pre_conv.scale_output_channels(&factors);
            fold_channel_factors(&mut self.blocks, &factors, &inverses);
        }
        self.blocks
            .iter_mut()
            .for_each(Block::transform_to_reduce_activations);
    }
}

/// The encoder of a human model's SGF metadata inputs. KataGo `SGFMetadataEncoderDesc`.
#[derive(Debug, Clone, PartialEq)]
pub struct SgfMetadataEncoderDesc {
    pub name: String,
    pub meta_encoder_version: i32,
    pub num_input_meta_channels: i32,
    pub mul1: MatMulLayerDesc,
    pub bias1: MatBiasLayerDesc,
    pub act1: ActivationLayerDesc,
    pub mul2: MatMulLayerDesc,
    pub bias2: MatBiasLayerDesc,
    pub act2: ActivationLayerDesc,
    pub mul3: MatMulLayerDesc,
}

impl SgfMetadataEncoderDesc {
    fn read(r: &mut Reader<'_>, version: i32, meta_encoder_version: i32) -> Result<Self> {
        let name = r.string(|| ": sgf metadata encoder failed to parse name".to_owned())?;
        let num_input_meta_channels =
            r.int(|| format!("{name}: sgf metadata encoder failed to parse num input channels"))?;
        if num_input_meta_channels != METADATA_INPUT_NUM_CHANNELS {
            return err(format!(
                "{name}: number of in channels ({num_input_meta_channels}) did not match expected ({METADATA_INPUT_NUM_CHANNELS})"
            ));
        }
        let e = Self {
            meta_encoder_version,
            num_input_meta_channels,
            mul1: MatMulLayerDesc::read(r)?,
            bias1: MatBiasLayerDesc::read(r)?,
            act1: ActivationLayerDesc::read(r, version)?,
            mul2: MatMulLayerDesc::read(r)?,
            bias2: MatBiasLayerDesc::read(r)?,
            act2: ActivationLayerDesc::read(r, version)?,
            mul3: MatMulLayerDesc::read(r)?,
            name,
        };
        let n = &e.name;
        check_eq(
            n,
            "mul1.outChannels",
            e.mul1.out_channels,
            "bias1.numChannels",
            e.bias1.num_channels,
        )?;
        check_eq(
            n,
            "mul2.inChannels",
            e.mul2.in_channels,
            "mul1.outChannels",
            e.mul1.out_channels,
        )?;
        check_eq(
            n,
            "mul2.outChannels",
            e.mul2.out_channels,
            "bias2.numChannels",
            e.bias2.num_channels,
        )?;
        check_eq(
            n,
            "mul2.outChannels",
            e.mul2.out_channels,
            "mul3.inChannels",
            e.mul3.in_channels,
        )?;
        Ok(e)
    }
}

/// The trunk: input layers, blocks and the tip. KataGo `TrunkDesc`.
#[derive(Debug, Clone, PartialEq)]
pub struct TrunkDesc {
    pub name: String,
    pub model_version: i32,
    pub num_blocks: i32,
    pub trunk_num_channels: i32,
    pub mid_num_channels: i32,
    pub regular_num_channels: i32,
    pub gpool_num_channels: i32,
    pub meta_encoder_version: i32,
    pub initial_conv: ConvLayerDesc,
    pub initial_mat_mul: MatMulLayerDesc,
    pub sgf_metadata_encoder: Option<SgfMetadataEncoderDesc>,
    pub blocks: Vec<Block>,
    pub trunk_tip: TrunkTip,
    pub trunk_tip_activation: ActivationLayerDesc,
}

/// The norm at a trunk's tip. KataGo `TrunkDesc::trunkNormKind`.
#[derive(Debug, Clone, PartialEq)]
pub enum TrunkTip {
    /// `TRUNK_NORM_KIND_STANDARD`.
    BatchNorm(BatchNormLayerDesc),
    /// `TRUNK_NORM_KIND_RMSNORM`.
    RmsNorm(RmsNormLayerDesc),
}

impl TrunkDesc {
    fn read(r: &mut Reader<'_>, version: i32, meta_encoder_version: i32) -> Result<Self> {
        let name = r.token().unwrap_or_default().to_owned();
        let fail =
            || format!("{name}: trunk failed to parse num blocks or various channel parameters");
        let num_blocks = r.int(fail)?;
        let trunk_num_channels = r.int(fail)?;
        let mid_num_channels = r.int(fail)?;
        let regular_num_channels = r.int(fail)?;
        let _dilated_num_channels = r.int(fail)?;
        let gpool_num_channels = r.int(fail)?;
        let trunk_norm_kind = if version >= 15 {
            let fail = || format!("{name}: trunk failed to parse trunk norm kind / unused params");
            let trunk_norm_kind = r.int(fail)?;
            for option in ['B', 'C', 'D', 'E', 'F'] {
                let unused = r.int(fail)?;
                if unused != 0 {
                    return err(format!(
                        "{name}: unknown/unsupported trunk option {option}: {unused}"
                    ));
                }
            }
            if trunk_norm_kind != 0 && trunk_norm_kind != 1 {
                return err(format!(
                    "{name}: unknown or unsupported trunk norm kind: {trunk_norm_kind}"
                ));
            }
            trunk_norm_kind
        } else {
            0
        };
        if num_blocks < 1 {
            return err(format!("{name}: trunk num blocks must be positive"));
        }
        if trunk_num_channels <= 0
            || mid_num_channels <= 0
            || regular_num_channels <= 0
            || gpool_num_channels <= 0
        {
            return err(format!("{name}: all numbers of channels must be positive"));
        }
        let initial_conv = ConvLayerDesc::read(r)?;
        if initial_conv.out_channels != trunk_num_channels {
            return err(format!(
                "{name}: {} initialConv.outChannels ({}) != trunkNumChannels ({trunk_num_channels})",
                initial_conv.name, initial_conv.out_channels
            ));
        }
        let initial_mat_mul = MatMulLayerDesc::read(r)?;
        if initial_mat_mul.out_channels != trunk_num_channels {
            return err(format!(
                "{name}: {} initialMatMul.outChannels ({}) != trunkNumChannels ({trunk_num_channels})",
                initial_mat_mul.name, initial_mat_mul.out_channels
            ));
        }
        let sgf_metadata_encoder = if meta_encoder_version > 0 {
            let e = SgfMetadataEncoderDesc::read(r, version, meta_encoder_version)?;
            if e.mul1.in_channels != METADATA_INPUT_NUM_CHANNELS {
                return err(format!(
                    "{name}: {} sgfMetadataEncoder.mul1.inChannels ({}) != numInputMetaChannels ({METADATA_INPUT_NUM_CHANNELS})",
                    e.name, e.mul1.in_channels
                ));
            }
            if e.mul3.out_channels != trunk_num_channels {
                return err(format!(
                    "{name}: {} sgfMetadataEncoder.mul3.outChannels ({}) != trunkNumChannels ({trunk_num_channels})",
                    e.name, e.mul3.out_channels
                ));
            }
            Some(e)
        } else {
            None
        };
        let blocks = read_block_stack(r, version, &name, num_blocks, trunk_num_channels)?;
        let trunk_tip = if trunk_norm_kind == 0 {
            let bn = BatchNormLayerDesc::read(r)?;
            check_eq(
                &name,
                "trunkTipBN.numChannels",
                bn.num_channels,
                "trunkNumChannels",
                trunk_num_channels,
            )?;
            TrunkTip::BatchNorm(bn)
        } else {
            let norm = RmsNormLayerDesc::read(r)?;
            check_eq(
                &name,
                "trunkTipRMSNorm.numChannels",
                norm.num_channels,
                "trunkNumChannels",
                trunk_num_channels,
            )?;
            TrunkTip::RmsNorm(norm)
        };
        let trunk_tip_activation = ActivationLayerDesc::read(r, version)?;
        Ok(Self {
            name,
            model_version: version,
            num_blocks,
            trunk_num_channels,
            mid_num_channels,
            regular_num_channels,
            gpool_num_channels,
            meta_encoder_version,
            initial_conv,
            initial_mat_mul,
            sgf_metadata_encoder,
            blocks,
            trunk_tip,
            trunk_tip_activation,
        })
    }

    /// KataGo `TrunkDesc::transformToReduceActivations`: the per-channel scaling needs a
    /// batch norm tip and no transformer block directly in the trunk.
    fn transform_to_reduce_activations(&mut self) {
        let has_transformer = self.blocks.iter().any(Block::is_transformer);
        if let (TrunkTip::BatchNorm(tip), false) = (&mut self.trunk_tip, has_transformer) {
            let (factors, inverses) = tip.extract_channel_factors_abs_lt_one_with_inverses();
            self.initial_conv.scale_output_channels(&factors);
            self.initial_mat_mul.scale_output_channels(&factors);
            if let Some(e) = &mut self.sgf_metadata_encoder {
                e.mul3.scale_output_channels(&factors);
            }
            fold_channel_factors(&mut self.blocks, &factors, &inverses);
        }
        self.blocks
            .iter_mut()
            .for_each(Block::transform_to_reduce_activations);
    }
}

/// The policy head. KataGo `PolicyHeadDesc`.
#[derive(Debug, Clone, PartialEq)]
pub struct PolicyHeadDesc {
    pub name: String,
    pub model_version: i32,
    pub policy_out_channels: i32,
    pub p1_conv: ConvLayerDesc,
    pub g1_conv: ConvLayerDesc,
    pub g1_bn: BatchNormLayerDesc,
    pub g1_activation: ActivationLayerDesc,
    pub gpool_to_bias_mul: MatMulLayerDesc,
    pub p1_bn: BatchNormLayerDesc,
    pub p1_activation: ActivationLayerDesc,
    pub p2_conv: ConvLayerDesc,
    pub gpool_to_pass_mul: MatMulLayerDesc,
    /// Present from model version 15.
    pub gpool_to_pass_bias: Option<MatBiasLayerDesc>,
    /// Present from model version 15.
    pub pass_activation: Option<ActivationLayerDesc>,
    /// Present from model version 15.
    pub gpool_to_pass_mul2: Option<MatMulLayerDesc>,
}

fn read_unused_options(r: &mut Reader<'_>, name: &str, what: &str) -> Result<()> {
    for option in ['A', 'B', 'C'] {
        let unused = r.int(|| format!("{name}: model failed to parse unused params"))?;
        if unused != 0 {
            return err(format!(
                "{name}: unknown/unsupported {what} option {option}: {unused}"
            ));
        }
    }
    Ok(())
}

impl PolicyHeadDesc {
    fn read(r: &mut Reader<'_>, version: i32) -> Result<Self> {
        let name = r.string(|| ": policy head failed to parse name".to_owned())?;
        let policy_out_channels = match version {
            17.. => {
                let c =
                    r.int(|| format!("{name}: policy head failed to parse policyOutChannels"))?;
                if c != 2 && c != 4 {
                    return err(format!(
                        "{name}: policy head got invalid policyOutChannels {c}"
                    ));
                }
                c
            }
            16 => 4,
            12..=15 => 2,
            _ => 1,
        };
        if version >= 17 {
            read_unused_options(r, &name, "policy")?;
        }
        let p1_conv = ConvLayerDesc::read(r)?;
        let g1_conv = ConvLayerDesc::read(r)?;
        let g1_bn = BatchNormLayerDesc::read(r)?;
        let g1_activation = ActivationLayerDesc::read(r, version)?;
        let gpool_to_bias_mul = MatMulLayerDesc::read(r)?;
        let p1_bn = BatchNormLayerDesc::read(r)?;
        let p1_activation = ActivationLayerDesc::read(r, version)?;
        let p2_conv = ConvLayerDesc::read(r)?;
        let gpool_to_pass_mul = MatMulLayerDesc::read(r)?;
        let (gpool_to_pass_bias, pass_activation, gpool_to_pass_mul2) = if version >= 15 {
            (
                Some(MatBiasLayerDesc::read(r)?),
                Some(ActivationLayerDesc::read(r, version)?),
                Some(MatMulLayerDesc::read(r)?),
            )
        } else {
            (None, None, None)
        };
        let h = Self {
            name,
            model_version: version,
            policy_out_channels,
            p1_conv,
            g1_conv,
            g1_bn,
            g1_activation,
            gpool_to_bias_mul,
            p1_bn,
            p1_activation,
            p2_conv,
            gpool_to_pass_mul,
            gpool_to_pass_bias,
            pass_activation,
            gpool_to_pass_mul2,
        };
        h.check()?;
        Ok(h)
    }

    fn check(&self) -> Result<()> {
        let n = &self.name;
        check_eq(
            n,
            "p1Conv.outChannels",
            self.p1_conv.out_channels,
            "p1BN.numChannels",
            self.p1_bn.num_channels,
        )?;
        check_eq(
            n,
            "g1Conv.outChannels",
            self.g1_conv.out_channels,
            "g1BN.numChannels",
            self.g1_bn.num_channels,
        )?;
        let g1x3 = self.g1_bn.num_channels * 3;
        check_eq(
            n,
            "gpoolToBiasMul.inChannels",
            self.gpool_to_bias_mul.in_channels,
            "g1BN.numChannels*3",
            g1x3,
        )?;
        check_eq(
            n,
            "gpoolToBiasMul.outChannels",
            self.gpool_to_bias_mul.out_channels,
            "p1BN.numChannels",
            self.p1_bn.num_channels,
        )?;
        check_eq(
            n,
            "p2Conv.inChannels",
            self.p2_conv.in_channels,
            "p1BN.numChannels",
            self.p1_bn.num_channels,
        )?;
        check_eq(
            n,
            "gpoolToPassMul.inChannels",
            self.gpool_to_pass_mul.in_channels,
            "g1BN.numChannels*3",
            g1x3,
        )?;
        let out = self.policy_out_channels;
        if self.p2_conv.out_channels != out {
            return err(format!(
                "{n}: p2Conv.outChannels ({}) != {out}",
                self.p2_conv.out_channels
            ));
        }
        let pass_out = self.gpool_to_pass_mul.out_channels;
        match (&self.gpool_to_pass_bias, &self.gpool_to_pass_mul2) {
            (Some(bias), Some(mul2)) => {
                check_eq(
                    n,
                    "gpoolToPassMul.outChannels",
                    pass_out,
                    "gpoolToPassBias.numChannels",
                    bias.num_channels,
                )?;
                check_eq(
                    n,
                    "gpoolToPassMul.outChannels",
                    pass_out,
                    "gpoolToPassMul2.inChannels",
                    mul2.in_channels,
                )?;
                check_eq(
                    n,
                    "gpoolToPassMul.outChannels",
                    pass_out,
                    "p1Conv.outChannels",
                    self.p1_conv.out_channels,
                )?;
                if mul2.out_channels != out {
                    return err(format!(
                        "{n}: gpoolToPassMul2.outChannels ({}) != {out}",
                        mul2.out_channels
                    ));
                }
            }
            _ => {
                if pass_out != out {
                    return err(format!(
                        "{n}: gpoolToPassMul.outChannels ({pass_out}) != {out}"
                    ));
                }
            }
        }
        Ok(())
    }

    /// KataGo `PolicyHeadDesc::transformToReduceActivations`.
    fn transform_to_reduce_activations(&mut self) {
        let factors = self.p1_bn.extract_channel_factors_abs_lt_one();
        self.p1_conv.scale_output_channels(&factors);
        self.gpool_to_bias_mul.scale_output_channels(&factors);
        let factors = self.g1_bn.extract_channel_factors_abs_lt_one();
        self.g1_conv.scale_output_channels(&factors);
    }
}

/// The value head. KataGo `ValueHeadDesc`.
#[derive(Debug, Clone, PartialEq)]
pub struct ValueHeadDesc {
    pub name: String,
    pub model_version: i32,
    pub v1_conv: ConvLayerDesc,
    pub v1_bn: BatchNormLayerDesc,
    pub v1_activation: ActivationLayerDesc,
    pub v2_mul: MatMulLayerDesc,
    pub v2_bias: MatBiasLayerDesc,
    pub v2_activation: ActivationLayerDesc,
    pub v3_mul: MatMulLayerDesc,
    pub v3_bias: MatBiasLayerDesc,
    pub sv3_mul: MatMulLayerDesc,
    pub sv3_bias: MatBiasLayerDesc,
    pub v_ownership_conv: ConvLayerDesc,
}

impl ValueHeadDesc {
    fn read(r: &mut Reader<'_>, version: i32) -> Result<Self> {
        let name = r.string(|| ": value head failed to parse name".to_owned())?;
        if version >= 17 {
            read_unused_options(r, &name, "value")?;
        }
        let h = Self {
            model_version: version,
            v1_conv: ConvLayerDesc::read(r)?,
            v1_bn: BatchNormLayerDesc::read(r)?,
            v1_activation: ActivationLayerDesc::read(r, version)?,
            v2_mul: MatMulLayerDesc::read(r)?,
            v2_bias: MatBiasLayerDesc::read(r)?,
            v2_activation: ActivationLayerDesc::read(r, version)?,
            v3_mul: MatMulLayerDesc::read(r)?,
            v3_bias: MatBiasLayerDesc::read(r)?,
            sv3_mul: MatMulLayerDesc::read(r)?,
            sv3_bias: MatBiasLayerDesc::read(r)?,
            v_ownership_conv: ConvLayerDesc::read(r)?,
            name,
        };
        h.check(version)?;
        Ok(h)
    }

    fn check(&self, version: i32) -> Result<()> {
        let n = &self.name;
        check_eq(
            n,
            "v1Conv.outChannels",
            self.v1_conv.out_channels,
            "v1BN.numChannels",
            self.v1_bn.num_channels,
        )?;
        let v1x3 = self.v1_bn.num_channels * 3;
        check_eq(
            n,
            "v2Mul.inChannels",
            self.v2_mul.in_channels,
            "v1BN.numChannels*3",
            v1x3,
        )?;
        check_eq(
            n,
            "v2Mul.outChannels",
            self.v2_mul.out_channels,
            "v2Bias.numChannels",
            self.v2_bias.num_channels,
        )?;
        check_eq(
            n,
            "v2Mul.outChannels",
            self.v2_mul.out_channels,
            "v3Mul.inChannels",
            self.v3_mul.in_channels,
        )?;
        if self.v3_mul.out_channels != 3 {
            return err(format!(
                "{n}: v3Mul.outChannels ({}) != 3",
                self.v3_mul.out_channels
            ));
        }
        if self.v3_bias.num_channels != 3 {
            return err(format!(
                "{n}: v3Bias.numChannels ({}) != 3",
                self.v3_bias.num_channels
            ));
        }
        check_eq(
            n,
            "sv3Mul.inChannels",
            self.sv3_mul.in_channels,
            "v2Mul.outChannels",
            self.v2_mul.out_channels,
        )?;
        let expected_sv3 = match version {
            9.. => 6,
            8 => 4,
            4..=7 => 2,
            _ => 1,
        };
        if self.sv3_mul.out_channels != expected_sv3 {
            return err(format!(
                "{n}: sv3Mul.outChannels ({}) != {expected_sv3}",
                self.sv3_mul.out_channels
            ));
        }
        if self.sv3_bias.num_channels != expected_sv3 {
            return err(format!(
                "{n}: sv3Bias.numChannels ({}) != {expected_sv3}",
                self.sv3_bias.num_channels
            ));
        }
        if self.v_ownership_conv.in_channels != self.v1_conv.out_channels {
            return err(format!(
                "{n}: vOwnershipConv.outChannels ({}) != v1Conv.outChannels ({})",
                self.v_ownership_conv.in_channels, self.v1_conv.out_channels
            ));
        }
        if self.v_ownership_conv.out_channels != 1 {
            return err(format!(
                "{n}: vOwnershipConv.outChannels ({}) != 1",
                self.v_ownership_conv.out_channels
            ));
        }
        Ok(())
    }

    /// KataGo `ValueHeadDesc::transformToReduceActivations`.
    fn transform_to_reduce_activations(&mut self) {
        let factors = self.v1_bn.extract_channel_factors_abs_lt_one();
        self.v1_conv.scale_output_channels(&factors);
    }
}

/// Multipliers for the value outputs. KataGo `ModelPostProcessParams`, with its defaults for
/// models before version 13.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelPostProcessParams {
    pub td_score_multiplier: f64,
    pub score_mean_multiplier: f64,
    pub score_stdev_multiplier: f64,
    pub lead_multiplier: f64,
    pub variance_time_multiplier: f64,
    pub shortterm_value_error_multiplier: f64,
    pub shortterm_score_error_multiplier: f64,
    pub output_scale_multiplier: f32,
}

impl Default for ModelPostProcessParams {
    fn default() -> Self {
        Self {
            td_score_multiplier: 20.0,
            score_mean_multiplier: 20.0,
            score_stdev_multiplier: 20.0,
            lead_multiplier: 20.0,
            variance_time_multiplier: 40.0,
            shortterm_value_error_multiplier: 0.25,
            shortterm_score_error_multiplier: 30.0,
            output_scale_multiplier: 1.0,
        }
    }
}

/// A whole model. KataGo `ModelDesc`.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelDesc {
    pub name: String,
    pub model_version: i32,
    pub num_input_channels: i32,
    pub num_input_global_channels: i32,
    pub num_input_meta_channels: i32,
    pub num_policy_channels: i32,
    pub num_value_channels: i32,
    pub num_score_value_channels: i32,
    pub num_ownership_channels: i32,
    pub meta_encoder_version: i32,
    pub prefer_pass_alive_under_suicide_rules: bool,
    pub prefer_exclude_territory_adjacent_to_atari: bool,
    pub post_process_params: ModelPostProcessParams,
    pub trunk: TrunkDesc,
    pub policy_head: PolicyHeadDesc,
    pub value_head: ValueHeadDesc,
    /// The SHA-256 of the model file as it is on disk, in lowercase hex, or empty for a model not
    /// read from a file. KataGo `ModelDesc::sha256`.
    pub sha256: String,
}

/// KataGo `ModelDesc::checkNameValid`.
fn check_name_valid(name: &str) -> Result<()> {
    if name.is_empty() {
        return err("Model name is empty, a nonempty model name is required");
    }
    if name.len() > 96 {
        return err(format!(
            "Model name is too long ({} chars, max 96): {name}",
            name.len()
        ));
    }
    if !name
        .bytes()
        .all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-')
    {
        return err(format!(
            "Model name must contain only alphanumeric characters, underscores, and hyphens: {name}"
        ));
    }
    Ok(())
}

impl ModelDesc {
    /// Reads a model from its uncompressed text. KataGo `ModelDesc::ModelDesc(istream&, ...)`.
    fn read(data: &[u8], binary_floats: bool) -> Result<Self> {
        let r = &mut Reader {
            data,
            pos: 0,
            binary_floats,
        };
        let bad_header = || "Model failed to parse name or version. Is this a valid model file? You probably specified the wrong file.";
        let name = r.string(|| bad_header().to_owned())?;
        let model_version = r.int(|| bad_header().to_owned())?;
        check_name_valid(&name)?;
        if model_version < 0 {
            return err(format!(
                "This neural net has an invalid version, you probably specified the wrong file. Supposed model version: {model_version}"
            ));
        }
        if model_version < 8 {
            // KataGo reads versions 3 to 7; this engine takes inputs version 7 only.
            return err(format!(
                "Model version {model_version} is not supported by this engine, versions 8 and later are"
            ));
        }
        if model_version > LATEST_MODEL_VERSION {
            return err(format!(
                "This neural net requires a newer KataGo version. Obtain a newer KataGo at https://github.com/lightvector/KataGo. Model version: {model_version}"
            ));
        }
        let num_input_channels =
            r.int(|| format!("{name}: model failed to parse numInputChannels"))?;
        if num_input_channels <= 0 {
            return err(format!("{name}: model numInputChannels must be positive"));
        }
        let num_input_global_channels =
            r.int(|| format!("{name}: model failed to parse numInputGlobalChannels"))?;
        if num_input_global_channels <= 0 {
            return err(format!(
                "{name}: model numInputGlobalChannels must be positive"
            ));
        }
        let post_process_params = if model_version >= 13 {
            read_post_process_params(r, &name)?
        } else {
            ModelPostProcessParams::default()
        };
        let (meta_encoder_version, prefer_pass_alive, prefer_exclude) = if model_version >= 15 {
            read_v15_options(r, &name)?
        } else {
            (0, false, false)
        };

        let trunk = TrunkDesc::read(r, model_version, meta_encoder_version)?;
        let policy_head = PolicyHeadDesc::read(r, model_version)?;
        let value_head = ValueHeadDesc::read(r, model_version)?;
        let desc = Self {
            num_input_meta_channels: if meta_encoder_version > 0 {
                METADATA_INPUT_NUM_CHANNELS
            } else {
                0
            },
            num_policy_channels: policy_head.policy_out_channels,
            num_value_channels: value_head.v3_mul.out_channels,
            num_score_value_channels: value_head.sv3_mul.out_channels,
            num_ownership_channels: value_head.v_ownership_conv.out_channels,
            name,
            model_version,
            num_input_channels,
            num_input_global_channels,
            meta_encoder_version,
            prefer_pass_alive_under_suicide_rules: prefer_pass_alive,
            prefer_exclude_territory_adjacent_to_atari: prefer_exclude,
            post_process_params,
            trunk,
            policy_head,
            value_head,
            sha256: String::new(),
        };
        desc.check()?;
        Ok(desc)
    }

    fn check(&self) -> Result<()> {
        let n = &self.name;
        let t = &self.trunk;
        check_eq(
            n,
            "numInputChannels",
            self.num_input_channels,
            "trunk.initialConv.inChannels",
            t.initial_conv.in_channels,
        )?;
        // KataGo's message names numInputChannels here too.
        check_eq(
            n,
            "numInputChannels",
            self.num_input_global_channels,
            "trunk.initialMatMul.inChannels",
            t.initial_mat_mul.in_channels,
        )?;
        let c = t.trunk_num_channels;
        check_eq(
            n,
            "trunk.trunkNumChannels",
            c,
            "policyHead.p1Conv.inChannels",
            self.policy_head.p1_conv.in_channels,
        )?;
        check_eq(
            n,
            "trunk.trunkNumChannels",
            c,
            "policyHead.g1Conv.inChannels",
            self.policy_head.g1_conv.in_channels,
        )?;
        check_eq(
            n,
            "trunk.trunkNumChannels",
            c,
            "valueHead.v1Conv.inChannels",
            self.value_head.v1_conv.in_channels,
        )?;
        Ok(())
    }

    /// KataGo `ModelDesc::transformToReduceActivations`.
    fn transform_to_reduce_activations(&mut self) {
        self.trunk.transform_to_reduce_activations();
        self.policy_head.transform_to_reduce_activations();
        self.value_head.transform_to_reduce_activations();
    }

    /// Loads a model file, uncompressing `.gz`. KataGo `ModelDesc::loadFromFileMaybeGZipped`.
    ///
    /// # Errors
    ///
    /// The file cannot be read or is not a model this engine supports, with KataGo's message
    /// where KataGo has one.
    pub fn load(path: &Path) -> Result<Self> {
        let file_name = path.display().to_string();
        Self::load_inner(path, &file_name.to_lowercase()).map_err(|e| {
            ModelError(format!(
                "Error loading or parsing model file {file_name}: {}",
                e.0
            ))
        })
    }

    fn load_inner(path: &Path, lower: &str) -> Result<Self> {
        if lower.ends_with(".onnx") || lower.ends_with(".onnx.gz") {
            return err(
                "Only the TensorRT and ONNX backends can load .onnx model files, KataGo normally requires a .bin.gz model.",
            );
        }
        if ![".txt", ".bin", ".gz"].iter().any(|e| lower.ends_with(e)) {
            return err(
                "Model file should end with .txt, .bin, .txt.gz, .bin.gz, or possibly just .gz. (If it doesn't have one of these extensions already, it's probably the wrong file, renaming will probably NOT help).",
            );
        }
        let bytes = std::fs::read(path)
            .map_err(|e| ModelError(format!("Could not open file {}: {e}", path.display())))?;
        let (desc, sha256) = with_sha256(&bytes, || Self::parse(path, lower, &bytes));
        let mut desc = desc?;
        desc.sha256 = sha256;
        desc.transform_to_reduce_activations();
        Ok(desc)
    }

    /// Reads the model in a file's `bytes`, whose format the end of its name tells.
    fn parse(path: &Path, lower: &str, bytes: &[u8]) -> Result<Self> {
        if !lower.ends_with(".gz") {
            return Self::read(bytes, lower.ends_with(".bin"));
        }
        let mut data = Vec::new();
        flate2::read::MultiGzDecoder::new(bytes)
            .read_to_end(&mut data)
            .map_err(|e| ModelError(format!("Error decompressing {}: {e}", path.display())))?;
        let binary_floats = !lower.ends_with(".txt.gz");
        match Self::read(&data, binary_floats) {
            Err(e) if binary_floats && !lower.ends_with(".bin.gz") => Self::read(&data, false).map_err(|e2| {
                ModelError(format!(
                    "Could neither parse .gz model as .txt.gz model nor as .bin.gz model, errors were:\n{}\n{}",
                    e2.0, e.0
                ))
            }),
            result => result,
        }
    }
}

/// What `work` returns, and the SHA-256 of `bytes` in hexadecimal, computed meanwhile on
/// another thread: for a large model it takes as long as uncompressing, where the processor has
/// no instructions for it. KataGo computes it first, in `FileUtils::loadFileIntoString`.
fn with_sha256<T>(bytes: &[u8], work: impl FnOnce() -> T) -> (T, String) {
    let hash = || {
        sha2::Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    };
    std::thread::scope(|scope| {
        let hashing = std::thread::Builder::new()
            .name("kosumi-engine-model-hash".to_owned())
            .spawn_scoped(scope, hash);
        let done = work();
        // Without the thread, or if it failed, the hash is computed here.
        let sha256 = hashing.ok().and_then(|h| h.join().ok());
        (done, sha256.unwrap_or_else(hash))
    })
}

/// The value multipliers of model versions 13 and later.
fn read_post_process_params(r: &mut Reader<'_>, name: &str) -> Result<ModelPostProcessParams> {
    let mut read = |field: &str| -> Result<f64> {
        let x = r.f64(|| format!("{name}: model failed to parse {field}"))?;
        if x <= 0.0 || !x.is_finite() {
            return err(format!("{name}: model {field} must be positive"));
        }
        Ok(x)
    };
    Ok(ModelPostProcessParams {
        td_score_multiplier: read("tdScoreMultiplier")?,
        score_mean_multiplier: read("scoreMeanMultiplier")?,
        score_stdev_multiplier: read("scoreStdevMultiplier")?,
        lead_multiplier: read("leadMultiplier")?,
        variance_time_multiplier: read("varianceTimeMultiplier")?,
        shortterm_value_error_multiplier: read("shorttermValueErrorMultiplier")?,
        shortterm_score_error_multiplier: read("shorttermScoreErrorMultiplier")?,
        output_scale_multiplier: 1.0,
    })
}

/// The metadata encoder version and model options of model versions 15 and later.
fn read_v15_options(r: &mut Reader<'_>, name: &str) -> Result<(i32, bool, bool)> {
    let meta = r.int(|| format!("{name}: model failed to parse metaEncoderVersion"))?;
    if meta < 0 {
        return err(format!(
            "{name}: model metaEncoderVersion unexpected value: {meta}"
        ));
    }
    if meta > 1 {
        return err(format!(
            "{name}: model metaEncoderVersion not implemented, you may need a newer KataGo version, value was: {meta}"
        ));
    }
    let mut flag = |field: &str| -> Result<bool> {
        match r.int(|| format!("{name}: model failed to parse {field}"))? {
            0 => Ok(false),
            1 => Ok(true),
            v => err(format!("{name}: model {field} unexpected value: {v}")),
        }
    };
    let prefer_pass_alive = flag("preferPassAliveUnderSuicideRules")?;
    let prefer_exclude = flag("preferExcludeTerritoryAdjacentToAtari")?;
    for option in ['D', 'E', 'F', 'G', 'H'] {
        let unused = r.int(|| format!("{name}: model failed to parse unused params"))?;
        if unused != 0 {
            return err(format!(
                "{name}: unknown/unsupported model option {option}: {unused}"
            ));
        }
    }
    Ok((meta, prefer_pass_alive, prefer_exclude))
}

#[path = "desc_scale8.rs"]
mod scale8;

#[cfg(test)]
#[path = "desc_tests.rs"]
mod tests;
