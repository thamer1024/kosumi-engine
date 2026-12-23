//! The graph builder and its layers. KataGo 1.19.0 `cpp/neuralnet/onnxmodelbuilder.cpp`
//! `struct Builder`, with the same node names, tensor names, initializers and order, so that
//! the graph matches the one KataGo hands TensorRT.

use super::super::compute::transformer::RopeTables;
use super::super::desc::{
    Activation, ActivationLayerDesc, BatchNormLayerDesc, Block, ConvLayerDesc,
    GlobalPoolingResidualBlockDesc, MatBiasLayerDesc, MatMulLayerDesc, ModelError,
    NestedBottleneckResidualBlockDesc, ResidualBlockDesc, RmsNormLayerDesc, Rope,
    SgfMetadataEncoderDesc, TransformerAttentionDesc, TransformerFfnDesc, TransformerRmsNormDesc,
};
use super::proto::Msg;

/// The mask input's name, used by every masking op.
pub(super) const INPUT_MASK: &str = "InputMask";

/// `TensorProto.DataType`.
const FLOAT: i64 = 1;
const INT64: i64 = 7;
/// `AttributeProto.AttributeType`.
const ATTR_INT: i64 = 2;
const ATTR_INTS: i64 = 7;

/// A node attribute.
pub(super) enum Attr<'a> {
    Int(&'a str, i64),
    Ints(&'a str, &'a [i64]),
}

fn i64_of(v: i32) -> i64 {
    i64::from(v)
}

fn usize_of(v: i32) -> usize {
    usize::try_from(v).unwrap_or(0)
}

/// Accumulates the nodes and initializers of one `GraphProto`. KataGo `Builder`.
pub(super) struct Builder {
    /// Encoded `NodeProto`s, in order.
    pub(super) nodes: Vec<Msg>,
    node_names: Vec<String>,
    /// Encoded `GraphProto.initializer` fields, in order.
    pub(super) initializers: Msg,
    pub(super) x_len: i32,
    pub(super) y_len: i32,
    pub(super) exact: bool,
    pub(super) mask_sum: String,
    pub(super) mask_mean: String,
    pub(super) mask_scale: String,
    pub(super) mask_quad: String,
    /// The additive attention mask `[N,1,1,S]`; empty when not masking.
    pub(super) mask_bias: String,
    pub(super) trunk_tip_and_head: Vec<String>,
    pub(super) rms_norm: Vec<String>,
    /// The nodes that multiply by the mask, for `OnnxModel::mask_node_names`. Not in KataGo.
    pub(super) mask_nodes: Vec<String>,
    counter: usize,
    hw_axes: String,
    nhwc_mask: String,
}

impl Builder {
    pub(super) fn new(x_len: i32, y_len: i32, exact: bool) -> Self {
        Self {
            nodes: Vec::new(),
            node_names: Vec::new(),
            initializers: Msg::default(),
            x_len,
            y_len,
            exact,
            mask_sum: String::new(),
            mask_mean: String::new(),
            mask_scale: String::new(),
            mask_quad: String::new(),
            mask_bias: String::new(),
            trunk_tip_and_head: Vec::new(),
            rms_norm: Vec::new(),
            mask_nodes: Vec::new(),
            counter: 0,
            hw_axes: String::new(),
            nhwc_mask: String::new(),
        }
    }

    pub(super) fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// The names of the nodes added since `from`. KataGo `recordNodesSince`.
    pub(super) fn names_since(&self, from: usize) -> Vec<String> {
        self.node_names[from..].to_vec()
    }

    fn record_rms_norm_since(&mut self, from: usize) {
        let names = self.names_since(from);
        self.rms_norm.extend(names);
    }

    pub(super) fn uniq(&mut self, base: &str) -> String {
        let name = format!("{base}/{}", self.counter);
        self.counter += 1;
        name
    }

    // ---- Initializers ----

    pub(super) fn add_initializer(&mut self, name: &str, dims: &[i64], data: &[f32]) -> String {
        let mut t = Msg::default();
        t.ints(1, dims)
            .int(2, FLOAT)
            .packed_floats(4, data)
            .str(8, name);
        self.initializers.msg(5, &t);
        name.to_owned()
    }

    pub(super) fn add_scalar(&mut self, name: &str, value: f32) -> String {
        self.add_initializer(name, &[1, 1, 1, 1], &[value])
    }

    pub(super) fn add_int64_initializer(&mut self, name: &str, values: &[i64]) -> String {
        let mut t = Msg::default();
        t.int(1, values.len() as i64)
            .int(2, INT64)
            .packed_ints(7, values)
            .str(8, name);
        self.initializers.msg(5, &t);
        name.to_owned()
    }

    fn hw_axes(&mut self) -> String {
        if self.hw_axes.is_empty() {
            self.hw_axes = self.add_int64_initializer("reduce_axes_hw", &[2, 3]);
        }
        self.hw_axes.clone()
    }

    // ---- Nodes ----

    /// A node with one output. KataGo `addNode` and the attributes it attaches after.
    pub(super) fn node_with(
        &mut self,
        op: &str,
        inputs: &[&str],
        out: String,
        name: &str,
        attrs: &[Attr<'_>],
    ) -> String {
        let mut n = Msg::default();
        for i in inputs {
            n.str(1, i);
        }
        n.str(2, &out).str(3, name).str(4, op);
        for a in attrs {
            let mut m = Msg::default();
            match a {
                Attr::Int(k, v) => {
                    m.str(1, k).int(3, *v).int(20, ATTR_INT);
                }
                Attr::Ints(k, vs) => {
                    m.str(1, k).ints(8, vs).int(20, ATTR_INTS);
                }
            }
            n.msg(5, &m);
        }
        self.nodes.push(n);
        self.node_names.push(name.to_owned());
        out
    }

    pub(super) fn node(&mut self, op: &str, inputs: &[&str], out: String, name: &str) -> String {
        self.node_with(op, inputs, out, name, &[])
    }

    /// A node whose output is `uniq(name)`, as most of KataGo's are.
    pub(super) fn op(&mut self, op: &str, inputs: &[&str], name: &str) -> String {
        let out = self.uniq(name);
        self.node(op, inputs, out, name)
    }

    pub(super) fn elementwise(&mut self, op: &str, a: &str, b: &str, name: &str) -> String {
        self.op(op, &[a, b], name)
    }

    // ---- Layers ----

    /// KataGo `buildConv`. Weights are `[oc][ic][y][x]`, ONNX's layout.
    pub(super) fn conv(&mut self, input: &str, desc: &ConvLayerDesc, nhwc: bool) -> String {
        let (ky, kx) = (desc.conv_y_size, desc.conv_x_size);
        let (ic, oc) = (usize_of(desc.in_channels), usize_of(desc.out_channels));
        if nhwc && ky == 1 && kx == 1 {
            // A 1×1 convolution is a channel projection: an NHWC MatMul with `[ic][oc]`.
            let mut w = vec![0.0; ic * oc];
            for o in 0..oc {
                for i in 0..ic {
                    w[i * oc + o] = desc.weights[o * ic + i];
                }
            }
            let w =
                self.add_initializer(&format!("{}.Wnhwc", desc.name), &[ic as i64, oc as i64], &w);
            return self.op("MatMul", &[input, &w], &format!("{}/nhwc", desc.name));
        }
        let conv_in = if nhwc {
            self.nhwc_to_nchw(input, &desc.name)
        } else {
            input.to_owned()
        };
        let pad_y = i64_of(desc.dilation_y * (ky - 1) / 2);
        let pad_x = i64_of(desc.dilation_x * (kx - 1) / 2);
        let w = self.add_initializer(
            &format!("{}.W", desc.name),
            &[oc as i64, ic as i64, i64_of(ky), i64_of(kx)],
            &desc.weights,
        );
        let out = self.uniq(&desc.name);
        let out = self.node_with(
            "Conv",
            &[&conv_in, &w],
            out,
            &desc.name,
            &[
                Attr::Ints(
                    "dilations",
                    &[i64_of(desc.dilation_y), i64_of(desc.dilation_x)],
                ),
                Attr::Ints("kernel_shape", &[i64_of(ky), i64_of(kx)]),
                Attr::Ints("pads", &[pad_y, pad_x, pad_y, pad_x]),
                Attr::Ints("strides", &[1, 1]),
            ],
        );
        if nhwc {
            self.nchw_to_nhwc(&out, &desc.name)
        } else {
            out
        }
    }

    /// KataGo `buildMatMul`: a 1×1 convolution with the weights turned to `[oc][ic]`.
    pub(super) fn mat_mul(&mut self, input: &str, desc: &MatMulLayerDesc) -> String {
        let (ic, oc) = (usize_of(desc.in_channels), usize_of(desc.out_channels));
        let mut w = vec![0.0; ic * oc];
        for i in 0..ic {
            for o in 0..oc {
                w[o * ic + i] = desc.weights[i * oc + o];
            }
        }
        let w = self.add_initializer(
            &format!("{}.W", desc.name),
            &[oc as i64, ic as i64, 1, 1],
            &w,
        );
        let out = self.uniq(&desc.name);
        self.node_with(
            "Conv",
            &[input, &w],
            out,
            &desc.name,
            &[Attr::Ints("kernel_shape", &[1, 1])],
        )
    }

    pub(super) fn nchw_to_nhwc(&mut self, input: &str, base: &str) -> String {
        self.transpose(input, &[0, 2, 3, 1], &format!("{base}/tonhwc"))
    }

    pub(super) fn nhwc_to_nchw(&mut self, input: &str, base: &str) -> String {
        self.transpose(input, &[0, 3, 1, 2], &format!("{base}/tonchw"))
    }

    /// KataGo `projMatMulNhwc`: the file's `[ic][oc]` is MatMul's layout.
    fn proj_mat_mul_nhwc(&mut self, input: &str, desc: &MatMulLayerDesc) -> String {
        let w = self.add_initializer(
            &format!("{}.Wnhwc", desc.name),
            &[i64_of(desc.in_channels), i64_of(desc.out_channels)],
            &desc.weights,
        );
        self.op("MatMul", &[input, &w], &format!("{}/nhwc", desc.name))
    }

    /// KataGo `buildMatBias`.
    pub(super) fn mat_bias(&mut self, input: &str, desc: &MatBiasLayerDesc) -> String {
        let b = self.add_initializer(
            &format!("{}.b", desc.name),
            &[1, i64_of(desc.num_channels), 1, 1],
            &desc.weights,
        );
        self.op("Add", &[input, &b], &desc.name)
    }

    /// KataGo `buildBatchNorm`: `input × mergedScale + mergedBias`.
    pub(super) fn batch_norm(
        &mut self,
        input: &str,
        desc: &BatchNormLayerDesc,
        nhwc: bool,
    ) -> String {
        let c = i64_of(desc.num_channels);
        let (dims, suffix) = if nhwc {
            ([1, 1, 1, c], ".nhwc")
        } else {
            ([1, c, 1, 1], "")
        };
        let s = self.add_initializer(
            &format!("{}.scale{suffix}", desc.name),
            &dims,
            &desc.merged_scale,
        );
        let b = self.add_initializer(
            &format!("{}.bias{suffix}", desc.name),
            &dims,
            &desc.merged_bias,
        );
        let scaled = self.op("Mul", &[input, &s], &format!("{}/scale", desc.name));
        self.op("Add", &[&scaled, &b], &format!("{}/bias", desc.name))
    }

    /// KataGo `buildActivation`.
    pub(super) fn activation(&mut self, input: &str, desc: &ActivationLayerDesc) -> String {
        let name = &desc.name;
        match desc.activation {
            Activation::Identity => self.op("Identity", &[input], name),
            Activation::Relu => self.op("Relu", &[input], name),
            Activation::Silu => {
                let sig = self.op("Sigmoid", &[input], &format!("{name}/sigmoid"));
                self.op("Mul", &[input, &sig], name)
            }
            Activation::Mish | Activation::MishScale8 => {
                // Scale 8: `x × tanh(softplus(8x))`, as ONNX's Softplus has no beta.
                let sp_in = if desc.activation == Activation::MishScale8 {
                    let b_name = self.uniq(&format!("{name}/beta8"));
                    let b = self.add_scalar(&b_name, 8.0);
                    self.op("Mul", &[input, &b], &format!("{name}/beta8mul"))
                } else {
                    input.to_owned()
                };
                let sp = self.op("Softplus", &[&sp_in], &format!("{name}/softplus"));
                let th = self.op("Tanh", &[&sp], &format!("{name}/tanh"));
                self.op("Mul", &[input, &th], name)
            }
        }
    }

    /// KataGo `applyMask`: a no-op on an exact board.
    pub(super) fn mask(&mut self, input: &str, base: &str) -> String {
        if self.exact {
            return input.to_owned();
        }
        let name = format!("{base}/mask");
        self.mask_nodes.push(name.clone());
        self.op("Mul", &[input, INPUT_MASK], &name)
    }

    fn mask_layout(&mut self, input: &str, base: &str, nhwc: bool) -> String {
        if nhwc {
            self.mask_nhwc(input, base)
        } else {
            self.mask(input, base)
        }
    }

    /// KataGo `reduceHW`.
    pub(super) fn reduce_hw(&mut self, op: &str, input: &str, out: String, name: &str) -> String {
        let axes = self.hw_axes();
        self.node_with(op, &[input, &axes], out, name, &[Attr::Int("keepdims", 1)])
    }

    fn reduce_mean_hw(&mut self, input: &str, base: &str) -> String {
        let name = format!("{base}/gpmean");
        if self.exact {
            let out = self.uniq(&name);
            self.reduce_hw("ReduceMean", input, out, &name)
        } else {
            let sum_name = format!("{base}/gpsum");
            let out = self.uniq(&sum_name);
            let sum = self.reduce_hw("ReduceSum", input, out, &sum_name);
            let mask_sum = self.mask_sum.clone();
            self.op("Div", &[&sum, &mask_sum], &name)
        }
    }

    fn reduce_max_hw(&mut self, input: &str, base: &str) -> String {
        let name = format!("{base}/gpmax");
        let out = self.uniq(&name);
        self.reduce_hw("ReduceMax", input, out, &name)
    }

    /// KataGo `applyGPool`: `[mean, mean × scale, max or mean × quad]` over the board.
    pub(super) fn gpool(&mut self, input: &str, base: &str, value_head: bool) -> String {
        let mean = self.reduce_mean_hw(input, base);
        let scale = self.mask_scale.clone();
        let mean_scale = self.elementwise("Mul", &mean, &scale, &format!("{base}/gpmeanscale"));
        let third = if value_head {
            let quad = self.mask_quad.clone();
            self.elementwise("Mul", &mean, &quad, &format!("{base}/gpmeanquad"))
        } else if !self.exact {
            // Off the board becomes -1, below every activation, so the max ignores it.
            let shift = self.mask_minus_one(base);
            let shifted = self.op("Add", &[input, &shift], &format!("{base}/gpmaskadd"));
            self.reduce_max_hw(&shifted, base)
        } else {
            self.reduce_max_hw(input, base)
        };
        let name = format!("{base}/gpconcat");
        let out = self.uniq(&name);
        self.node_with(
            "Concat",
            &[&mean, &mean_scale, &third],
            out,
            &name,
            &[Attr::Int("axis", 1)],
        )
    }

    /// KataGo `maskMinusOne`.
    fn mask_minus_one(&mut self, base: &str) -> String {
        let name = self.uniq(&format!("{base}/negone"));
        let c = self.add_scalar(&name, -1.0);
        self.op("Add", &[INPUT_MASK, &c], &format!("{base}/gpmaskshift"))
    }

    /// KataGo `buildSGFMetadataEncoder`.
    pub(super) fn sgf_metadata_encoder(
        &mut self,
        input: &str,
        desc: &SgfMetadataEncoderDesc,
    ) -> String {
        let x = self.mat_mul(input, &desc.mul1);
        let x = self.mat_bias(&x, &desc.bias1);
        let x = self.activation(&x, &desc.act1);
        let x = self.mat_mul(&x, &desc.mul2);
        let x = self.mat_bias(&x, &desc.bias2);
        let x = self.activation(&x, &desc.act2);
        self.mat_mul(&x, &desc.mul3)
    }

    // ---- Residual blocks ----

    /// KataGo `buildResidualBlock`.
    fn residual_block(&mut self, input: &str, rb: &ResidualBlockDesc, nhwc: bool) -> String {
        let x = self.batch_norm(input, &rb.pre_bn, nhwc);
        let x = self.activation(&x, &rb.pre_activation);
        let x = self.mask_layout(&x, &format!("{}/pre", rb.name), nhwc);
        let x = self.conv(&x, &rb.regular_conv, nhwc);
        let x = self.batch_norm(&x, &rb.mid_bn, nhwc);
        let x = self.activation(&x, &rb.mid_activation);
        let x = self.mask_layout(&x, &format!("{}/mid", rb.name), nhwc);
        let x = self.conv(&x, &rb.final_conv, nhwc);
        self.elementwise("Add", input, &x, &rb.name)
    }

    /// KataGo `buildGlobalPoolingResidualBlock`: the inside runs NCHW.
    fn gpool_block(
        &mut self,
        input: &str,
        gb: &GlobalPoolingResidualBlockDesc,
        nhwc: bool,
    ) -> String {
        let name = &gb.name;
        let input = if nhwc {
            self.nhwc_to_nchw(input, &format!("{name}/in"))
        } else {
            input.to_owned()
        };
        let pre = self.batch_norm(&input, &gb.pre_bn, false);
        let pre = self.activation(&pre, &gb.pre_activation);
        let pre = self.mask(&pre, &format!("{name}/pre"));
        let regular = self.conv(&pre, &gb.regular_conv, false);
        let gp = self.conv(&pre, &gb.gpool_conv, false);
        let gp = self.batch_norm(&gp, &gb.gpool_bn, false);
        let gp = self.activation(&gp, &gb.gpool_activation);
        let gp = self.mask(&gp, &format!("{name}/gpool"));
        let pooled = self.gpool(&gp, name, false);
        let bias = self.mat_mul(&pooled, &gb.gpool_to_bias_mul);
        let biased = self.elementwise("Add", &regular, &bias, &format!("{name}/gpbias"));
        let mid = self.batch_norm(&biased, &gb.mid_bn, false);
        let mid = self.activation(&mid, &gb.mid_activation);
        let mid = self.mask(&mid, &format!("{name}/mid"));
        let mid = self.conv(&mid, &gb.final_conv, false);
        let out = self.elementwise("Add", &input, &mid, name);
        if nhwc {
            self.nchw_to_nhwc(&out, &format!("{name}/out"))
        } else {
            out
        }
    }

    /// KataGo `buildNestedBottleneckResidualBlock`.
    fn nested_block(
        &mut self,
        input: &str,
        nb: &NestedBottleneckResidualBlockDesc,
        nhwc: bool,
    ) -> Result<String, ModelError> {
        let pre = self.batch_norm(input, &nb.pre_bn, nhwc);
        let pre = self.activation(&pre, &nb.pre_activation);
        let pre = self.mask_layout(&pre, &format!("{}/pre", nb.name), nhwc);
        let pre = self.conv(&pre, &nb.pre_conv, nhwc);
        let stack = self.block_stack(&pre, &nb.blocks, nhwc)?;
        let post = self.batch_norm(&stack, &nb.post_bn, nhwc);
        let post = self.activation(&post, &nb.post_activation);
        let post = self.mask_layout(&post, &format!("{}/post", nb.name), nhwc);
        let post = self.conv(&post, &nb.post_conv, nhwc);
        Ok(self.elementwise("Add", input, &post, &nb.name))
    }

    // ---- Transformer pieces ----

    /// KataGo `reshape`: 0 copies the input's size, -1 infers it.
    pub(super) fn reshape(&mut self, input: &str, shape: &[i64], base: &str) -> String {
        let shape_name = self.uniq(&format!("{base}/shape"));
        let shape = self.add_int64_initializer(&shape_name, shape);
        self.op("Reshape", &[input, &shape], &format!("{base}/reshape"))
    }

    pub(super) fn transpose(&mut self, input: &str, perm: &[i64], base: &str) -> String {
        let name = format!("{base}/transpose");
        let out = self.uniq(&name);
        self.node_with(
            "Transpose",
            &[input],
            out,
            &name,
            &[Attr::Ints("perm", perm)],
        )
    }

    /// `x^2`, its mean over `axes` and `sqrt(mean + eps)`; the nodes are recorded to stay in
    /// f32. The shared start of KataGo's transformer RMSNorms.
    fn rms(&mut self, input: &str, name: &str, axis: i64, epsilon: f32) -> String {
        let start = self.node_count();
        // Pow(x, 2), not Mul(x, x), as KataGo writes it for OpenVINO's fusion.
        let two_name = self.uniq(&format!("{name}/pow2"));
        let two = self.add_scalar(&two_name, 2.0);
        let sq = self.op("Pow", &[input, &two], &format!("{name}/sq"));
        let axis_name = self.uniq(&format!("{name}/axC"));
        let axis = self.add_int64_initializer(&axis_name, &[axis]);
        let mean_name = format!("{name}/meansq");
        let out = self.uniq(&mean_name);
        let mean_sq = self.node_with(
            "ReduceMean",
            &[&sq, &axis],
            out,
            &mean_name,
            &[Attr::Int("keepdims", 1)],
        );
        let rms = self.eps_sqrt(&mean_sq, name, epsilon);
        self.record_rms_norm_since(start);
        rms
    }

    fn eps_sqrt(&mut self, mean_sq: &str, name: &str, epsilon: f32) -> String {
        let eps_name = self.uniq(&format!("{name}/eps"));
        let eps = self.add_scalar(&eps_name, epsilon);
        let denom = self.op("Add", &[mean_sq, &eps], &format!("{name}/denom"));
        self.op("Sqrt", &[&denom], &format!("{name}/rmsstd"))
    }

    /// KataGo `transformerRMSNorm` (NCHW) and `transformerRMSNormNhwc`.
    fn transformer_rms_norm(
        &mut self,
        input: &str,
        desc: &TransformerRmsNormDesc,
        nhwc: bool,
    ) -> String {
        let name = &desc.name;
        let c = i64_of(desc.num_channels);
        let rms = self.rms(input, name, if nhwc { 3 } else { 1 }, desc.epsilon);
        let normed = self.op("Div", &[input, &rms], &format!("{name}/normed"));
        let (w_name, dims) = if nhwc {
            (format!("{name}.weightnhwc"), [1, 1, 1, c])
        } else {
            (format!("{name}.weight"), [1, c, 1, 1])
        };
        let w = self.add_initializer(&w_name, &dims, &desc.weight);
        let scaled = self.op("Mul", &[&normed, &w], &format!("{name}/scaled"));
        if nhwc {
            self.mask_nhwc(&scaled, name)
        } else {
            self.mask(&scaled, name)
        }
    }

    /// KataGo `applyMaskNhwc` with the `[N,H,W,1]` mask made once.
    fn mask_nhwc(&mut self, input: &str, base: &str) -> String {
        if self.exact {
            return input.to_owned();
        }
        if self.nhwc_mask.is_empty() {
            self.nhwc_mask = self.transpose(INPUT_MASK, &[0, 2, 3, 1], "InputMask/nhwc");
        }
        let mask = self.nhwc_mask.clone();
        let name = format!("{base}/mask");
        self.mask_nodes.push(name.clone());
        self.op("Mul", &[input, &mask], &name)
    }

    /// KataGo `buildTrunkTipRMSNorm`.
    pub(super) fn trunk_tip_rms_norm(
        &mut self,
        input: &str,
        desc: &RmsNormLayerDesc,
        activation: Activation,
    ) -> Result<String, ModelError> {
        let name = &desc.name;
        let c = i64_of(desc.num_channels);
        let start = self.node_count();
        // One RMS for the whole board divides every position, so a value off the board far larger
        // than those on it could overflow fp16, and the mask would then make it NaN: the input is
        // masked first. KataGo 1.19.0.
        let norm_input = if desc.spatial && !self.exact {
            self.op("Mul", &[input, INPUT_MASK], &format!("{name}/inmask"))
        } else {
            input.to_owned()
        };
        let sq = self.op("Mul", &[&norm_input, &norm_input], &format!("{name}/sq"));
        let mean_sq = if desc.spatial {
            // Over the channels and the board, as a mean so that fp16 cannot overflow; off the
            // board, divided by the board's share of the buffer.
            let axes_name = self.uniq(&format!("{name}/axCHW"));
            let axes = self.add_int64_initializer(&axes_name, &[1, 2, 3]);
            let full_name = format!("{name}/meansqfull");
            let out = self.uniq(&full_name);
            let full = self.node_with(
                "ReduceMean",
                &[&sq, &axes],
                out,
                &full_name,
                &[Attr::Int("keepdims", 1)],
            );
            if self.exact {
                full
            } else {
                let mask_mean = self.mask_mean.clone();
                self.op("Div", &[&full, &mask_mean], &format!("{name}/meansq"))
            }
        } else {
            let axis_name = self.uniq(&format!("{name}/axC"));
            let axis = self.add_int64_initializer(&axis_name, &[1]);
            let mean_name = format!("{name}/meansq");
            let out = self.uniq(&mean_name);
            self.node_with(
                "ReduceMean",
                &[&sq, &axis],
                out,
                &mean_name,
                &[Attr::Int("keepdims", 1)],
            )
        };
        let rms = self.eps_sqrt(&mean_sq, name, desc.epsilon);
        self.record_rms_norm_since(start);
        let normed = self.op("Div", &[&norm_input, &rms], &format!("{name}/normed"));
        let g = self.add_initializer(&format!("{name}.gamma"), &[1, c, 1, 1], &desc.gamma);
        let b = self.add_initializer(&format!("{name}.beta"), &[1, c, 1, 1], &desc.beta);
        let scaled = self.op("Mul", &[&normed, &g], &format!("{name}/scaled"));
        let affine = self.op("Add", &[&scaled, &b], &format!("{name}/affine"));
        let activated = match activation {
            Activation::Identity => affine,
            Activation::Silu => {
                let sig = self.op("Sigmoid", &[&affine], &format!("{name}/silu/sig"));
                self.op("Mul", &[&affine, &sig], &format!("{name}/silu"))
            }
            _ => {
                return Err(ModelError(
                    "OnnxModelBuilder: trunk-tip RMSNorm activation must be identity or silu"
                        .to_owned(),
                ));
            }
        };
        Ok(self.mask(&activated, name))
    }

    /// KataGo `buildTransformerFFNBlock` and `buildTransformerFFNBlockNhwc`: SwiGLU.
    fn ffn_block(
        &mut self,
        input: &str,
        ffn: &TransformerFfnDesc,
        nhwc: bool,
    ) -> Result<String, ModelError> {
        let Some(gate) = &ffn.linear_gate else {
            return Err(ModelError(
                "OnnxModelBuilder: non-SwiGLU transformer FFN not supported".to_owned(),
            ));
        };
        let name = &ffn.name;
        let xn = self.transformer_rms_norm(input, &ffn.pre_ln, nhwc);
        let (a, g) = if nhwc {
            (
                self.proj_mat_mul_nhwc(&xn, &ffn.linear1),
                self.proj_mat_mul_nhwc(&xn, gate),
            )
        } else {
            (self.mat_mul(&xn, &ffn.linear1), self.mat_mul(&xn, gate))
        };
        let sig = self.op("Sigmoid", &[&a], &format!("{name}/silu/sig"));
        let silu = self.op("Mul", &[&a, &sig], &format!("{name}/silu"));
        let gated = self.op("Mul", &[&silu, &g], &format!("{name}/swiglu"));
        let out = if nhwc {
            self.proj_mat_mul_nhwc(&gated, &ffn.linear2)
        } else {
            self.mat_mul(&gated, &ffn.linear2)
        };
        let masked = self.mask_layout(&out, &format!("{name}/out"), nhwc);
        Ok(self.op("Add", &[input, &masked], name))
    }

    /// KataGo `applyRope` (`head_last` false: `[N,heads,hd,S]`) and `applyRopeHeadLast`
    /// (`[N,heads,S,hd]`): `x × cos + swap(x) × ±sin` over interleaved pairs.
    fn rope(
        &mut self,
        input: &str,
        heads: usize,
        tables: &RopeTables,
        att: &TransformerAttentionDesc,
        head_last: bool,
        base: &str,
    ) -> String {
        let hd = usize_of(att.q_head_dim);
        let pairs = hd / 2;
        let seq = usize_of(self.x_len * self.y_len);
        let learnable = matches!(att.rope, Rope::Learnable(_));
        let kv = usize_of(att.num_kv_heads);
        let mut cos_full = vec![0.0; heads * hd * seq];
        let mut sin_signed = vec![0.0; heads * hd * seq];
        for h in 0..heads {
            for p in 0..pairs {
                for s in 0..seq {
                    let t = if learnable {
                        ((h * kv / heads) * pairs + p) * seq + s
                    } else {
                        p * seq + s
                    };
                    let (c, sn) = (tables.cos[t], tables.sin[t]);
                    let (i0, i1) = if head_last {
                        let at = (h * seq + s) * hd + 2 * p;
                        (at, at + 1)
                    } else {
                        ((h * hd + 2 * p) * seq + s, (h * hd + 2 * p + 1) * seq + s)
                    };
                    cos_full[i0] = c;
                    cos_full[i1] = c;
                    sin_signed[i0] = -sn;
                    sin_signed[i1] = sn;
                }
            }
        }
        let dims = if head_last {
            [1, heads as i64, seq as i64, hd as i64]
        } else {
            [1, heads as i64, hd as i64, seq as i64]
        };
        let cos = self.add_initializer(&format!("{base}/ropecos"), &dims, &cos_full);
        let sin = self.add_initializer(&format!("{base}/ropesinsigned"), &dims, &sin_signed);
        let mut swap = vec![0i64; hd];
        for p in 0..pairs {
            swap[2 * p] = 2 * p as i64 + 1;
            swap[2 * p + 1] = 2 * p as i64;
        }
        let idx = self.add_int64_initializer(&format!("{base}/ropeswapidx"), &swap);
        let swap_name = format!("{base}/rope_swap");
        let out = self.uniq(&swap_name);
        let x_swap = self.node_with(
            "Gather",
            &[input, &idx],
            out,
            &swap_name,
            &[Attr::Int("axis", if head_last { 3 } else { 2 })],
        );
        let t1 = self.op("Mul", &[input, &cos], &format!("{base}/rope_t1"));
        let t2 = self.op("Mul", &[&x_swap, &sin], &format!("{base}/rope_t2"));
        self.op("Add", &[&t1, &t2], &format!("{base}/rope_out"))
    }

    /// KataGo `expandKVHeads`: repeats each key and value head for its query heads.
    fn expand_kv_heads(&mut self, input: &str, kv: i32, heads: i32, base: &str) -> String {
        if heads == kv {
            return input.to_owned();
        }
        let rep = heads / kv;
        let idx: Vec<i64> = (0..heads).map(|h| i64_of(h / rep)).collect();
        let idx_name = self.uniq(&format!("{base}/gqaidx"));
        let idx = self.add_int64_initializer(&idx_name, &idx);
        let name = format!("{base}/gqa");
        let out = self.uniq(&name);
        self.node_with(
            "Gather",
            &[input, &idx],
            out,
            &name,
            &[Attr::Int("axis", 1)],
        )
    }

    /// Scores, scale, mask bias and softmax over `[N,heads,S,S]`, shared by both layouts.
    fn attention_probs(&mut self, q: &str, k: &str, att: &TransformerAttentionDesc) -> String {
        let name = &att.name;
        let scores = self.op("MatMul", &[q, k], &format!("{name}/scores"));
        let scale_name = self.uniq(&format!("{name}/scale"));
        #[expect(clippy::cast_precision_loss, reason = "head sizes are small")]
        let scale = self.add_scalar(&scale_name, 1.0 / (att.q_head_dim as f32).sqrt());
        let mut scores = self.op("Mul", &[&scores, &scale], &format!("{name}/scoresscaled"));
        if !self.mask_bias.is_empty() {
            let bias = self.mask_bias.clone();
            scores = self.op("Add", &[&scores, &bias], &format!("{name}/scoresmasked"));
        }
        let out = self.uniq(&format!("{name}/probs"));
        self.node_with(
            "Softmax",
            &[&scores],
            out,
            &format!("{name}/softmax"),
            &[Attr::Int("axis", 3)],
        )
    }

    fn rope_tables(&self, att: &TransformerAttentionDesc) -> Option<RopeTables> {
        (!matches!(att.rope, Rope::None)).then(|| {
            let hd = usize_of(att.q_head_dim);
            RopeTables::new(
                &att.rope,
                hd / 2,
                hd,
                usize_of(self.x_len),
                usize_of(self.y_len),
            )
        })
    }

    /// KataGo `buildTransformerAttentionBlockNhwc`.
    fn attention_block_nhwc(&mut self, input: &str, att: &TransformerAttentionDesc) -> String {
        let name = &att.name;
        let seq = i64_of(self.x_len * self.y_len);
        let (nh, nkv) = (att.num_heads, att.num_kv_heads);
        let (hd, vhd) = (i64_of(att.q_head_dim), i64_of(att.v_head_dim));
        let xn = self.transformer_rms_norm(input, &att.pre_ln, true);
        let q = self.proj_mat_mul_nhwc(&xn, &att.q_proj);
        let k = self.proj_mat_mul_nhwc(&xn, &att.k_proj);
        let v = self.proj_mat_mul_nhwc(&xn, &att.v_proj);
        let heads = |b: &mut Self, x: &str, n: i32, d: i64, what: &str| {
            let r = b.reshape(x, &[-1, seq, i64_of(n), d], &format!("{name}/{what}"));
            b.transpose(&r, &[0, 2, 1, 3], &format!("{name}/{what}h"))
        };
        let mut qh = heads(self, &q, nh, hd, "q");
        let mut kh = heads(self, &k, nkv, hd, "k");
        let vh = heads(self, &v, nkv, vhd, "v");
        if let Some(t) = self.rope_tables(att) {
            qh = self.rope(&qh, usize_of(nh), &t, att, true, &format!("{name}/qrope"));
            kh = self.rope(&kh, usize_of(nkv), &t, att, true, &format!("{name}/krope"));
        }
        let kh = self.expand_kv_heads(&kh, nkv, nh, &format!("{name}/k"));
        let vh = self.expand_kv_heads(&vh, nkv, nh, &format!("{name}/v"));
        let kh_t = self.transpose(&kh, &[0, 1, 3, 2], &format!("{name}/khT"));
        let probs = self.attention_probs(&qh, &kh_t, att);
        let sv = self.op("MatMul", &[&probs, &vh], &format!("{name}/sv"));
        let sv_t = self.transpose(&sv, &[0, 2, 1, 3], &format!("{name}/svT"));
        let attn = self.reshape(
            &sv_t,
            &[-1, i64_of(self.y_len), i64_of(self.x_len), i64_of(nh) * vhd],
            &format!("{name}/attnnhwc"),
        );
        let out = self.proj_mat_mul_nhwc(&attn, &att.out_proj);
        let masked = self.mask_nhwc(&out, &format!("{name}/out"));
        self.op("Add", &[input, &masked], name)
    }

    /// KataGo `buildTransformerAttentionBlock` (NCHW).
    fn attention_block(&mut self, input: &str, att: &TransformerAttentionDesc) -> String {
        let name = &att.name;
        let seq = i64_of(self.x_len * self.y_len);
        let (nh, nkv) = (att.num_heads, att.num_kv_heads);
        let (hd, vhd) = (i64_of(att.q_head_dim), i64_of(att.v_head_dim));
        let xn = self.transformer_rms_norm(input, &att.pre_ln, false);
        let q = self.mat_mul(&xn, &att.q_proj);
        let k = self.mat_mul(&xn, &att.k_proj);
        let v = self.mat_mul(&xn, &att.v_proj);
        let mut qh = self.reshape(&q, &[0, i64_of(nh), hd, seq], &format!("{name}/q"));
        let mut kh = self.reshape(&k, &[0, i64_of(nkv), hd, seq], &format!("{name}/k"));
        let vh = self.reshape(&v, &[0, i64_of(nkv), vhd, seq], &format!("{name}/v"));
        if let Some(t) = self.rope_tables(att) {
            qh = self.rope(&qh, usize_of(nh), &t, att, false, &format!("{name}/qrope"));
            kh = self.rope(&kh, usize_of(nkv), &t, att, false, &format!("{name}/krope"));
        }
        let kh = self.expand_kv_heads(&kh, nkv, nh, &format!("{name}/k"));
        let vh = self.expand_kv_heads(&vh, nkv, nh, &format!("{name}/v"));
        let q_t = self.transpose(&qh, &[0, 1, 3, 2], &format!("{name}/qT"));
        let probs = self.attention_probs(&q_t, &kh, att);
        let v_t = self.transpose(&vh, &[0, 1, 3, 2], &format!("{name}/vT"));
        let sv = self.op("MatMul", &[&probs, &v_t], &format!("{name}/sv"));
        let sv_t = self.transpose(&sv, &[0, 1, 3, 2], &format!("{name}/svT"));
        let attn = self.reshape(
            &sv_t,
            &[0, i64_of(nh) * vhd, i64_of(self.y_len), i64_of(self.x_len)],
            &format!("{name}/attnnchw"),
        );
        let out = self.mat_mul(&attn, &att.out_proj);
        let masked = self.mask(&out, &format!("{name}/out"));
        self.op("Add", &[input, &masked], name)
    }

    /// KataGo `buildBlockStack`: the stack keeps one layout throughout.
    pub(super) fn block_stack(
        &mut self,
        input: &str,
        blocks: &[Block],
        nhwc: bool,
    ) -> Result<String, ModelError> {
        let mut cur = input.to_owned();
        for block in blocks {
            cur = match block {
                Block::TransformerAttention(att) if nhwc => self.attention_block_nhwc(&cur, att),
                Block::TransformerAttention(att) => self.attention_block(&cur, att),
                Block::TransformerFfn(ffn) => self.ffn_block(&cur, ffn, nhwc)?,
                Block::Ordinary(rb) => self.residual_block(&cur, rb, nhwc),
                Block::GlobalPooling(gb) => self.gpool_block(&cur, gb, nhwc),
                Block::NestedBottleneck(nb) => self.nested_block(&cur, nb, nhwc)?,
            };
        }
        Ok(cur)
    }
}
