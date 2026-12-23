//! The net's layers on OpenCL, KataGo 1.19.0 `cpp/neuralnet/openclbackend.cpp` from
//! `ScratchBuffers` to `Buffers`; the transformer layers and the RMS norms are in
//! [`transformer`].

mod transformer;

use std::cell::RefCell;
use std::collections::HashMap;

use half::f16;

pub(crate) use self::transformer::TransformerAttentionKernelSet;
use self::transformer::{RmsNormLayer, TransformerAttentionBlock, TransformerFfnBlock};
use super::ComputeHandleInternal;
use super::ffi::{ClKernel, ClMem};
use super::helpers::{
    self, Local, Mem, WinogradShape, check_err, enqueue, power_of_2ify, round_up_to_multiple,
    round_up_to_multiple_int, set_args,
};
use crate::nn::backend::BackendError;
use crate::nn::desc::{
    Activation, ActivationLayerDesc, BatchNormLayerDesc, Block, ConvLayerDesc,
    GlobalPoolingResidualBlockDesc, MatBiasLayerDesc, MatMulLayerDesc, ModelDesc,
    NestedBottleneckResidualBlockDesc, PolicyHeadDesc, ResidualBlockDesc, SgfMetadataEncoderDesc,
    TrunkDesc, TrunkTip, ValueHeadDesc,
};
use crate::nn::tensor_limits;

type Result<T> = std::result::Result<T, BackendError>;

/// KataGo `checkBufferSize`.
fn check_buffer_size(batch_size: i32, nn_x_len: i32, nn_y_len: i32, channels: i32) -> Result<()> {
    if i64::from(batch_size) * i64::from(nn_x_len) * i64::from(nn_y_len) * i64::from(channels)
        >= 1 << 31
    {
        return Err(BackendError(
            "Batch size too large, resulting GPU buffers might exceed 2^31 entries which is not currently supported".to_owned(),
        ));
    }
    Ok(())
}

/// KataGo `checkedTotalElts`: the element-wise kernels index with 32-bit ints.
fn checked_total_elts(a: i32, b: i32, c: i32, what: &str) -> Result<i32> {
    let total = i64::from(a) * i64::from(b) * i64::from(c);
    if total > tensor_limits::MAX_ELEMENTS_INT32_INDEXED {
        return Err(BackendError(format!(
            "{what}: total element count {total} exceeds the 32-bit index limit used by this kernel"
        )));
    }
    Ok(total as i32)
}

/// The static `createReadOnlyBuffer` of `openclbackend.cpp`: halves when `use_fp16`.
fn create_read_only_buffer(
    h: &ComputeHandleInternal,
    data: &mut [f32],
    use_fp16: bool,
) -> Result<Mem> {
    if use_fp16 {
        let mut half: Vec<f16> = data.iter().map(|&x| f16::from_f32(x)).collect();
        helpers::create_read_only_buffer_half(h.cl_context, &mut half)
    } else {
        helpers::create_read_only_buffer(h.cl_context, data)
    }
}

/// The static `createReadWriteBuffer` of `openclbackend.cpp` for a count of elements.
fn create_read_write_buffer(
    h: &ComputeHandleInternal,
    num_elts: usize,
    use_fp16: bool,
) -> Result<Mem> {
    let elt_bytes = if use_fp16 {
        size_of::<f16>()
    } else {
        size_of::<f32>()
    };
    helpers::create_zeroed_buffer(h.cl_context, h.command_queue, num_elts * elt_bytes)
}

/// KataGo `addChannelBiases`.
fn add_channel_biases(
    h: &ComputeHandleInternal,
    src: ClMem,
    bias: ClMem,
    nc_size: i32,
    nn_xy_len: i32,
) -> Result<()> {
    let p = &h.tune_params.add_channel_biases_nchw;
    let xy_threads = (nn_xy_len as usize).div_ceil(p.XY_ELTS_PER_THREAD as usize);
    let nc_threads = (nc_size as usize).div_ceil(p.NC_ELTS_PER_THREAD as usize);
    let global = [round_up_to_multiple(xy_threads, 32), nc_threads];
    let local = [32, 1];
    let kernel = h.add_channel_biases_nchw.0;
    set_args!(kernel; src, bias, nc_size, nn_xy_len);
    check_err(
        enqueue(h.command_queue, kernel, &global, Some(&local), None),
        "AddChannelBiases",
    )
}

/// KataGo's static `addPointWise`.
fn add_point_wise(h: &ComputeHandleInternal, acc: ClMem, value: ClMem, total: i32) -> Result<()> {
    check_err(
        helpers::do_add_point_wise(
            h.add_point_wise.0,
            h.command_queue,
            &h.tune_params,
            acc,
            value,
            total,
            None,
        ),
        "AddPointWise",
    )
}

/// KataGo's static `performGPoolMask`.
#[expect(clippy::too_many_arguments, reason = "as KataGo's function")]
fn perform_gpool_mask(
    h: &ComputeHandleInternal,
    batch_size: i32,
    gpool_channels: i32,
    nn_xy_len: i32,
    gpool_conv_out: ClMem,
    gpool_concat: ClMem,
    mask: ClMem,
    mask_sum: ClMem,
) -> Result<()> {
    check_err(
        helpers::perform_gpool_mask(
            h.g_pool_channels_nchw_mask.0,
            h.command_queue,
            &h.tune_params,
            batch_size,
            gpool_channels,
            nn_xy_len,
            gpool_conv_out,
            gpool_concat,
            mask,
            mask_sum,
            None,
        ),
        "PerformGPoolMask",
    )
}

/// KataGo's static `performValueHeadPool`.
fn perform_value_head_pool(
    h: &ComputeHandleInternal,
    batch_size: i32,
    gpool_channels: i32,
    nn_xy_len: i32,
    gpool_conv_out: ClMem,
    gpool_concat: ClMem,
    mask_sum: ClMem,
) -> Result<()> {
    check_err(
        helpers::perform_value_head_pool(
            h.value_head_pool_channels_nchw.0,
            h.command_queue,
            &h.tune_params,
            batch_size,
            gpool_channels,
            nn_xy_len,
            gpool_conv_out,
            gpool_concat,
            mask_sum,
            None,
        ),
        "PerformVHPool",
    )
}

/// KataGo `ScratchBuffers`, with its `SimpleAllocator<cl_mem>`: buffers by size in bytes,
/// reused.
pub(crate) struct ScratchBuffers {
    batch_xy_float_bytes: usize,
    batch_float_bytes: usize,
    batch_xy_bytes: usize,
    batch_bytes: usize,
    cl_context: super::ffi::ClContext,
    /// The handle's, on which every use of the buffers is queued after they are filled.
    command_queue: super::ffi::ClCommandQueue,
    buffers: RefCell<HashMap<usize, Vec<Mem>>>,
}

// SAFETY: the buffers may be used from any thread (OpenCL 1.2 appendix A.2); the scratch
// belongs to one compute handle, which one thread holds at a time.
unsafe impl Send for ScratchBuffers {}

impl ScratchBuffers {
    /// KataGo `ScratchBuffers::ScratchBuffers`.
    pub(crate) fn new(h: &ComputeHandleInternal, max_batch_size: i32) -> Self {
        let padded = h.padded_nn_xy_len as usize;
        let batch = max_batch_size as usize;
        let elt = if h.using_fp16_storage {
            size_of::<f16>()
        } else {
            size_of::<f32>()
        };
        Self {
            batch_xy_float_bytes: batch * padded * size_of::<f32>(),
            batch_float_bytes: batch * size_of::<f32>(),
            batch_xy_bytes: batch * padded * elt,
            batch_bytes: batch * elt,
            cl_context: h.cl_context,
            command_queue: h.command_queue,
            buffers: RefCell::new(HashMap::new()),
        }
    }

    fn get_buf_size_xy(&self, channels: i32) -> usize {
        channels as usize * self.batch_xy_bytes
    }

    #[expect(dead_code, reason = "KataGo's, unused by KataGo's backend as well")]
    fn get_buf_size_xy_float(&self, channels: i32) -> usize {
        channels as usize * self.batch_xy_float_bytes
    }

    fn get_buf_size_float(&self, channels: i32) -> usize {
        channels as usize * self.batch_float_bytes
    }

    #[expect(dead_code, reason = "KataGo's, unused by KataGo's backend as well")]
    fn get_buf_size(&self, channels: i32) -> usize {
        channels as usize * self.batch_bytes
    }

    /// KataGo `SizedBuf<cl_mem>(allocator, size)`.
    fn take(&self, size: usize) -> Result<SizedBuf<'_>> {
        let reused = self.buffers.borrow_mut().get_mut(&size).and_then(Vec::pop);
        let buf = match reused {
            Some(b) => b,
            None => helpers::create_zeroed_buffer(self.cl_context, self.command_queue, size)?,
        };
        Ok(SizedBuf {
            size,
            buf: Some(buf),
            scratch: self,
        })
    }
}

/// KataGo `SizedBuf<cl_mem>`: a scratch buffer, given back when dropped.
struct SizedBuf<'a> {
    size: usize,
    buf: Option<Mem>,
    scratch: &'a ScratchBuffers,
}

impl SizedBuf<'_> {
    fn buf(&self) -> ClMem {
        self.buf.as_ref().map_or(std::ptr::null_mut(), |m| m.0)
    }
}

impl Drop for SizedBuf<'_> {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            self.scratch
                .buffers
                .borrow_mut()
                .entry(self.size)
                .or_default()
                .push(buf);
        }
    }
}

/// KataGo `ConvWorkspaceEltsNeeded`.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ConvWorkspaceEltsNeeded {
    size1: usize,
    size2: usize,
}

impl ConvWorkspaceEltsNeeded {
    fn get_max(a: Self, b: Self) -> Self {
        Self {
            size1: a.size1.max(b.size1),
            size2: a.size2.max(b.size2),
        }
    }
}

/// KataGo `BatchNormLayer`, with its activation.
pub(crate) struct BatchNormLayer {
    num_channels: i32,
    activation: Activation,
    padded_nn_xy_len: i32,
    merged_scale_buf: Mem,
    merged_bias_buf: Mem,
    global_sizes: [usize; 2],
}

impl BatchNormLayer {
    fn new(
        h: &ComputeHandleInternal,
        desc: &BatchNormLayerDesc,
        act: &ActivationLayerDesc,
        use_fp16: bool,
    ) -> Result<Self> {
        let n = desc.num_channels as usize;
        assert_eq!(desc.merged_scale.len(), n);
        assert_eq!(desc.merged_bias.len(), n);
        let mut merged_scale = desc.merged_scale.clone();
        let mut merged_bias = desc.merged_bias.clone();
        Ok(Self {
            num_channels: desc.num_channels,
            activation: act.activation,
            padded_nn_xy_len: h.padded_nn_xy_len,
            merged_scale_buf: create_read_only_buffer(h, &mut merged_scale, use_fp16)?,
            merged_bias_buf: create_read_only_buffer(h, &mut merged_bias, use_fp16)?,
            global_sizes: [power_of_2ify(h.padded_nn_xy_len as usize), power_of_2ify(n)],
        })
    }

    fn apply(
        &self,
        h: &ComputeHandleInternal,
        batch_size: i32,
        input: ClMem,
        output: ClMem,
        mask: ClMem,
    ) -> Result<()> {
        let kernel = match self.activation {
            Activation::Identity => h.scale_bias_mask.0,
            Activation::Relu => h.scale_bias_mask_relu.0,
            Activation::Mish => h.scale_bias_mask_mish.0,
            Activation::MishScale8 => h.scale_bias_mask_mish_scale8.0,
            Activation::Silu => h.scale_bias_mask_silu.0,
        };
        set_args!(kernel;
            input, output, self.merged_scale_buf, self.merged_bias_buf, mask, batch_size,
            self.num_channels, self.padded_nn_xy_len);
        // TODO in KataGo: actually pick the local sizes with tuning?
        check_err(
            enqueue(h.command_queue, kernel, &self.global_sizes, None, None),
            "BatchNorm",
        )
    }
}

/// The largest Winograd tile, KataGo `maxTileXSize` and `maxTileYSize`.
const MAX_TILE_SIZE: usize = 6;

/// KataGo's `transform3x3_4` lambda on `a[0..4]`.
fn transform3x3_4(a: &mut [f32]) {
    let (z0, z1, z2) = (a[0], a[1], a[2]);
    a[0] = z0;
    a[1] = 0.5 * (z0 + z1 + z2);
    a[2] = 0.5 * (z0 - z1 + z2);
    a[3] = z2;
}

/// KataGo's `transform3x3_6` lambda on `a[0..6]`.
fn transform3x3_6(a: &mut [f32]) {
    let (z0, z1, z2) = (a[0], a[1], a[2]);
    let (d0, d1, d2) = (f64::from(z0), f64::from(z1), f64::from(z2));
    a[0] = 0.25 * z0;
    a[1] = ((1.0 / 6.0) * (-d0 - d1 - d2)) as f32;
    a[2] = ((1.0 / 6.0) * (-d0 + d1 - d2)) as f32;
    a[3] = ((1.0 / 24.0) * (d0 + 2.0 * d1 + 4.0 * d2)) as f32;
    a[4] = ((1.0 / 24.0) * (d0 - 2.0 * d1 + 4.0 * d2)) as f32;
    a[5] = z2;
}

/// KataGo's `transform5x5_6` lambda on `a[0..6]`.
fn transform5x5_6(a: &mut [f32]) {
    let z: [f64; 5] = std::array::from_fn(|i| f64::from(a[i]));
    let z0 = a[0];
    let z4 = a[4];
    a[0] = 0.25 * z0;
    a[1] = ((1.0 / 6.0) * (-z[0] - z[1] - z[2] - z[3] - z[4])) as f32;
    a[2] = ((1.0 / 6.0) * (-z[0] + z[1] - z[2] + z[3] - z[4])) as f32;
    a[3] = ((1.0 / 24.0) * (z[0] + 2.0 * z[1] + 4.0 * z[2] + 8.0 * z[3] + 16.0 * z[4])) as f32;
    a[4] = ((1.0 / 24.0) * (z[0] - 2.0 * z[1] + 4.0 * z[2] - 8.0 * z[3] + 16.0 * z[4])) as f32;
    a[5] = z4;
}

/// KataGo `ConvLayer`, a convolution with zero-padding.
pub(crate) struct ConvLayer {
    conv_y_size: i32,
    conv_x_size: i32,
    conv_y_radius: i32,
    conv_x_radius: i32,
    in_channels: i32,
    out_channels: i32,
    nn_x_len: i32,
    nn_y_len: i32,
    padded_nn_xy_len: i32,
    /// For 1x1 convs
    using_hgemm_wmma_nhcw: bool,
    num_tiles_x: i32,
    num_tiles_y: i32,
    in_tile_xy_size: i32,
    filter: Mem,
}

impl ConvLayer {
    fn new(h: &ComputeHandleInternal, desc: &ConvLayerDesc, use_fp16: bool) -> Result<Self> {
        let (cx, cy) = (desc.conv_x_size, desc.conv_y_size);
        let (ic, oc) = (desc.in_channels, desc.out_channels);
        assert!(cx % 2 == 1 && cy % 2 == 1);
        if desc.dilation_x != 1 || desc.dilation_y != 1 {
            return Err(BackendError(
                "OpenCL backend: Encountered convolution dilation factors other than 1, not supported".to_owned(),
            ));
        }
        let mut layer = Self {
            conv_y_size: cy,
            conv_x_size: cx,
            conv_y_radius: cy / 2,
            conv_x_radius: cx / 2,
            in_channels: ic,
            out_channels: oc,
            nn_x_len: h.nn_x_len,
            nn_y_len: h.nn_y_len,
            padded_nn_xy_len: h.padded_nn_xy_len,
            using_hgemm_wmma_nhcw: false,
            num_tiles_x: 0,
            num_tiles_y: 0,
            in_tile_xy_size: 0,
            filter: helpers::Mem(std::ptr::null_mut()),
        };
        let (ic_u, oc_u) = (ic as usize, oc as usize);
        if cx == 1 && cy == 1 {
            // ic,oc
            let mut trans_weights = vec![0.0f32; ic_u * oc_u];
            for o in 0..oc_u {
                for i in 0..ic_u {
                    trans_weights[i * oc_u + o] = desc.weights[o * ic_u + i];
                }
            }
            layer.filter = create_read_only_buffer(h, &mut trans_weights, use_fp16)?;
            if h.using_fp16_tensor_cores_for_1x1 {
                let d = h.get_hgemm_wmma_nchw_required_c_divisor();
                if ic % d == 0 && oc % d == 0 {
                    layer.using_hgemm_wmma_nhcw = true;
                }
            }
        } else if (cx == 3 && cy == 3) || (cx == 5 && cy == 5) {
            layer.filter = layer.winograd_filter(h, desc, use_fp16)?;
        } else {
            let mut weights = desc.weights.clone();
            layer.filter = create_read_only_buffer(h, &mut weights, use_fp16)?;
        }
        Ok(layer)
    }

    /// The Winograd-transformed filter, `[INTILE_YSIZE][INTILE_XSIZE][ic][oc]`, padded.
    fn winograd_filter(
        &mut self,
        h: &ComputeHandleInternal,
        desc: &ConvLayerDesc,
        use_fp16: bool,
    ) -> Result<Mem> {
        let (cx, cy) = (self.conv_x_size, self.conv_y_size);
        let t = &h.tune_params;
        let (in_tile_x, in_tile_y, out_tile_x, out_tile_y) = if cx == 3 {
            (
                t.conv3x3.INTILE_XSIZE,
                t.conv3x3.INTILE_YSIZE,
                t.conv3x3.OUTTILE_XSIZE,
                t.conv3x3.OUTTILE_YSIZE,
            )
        } else {
            (
                t.conv5x5.INTILE_XSIZE,
                t.conv5x5.INTILE_YSIZE,
                t.conv5x5.OUTTILE_XSIZE,
                t.conv5x5.OUTTILE_YSIZE,
            )
        };
        let (ic, oc) = (self.in_channels as usize, self.out_channels as usize);
        let oc_padded =
            round_up_to_multiple_int(oc, h.get_xgemm_n_padding_mult() as usize) as usize;
        let ic_padded =
            round_up_to_multiple_int(ic, h.get_xgemm_k_padding_mult() as usize) as usize;
        self.num_tiles_x = (self.nn_x_len + out_tile_x - 1) / out_tile_x;
        self.num_tiles_y = (self.nn_y_len + out_tile_y - 1) / out_tile_y;
        self.in_tile_xy_size = in_tile_x * in_tile_y;
        if cx == 3 {
            assert!((in_tile_x == 4 && out_tile_x == 2) || (in_tile_x == 6 && out_tile_x == 4));
        } else {
            assert!(in_tile_y == 6 && out_tile_y == 2);
        }
        let (itx, ity) = (in_tile_x as usize, in_tile_y as usize);
        let (ksx, ksy) = (cx as usize, cy as usize);
        let mut trans_weights = vec![0.0f32; itx * ity * ic_padded * oc_padded];
        for o in 0..oc_padded {
            for i in 0..ic_padded {
                let mut tmp = [[0.0f32; MAX_TILE_SIZE]; MAX_TILE_SIZE];
                if o < oc && i < ic {
                    for (sub_y, row) in tmp.iter_mut().enumerate().take(ksy) {
                        for (sub_x, v) in row.iter_mut().enumerate().take(ksx) {
                            *v = desc.weights[((o * ic + i) * ksy + sub_y) * ksx + sub_x];
                        }
                    }
                }
                let row_transform: fn(&mut [f32]) = match (cx, in_tile_x) {
                    (3, 4) => transform3x3_4,
                    (3, 6) => transform3x3_6,
                    _ => transform5x5_6,
                };
                for row in tmp.iter_mut().take(ksy) {
                    row_transform(row);
                }
                let col_transform: fn(&mut [f32]) = match (cy, in_tile_y) {
                    (3, 4) => transform3x3_4,
                    (3, 6) => transform3x3_6,
                    _ => transform5x5_6,
                };
                for sub_x in 0..itx {
                    let mut col: [f32; MAX_TILE_SIZE] = std::array::from_fn(|y| tmp[y][sub_x]);
                    col_transform(&mut col);
                    for (y, v) in col.iter().enumerate() {
                        tmp[y][sub_x] = *v;
                    }
                }
                for (sub_y, row) in tmp.iter().enumerate().take(ity) {
                    for (sub_x, &v) in row.iter().enumerate().take(itx) {
                        trans_weights[((sub_y * itx + sub_x) * ic_padded + i) * oc_padded + o] = v;
                    }
                }
            }
        }
        create_read_only_buffer(h, &mut trans_weights, use_fp16)
    }

    /// KataGo `requiredConvWorkspaceElts`: the Winograd workspace for 3x3/5x5 convolutions.
    fn required_conv_workspace_elts(
        &self,
        h: &ComputeHandleInternal,
        max_batch_size: usize,
    ) -> ConvWorkspaceEltsNeeded {
        let num_tiles_total_padded = round_up_to_multiple_int(
            max_batch_size * (self.num_tiles_x * self.num_tiles_y) as usize,
            h.get_xgemm_m_padding_mult() as usize,
        ) as usize;
        let oc_padded = round_up_to_multiple_int(
            self.out_channels as usize,
            h.get_xgemm_n_padding_mult() as usize,
        ) as usize;
        let ic_padded = round_up_to_multiple_int(
            self.in_channels as usize,
            h.get_xgemm_k_padding_mult() as usize,
        ) as usize;
        let tile = self.in_tile_xy_size as usize;
        ConvWorkspaceEltsNeeded {
            size1: num_tiles_total_padded * ic_padded * tile,
            size2: num_tiles_total_padded * oc_padded * tile,
        }
    }

    fn winograd_shape(&self, h: &ComputeHandleInternal, batch_size: i32) -> WinogradShape {
        WinogradShape {
            nn_x_len: self.nn_x_len,
            nn_y_len: self.nn_y_len,
            xy_stride: self.padded_nn_xy_len,
            batch_size,
            num_tiles_x: self.num_tiles_x,
            num_tiles_y: self.num_tiles_y,
            batch_num_tiles_pad_multiple: h.get_xgemm_m_padding_mult(), // M in gemm
            conv_size: self.conv_x_size,
        }
    }

    fn is_winograd(&self) -> bool {
        (self.conv_x_size == 3 && self.conv_y_size == 3)
            || (self.conv_x_size == 5 && self.conv_y_size == 5)
    }

    fn apply(
        &self,
        h: &ComputeHandleInternal,
        batch_size: i32,
        input: ClMem,
        output: ClMem,
        conv_workspace: ClMem,
        conv_workspace2: ClMem,
    ) -> Result<()> {
        if self.conv_x_size == 1 && self.conv_y_size == 1 {
            self.apply_1x1(h, batch_size, input, output)
        } else if self.is_winograd() {
            let s = self.winograd_shape(h, batch_size);
            let transform = if self.conv_x_size == 3 {
                h.winograd_conv3x3_transform.0
            } else {
                h.winograd_conv5x5_transform.0
            };
            check_err(
                helpers::do_winograd_transform(
                    transform,
                    h.command_queue,
                    &h.tune_params,
                    input,
                    conv_workspace,
                    s,
                    self.in_channels,
                    h.get_xgemm_k_padding_mult(), // K in gemm
                    None,
                ),
                "TRANSFORM",
            )?;
            self.winograd_gemm_and_untransform(
                h,
                batch_size,
                output,
                conv_workspace,
                conv_workspace2,
            )
        } else {
            self.apply_direct(h, batch_size, input, output)
        }
    }

    fn apply_1x1(
        &self,
        h: &ComputeHandleInternal,
        batch_size: i32,
        input: ClMem,
        output: ClMem,
    ) -> Result<()> {
        if self.using_hgemm_wmma_nhcw {
            // Input is already padded to paddedNNXYLen which satisfies WMMA alignment
            let kernel = h
                .hgemm_wmma_nchw
                .as_ref()
                .map_or(std::ptr::null_mut(), |k| k.0);
            return check_err(
                helpers::do_hgemm_wmma_nchw_icoc(
                    kernel,
                    h.command_queue,
                    &h.tune_params,
                    batch_size,
                    self.in_channels,
                    self.padded_nn_xy_len,
                    self.out_channels,
                    input,
                    self.filter.0,
                    output,
                    None,
                ),
                "HGEMM1x1",
            );
        }
        let filter_stride = 0; // Reuse same filter for all matrices in batch
        let input_stride = self.padded_nn_xy_len * self.in_channels;
        let output_stride = self.padded_nn_xy_len * self.out_channels;
        check_err(
            helpers::do_strided_batched_xgemm_direct_km_kn_nm(
                h.xgemm_direct_strided_batched_nn.0,
                h.command_queue,
                &h.tune_params,
                self.padded_nn_xy_len,
                self.out_channels,
                self.in_channels,
                input_stride,
                filter_stride,
                output_stride,
                input,
                self.filter.0,
                output,
                batch_size,
                None,
            ),
            "MATMULCONV1x1",
        )
    }

    /// The Winograd matrix multiply and untransform, shared by `apply` and `applyWithBNAct`.
    fn winograd_gemm_and_untransform(
        &self,
        h: &ComputeHandleInternal,
        batch_size: i32,
        output: ClMem,
        conv_workspace: ClMem,
        conv_workspace2: ClMem,
    ) -> Result<()> {
        let num_tiles_total_padded = round_up_to_multiple_int(
            (batch_size * self.num_tiles_x * self.num_tiles_y) as usize,
            h.get_xgemm_m_padding_mult() as usize,
        );
        let oc_padded = round_up_to_multiple_int(
            self.out_channels as usize,
            h.get_xgemm_n_padding_mult() as usize,
        );
        let ic_padded = round_up_to_multiple_int(
            self.in_channels as usize,
            h.get_xgemm_k_padding_mult() as usize,
        );
        let err = if h.using_fp16_tensor_cores {
            helpers::do_batched_hgemm_wmma_km_kn_nm(
                h.xgemm_batched_nn.0,
                h.command_queue,
                &h.tune_params,
                num_tiles_total_padded,
                oc_padded,
                ic_padded,
                conv_workspace,
                self.filter.0,
                conv_workspace2,
                self.in_tile_xy_size,
                None,
            )
        } else {
            helpers::do_batched_xgemm_km_kn_nm(
                h.xgemm_batched_nn.0,
                h.command_queue,
                if h.using_fp16_compute {
                    &h.tune_params.x_gemm16
                } else {
                    &h.tune_params.x_gemm
                },
                num_tiles_total_padded,
                oc_padded,
                ic_padded,
                conv_workspace,
                self.filter.0,
                conv_workspace2,
                self.in_tile_xy_size,
                None,
            )
        };
        check_err(err, "MATMULCONV")?;
        let untransform = if self.conv_x_size == 3 {
            h.winograd_conv3x3_untransform.0
        } else {
            h.winograd_conv5x5_untransform.0
        };
        check_err(
            helpers::do_winograd_untransform(
                untransform,
                h.command_queue,
                &h.tune_params,
                conv_workspace2,
                output,
                self.winograd_shape(h, batch_size),
                self.out_channels,
                h.get_xgemm_n_padding_mult(), // N in gemm
                None,
            ),
            "UNTRANSFORM",
        )
    }

    /// The direct convolution for sizes other than 1x1, 3x3 and 5x5.
    fn apply_direct(
        &self,
        h: &ComputeHandleInternal,
        batch_size: i32,
        input: ClMem,
        output: ClMem,
    ) -> Result<()> {
        // TODO in KataGo: throw this all away and just use winograd entirely
        const TILE_XSIZE: usize = 32;
        const TILE_YSIZE: usize = 4;
        const TILE_CHANNELS: usize = 4;
        let input_tile_x_size = TILE_XSIZE + 2 * self.conv_x_radius as usize;
        let input_tile_y_size = TILE_YSIZE + 2 * self.conv_y_radius as usize;
        let kernel = h.conv2d_nchw.0;
        set_args!(kernel;
            input, self.filter.0, output,
            Local(size_of::<f32>() * TILE_CHANNELS * input_tile_x_size * input_tile_y_size),
            Local(size_of::<f32>() * TILE_XSIZE * TILE_YSIZE),
            batch_size, self.nn_x_len, self.nn_y_len, self.out_channels, self.in_channels,
            self.conv_x_radius, self.conv_y_radius, self.padded_nn_xy_len);
        let local = [TILE_XSIZE, TILE_YSIZE, 1];
        let global = [
            round_up_to_multiple(self.nn_x_len as usize, TILE_XSIZE),
            round_up_to_multiple(self.nn_y_len as usize, TILE_YSIZE),
            self.out_channels as usize,
        ];
        check_err(
            enqueue(h.command_queue, kernel, &global, Some(&local), None),
            "CONV",
        )
    }

    /// KataGo `applyWithBNAct`: the batch norm and activation fused into the Winograd
    /// transform.
    #[expect(clippy::too_many_arguments, reason = "as KataGo's function")]
    fn apply_with_bn_act(
        &self,
        h: &ComputeHandleInternal,
        bn: &BatchNormLayer,
        batch_size: i32,
        input: ClMem,
        output: ClMem,
        mask: ClMem,
        conv_workspace: ClMem,
        conv_workspace2: ClMem,
    ) -> Result<()> {
        if !self.is_winograd() {
            return Err(BackendError(
                "Attempted ConvLayer::applyWithBNAct on non-3x3 or non-5x5 conv, implementation dues not currently support this".to_owned(),
            ));
        }
        let three = self.conv_x_size == 3;
        let kernel = match (three, bn.activation) {
            (true, Activation::Relu) => h.winograd_conv3x3_bn_relu_transform.0,
            (true, Activation::Mish) => h.winograd_conv3x3_bn_mish_transform.0,
            (true, Activation::Silu) => h.winograd_conv3x3_bn_silu_transform.0,
            (true, Activation::MishScale8) => h.winograd_conv3x3_bn_mish_scale8_transform.0,
            (false, Activation::Relu) => h.winograd_conv5x5_bn_relu_transform.0,
            (false, Activation::Mish) => h.winograd_conv5x5_bn_mish_transform.0,
            (false, Activation::Silu) => h.winograd_conv5x5_bn_silu_transform.0,
            (false, Activation::MishScale8) => h.winograd_conv5x5_bn_mish_scale8_transform.0,
            (_, a) => {
                return Err(BackendError(format!(
                    "ConvLayer::applyWithBNAct: Unsupported activation for {} conv: {a:?}",
                    if three { "3x3" } else { "5x5" }
                )));
            }
        };
        check_err(
            helpers::do_winograd_transform_with_bn_act(
                kernel,
                h.command_queue,
                &h.tune_params,
                input,
                conv_workspace,
                bn.merged_scale_buf.0,
                bn.merged_bias_buf.0,
                mask,
                self.winograd_shape(h, batch_size),
                self.in_channels,
                h.get_xgemm_k_padding_mult(), // K in gemm
                None,
            ),
            "TRANSFORMBNACT",
        )?;
        self.winograd_gemm_and_untransform(h, batch_size, output, conv_workspace, conv_workspace2)
    }
}

/// KataGo `MatMulLayer`. See KataGo's FP16 conventions: never in fp16.
pub(crate) struct MatMulLayer {
    in_channels: i32,
    out_channels: i32,
    mat_buf: Option<Mem>,
}

impl MatMulLayer {
    fn new(h: &ComputeHandleInternal, desc: &MatMulLayerDesc) -> Result<Self> {
        let (ic, oc) = (desc.in_channels as usize, desc.out_channels as usize);
        let mat_buf = if ic > 0 && oc > 0 {
            assert_eq!(desc.weights.len(), ic * oc);
            // Transpose weights, we implemented the opencl kernel to expect oc,ic
            let mut weights = vec![0.0f32; ic * oc];
            for o in 0..oc {
                for i in 0..ic {
                    weights[o * ic + i] = desc.weights[i * oc + o];
                }
            }
            Some(create_read_only_buffer(h, &mut weights, false)?)
        } else {
            None
        };
        Ok(Self {
            in_channels: desc.in_channels,
            out_channels: desc.out_channels,
            mat_buf,
        })
    }

    fn apply(
        &self,
        h: &ComputeHandleInternal,
        batch_size: i32,
        input: ClMem,
        output: ClMem,
    ) -> Result<()> {
        let mat = self.mat_buf.as_ref().map_or(std::ptr::null_mut(), |m| m.0);
        check_err(
            helpers::do_batched_xgemm_direct_mk_nk_mn(
                h.xgemm_direct_batched_tt_always_fp32.0,
                h.command_queue,
                &h.tune_params,
                batch_size,
                self.out_channels,
                self.in_channels,
                input,
                mat,
                output,
                1,
                None,
            ),
            "MATMUL",
        )
    }
}

/// KataGo `MatBiasLayer`, with its activation. Never in fp16.
pub(crate) struct MatBiasLayer {
    num_channels: i32,
    activation: Activation,
    bias_buf: Option<Mem>,
}

impl MatBiasLayer {
    fn new(
        h: &ComputeHandleInternal,
        desc: &MatBiasLayerDesc,
        activation: Activation,
    ) -> Result<Self> {
        let bias_buf = if desc.num_channels > 0 {
            assert_eq!(desc.weights.len(), desc.num_channels as usize);
            let mut weights = desc.weights.clone();
            Some(create_read_only_buffer(h, &mut weights, false)?)
        } else {
            None
        };
        Ok(Self {
            num_channels: desc.num_channels,
            activation,
            bias_buf,
        })
    }

    fn apply(&self, h: &ComputeHandleInternal, batch_size: i32, input: ClMem) -> Result<()> {
        let kernel: ClKernel = match self.activation {
            Activation::Identity => h.add_c_biases_nc.0,
            Activation::Relu => h.add_c_biases_nc_relu.0,
            Activation::Mish => h.add_c_biases_nc_mish.0,
            Activation::MishScale8 => h.add_c_biases_nc_mish_scale8.0,
            Activation::Silu => h.add_c_biases_nc_silu.0,
        };
        let bias = self.bias_buf.as_ref().map_or(std::ptr::null_mut(), |m| m.0);
        set_args!(kernel; input, bias, batch_size, self.num_channels);
        let global = [
            power_of_2ify(self.num_channels as usize),
            power_of_2ify(batch_size as usize),
        ];
        check_err(
            enqueue(h.command_queue, kernel, &global, None, None),
            "MatBias",
        )
    }
}

/// KataGo `NormActConv`.
struct NormActConv {
    norm: BatchNormLayer,
    conv: ConvLayer,
}

impl NormActConv {
    fn new(
        h: &ComputeHandleInternal,
        norm: &BatchNormLayerDesc,
        act: &ActivationLayerDesc,
        conv: &ConvLayerDesc,
        use_fp16: bool,
    ) -> Result<Self> {
        let norm = BatchNormLayer::new(h, norm, act, use_fp16)?;
        let conv = ConvLayer::new(h, conv, use_fp16)?;
        assert_eq!(norm.num_channels, conv.in_channels);
        Ok(Self { norm, conv })
    }

    fn required_conv_workspace_elts(
        &self,
        h: &ComputeHandleInternal,
        max_batch_size: usize,
    ) -> ConvWorkspaceEltsNeeded {
        self.conv.required_conv_workspace_elts(h, max_batch_size)
    }

    /// `input_scratch_or_input` may be `input`, if it is okay to mutate input.
    #[expect(clippy::too_many_arguments, reason = "as KataGo's function")]
    fn apply(
        &self,
        h: &ComputeHandleInternal,
        batch_size: i32,
        input: ClMem,
        input_scratch_or_input: ClMem,
        output: ClMem,
        mask: ClMem,
        ws: (ClMem, ClMem),
    ) -> Result<()> {
        if self.conv.is_winograd() {
            self.conv
                .apply_with_bn_act(h, &self.norm, batch_size, input, output, mask, ws.0, ws.1)
        } else {
            self.norm
                .apply(h, batch_size, input, input_scratch_or_input, mask)?;
            self.conv
                .apply(h, batch_size, input_scratch_or_input, output, ws.0, ws.1)
        }
    }
}

/// KataGo `ResidualBlock`.
struct ResidualBlock {
    norm_act_conv1: NormActConv,
    norm_act_conv2: NormActConv,
}

/// KataGo `GlobalPoolingResidualBlock`.
struct GlobalPoolingResidualBlock {
    pre_bn: BatchNormLayer,
    regular_conv: ConvLayer,
    gpool_conv: ConvLayer,
    gpool_bn: BatchNormLayer,
    gpool_to_bias_mul: MatMulLayer,
    norm_act_conv2: NormActConv,
    regular_channels: i32,
    gpool_channels: i32,
}

/// KataGo `NestedBottleneckResidualBlock`.
struct NestedBottleneckResidualBlock {
    norm_act_conv1: NormActConv,
    blocks: BlockStack,
    norm_act_conv2: NormActConv,
}

/// A block of the trunk, KataGo's `(kind, block)` pairs in `BlockStack`.
enum ResidualBlockKind {
    Ordinary(ResidualBlock),
    GlobalPooling(GlobalPoolingResidualBlock),
    NestedBottleneck(NestedBottleneckResidualBlock),
    TransformerAttention(TransformerAttentionBlock),
    TransformerFfn(TransformerFfnBlock),
}

/// KataGo `BlockStack`.
struct BlockStack {
    blocks: Vec<ResidualBlockKind>,
}

/// The buffers a block runs on.
#[derive(Clone, Copy)]
struct BlockBufs {
    trunk: ClMem,
    trunk_scratch: ClMem,
    mask: ClMem,
    mask_sum: ClMem,
    ws: (ClMem, ClMem),
}

impl BlockStack {
    /// KataGo `BlockStack::BlockStack`.
    fn new(h: &ComputeHandleInternal, desc_blocks: &[Block], use_fp16: bool) -> Result<Self> {
        let mut blocks = Vec::with_capacity(desc_blocks.len());
        for block in desc_blocks {
            blocks.push(match block {
                Block::Ordinary(d) => ResidualBlockKind::Ordinary(Self::ordinary(h, d, use_fp16)?),
                Block::GlobalPooling(d) => {
                    ResidualBlockKind::GlobalPooling(Self::global_pooling(h, d, use_fp16)?)
                }
                Block::NestedBottleneck(d) => {
                    ResidualBlockKind::NestedBottleneck(Self::nested(h, d, use_fp16)?)
                }
                Block::TransformerAttention(d) => {
                    ResidualBlockKind::TransformerAttention(TransformerAttentionBlock::new(h, d)?)
                }
                Block::TransformerFfn(d) => {
                    ResidualBlockKind::TransformerFfn(TransformerFfnBlock::new(h, d)?)
                }
            });
        }
        Ok(Self { blocks })
    }

    fn ordinary(
        h: &ComputeHandleInternal,
        d: &ResidualBlockDesc,
        use_fp16: bool,
    ) -> Result<ResidualBlock> {
        Ok(ResidualBlock {
            norm_act_conv1: NormActConv::new(
                h,
                &d.pre_bn,
                &d.pre_activation,
                &d.regular_conv,
                use_fp16,
            )?,
            norm_act_conv2: NormActConv::new(
                h,
                &d.mid_bn,
                &d.mid_activation,
                &d.final_conv,
                use_fp16,
            )?,
        })
    }

    fn global_pooling(
        h: &ComputeHandleInternal,
        d: &GlobalPoolingResidualBlockDesc,
        use_fp16: bool,
    ) -> Result<GlobalPoolingResidualBlock> {
        Ok(GlobalPoolingResidualBlock {
            pre_bn: BatchNormLayer::new(h, &d.pre_bn, &d.pre_activation, use_fp16)?,
            regular_conv: ConvLayer::new(h, &d.regular_conv, use_fp16)?,
            gpool_conv: ConvLayer::new(h, &d.gpool_conv, use_fp16)?,
            gpool_bn: BatchNormLayer::new(h, &d.gpool_bn, &d.gpool_activation, use_fp16)?,
            gpool_to_bias_mul: MatMulLayer::new(h, &d.gpool_to_bias_mul)?,
            norm_act_conv2: NormActConv::new(
                h,
                &d.mid_bn,
                &d.mid_activation,
                &d.final_conv,
                use_fp16,
            )?,
            regular_channels: d.regular_conv.out_channels,
            gpool_channels: d.gpool_conv.out_channels,
        })
    }

    fn nested(
        h: &ComputeHandleInternal,
        d: &NestedBottleneckResidualBlockDesc,
        use_fp16: bool,
    ) -> Result<NestedBottleneckResidualBlock> {
        Ok(NestedBottleneckResidualBlock {
            norm_act_conv1: NormActConv::new(
                h,
                &d.pre_bn,
                &d.pre_activation,
                &d.pre_conv,
                use_fp16,
            )?,
            blocks: Self::new(h, &d.blocks, use_fp16)?,
            norm_act_conv2: NormActConv::new(
                h,
                &d.post_bn,
                &d.post_activation,
                &d.post_conv,
                use_fp16,
            )?,
        })
    }

    /// KataGo `BlockStack::requiredConvWorkspaceElts`.
    fn required_conv_workspace_elts(
        &self,
        h: &ComputeHandleInternal,
        max_batch_size: usize,
    ) -> ConvWorkspaceEltsNeeded {
        let m = ConvWorkspaceEltsNeeded::get_max;
        self.blocks
            .iter()
            .fold(ConvWorkspaceEltsNeeded::default(), |acc, b| {
                let e = match b {
                    ResidualBlockKind::Ordinary(r) => m(
                        r.norm_act_conv1
                            .required_conv_workspace_elts(h, max_batch_size),
                        r.norm_act_conv2
                            .required_conv_workspace_elts(h, max_batch_size),
                    ),
                    ResidualBlockKind::GlobalPooling(g) => m(
                        m(
                            g.regular_conv
                                .required_conv_workspace_elts(h, max_batch_size),
                            g.gpool_conv.required_conv_workspace_elts(h, max_batch_size),
                        ),
                        g.norm_act_conv2
                            .required_conv_workspace_elts(h, max_batch_size),
                    ),
                    ResidualBlockKind::NestedBottleneck(n) => m(
                        n.norm_act_conv1
                            .required_conv_workspace_elts(h, max_batch_size),
                        m(
                            n.blocks.required_conv_workspace_elts(h, max_batch_size),
                            n.norm_act_conv2
                                .required_conv_workspace_elts(h, max_batch_size),
                        ),
                    ),
                    // The projections read the pre-padded input and need no workspace.
                    ResidualBlockKind::TransformerAttention(_)
                    | ResidualBlockKind::TransformerFfn(_) => ConvWorkspaceEltsNeeded::default(),
                };
                m(acc, e)
            })
    }

    /// KataGo `BlockStack::apply`.
    fn apply(
        &self,
        h: &ComputeHandleInternal,
        scratch: &ScratchBuffers,
        batch_size: i32,
        b: BlockBufs,
    ) -> Result<()> {
        for block in &self.blocks {
            match block {
                ResidualBlockKind::Ordinary(r) => r.apply(h, scratch, batch_size, b)?,
                ResidualBlockKind::GlobalPooling(g) => g.apply(h, scratch, batch_size, b)?,
                ResidualBlockKind::NestedBottleneck(n) => n.apply(h, scratch, batch_size, b)?,
                ResidualBlockKind::TransformerAttention(a) => a.apply(h, scratch, batch_size, b)?,
                ResidualBlockKind::TransformerFfn(f) => f.apply(h, scratch, batch_size, b)?,
            }
        }
        Ok(())
    }
}

impl ResidualBlock {
    /// KataGo `ResidualBlock::apply`.
    fn apply(
        &self,
        h: &ComputeHandleInternal,
        scratch: &ScratchBuffers,
        batch_size: i32,
        b: BlockBufs,
    ) -> Result<()> {
        let mid = scratch.take(scratch.get_buf_size_xy(self.norm_act_conv1.conv.out_channels))?;
        self.norm_act_conv1.apply(
            h,
            batch_size,
            b.trunk,
            b.trunk_scratch,
            mid.buf(),
            b.mask,
            b.ws,
        )?;
        self.norm_act_conv2.apply(
            h,
            batch_size,
            mid.buf(),
            mid.buf(),
            b.trunk_scratch,
            b.mask,
            b.ws,
        )?;
        let total = checked_total_elts(
            batch_size,
            self.norm_act_conv2.conv.out_channels,
            h.padded_nn_xy_len,
            "OpenCL addPointWise",
        )?;
        add_point_wise(h, b.trunk, b.trunk_scratch, total)
    }
}

impl GlobalPoolingResidualBlock {
    /// KataGo `GlobalPoolingResidualBlock::apply`.
    fn apply(
        &self,
        h: &ComputeHandleInternal,
        scratch: &ScratchBuffers,
        batch_size: i32,
        b: BlockBufs,
    ) -> Result<()> {
        let regular_out = scratch.take(scratch.get_buf_size_xy(self.regular_channels))?;
        let gpool_out = scratch.take(scratch.get_buf_size_xy(self.gpool_channels))?;
        let gpool_concat = scratch.take(scratch.get_buf_size_float(self.gpool_channels * 3))?;
        let gpool_bias = scratch.take(scratch.get_buf_size_float(self.regular_channels))?;
        let padded = h.padded_nn_xy_len;

        self.pre_bn
            .apply(h, batch_size, b.trunk, b.trunk_scratch, b.mask)?;
        self.regular_conv.apply(
            h,
            batch_size,
            b.trunk_scratch,
            regular_out.buf(),
            b.ws.0,
            b.ws.1,
        )?;
        self.gpool_conv.apply(
            h,
            batch_size,
            b.trunk_scratch,
            gpool_out.buf(),
            b.ws.0,
            b.ws.1,
        )?;
        self.gpool_bn
            .apply(h, batch_size, gpool_out.buf(), gpool_out.buf(), b.mask)?;
        perform_gpool_mask(
            h,
            batch_size,
            self.gpool_channels,
            padded,
            gpool_out.buf(),
            gpool_concat.buf(),
            b.mask,
            b.mask_sum,
        )?;
        self.gpool_to_bias_mul
            .apply(h, batch_size, gpool_concat.buf(), gpool_bias.buf())?;
        add_channel_biases(
            h,
            regular_out.buf(),
            gpool_bias.buf(),
            batch_size * self.regular_channels,
            padded,
        )?;
        self.norm_act_conv2.apply(
            h,
            batch_size,
            regular_out.buf(),
            regular_out.buf(),
            b.trunk_scratch,
            b.mask,
            b.ws,
        )?;
        let total = checked_total_elts(
            batch_size,
            self.norm_act_conv2.conv.out_channels,
            padded,
            "OpenCL addPointWise",
        )?;
        add_point_wise(h, b.trunk, b.trunk_scratch, total)
    }
}

impl NestedBottleneckResidualBlock {
    /// KataGo `NestedBottleneckResidualBlock::apply`.
    fn apply(
        &self,
        h: &ComputeHandleInternal,
        scratch: &ScratchBuffers,
        batch_size: i32,
        b: BlockBufs,
    ) -> Result<()> {
        let mid_channels = self.norm_act_conv1.conv.out_channels;
        let mid = scratch.take(scratch.get_buf_size_xy(mid_channels))?;
        let mid_scratch = scratch.take(scratch.get_buf_size_xy(mid_channels))?;
        self.norm_act_conv1.apply(
            h,
            batch_size,
            b.trunk,
            b.trunk_scratch,
            mid.buf(),
            b.mask,
            b.ws,
        )?;
        self.blocks.apply(
            h,
            scratch,
            batch_size,
            BlockBufs {
                trunk: mid.buf(),
                trunk_scratch: mid_scratch.buf(),
                ..b
            },
        )?;
        self.norm_act_conv2.apply(
            h,
            batch_size,
            mid.buf(),
            mid.buf(),
            b.trunk_scratch,
            b.mask,
            b.ws,
        )?;
        let total = checked_total_elts(
            batch_size,
            self.norm_act_conv2.conv.out_channels,
            h.padded_nn_xy_len,
            "OpenCL addPointWise",
        )?;
        add_point_wise(h, b.trunk, b.trunk_scratch, total)
    }
}

/// KataGo `SGFMetadataEncoder`.
struct SgfMetadataEncoder {
    mul1: MatMulLayer,
    bias1: MatBiasLayer,
    mul2: MatMulLayer,
    bias2: MatBiasLayer,
    mul3: MatMulLayer,
}

impl SgfMetadataEncoder {
    fn new(h: &ComputeHandleInternal, d: &SgfMetadataEncoderDesc) -> Result<Self> {
        Ok(Self {
            mul1: MatMulLayer::new(h, &d.mul1)?,
            bias1: MatBiasLayer::new(h, &d.bias1, d.act1.activation)?,
            mul2: MatMulLayer::new(h, &d.mul2)?,
            bias2: MatBiasLayer::new(h, &d.bias2, d.act2.activation)?,
            mul3: MatMulLayer::new(h, &d.mul3)?,
        })
    }

    fn apply(
        &self,
        h: &ComputeHandleInternal,
        scratch: &ScratchBuffers,
        batch_size: i32,
        input: ClMem,
        output: ClMem,
    ) -> Result<()> {
        let size = scratch.get_buf_size_float(self.mul1.out_channels.max(self.mul2.out_channels));
        let internal1 = scratch.take(size)?;
        let internal2 = scratch.take(size)?;
        self.mul1.apply(h, batch_size, input, internal1.buf())?;
        self.bias1.apply(h, batch_size, internal1.buf())?;
        self.mul2
            .apply(h, batch_size, internal1.buf(), internal2.buf())?;
        self.bias2.apply(h, batch_size, internal2.buf())?;
        self.mul3.apply(h, batch_size, internal2.buf(), output)
    }
}

/// KataGo `Trunk`, with a batch norm at its tip.
struct Trunk {
    trunk_num_channels: i32,
    initial_conv: ConvLayer,
    initial_mat_mul: MatMulLayer,
    sgf_metadata_encoder: Option<SgfMetadataEncoder>,
    blocks: BlockStack,
    trunk_tip: TrunkTipLayer,
}

/// KataGo `Trunk::trunkTipBN` or `Trunk::trunkTipRMSNorm`, by `trunkNormKind`.
enum TrunkTipLayer {
    BatchNorm(BatchNormLayer),
    RmsNorm(RmsNormLayer),
}

impl Trunk {
    fn new(
        h: &ComputeHandleInternal,
        d: &TrunkDesc,
        max_batch_size: i32,
        use_fp16: bool,
    ) -> Result<Self> {
        for c in [
            d.trunk_num_channels,
            d.mid_num_channels,
            d.regular_num_channels,
            d.gpool_num_channels,
        ] {
            check_buffer_size(max_batch_size, h.nn_x_len, h.nn_y_len, c)?;
        }
        let blocks = BlockStack::new(h, &d.blocks, use_fp16)?;
        let initial_conv = ConvLayer::new(h, &d.initial_conv, use_fp16)?;
        let initial_mat_mul = MatMulLayer::new(h, &d.initial_mat_mul)?;
        let sgf_metadata_encoder = match &d.sgf_metadata_encoder {
            Some(e) if d.meta_encoder_version > 0 => {
                let enc = SgfMetadataEncoder::new(h, e)?;
                assert_eq!(enc.mul3.out_channels, initial_mat_mul.out_channels);
                Some(enc)
            }
            _ => None,
        };
        let trunk_tip = match &d.trunk_tip {
            TrunkTip::BatchNorm(tip) => TrunkTipLayer::BatchNorm(BatchNormLayer::new(
                h,
                tip,
                &d.trunk_tip_activation,
                use_fp16,
            )?),
            TrunkTip::RmsNorm(tip) => TrunkTipLayer::RmsNorm(RmsNormLayer::new(
                h,
                tip,
                d.trunk_tip_activation.activation,
            )?),
        };
        Ok(Self {
            trunk_num_channels: d.trunk_num_channels,
            initial_conv,
            initial_mat_mul,
            sgf_metadata_encoder,
            blocks,
            trunk_tip,
        })
    }

    fn required_conv_workspace_elts(
        &self,
        h: &ComputeHandleInternal,
        max_batch_size: usize,
    ) -> ConvWorkspaceEltsNeeded {
        let max_elts = ConvWorkspaceEltsNeeded::get_max(
            self.initial_conv
                .required_conv_workspace_elts(h, max_batch_size),
            self.blocks.required_conv_workspace_elts(h, max_batch_size),
        );
        match &self.trunk_tip {
            TrunkTipLayer::BatchNorm(_) => max_elts,
            TrunkTipLayer::RmsNorm(r) => ConvWorkspaceEltsNeeded::get_max(
                max_elts,
                r.required_conv_workspace_elts(h, max_batch_size),
            ),
        }
    }

    #[expect(clippy::too_many_arguments, reason = "as KataGo's function")]
    fn apply(
        &self,
        h: &ComputeHandleInternal,
        scratch: &ScratchBuffers,
        batch_size: i32,
        input: ClMem,
        input_global: ClMem,
        input_meta: ClMem,
        b: BlockBufs,
    ) -> Result<()> {
        let trunk_scratch = scratch.take(scratch.get_buf_size_xy(self.trunk_num_channels))?;
        let padded = h.padded_nn_xy_len;
        self.initial_conv
            .apply(h, batch_size, input, b.trunk, b.ws.0, b.ws.1)?;
        // The matmul's and the metadata encoder's outputs are FP32 for each batch element and
        // channel, so they get their own buffer. In trunk_scratch they would leave FP32 bit patterns
        // in its spatial padding, which no later kernel overwrites, and the residual adds would
        // carry them into the trunk as any FP16 values, also infinities and NaNs (KataGo 1.19.0).
        let channel_biases = scratch.take(scratch.get_buf_size_float(self.trunk_num_channels))?;
        self.initial_mat_mul
            .apply(h, batch_size, input_global, channel_biases.buf())?;
        // Then accumulate it into trunk, broadcasting during the process
        add_channel_biases(
            h,
            b.trunk,
            channel_biases.buf(),
            batch_size * self.trunk_num_channels,
            padded,
        )?;
        if let Some(encoder) = &self.sgf_metadata_encoder {
            assert!(!input_meta.is_null());
            encoder.apply(h, scratch, batch_size, input_meta, channel_biases.buf())?;
            add_channel_biases(
                h,
                b.trunk,
                channel_biases.buf(),
                batch_size * self.trunk_num_channels,
                padded,
            )?;
        }
        self.blocks.apply(
            h,
            scratch,
            batch_size,
            BlockBufs {
                trunk_scratch: trunk_scratch.buf(),
                ..b
            },
        )?;
        match &self.trunk_tip {
            TrunkTipLayer::BatchNorm(bn) => bn.apply(h, batch_size, b.trunk, b.trunk, b.mask),
            // RMSNorm (spatial or non-spatial) for trunk tip, with fused activation
            TrunkTipLayer::RmsNorm(r) => r.apply(h, batch_size, b.trunk, b.trunk, b),
        }
    }
}

/// KataGo `PolicyHead`.
struct PolicyHead {
    model_version: i32,
    p1_channels: i32,
    g1_channels: i32,
    p2_channels: i32,
    p1_conv: ConvLayer,
    g1_conv: ConvLayer,
    g1_bn: BatchNormLayer,
    gpool_to_bias_mul: MatMulLayer,
    p1_bn: BatchNormLayer,
    p2_conv: ConvLayer,
    gpool_to_pass_mul: MatMulLayer,
    gpool_to_pass_bias: Option<MatBiasLayer>,
    gpool_to_pass_mul2: Option<MatMulLayer>,
}

impl PolicyHead {
    fn new(h: &ComputeHandleInternal, d: &PolicyHeadDesc, use_fp16: bool) -> Result<Self> {
        let pass_activation = d
            .pass_activation
            .as_ref()
            .map_or(Activation::Identity, |a| a.activation);
        Ok(Self {
            model_version: d.model_version,
            p1_channels: d.p1_conv.out_channels,
            g1_channels: d.g1_conv.out_channels,
            p2_channels: d.p2_conv.out_channels,
            p1_conv: ConvLayer::new(h, &d.p1_conv, use_fp16)?,
            g1_conv: ConvLayer::new(h, &d.g1_conv, use_fp16)?,
            g1_bn: BatchNormLayer::new(h, &d.g1_bn, &d.g1_activation, use_fp16)?,
            gpool_to_bias_mul: MatMulLayer::new(h, &d.gpool_to_bias_mul)?,
            p1_bn: BatchNormLayer::new(h, &d.p1_bn, &d.p1_activation, use_fp16)?,
            p2_conv: ConvLayer::new(h, &d.p2_conv, use_fp16)?,
            gpool_to_pass_mul: MatMulLayer::new(h, &d.gpool_to_pass_mul)?,
            gpool_to_pass_bias: d
                .gpool_to_pass_bias
                .as_ref()
                .map(|b| MatBiasLayer::new(h, b, pass_activation))
                .transpose()?,
            gpool_to_pass_mul2: d
                .gpool_to_pass_mul2
                .as_ref()
                .map(|m| MatMulLayer::new(h, m))
                .transpose()?,
        })
    }

    fn required_conv_workspace_elts(
        &self,
        h: &ComputeHandleInternal,
        max_batch_size: usize,
    ) -> ConvWorkspaceEltsNeeded {
        let m = ConvWorkspaceEltsNeeded::get_max;
        m(
            m(
                self.p1_conv.required_conv_workspace_elts(h, max_batch_size),
                self.g1_conv.required_conv_workspace_elts(h, max_batch_size),
            ),
            self.p2_conv.required_conv_workspace_elts(h, max_batch_size),
        )
    }

    fn apply(
        &self,
        h: &ComputeHandleInternal,
        scratch: &ScratchBuffers,
        batch_size: i32,
        b: BlockBufs,
        policy_pass: ClMem,
        policy: ClMem,
    ) -> Result<()> {
        let p1_out = scratch.take(scratch.get_buf_size_xy(self.p1_channels))?;
        let gpool_out = scratch.take(scratch.get_buf_size_xy(self.g1_channels))?;
        let gpool_concat = scratch.take(scratch.get_buf_size_float(self.g1_channels * 3))?;
        let gpool_bias = scratch.take(scratch.get_buf_size_float(self.p1_channels))?;
        let p1_pass = scratch.take(scratch.get_buf_size_float(self.p1_channels))?;
        let padded = h.padded_nn_xy_len;

        self.p1_conv
            .apply(h, batch_size, b.trunk, p1_out.buf(), b.ws.0, b.ws.1)?;
        self.g1_conv
            .apply(h, batch_size, b.trunk, gpool_out.buf(), b.ws.0, b.ws.1)?;
        self.g1_bn
            .apply(h, batch_size, gpool_out.buf(), gpool_out.buf(), b.mask)?;
        perform_gpool_mask(
            h,
            batch_size,
            self.g1_channels,
            padded,
            gpool_out.buf(),
            gpool_concat.buf(),
            b.mask,
            b.mask_sum,
        )?;
        self.gpool_to_bias_mul
            .apply(h, batch_size, gpool_concat.buf(), gpool_bias.buf())?;
        add_channel_biases(
            h,
            p1_out.buf(),
            gpool_bias.buf(),
            batch_size * self.p1_channels,
            padded,
        )?;
        self.p1_bn
            .apply(h, batch_size, p1_out.buf(), p1_out.buf(), b.mask)?;
        self.p2_conv
            .apply(h, batch_size, p1_out.buf(), policy, b.ws.0, b.ws.1)?;
        match (&self.gpool_to_pass_bias, &self.gpool_to_pass_mul2) {
            (Some(bias), Some(mul2)) if self.model_version >= 15 => {
                self.gpool_to_pass_mul
                    .apply(h, batch_size, gpool_concat.buf(), p1_pass.buf())?;
                bias.apply(h, batch_size, p1_pass.buf())?;
                mul2.apply(h, batch_size, p1_pass.buf(), policy_pass)
            }
            _ => self
                .gpool_to_pass_mul
                .apply(h, batch_size, gpool_concat.buf(), policy_pass),
        }
    }
}

/// KataGo `ValueHead`.
struct ValueHead {
    v1_channels: i32,
    v2_channels: i32,
    value_channels: i32,
    score_value_channels: i32,
    ownership_channels: i32,
    v1_conv: ConvLayer,
    v1_bn: BatchNormLayer,
    v2_mul: MatMulLayer,
    v2_bias: MatBiasLayer,
    v3_mul: MatMulLayer,
    v3_bias: MatBiasLayer,
    sv3_mul: MatMulLayer,
    sv3_bias: MatBiasLayer,
    v_ownership_conv: ConvLayer,
}

impl ValueHead {
    fn new(h: &ComputeHandleInternal, d: &ValueHeadDesc, use_fp16: bool) -> Result<Self> {
        Ok(Self {
            v1_channels: d.v1_conv.out_channels,
            v2_channels: d.v2_mul.out_channels,
            value_channels: d.v3_mul.out_channels,
            score_value_channels: d.sv3_mul.out_channels,
            ownership_channels: d.v_ownership_conv.out_channels,
            v1_conv: ConvLayer::new(h, &d.v1_conv, use_fp16)?,
            v1_bn: BatchNormLayer::new(h, &d.v1_bn, &d.v1_activation, use_fp16)?,
            v2_mul: MatMulLayer::new(h, &d.v2_mul)?,
            v2_bias: MatBiasLayer::new(h, &d.v2_bias, d.v2_activation.activation)?,
            v3_mul: MatMulLayer::new(h, &d.v3_mul)?,
            v3_bias: MatBiasLayer::new(h, &d.v3_bias, Activation::Identity)?,
            sv3_mul: MatMulLayer::new(h, &d.sv3_mul)?,
            sv3_bias: MatBiasLayer::new(h, &d.sv3_bias, Activation::Identity)?,
            v_ownership_conv: ConvLayer::new(h, &d.v_ownership_conv, use_fp16)?,
        })
    }

    fn required_conv_workspace_elts(
        &self,
        h: &ComputeHandleInternal,
        max_batch_size: usize,
    ) -> ConvWorkspaceEltsNeeded {
        ConvWorkspaceEltsNeeded::get_max(
            self.v1_conv.required_conv_workspace_elts(h, max_batch_size),
            self.v_ownership_conv
                .required_conv_workspace_elts(h, max_batch_size),
        )
    }

    #[expect(clippy::too_many_arguments, reason = "as KataGo's function")]
    fn apply(
        &self,
        h: &ComputeHandleInternal,
        scratch: &ScratchBuffers,
        batch_size: i32,
        b: BlockBufs,
        value: ClMem,
        score_value: ClMem,
        ownership: ClMem,
    ) -> Result<()> {
        let v1_out = scratch.take(scratch.get_buf_size_xy(self.v1_channels))?;
        let v1_mean = scratch.take(scratch.get_buf_size_float(self.v1_channels * 3))?;
        let v2_out = scratch.take(scratch.get_buf_size_float(self.v2_channels))?;
        self.v1_conv
            .apply(h, batch_size, b.trunk, v1_out.buf(), b.ws.0, b.ws.1)?;
        self.v1_bn
            .apply(h, batch_size, v1_out.buf(), v1_out.buf(), b.mask)?;
        perform_value_head_pool(
            h,
            batch_size,
            self.v1_channels,
            h.padded_nn_xy_len,
            v1_out.buf(),
            v1_mean.buf(),
            b.mask_sum,
        )?;
        self.v2_mul
            .apply(h, batch_size, v1_mean.buf(), v2_out.buf())?;
        self.v2_bias.apply(h, batch_size, v2_out.buf())?;
        self.v3_mul.apply(h, batch_size, v2_out.buf(), value)?;
        self.v3_bias.apply(h, batch_size, value)?;
        self.sv3_mul
            .apply(h, batch_size, v2_out.buf(), score_value)?;
        self.sv3_bias.apply(h, batch_size, score_value)?;
        self.v_ownership_conv
            .apply(h, batch_size, v1_out.buf(), ownership, b.ws.0, b.ws.1)
    }
}

/// `None` when `max_batch_size` fits, else the largest batch size below it that does, or 0.
fn largest_batch_size_below(max_batch_size: usize, fits: impl Fn(usize) -> bool) -> Option<usize> {
    if fits(max_batch_size) {
        return None;
    }
    let (mut lo, mut hi) = (0, max_batch_size);
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Some(lo)
}

/// KataGo `Model`.
pub(crate) struct Model {
    model_version: i32,
    max_batch_size: i32,
    pub num_input_channels: i32,
    pub num_input_global_channels: i32,
    pub num_input_meta_channels: i32,
    pub num_policy_channels: i32,
    pub num_value_channels: i32,
    pub num_score_value_channels: i32,
    pub num_ownership_channels: i32,
    trunk: Trunk,
    policy_head: PolicyHead,
    value_head: ValueHead,
}

impl Model {
    /// KataGo `Model::Model`. The model's input sizes were checked when it was loaded.
    pub(crate) fn new(
        h: &ComputeHandleInternal,
        desc: &ModelDesc,
        max_batch_size: i32,
    ) -> Result<Self> {
        for c in [
            desc.num_input_channels,
            desc.num_input_global_channels,
            desc.num_input_meta_channels,
            desc.num_policy_channels,
            desc.num_value_channels,
            desc.num_score_value_channels,
            desc.num_ownership_channels,
        ] {
            check_buffer_size(max_batch_size, h.nn_x_len, h.nn_y_len, c)?;
        }
        // Most kernels index a tensor of batch * padded board positions * channels with 32-bit ints.
        let max_channels =
            tensor_limits::max_channels_per_position(desc, tensor_limits::Projections::Separate);
        let padded = h.padded_nn_xy_len;
        tensor_limits::check_max_batch_size_fits(
            "OpenCL",
            &format!(
                "its widest activation tensor, with {max_channels} channels over {padded} padded board positions,"
            ),
            max_batch_size as usize,
            i64::from(padded) * i64::from(max_channels),
            tensor_limits::MAX_ELEMENTS_INT32_INDEXED,
        )?;
        let use_fp16 = h.using_fp16_storage;
        Ok(Self {
            model_version: desc.model_version,
            max_batch_size,
            num_input_channels: desc.num_input_channels,
            num_input_global_channels: desc.num_input_global_channels,
            num_input_meta_channels: desc.num_input_meta_channels,
            num_policy_channels: desc.num_policy_channels,
            num_value_channels: desc.num_value_channels,
            num_score_value_channels: desc.num_score_value_channels,
            num_ownership_channels: desc.num_ownership_channels,
            trunk: Trunk::new(h, &desc.trunk, max_batch_size, use_fp16)?,
            policy_head: PolicyHead::new(h, &desc.policy_head, use_fp16)?,
            value_head: ValueHead::new(h, &desc.value_head, use_fp16)?,
        })
    }

    /// KataGo 1.19.0 `checkConvWorkspaceFits`: the Winograd kernels index their workspaces with
    /// 32-bit ints, and the workspaces' size depends on the tuned tile size and padding.
    fn check_conv_workspace_fits(&self, h: &ComputeHandleInternal) -> Result<()> {
        let max_elts = tensor_limits::MAX_ELEMENTS_INT32_INDEXED;
        let max_batch_size = self.max_batch_size as usize;
        let Some(largest) = largest_batch_size_below(max_batch_size, |batch_size| {
            let elts = self.required_conv_workspace_elts(h, batch_size);
            elts.size1.max(elts.size2) as u64 <= max_elts.unsigned_abs()
        }) else {
            return Ok(());
        };
        Err(BackendError(format!(
            "OpenCL backend: nnMaxBatchSize is {max_batch_size}, but at most {largest} is supported for this neural net at this board size (its convolution workspace would exceed {max_elts} elements). Lower nnMaxBatchSize."
        )))
    }

    fn required_conv_workspace_elts(
        &self,
        h: &ComputeHandleInternal,
        max: usize,
    ) -> ConvWorkspaceEltsNeeded {
        let m = ConvWorkspaceEltsNeeded::get_max;
        m(
            m(
                self.trunk.required_conv_workspace_elts(h, max),
                self.policy_head.required_conv_workspace_elts(h, max),
            ),
            self.value_head.required_conv_workspace_elts(h, max),
        )
    }

    /// KataGo `Model::apply`.
    pub(crate) fn apply(
        &self,
        h: &ComputeHandleInternal,
        scratch: &ScratchBuffers,
        batch_size: i32,
        bufs: &Buffers,
    ) -> Result<()> {
        let padded = h.padded_nn_xy_len;
        let kernel = h.extract_channel0_nchw.0;
        set_args!(kernel; bufs.input.0, bufs.mask.0, batch_size, self.num_input_channels, padded);
        let global = [
            power_of_2ify(padded as usize),
            power_of_2ify(batch_size as usize),
        ];
        check_err(
            enqueue(h.command_queue, kernel, &global, None, None),
            "ExtractChannel0",
        )?;
        check_err(
            helpers::compute_mask_sums(
                h.sum_channels_nchw.0,
                h.command_queue,
                &h.tune_params,
                bufs.mask.0,
                bufs.mask_sum.0,
                batch_size,
                padded,
                None,
            ),
            "ComputeMaskSums",
        )?;
        let b = BlockBufs {
            trunk: bufs.trunk.0,
            trunk_scratch: std::ptr::null_mut(),
            mask: bufs.mask.0,
            mask_sum: bufs.mask_sum.0,
            ws: (bufs.conv_workspace.0, bufs.conv_workspace2.0),
        };
        let meta = bufs
            .input_meta
            .as_ref()
            .map_or(std::ptr::null_mut(), |m| m.0);
        self.trunk.apply(
            h,
            scratch,
            batch_size,
            bufs.input.0,
            bufs.input_global.0,
            meta,
            b,
        )?;
        self.policy_head
            .apply(h, scratch, batch_size, b, bufs.policy_pass.0, bufs.policy.0)?;
        self.value_head.apply(
            h,
            scratch,
            batch_size,
            b,
            bufs.value.0,
            bufs.score_value.0,
            bufs.ownership.0,
        )
    }
}

/// KataGo `Buffers`: the device buffers of one compute handle.
pub(crate) struct Buffers {
    pub input: Mem,
    pub input_global: Mem,
    pub input_meta: Option<Mem>,
    pub mask: Mem,
    pub mask_sum: Mem,
    pub trunk: Mem,
    pub policy_pass: Mem,
    pub policy: Mem,
    pub value: Mem,
    pub score_value: Mem,
    pub ownership: Mem,
    pub conv_workspace: Mem,
    pub conv_workspace2: Mem,
}

impl Buffers {
    /// KataGo `Buffers::Buffers`.
    pub(crate) fn new(h: &ComputeHandleInternal, m: &Model) -> Result<Self> {
        let batch_xy_elts = m.max_batch_size as usize * h.padded_nn_xy_len as usize;
        let batch_elts = m.max_batch_size as usize;
        let use_fp16 = h.using_fp16_storage;
        let p2 = m.policy_head.p2_channels;
        let ok = match m.model_version {
            v if v >= 17 => p2 == 2 || p2 == 4,
            16 => p2 == 4,
            v if v >= 12 => p2 == 2,
            _ => p2 == 1,
        };
        assert!(
            ok,
            "unexpected policy channels {p2} for model version {}",
            m.model_version
        );
        m.check_conv_workspace_fits(h)?;
        let ws = m.required_conv_workspace_elts(h, batch_elts);
        let rw = |n: usize, fp16: bool| create_read_write_buffer(h, n, fp16);
        Ok(Self {
            input: rw(m.num_input_channels as usize * batch_xy_elts, use_fp16)?,
            input_global: rw(m.num_input_global_channels as usize * batch_elts, false)?,
            input_meta: if m.num_input_meta_channels > 0 {
                Some(rw(m.num_input_meta_channels as usize * batch_elts, false)?)
            } else {
                None
            },
            mask: rw(batch_xy_elts, use_fp16)?,
            mask_sum: rw(batch_elts, false)?,
            trunk: rw(
                m.trunk.trunk_num_channels as usize * batch_xy_elts,
                use_fp16,
            )?,
            policy_pass: rw(p2 as usize * batch_elts, false)?,
            policy: rw(p2 as usize * batch_xy_elts, use_fp16)?,
            value: rw(m.value_head.value_channels as usize * batch_elts, false)?,
            score_value: rw(
                m.value_head.score_value_channels as usize * batch_elts,
                false,
            )?,
            ownership: rw(
                m.value_head.ownership_channels as usize * batch_xy_elts,
                use_fp16,
            )?,
            conv_workspace: rw(ws.size1, use_fp16)?,
            conv_workspace2: rw(ws.size2, use_fp16)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_largest_batch_size_is_found() {
        assert_eq!(largest_batch_size_below(64, |b| b <= 64), None);
        assert_eq!(largest_batch_size_below(64, |b| b <= 37), Some(37));
        assert_eq!(largest_batch_size_below(64, |b| b <= 63), Some(63));
        assert_eq!(largest_batch_size_below(64, |_| false), Some(0));
    }

    #[test]
    fn totals_stay_below_the_32_bit_index_limit() {
        assert!(checked_total_elts(1, 2_130_706_432, 1, "kernel").is_ok());
        assert!(checked_total_elts(1, 2_130_706_433, 1, "kernel").is_err());
        assert!(checked_total_elts(i32::MAX, i32::MAX, 1, "kernel").is_err());
    }

    #[test]
    fn winograd_row_transforms_match_katago() {
        let mut a = [1.0, 2.0, 3.0, 0.0];
        transform3x3_4(&mut a);
        assert_eq!(a, [1.0, 3.0, 1.0, 3.0]);
        let mut b = [1.0, 2.0, 3.0, 0.0, 0.0, 0.0];
        transform3x3_6(&mut b);
        assert_eq!(b[0], 0.25);
        assert_eq!(b[5], 3.0);
        assert!((b[3] - 17.0 / 24.0).abs() < 1e-7);
    }
}
