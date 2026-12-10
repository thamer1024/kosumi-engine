//! The argument structs the kernels take, field for field as `shaders/mf_kernels_common.h`
//! (Metal Fused `mf_engine.mm` repeats them on the host the same way).

/// `MF_EPI_*`: what a convolution's epilogue does, as bits of [`ConvParams::flags`].
pub(crate) mod epi {
    /// Adds a bias for each board (`[B][cout]`), from the global inputs.
    pub(crate) const BOARD_BIAS: i32 = 1;
    /// Adds to what the output holds (a residual).
    pub(crate) const RESIDUAL: i32 = 2;
    /// Multiplies each row by `rowScale[row]` (the rest of an RMSNorm folded into the weights).
    pub(crate) const ROWSCALE: i32 = 4;
    /// Rotates the column pairs of Q and K (RoPE).
    pub(crate) const ROPE: i32 = 8;
    /// Writes `silu(a) * g` from the column pairs `(a, g)`.
    pub(crate) const SWIGLU: i32 = 16;
    /// Padded input, compact output (only the board's points).
    pub(crate) const TO_COMPACT: i32 = 32;
    /// Compact input, padded output.
    pub(crate) const TO_PADDED: i32 = 64;
    /// BatchNorm and activation after the convolution (never used by the plan, as Metal Fused
    /// leaves `MF_FUSE_BN` off by default).
    pub(crate) const BNACT: i32 = 128;
    /// The bits whose epilogue stages the tile first (`MF_EPI_STAGED`).
    #[cfg(test)]
    pub(crate) const STAGED: i32 = ROWSCALE | ROPE | SWIGLU | TO_COMPACT | TO_PADDED;
}

/// `MFPadLayout`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PadLayout {
    pub b: i32,
    pub h: i32,
    pub w: i32,
    pub p: i32,
    pub ph: i32,
    pub pw: i32,
    pub guard: i32,
    pub rows: i32,
}

/// `MFConvParams`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ConvParams {
    pub rows: i32,
    pub cin: i32,
    pub cout: i32,
    pub guard: i32,
    pub pw: i32,
    pub ksize: i32,
    pub board_rows: i32,
    pub flags: i32,
}

/// `MFEpiParams`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct EpiParams {
    pub out_ld: i32,
    pub rope_cols: i32,
    pub head_dim: i32,
    pub num_q_heads: i32,
    pub num_k_heads: i32,
    pub k_offset: i32,
    pub table_heads: i32,
    pub num_pairs: i32,
    pub h: i32,
    pub w: i32,
    pub p: i32,
    pub pw: i32,
    pub pad_board_rows: i32,
    pub bn_act: i32,
}

/// `MFBnActParams`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BnActParams {
    pub rows: i32,
    pub ch: i32,
    pub guard: i32,
    pub act: i32,
    pub board_rows: i32,
    pub has_board_bias: i32,
}

/// `MFPoolParams`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PoolParams {
    pub b: i32,
    pub ch: i32,
    pub guard: i32,
    pub board_rows: i32,
    pub mode: i32,
}

/// `MFMatVecParams`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MatVecParams {
    pub b: i32,
    pub in_c: i32,
    pub out_c: i32,
    pub has_bias: i32,
    pub act: i32,
}

/// `MFUnpackParams`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct UnpackParams {
    pub b: i32,
    pub ch: i32,
    pub guard: i32,
    pub h: i32,
    pub w: i32,
    pub p: i32,
    pub pw: i32,
    pub board_rows: i32,
}

/// `MFRmsNormParams` and `MFRowScaleParams`, which are the same.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RmsNormParams {
    pub rows: i32,
    pub ch: i32,
    pub guard: i32,
    pub eps: f32,
}

/// `MFRopeParams`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RopeParams {
    pub rows: i32,
    pub ld: i32,
    pub guard: i32,
    pub head_dim: i32,
    pub num_pairs: i32,
    pub num_q_heads: i32,
    pub num_k_heads: i32,
    pub k_offset: i32,
    pub table_heads: i32,
    pub h: i32,
    pub w: i32,
    pub p: i32,
    pub pw: i32,
    pub board_rows: i32,
}

/// `MFAttnParams`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct AttnParams {
    pub b: i32,
    pub board_rows: i32,
    pub guard: i32,
    pub ld: i32,
    pub num_heads: i32,
    pub num_kv_heads: i32,
    pub qhd: i32,
    pub vhd: i32,
    pub k_offset: i32,
    pub v_offset: i32,
    pub out_ld: i32,
    pub scale: f32,
}

/// `MFSwiGLUParams`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SwiGluParams {
    pub rows: i32,
    pub f: i32,
    pub guard: i32,
}

/// `MFWinoParams`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WinoParams {
    pub b: i32,
    pub h: i32,
    pub w: i32,
    pub p: i32,
    pub ph: i32,
    pub pw: i32,
    pub guard: i32,
    pub cin: i32,
    pub cout: i32,
    pub tiles_x: i32,
    pub tiles_y: i32,
    pub t: i32,
    pub board_rows: i32,
    pub flags: i32,
    pub act: i32,
}

/// The constant arguments of a dispatch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Params {
    Pad(PadLayout),
    /// `int2 (C, ld)` of `mf_pack_input`.
    Int2([i32; 2]),
    Conv(ConvParams),
    Epi(EpiParams),
    BnAct(BnActParams),
    Pool(PoolParams),
    MatVec(MatVecParams),
    Unpack(UnpackParams),
    RmsNorm(RmsNormParams),
    Rope(RopeParams),
    Attn(AttnParams),
    SwiGlu(SwiGluParams),
    Wino(WinoParams),
}

/// The bytes of a `#[repr(C)]` struct of 4-byte fields.
fn bytes_of<T: Copy>(v: &T) -> &[u8] {
    // SAFETY: every struct here is `#[repr(C)]` with only `i32` and `f32` fields, so it has no
    // padding and every byte is initialized.
    unsafe { std::slice::from_raw_parts(std::ptr::from_ref(v).cast::<u8>(), size_of::<T>()) }
}

impl Params {
    /// The bytes the kernel reads.
    pub(crate) fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Pad(p) => bytes_of(p),
            Self::Int2(p) => bytes_of(p),
            Self::Conv(p) => bytes_of(p),
            Self::Epi(p) => bytes_of(p),
            Self::BnAct(p) => bytes_of(p),
            Self::Pool(p) => bytes_of(p),
            Self::MatVec(p) => bytes_of(p),
            Self::Unpack(p) => bytes_of(p),
            Self::RmsNorm(p) => bytes_of(p),
            Self::Rope(p) => bytes_of(p),
            Self::Attn(p) => bytes_of(p),
            Self::SwiGlu(p) => bytes_of(p),
            Self::Wino(p) => bytes_of(p),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_match_the_shaders() {
        assert_eq!(size_of::<PadLayout>(), 8 * 4);
        assert_eq!(size_of::<ConvParams>(), 8 * 4);
        assert_eq!(size_of::<EpiParams>(), 14 * 4);
        assert_eq!(size_of::<BnActParams>(), 6 * 4);
        assert_eq!(size_of::<PoolParams>(), 5 * 4);
        assert_eq!(size_of::<MatVecParams>(), 5 * 4);
        assert_eq!(size_of::<UnpackParams>(), 8 * 4);
        assert_eq!(size_of::<RmsNormParams>(), 4 * 4);
        assert_eq!(size_of::<RopeParams>(), 14 * 4);
        assert_eq!(size_of::<AttnParams>(), 12 * 4);
        assert_eq!(size_of::<SwiGluParams>(), 3 * 4);
        assert_eq!(size_of::<WinoParams>(), 15 * 4);
        let p = Params::Int2([3, 8]);
        assert_eq!(p.as_bytes(), [3, 0, 0, 0, 8, 0, 0, 0]);
    }
}
