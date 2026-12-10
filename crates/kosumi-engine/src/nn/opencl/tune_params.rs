//! The tuned parameters of KataGo's OpenCL kernels, and their file. KataGo 1.18.1
//! `cpp/neuralnet/opencltuner.h` and the first part of `opencltuner.cpp`: each kernel's
//! parameters, their `desc` (the file's line), `compileOptions` (the `-D` defines),
//! `fillFromDesc` and `isValid`, and `OpenCLTuneParams::save` and `load`.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

/// KataGo `readDescKeyValues`.
fn read_desc_key_values(file_name: &str, desc: &str) -> Result<BTreeMap<String, i32>, String> {
    let mut key_values = BTreeMap::new();
    for kv_chunk in desc.split(' ') {
        if kv_chunk.is_empty() {
            continue;
        }
        let Some(equals_pos) = kv_chunk.find('=') else {
            continue;
        };
        let left_chunk = kv_chunk[..equals_pos].trim();
        let right_chunk = kv_chunk[equals_pos + 1..].trim();
        if left_chunk.is_empty() {
            return Err(format!(
                "OpenCLTuner readDescKeyValues: key value pair without key in: {desc} in file {file_name}"
            ));
        }
        if right_chunk.is_empty() {
            return Err(format!(
                "OpenCLTuner readDescKeyValues: key value pair without value in: {desc} in file {file_name}"
            ));
        }
        if key_values.contains_key(left_chunk) {
            return Err(format!(
                "OpenCLTuner readDescKeyValues: duplicate key: {left_chunk}"
            ));
        }
        let value: i32 = right_chunk.parse().map_err(|_| {
            format!(
                "OpenCLTuner readDescKeyValues: could not parse value for key {left_chunk} in file {file_name}"
            )
        })?;
        key_values.insert(left_chunk.to_owned(), value);
    }
    Ok(key_values)
}

/// KataGo `isMultipleOf`.
fn is_multiple_of(x: i32, y: i32) -> bool {
    x % y == 0
}

/// Whether `x` is a power of 2 or 0, as KataGo's `(x & (x-1)) != 0` tests.
fn is_pow2(x: i32) -> bool {
    x & (x - 1) == 0
}

/// `-DKEY=value` defines, joined by spaces, as each `compileOptions` builds them.
fn defines(pairs: &[(&str, i32)]) -> String {
    let mut s = String::new();
    for (i, (key, value)) in pairs.iter().enumerate() {
        let sep = if i == 0 { "" } else { " " };
        let _ = write!(s, "{sep}-D{key}={value}");
    }
    s
}

/// Declares a kernel's parameters with KataGo's names, keys in the file and defaults, and their
/// `desc` and `fillFromDesc`.
macro_rules! params {
    ($(#[$m:meta])* $name:ident { $($field:ident : $key:literal = $default:expr),* $(,)? }) => {
        $(#[$m])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        #[expect(non_snake_case, reason = "KataGo's names, as the kernels' defines")]
        pub(crate) struct $name {
            $(pub $field: i32,)*
        }

        impl Default for $name {
            fn default() -> Self {
                Self { $($field: $default,)* }
            }
        }

        impl $name {
            /// KataGo `desc`.
            pub(crate) fn desc(&self) -> String {
                [$(format!("{}={}", $key, self.$field)),*].join(" ")
            }

            /// KataGo `fillFromDesc`: keys not in `desc` keep their values.
            pub(crate) fn fill_from_desc(&mut self, file_name: &str, desc: &str) -> Result<(), String> {
                let kvs = read_desc_key_values(file_name, desc)?;
                $(self.$field = kvs.get($key).copied().unwrap_or(self.$field);)*
                Ok(())
            }
        }
    };
}

params! {
    /// KataGo `OpenCLParams::XGemmDirectParams`.
    XGemmDirectParams {
        WGD: "WGD" = 8, MDIMCD: "MDIMCD" = 1, NDIMCD: "NDIMCD" = 1, MDIMAD: "MDIMAD" = 1,
        NDIMBD: "NDIMBD" = 1, KWID: "KWID" = 1, VWMD: "VWMD" = 1, VWND: "VWND" = 1,
        PADA: "PADA" = 1, PADB: "PADB" = 1,
    }
}

impl XGemmDirectParams {
    /// KataGo `compileOptions`.
    pub(crate) fn compile_options(&self) -> String {
        defines(&[
            ("WGD", self.WGD),
            ("MDIMCD", self.MDIMCD),
            ("NDIMCD", self.NDIMCD),
            ("MDIMAD", self.MDIMAD),
            ("NDIMBD", self.NDIMBD),
            ("KWID", self.KWID),
            ("VWMD", self.VWMD),
            ("VWND", self.VWND),
            ("PADA", self.PADA),
            ("PADB", self.PADB),
        ])
    }

    /// KataGo `isValid`.
    pub(crate) fn is_valid(&self) -> bool {
        self.WGD > 0
            && self.MDIMCD > 0
            && self.NDIMCD > 0
            && self.MDIMAD > 0
            && self.NDIMBD > 0
            && self.KWID > 0
            && self.VWMD > 0
            && self.VWND > 0
            && self.PADA >= 0
            && self.PADB >= 0
            && is_multiple_of(self.WGD, self.KWID)
            && is_multiple_of(self.WGD, self.MDIMCD * self.VWMD)
            && is_multiple_of(self.WGD, self.NDIMCD * self.VWND)
            && is_multiple_of(self.WGD, self.MDIMAD * self.VWMD)
            && is_multiple_of(self.WGD, self.NDIMBD * self.VWND)
            && is_multiple_of(self.WGD, self.MDIMCD * self.NDIMCD / self.MDIMAD)
            && is_multiple_of(self.WGD, self.MDIMCD * self.NDIMCD / self.NDIMBD)
    }
}

params! {
    /// KataGo `OpenCLParams::XGemmParams`.
    XGemmParams {
        MWG: "MWG" = 8, NWG: "NWG" = 8, KWG: "KWG" = 8, MDIMC: "MDIMC" = 1, NDIMC: "NDIMC" = 1,
        MDIMA: "MDIMA" = 1, NDIMB: "NDIMB" = 1, KWI: "KWI" = 1, VWM: "VWM" = 1, VWN: "VWN" = 1,
        STRM: "STRM" = 0, STRN: "STRN" = 0, SA: "SA" = 0, SB: "SB" = 0,
    }
}

impl XGemmParams {
    /// KataGo `compileOptions`.
    pub(crate) fn compile_options(&self) -> String {
        defines(&[
            ("MWG", self.MWG),
            ("NWG", self.NWG),
            ("KWG", self.KWG),
            ("MDIMC", self.MDIMC),
            ("NDIMC", self.NDIMC),
            ("MDIMA", self.MDIMA),
            ("NDIMB", self.NDIMB),
            ("KWI", self.KWI),
            ("VWM", self.VWM),
            ("VWN", self.VWN),
            ("STRM", self.STRM),
            ("STRN", self.STRN),
            ("SA", self.SA),
            ("SB", self.SB),
        ])
    }

    /// KataGo `isValid`.
    pub(crate) fn is_valid(&self) -> bool {
        self.MWG > 0
            && self.NWG > 0
            && self.KWG > 0
            && self.MDIMC > 0
            && self.NDIMC > 0
            && self.MDIMA > 0
            && self.NDIMB > 0
            && self.KWI > 0
            && self.VWM > 0
            && self.VWN > 0
            && (0..=1).contains(&self.STRM)
            && (0..=1).contains(&self.STRN)
            && (0..=1).contains(&self.SA)
            && (0..=1).contains(&self.SB)
            && is_multiple_of(self.KWG, self.KWI)
            && is_multiple_of(self.MWG, self.MDIMC * self.VWM)
            && is_multiple_of(self.NWG, self.NDIMC * self.VWN)
            && is_multiple_of(self.MWG, self.MDIMA * self.VWM)
            && is_multiple_of(self.NWG, self.NDIMB * self.VWN)
            && is_multiple_of(self.KWG, self.VWM)
            && is_multiple_of(self.KWG, self.MDIMC * self.NDIMC / self.MDIMA)
            && is_multiple_of(self.KWG, self.MDIMC * self.NDIMC / self.NDIMB)
    }

    /// KataGo `isSimple`.
    pub(crate) fn is_simple(&self) -> bool {
        self.MDIMC == self.MDIMA
            && self.NDIMC == self.NDIMB
            && self.SA == self.SB
            && self.VWM == self.VWN
            && self.MWG == self.NWG
    }
}

/// The threads in a warp, as KataGo's `isValid` checks assume.
const WARP_SIZE: i32 = 32;

params! {
    /// KataGo `OpenCLParams::HGemmWmmaParams`.
    HGemmWmmaParams {
        MWG: "MWG" = 16, NWG: "NWG" = 16, KWG: "KWG" = 16, MWAVE: "MWAVE" = 16,
        NWAVE: "NWAVE" = 16, MWARP: "MWARP" = 16, NWARP: "NWARP" = 16, VWM: "VWM" = 2,
        VWN: "VWN" = 2, SA: "SA" = 0, SB: "SB" = 0,
    }
}

impl HGemmWmmaParams {
    /// KataGo `compileOptions`.
    pub(crate) fn compile_options(&self) -> String {
        defines(&[
            ("MWG", self.MWG),
            ("NWG", self.NWG),
            ("KWG", self.KWG),
            ("MWAVE", self.MWAVE),
            ("NWAVE", self.NWAVE),
            ("MWARP", self.MWARP),
            ("NWARP", self.NWARP),
            ("VWM", self.VWM),
            ("VWN", self.VWN),
            ("SA", self.SA),
            ("SB", self.SB),
        ])
    }

    /// KataGo `isValid`.
    pub(crate) fn is_valid(&self) -> bool {
        self.MWG > 0
            && self.NWG > 0
            && self.KWG > 0
            && self.MWAVE > 0
            && self.NWAVE > 0
            && self.MWARP > 0
            && self.NWARP > 0
            && self.VWM > 0
            && self.VWN > 0
            && (0..=1).contains(&self.SA)
            && (0..=1).contains(&self.SB)
            && !(self.SA == 0 && self.VWM != 2)
            && !(self.SB == 0 && self.VWN != 2)
            && is_multiple_of(self.MWG, self.VWM)
            && is_multiple_of(self.NWG, self.VWN)
            && is_multiple_of(self.MWG, self.MWAVE)
            && is_multiple_of(self.NWG, self.NWAVE)
            && is_multiple_of(self.MWAVE, self.MWARP)
            && is_multiple_of(self.NWAVE, self.NWARP)
            && is_multiple_of(self.KWG, 16)
            && matches!((self.MWARP, self.NWARP), (8, 32) | (16, 16) | (32, 8))
            && self.MWAVE / self.MWARP * WARP_SIZE * self.NWAVE / self.NWARP <= 1024
    }

    /// KataGo `isSimple`.
    pub(crate) fn is_simple(&self) -> bool {
        !(self.MWAVE != self.MWARP && self.MWAVE == self.MWG)
            && !(self.NWAVE != self.NWARP && self.NWAVE == self.NWG)
            && self.SA == self.SB
            && self.VWM == self.VWN
            && self.MWG == self.NWG
    }
}

params! {
    /// KataGo `OpenCLParams::HGemmWmmaNCHWParams`. The pad parameters are no longer tuned but
    /// kept for tune file compatibility.
    HGemmWmmaNchwParams {
        MWG: "MWG" = 16, NWG: "NWG" = 16, KWG: "KWG" = 16, MWAVE: "MWAVE" = 16,
        NWAVE: "NWAVE" = 16, MWARP: "MWARP" = 16, NWARP: "NWARP" = 16, VWM: "VWM" = 1,
        VWN: "VWN" = 2, SB: "SB" = 0, PAD_ELTS_PER_THREAD: "PAD_ELTS_PER_THREAD" = 1,
        PAD_ROWS_PER_THREAD: "PAD_ROWS_PER_THREAD" = 1,
    }
}

impl HGemmWmmaNchwParams {
    /// Maximum MWARP allowed for NCHW WMMA: spatial padding (paddedNNXYLen) is aligned to MWARP
    /// so that WMMA fragments don't straddle the boundary. KataGo `MAX_MWARP`.
    pub(crate) const MAX_MWARP: i32 = 16;

    /// Use of HGemmWmmaNCHW on a matrix mult requires that input and output C is divisible by
    /// this. KataGo `getRequiredCDivisor`.
    pub(crate) fn get_required_c_divisor(&self) -> i32 {
        32
    }

    /// KataGo `compileOptions`.
    pub(crate) fn compile_options(&self) -> String {
        defines(&[
            ("MWG", self.MWG),
            ("NWG", self.NWG),
            ("KWG", self.KWG),
            ("MWAVE", self.MWAVE),
            ("NWAVE", self.NWAVE),
            ("MWARP", self.MWARP),
            ("NWARP", self.NWARP),
            ("VWM", self.VWM),
            ("VWN", self.VWN),
            ("SB", self.SB),
            ("ELTS_PER_THREAD", self.PAD_ELTS_PER_THREAD),
            ("ROWS_PER_THREAD", self.PAD_ROWS_PER_THREAD),
        ])
    }

    /// KataGo `isValid`.
    pub(crate) fn is_valid(&self) -> bool {
        let c = self.get_required_c_divisor();
        self.MWG > 0
            && self.NWG > 0
            && self.KWG > 0
            && self.MWAVE > 0
            && self.NWAVE > 0
            && self.MWARP > 0
            && self.NWARP > 0
            && self.VWM > 0
            && self.VWN > 0
            && (0..=1).contains(&self.SB)
            && !(self.SB == 0 && self.VWN != 2)
            && self.PAD_ELTS_PER_THREAD > 0
            && self.PAD_ROWS_PER_THREAD > 0
            && is_multiple_of(self.MWG, self.VWM)
            && is_multiple_of(self.NWG, self.VWN)
            && is_multiple_of(self.MWG, self.MWAVE)
            && is_multiple_of(self.NWG, self.NWAVE)
            && is_multiple_of(self.MWAVE, self.MWARP)
            && is_multiple_of(self.NWAVE, self.NWARP)
            && is_multiple_of(self.KWG, 16)
            && is_multiple_of(c, self.NWG)
            && is_multiple_of(c, self.KWG)
            && self.MWARP <= Self::MAX_MWARP
            && matches!((self.MWARP, self.NWARP), (8, 32) | (16, 16))
            && self.MWAVE / self.MWARP * WARP_SIZE * self.NWAVE / self.NWARP <= 1024
    }

    /// KataGo `isSimple`.
    pub(crate) fn is_simple(&self) -> bool {
        !(self.MWAVE != self.MWARP && self.MWAVE == self.MWG)
            && !(self.NWAVE != self.NWARP && self.NWAVE == self.NWG)
            && self.MWG == self.NWG
    }
}

params! {
    /// KataGo `OpenCLParams::Conv3x3Params`: the Winograd input and output tile sizes and the
    /// local sizes of the transforms.
    Conv3x3Params {
        INTILE_XSIZE: "INTILE_XSIZE" = 4, INTILE_YSIZE: "INTILE_YSIZE" = 4,
        OUTTILE_XSIZE: "OUTTILE_XSIZE" = 2, OUTTILE_YSIZE: "OUTTILE_YSIZE" = 2,
        trans_local_size0: "transLocalSize0" = 1, trans_local_size1: "transLocalSize1" = 1,
        untrans_local_size0: "untransLocalSize0" = 1, untrans_local_size1: "untransLocalSize1" = 1,
        untrans_local_size2: "untransLocalSize2" = 1,
    }
}

params! {
    /// KataGo `OpenCLParams::Conv5x5Params`.
    Conv5x5Params {
        INTILE_XSIZE: "INTILE_XSIZE" = 6, INTILE_YSIZE: "INTILE_YSIZE" = 6,
        OUTTILE_XSIZE: "OUTTILE_XSIZE" = 2, OUTTILE_YSIZE: "OUTTILE_YSIZE" = 2,
        trans_local_size0: "transLocalSize0" = 1, trans_local_size1: "transLocalSize1" = 1,
        untrans_local_size0: "untransLocalSize0" = 1, untrans_local_size1: "untransLocalSize1" = 1,
        untrans_local_size2: "untransLocalSize2" = 1,
    }
}

/// The parts the Winograd parameters share.
macro_rules! winograd_params {
    ($name:ident, $conv:literal, $offset:literal, $($tile:pat),*) => {
        impl $name {
            /// KataGo `transDesc`.
            pub(crate) fn trans_desc(&self) -> String {
                format!(
                    " transLocalSize0={} transLocalSize1={}",
                    self.trans_local_size0, self.trans_local_size1
                )
            }

            /// KataGo `untransDesc`.
            pub(crate) fn untrans_desc(&self) -> String {
                format!(
                    " untransLocalSize0={} untransLocalSize1={} untransLocalSize2={}",
                    self.untrans_local_size0, self.untrans_local_size1, self.untrans_local_size2
                )
            }

            /// KataGo `compileOptions`.
            pub(crate) fn compile_options(&self) -> String {
                defines(&[
                    ("INTILE_XSIZE", self.INTILE_XSIZE),
                    ("INTILE_YSIZE", self.INTILE_YSIZE),
                    ("OUTTILE_XSIZE", self.OUTTILE_XSIZE),
                    ("OUTTILE_YSIZE", self.OUTTILE_YSIZE),
                ]) + concat!(
                    " -DCONV_XSIZE=", $conv, " -DCONV_YSIZE=", $conv,
                    " -DINTILE_XOFFSET=(", $offset, ") -DINTILE_YOFFSET=(", $offset, ")"
                )
            }

            /// KataGo `isValid`: only the supported Winograd tile sizes.
            pub(crate) fn is_valid(&self) -> bool {
                self.trans_local_size0 > 0
                    && self.trans_local_size1 > 0
                    && self.untrans_local_size0 > 0
                    && self.untrans_local_size1 > 0
                    && self.untrans_local_size2 > 0
                    && self.trans_local_size0 * self.trans_local_size1 <= 1024
                    && self.untrans_local_size0
                        * self.untrans_local_size1
                        * self.untrans_local_size2
                        <= 1024
                    && matches!(
                        (self.INTILE_XSIZE, self.OUTTILE_XSIZE, self.INTILE_YSIZE, self.OUTTILE_YSIZE),
                        $($tile)|*
                    )
            }
        }
    };
}
winograd_params!(Conv3x3Params, "3", "-1", (4, 2, 4, 2), (6, 4, 6, 4));
winograd_params!(Conv5x5Params, "5", "-2", (6, 2, 6, 2));

params! {
    /// KataGo `OpenCLParams::GPoolParams`.
    GPoolParams {
        XYSTRIDE: "XYSTRIDE" = 1, CHANNELSTRIDE: "CHANNELSTRIDE" = 1,
        BATCHSTRIDE: "BATCHSTRIDE" = 1,
    }
}

impl GPoolParams {
    /// KataGo `compileOptions`.
    pub(crate) fn compile_options(&self) -> String {
        defines(&[
            ("XYSTRIDE", self.XYSTRIDE),
            ("CHANNELSTRIDE", self.CHANNELSTRIDE),
            ("BATCHSTRIDE", self.BATCHSTRIDE),
            (
                "LOCALSIZE_TOTAL",
                self.XYSTRIDE * self.CHANNELSTRIDE * self.BATCHSTRIDE,
            ),
        ])
    }

    /// KataGo `isValid`.
    pub(crate) fn is_valid(&self) -> bool {
        self.XYSTRIDE > 0
            && self.CHANNELSTRIDE > 0
            && self.BATCHSTRIDE > 0
            && is_pow2(self.XYSTRIDE)
            && self.XYSTRIDE * self.CHANNELSTRIDE * self.BATCHSTRIDE <= 1024
    }
}

params! {
    /// KataGo `OpenCLParams::TransformerParams`: the attention kernel's parameters.
    TransformerParams {
        ATTN_BLOCK_Q: "ATTN_BLOCK_Q" = 32, ATTN_BLOCK_KV: "ATTN_BLOCK_KV" = 32,
        Q_PER_THREAD: "Q_PER_THREAD" = 1, USE_TILED_ATTN: "USE_TILED_ATTN" = 1,
    }
}

impl TransformerParams {
    /// KataGo `compileOptions`.
    pub(crate) fn compile_options(&self) -> String {
        defines(&[
            ("ATTN_BLOCK_Q", self.ATTN_BLOCK_Q),
            ("ATTN_BLOCK_KV", self.ATTN_BLOCK_KV),
            ("Q_PER_THREAD", self.Q_PER_THREAD),
        ])
    }

    /// KataGo `isValid`.
    pub(crate) fn is_valid(&self) -> bool {
        self.ATTN_BLOCK_Q > 0
            && self.ATTN_BLOCK_KV > 0
            && is_pow2(self.ATTN_BLOCK_Q)
            && is_pow2(self.ATTN_BLOCK_KV)
            && self.ATTN_BLOCK_Q <= 256
            && self.ATTN_BLOCK_KV <= 128
            && (1..=8).contains(&self.Q_PER_THREAD)
            && is_pow2(self.Q_PER_THREAD)
            && (self.USE_TILED_ATTN == 0 || self.USE_TILED_ATTN == 1)
    }
}

params! {
    /// KataGo `OpenCLParams::TransformerRMSNormParams`.
    TransformerRmsNormParams {
        WG_C_SIZE: "WG_C_SIZE" = 64, WG_XY_SIZE: "WG_XY_SIZE" = 1,
        C_PER_THREAD: "C_PER_THREAD" = 4,
    }
}

impl TransformerRmsNormParams {
    /// KataGo `compileOptions`.
    pub(crate) fn compile_options(&self) -> String {
        defines(&[
            ("WG_C_SIZE", self.WG_C_SIZE),
            ("WG_XY_SIZE", self.WG_XY_SIZE),
            ("C_PER_THREAD", self.C_PER_THREAD),
        ])
    }

    /// KataGo `isValid`.
    pub(crate) fn is_valid(&self) -> bool {
        (1..=1024).contains(&self.WG_C_SIZE)
            && is_pow2(self.WG_C_SIZE)
            && (1..=32).contains(&self.WG_XY_SIZE)
            && is_pow2(self.WG_XY_SIZE)
            && self.WG_C_SIZE * self.WG_XY_SIZE <= 1024
            && (1..=32).contains(&self.C_PER_THREAD)
            && is_pow2(self.C_PER_THREAD)
    }
}

params! {
    /// KataGo `OpenCLParams::PointWiseParams`.
    PointWiseParams { ELTS_PER_THREAD: "ELTS_PER_THREAD" = 1, LOCAL_SIZE: "LOCAL_SIZE" = 32 }
}

impl PointWiseParams {
    /// KataGo `compileOptions`: the local size is not a define.
    pub(crate) fn compile_options(&self) -> String {
        defines(&[("ELTS_PER_THREAD", self.ELTS_PER_THREAD)])
    }

    /// KataGo `isValid`.
    pub(crate) fn is_valid(&self) -> bool {
        (1..=32).contains(&self.ELTS_PER_THREAD)
            && is_pow2(self.ELTS_PER_THREAD)
            && (32..=512).contains(&self.LOCAL_SIZE)
            && is_pow2(self.LOCAL_SIZE)
    }
}

params! {
    /// KataGo `OpenCLParams::AddChannelBiasesNCHWParams`.
    AddChannelBiasesNchwParams {
        XY_ELTS_PER_THREAD: "XY_ELTS_PER_THREAD" = 1, NC_ELTS_PER_THREAD: "NC_ELTS_PER_THREAD" = 1,
    }
}

impl AddChannelBiasesNchwParams {
    /// KataGo `compileOptions`.
    pub(crate) fn compile_options(&self) -> String {
        defines(&[
            ("XY_ELTS_PER_THREAD", self.XY_ELTS_PER_THREAD),
            ("NC_ELTS_PER_THREAD", self.NC_ELTS_PER_THREAD),
        ])
    }

    /// KataGo `isValid`.
    pub(crate) fn is_valid(&self) -> bool {
        (1..=4).contains(&self.XY_ELTS_PER_THREAD)
            && is_pow2(self.XY_ELTS_PER_THREAD)
            && (1..=8).contains(&self.NC_ELTS_PER_THREAD)
            && is_pow2(self.NC_ELTS_PER_THREAD)
    }
}

params! {
    /// KataGo `OpenCLParams::SpatialRMSNormParams`.
    SpatialRmsNormParams {
        TILE_SIZE: "TILE_SIZE" = 32, APPLY_ELTS_PER_THREAD: "APPLY_ELTS_PER_THREAD" = 1,
    }
}

impl SpatialRmsNormParams {
    /// KataGo `reduceCompileOptions`.
    pub(crate) fn reduce_compile_options(&self) -> String {
        defines(&[("TILE_SIZE", self.TILE_SIZE)])
    }

    /// KataGo `applyCompileOptions`.
    pub(crate) fn apply_compile_options(&self) -> String {
        defines(&[("APPLY_ELTS_PER_THREAD", self.APPLY_ELTS_PER_THREAD)])
    }

    /// KataGo `isValid`.
    pub(crate) fn is_valid(&self) -> bool {
        (1..=1024).contains(&self.TILE_SIZE)
            && is_pow2(self.TILE_SIZE)
            && (1..=32).contains(&self.APPLY_ELTS_PER_THREAD)
            && is_pow2(self.APPLY_ELTS_PER_THREAD)
    }
}

/// KataGo `OpenCLTuneParams`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "KataGo's flags, saved one per line"
)]
pub(crate) struct OpenCLTuneParams {
    pub x_gemm_direct: XGemmDirectParams,
    pub x_gemm: XGemmParams,
    pub can_use_fp16_storage: bool,
    pub can_use_fp16_compute: bool,
    pub can_use_fp16_tensor_cores: bool,
    pub can_use_fp16_tensor_cores_for_1x1: bool,
    pub should_use_fp16_storage: bool,
    pub should_use_fp16_compute: bool,
    pub x_gemm16: XGemmParams,
    pub should_use_fp16_tensor_cores: bool,
    pub should_use_fp16_tensor_cores_for_1x1: bool,
    pub h_gemm_wmma: HGemmWmmaParams,
    pub h_gemm_wmma_nchw: HGemmWmmaNchwParams,
    pub conv3x3: Conv3x3Params,
    pub conv5x5: Conv5x5Params,
    pub g_pool: GPoolParams,
    pub transformer: TransformerParams,
    pub transformer_rms_norm: TransformerRmsNormParams,
    pub point_wise: PointWiseParams,
    pub add_channel_biases_nchw: AddChannelBiasesNchwParams,
    pub spatial_rms_norm: SpatialRmsNormParams,
}

/// KataGo `TUNEPARAMS_VERSION_LINE`, for `TUNER_VERSION` 13.
const TUNEPARAMS_VERSION_LINE: &str = "VERSION=13";

/// KataGo `TUNER_VERSION`, which names the tune files.
pub(crate) const TUNER_VERSION: i32 = 13;

impl OpenCLTuneParams {
    /// KataGo `OpenCLTuneParams::isValid`.
    pub(crate) fn is_valid(&self) -> bool {
        self.x_gemm_direct.is_valid()
            && self.x_gemm.is_valid()
            && self.x_gemm16.is_valid()
            && self.h_gemm_wmma.is_valid()
            && self.h_gemm_wmma_nchw.is_valid()
            && self.conv3x3.is_valid()
            && self.conv5x5.is_valid()
            && self.g_pool.is_valid()
            && self.transformer.is_valid()
            && self.transformer_rms_norm.is_valid()
            && self.point_wise.is_valid()
            && self.add_channel_biases_nchw.is_valid()
            && self.spatial_rms_norm.is_valid()
            // "should" implies "can"
            && !(self.should_use_fp16_storage && !self.can_use_fp16_storage)
            && !(self.should_use_fp16_compute && !self.can_use_fp16_compute)
            && !(self.should_use_fp16_tensor_cores && !self.can_use_fp16_tensor_cores)
            && !(self.should_use_fp16_tensor_cores_for_1x1
                && !self.can_use_fp16_tensor_cores_for_1x1)
            // Tensor cores (batched or 1x1) require FP16 storage
            && !(self.can_use_fp16_tensor_cores && !self.can_use_fp16_storage)
            && !(self.can_use_fp16_tensor_cores_for_1x1 && !self.can_use_fp16_storage)
    }

    /// KataGo `getXGemmMPaddingMult`.
    pub(crate) fn get_xgemm_m_padding_mult(&self, fp16_compute: bool, tensor_cores: bool) -> i32 {
        if tensor_cores {
            self.h_gemm_wmma.MWG
        } else if fp16_compute {
            self.x_gemm16.MWG
        } else {
            self.x_gemm.MWG
        }
    }

    /// KataGo `getXGemmNPaddingMult`.
    pub(crate) fn get_xgemm_n_padding_mult(&self, fp16_compute: bool, tensor_cores: bool) -> i32 {
        if tensor_cores {
            self.h_gemm_wmma.NWG
        } else if fp16_compute {
            self.x_gemm16.NWG
        } else {
            self.x_gemm.NWG
        }
    }

    /// KataGo `getXGemmKPaddingMult`.
    pub(crate) fn get_xgemm_k_padding_mult(&self, fp16_compute: bool, tensor_cores: bool) -> i32 {
        if tensor_cores {
            self.h_gemm_wmma.KWG
        } else if fp16_compute {
            self.x_gemm16.KWG
        } else {
            self.x_gemm.KWG
        }
    }

    /// The padded spatial size of the NCHW layout: with WMMA for 1x1 convolutions, rounded up
    /// to MWARP (at least 16) so WMMA loads don't straddle spatial boundaries. KataGo
    /// `getPaddedNNXYLen`.
    pub(crate) fn get_padded_nn_xy_len(
        &self,
        nn_x_len: i32,
        nn_y_len: i32,
        tensor_cores_for_1x1: bool,
    ) -> i32 {
        if tensor_cores_for_1x1 {
            let spatial_alignment = 16.max(self.h_gemm_wmma_nchw.MWARP);
            super::helpers::round_up_to_multiple_int(
                (nn_x_len * nn_y_len) as usize,
                spatial_alignment as usize,
            )
        } else {
            nn_x_len * nn_y_len
        }
    }

    /// The file's text. KataGo `OpenCLTuneParams::save`, which writes it.
    pub(crate) fn to_file_text(self) -> String {
        let b = |x: bool| i32::from(x).to_string();
        let lines = [
            TUNEPARAMS_VERSION_LINE.to_owned(),
            "#canUseFP16Storage".to_owned(),
            b(self.can_use_fp16_storage),
            "#canUseFP16Compute".to_owned(),
            b(self.can_use_fp16_compute),
            "#canUseFP16TensorCores".to_owned(),
            b(self.can_use_fp16_tensor_cores),
            "#canUseFP16TensorCoresFor1x1".to_owned(),
            b(self.can_use_fp16_tensor_cores_for_1x1),
            "#shouldUseFP16Storage".to_owned(),
            b(self.should_use_fp16_storage),
            "#shouldUseFP16Compute".to_owned(),
            b(self.should_use_fp16_compute),
            "#shouldUseFP16TensorCores".to_owned(),
            b(self.should_use_fp16_tensor_cores),
            "#shouldUseFP16TensorCoresFor1x1".to_owned(),
            b(self.should_use_fp16_tensor_cores_for_1x1),
            "#xGemmDirect".to_owned(),
            self.x_gemm_direct.desc(),
            "#xGemm".to_owned(),
            self.x_gemm.desc(),
            "#xGemm16".to_owned(),
            self.x_gemm16.desc(),
            "#hGemmWmma".to_owned(),
            self.h_gemm_wmma.desc(),
            "#hGemmWmmaNCHW".to_owned(),
            self.h_gemm_wmma_nchw.desc(),
            "#conv3x3".to_owned(),
            self.conv3x3.desc(),
            "#conv5x5".to_owned(),
            self.conv5x5.desc(),
            "#gPool".to_owned(),
            self.g_pool.desc(),
            "#transformer".to_owned(),
            self.transformer.desc(),
            "#transformerRMSNorm".to_owned(),
            self.transformer_rms_norm.desc(),
            "#pointWise".to_owned(),
            self.point_wise.desc(),
            "#addChannelBiasesNCHW".to_owned(),
            self.add_channel_biases_nchw.desc(),
            "#spatialRMSNorm".to_owned(),
            self.spatial_rms_norm.desc(),
        ];
        lines.join("\n") + "\n"
    }

    /// KataGo `OpenCLTuneParams::save`.
    pub(crate) fn save(path: &Path, config: &Self) -> Result<(), String> {
        std::fs::write(path, config.to_file_text())
            .map_err(|e| format!("could not write {}: {e}", path.display()))
    }

    /// KataGo `OpenCLTuneParams::load`.
    pub(crate) fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("could not read {}: {e}", path.display()))?;
        Self::from_file_text(&path.display().to_string(), &text)
    }

    /// Parses the file's text, KataGo `OpenCLTuneParams::load`.
    pub(crate) fn from_file_text(filename: &str, text: &str) -> Result<Self, String> {
        // Global::stripComments drops from '#' to the end of each line.
        let lines: Vec<&str> = text
            .split('\n')
            .map(|l| l.split('#').next().unwrap_or("").trim())
            .filter(|l| !l.is_empty())
            .collect();
        if lines.is_empty() {
            return Err(format!(
                "OpenCLTuneParams::load: no params in file {filename}"
            ));
        }
        if lines[0] != TUNEPARAMS_VERSION_LINE {
            return Err(format!(
                "OpenCLTuneParams::load: expected first line to be {TUNEPARAMS_VERSION_LINE} in {filename}"
            ));
        }
        if lines.len() != 22 {
            return Err(format!(
                "OpenCLTuneParams::load: unexpected number of parameter lines in file {filename}"
            ));
        }
        let flag = |i: usize| -> Result<bool, String> {
            lines[i]
                .parse::<i32>()
                .map(|v| v != 0)
                .map_err(|_| format!("could not parse {} as an int in {filename}", lines[i]))
        };
        let mut c = Self {
            can_use_fp16_storage: flag(1)?,
            can_use_fp16_compute: flag(2)?,
            can_use_fp16_tensor_cores: flag(3)?,
            can_use_fp16_tensor_cores_for_1x1: flag(4)?,
            should_use_fp16_storage: flag(5)?,
            should_use_fp16_compute: flag(6)?,
            should_use_fp16_tensor_cores: flag(7)?,
            should_use_fp16_tensor_cores_for_1x1: flag(8)?,
            ..Self::default()
        };
        c.x_gemm_direct.fill_from_desc(filename, lines[9])?;
        c.x_gemm.fill_from_desc(filename, lines[10])?;
        c.x_gemm16.fill_from_desc(filename, lines[11])?;
        c.h_gemm_wmma.fill_from_desc(filename, lines[12])?;
        c.h_gemm_wmma_nchw.fill_from_desc(filename, lines[13])?;
        c.conv3x3.fill_from_desc(filename, lines[14])?;
        c.conv5x5.fill_from_desc(filename, lines[15])?;
        c.g_pool.fill_from_desc(filename, lines[16])?;
        c.transformer.fill_from_desc(filename, lines[17])?;
        c.transformer_rms_norm.fill_from_desc(filename, lines[18])?;
        c.point_wise.fill_from_desc(filename, lines[19])?;
        c.add_channel_biases_nchw
            .fill_from_desc(filename, lines[20])?;
        c.spatial_rms_norm.fill_from_desc(filename, lines[21])?;
        Ok(c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_valid() {
        assert!(OpenCLTuneParams::default().is_valid());
    }

    #[test]
    fn file_text_round_trips() {
        let mut p = OpenCLTuneParams::default();
        p.x_gemm.MWG = 64;
        p.x_gemm.MDIMC = 16;
        p.conv3x3.trans_local_size0 = 64;
        p.can_use_fp16_storage = true;
        let text = p.to_file_text();
        assert!(text.starts_with("VERSION=13\n#canUseFP16Storage\n1\n"));
        assert!(text.contains("transLocalSize0=64"));
        assert_eq!(OpenCLTuneParams::from_file_text("t", &text), Ok(p));
    }

    #[test]
    fn compile_options_are_katagos() {
        let p = OpenCLTuneParams::default();
        assert_eq!(
            p.conv3x3.compile_options(),
            "-DINTILE_XSIZE=4 -DINTILE_YSIZE=4 -DOUTTILE_XSIZE=2 -DOUTTILE_YSIZE=2 -DCONV_XSIZE=3 -DCONV_YSIZE=3 -DINTILE_XOFFSET=(-1) -DINTILE_YOFFSET=(-1)"
        );
        assert_eq!(
            p.g_pool.compile_options(),
            "-DXYSTRIDE=1 -DCHANNELSTRIDE=1 -DBATCHSTRIDE=1 -DLOCALSIZE_TOTAL=1"
        );
        assert_eq!(p.point_wise.compile_options(), "-DELTS_PER_THREAD=1");
    }

    #[test]
    fn a_bad_value_is_an_error() {
        let text = OpenCLTuneParams::default()
            .to_file_text()
            .replace("MWG=8", "MWG=x");
        assert!(OpenCLTuneParams::from_file_text("t", &text).is_err());
    }
}
