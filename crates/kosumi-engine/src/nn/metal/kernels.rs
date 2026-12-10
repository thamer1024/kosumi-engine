//! The table of kernels and how one is picked for each operation, as Metal Fused
//! `mf_kernel_registry.mm`: the same operation has a version for each tier of the GPU
//! (`tensorops`, `simdgroup`), and the version is picked by what the GPU has and a priority.
//! `MF_KERNELS=auto` (the default), `tensorops` or `simdgroup` pins the family.

/// What the GPU has, as bits. Metal Fused `MFCap`.
pub(crate) mod cap {
    /// `simdgroup_matrix` (A14, M1 or later), with the simdgroup shaders built.
    pub(crate) const SIMDGROUP_MATRIX: u32 = 1 << 0;
    /// TensorOps (Metal 4: macOS and iPadOS 26 or later), with the tensorops shaders built.
    pub(crate) const TENSOROPS: u32 = 1 << 1;
    /// The GPU's Neural Accelerators (A19, M5 or later), on which TensorOps run fast.
    pub(crate) const NEURAL_ACCELERATOR: u32 = 1 << 2;
    /// Dynamic Caching (A17 Pro, M3 or later).
    pub(crate) const DYNAMIC_CACHING: u32 = 1 << 3;
}

/// The caps as text, for logs. Metal Fused `mfCapsString`.
pub(crate) fn caps_string(caps: u32) -> String {
    let names = [
        (cap::SIMDGROUP_MATRIX, "simdgroup"),
        (cap::TENSOROPS, "tensorops"),
        (cap::NEURAL_ACCELERATOR, "neuralAccelerator"),
        (cap::DYNAMIC_CACHING, "dynamicCaching"),
    ];
    let s: Vec<&str> = names
        .iter()
        .filter(|(bit, _)| caps & bit != 0)
        .map(|(_, name)| *name)
        .collect();
    if s.is_empty() {
        "none".to_owned()
    } else {
        s.join("+")
    }
}

/// One version of an operation. Metal Fused `MFKernelVariant`.
struct Variant {
    op: &'static str,
    kernel: &'static str,
    family: &'static str,
    required: u32,
    preferred_with: u32,
    priority: i32,
    tile_m: u32,
    tile_n: u32,
    simdgroups: u32,
}

const fn v(
    op: &'static str,
    kernel: &'static str,
    family: &'static str,
    (required, preferred_with, priority): (u32, u32, i32),
    (tile_m, tile_n, simdgroups): (u32, u32, u32),
) -> Variant {
    Variant {
        op,
        kernel,
        family,
        required,
        preferred_with,
        priority,
        tile_m,
        tile_n,
        simdgroups,
    }
}

const COMMON: (u32, u32, i32) = (0, 0, 0);
const TOPS: (u32, u32, i32) = (cap::TENSOROPS, cap::NEURAL_ACCELERATOR, 10);
const SIMD: (u32, u32, i32) = (cap::SIMDGROUP_MATRIX, 0, 50);

/// Metal Fused `kVariants`. TensorOps win only with the Neural Accelerators (110 against 50);
/// on M1 to M4 they may run, but how fast is not known.
const VARIANTS: &[Variant] = &[
    v("pack_input", "mf_pack_input", "common", COMMON, (0, 0, 0)),
    v("bn_act_mask", "mf_bn_act_mask", "common", COMMON, (0, 0, 0)),
    v("gpool", "mf_gpool", "common", COMMON, (0, 0, 0)),
    v("matvec", "mf_matvec", "common", COMMON, (0, 0, 0)),
    v(
        "unpack_spatial",
        "mf_unpack_spatial",
        "common",
        COMMON,
        (0, 0, 0),
    ),
    v("rmsnorm", "mf_rmsnorm", "common", COMMON, (0, 0, 4)),
    v("rope", "mf_rope", "common", COMMON, (0, 0, 0)),
    v("attention", "mf_attention", "common", COMMON, (0, 0, 4)),
    v(
        "attention",
        "mf_attention_tensorops",
        "tensorops",
        TOPS,
        (16, 0, 4),
    ),
    v("swiglu", "mf_swiglu", "common", COMMON, (0, 0, 0)),
    v(
        "rms_rowscale",
        "mf_rms_rowscale",
        "common",
        COMMON,
        (0, 0, 4),
    ),
    v("conv", "mf_conv_tensorops", "tensorops", TOPS, (64, 32, 4)),
    v("conv", "mf_conv_simdgroup", "simdgroup", SIMD, (64, 32, 4)),
    v(
        "conv_wide",
        "mf_conv_tensorops_64x64",
        "tensorops",
        TOPS,
        (64, 64, 4),
    ),
    v(
        "conv_wide",
        "mf_conv_simdgroup_64x64",
        "simdgroup",
        SIMD,
        (64, 64, 4),
    ),
    v(
        "conv_small",
        "mf_conv_simdgroup_32x64",
        "simdgroup",
        SIMD,
        (32, 64, 4),
    ),
    v("wino_input", "mf_wino_input", "common", COMMON, (0, 0, 0)),
    v("wino_output", "mf_wino_output", "common", COMMON, (0, 0, 0)),
    v(
        "wino_gemm",
        "mf_wino_gemm_tensorops",
        "tensorops",
        TOPS,
        (64, 64, 4),
    ),
    v(
        "wino_gemm",
        "mf_wino_gemm_simdgroup",
        "simdgroup",
        SIMD,
        (64, 64, 4),
    ),
    // tileN = 128 counts the weights' columns (64 of linear1 and 64 of the gate); 64 come out.
    v(
        "linear_swiglu",
        "mf_linear_swiglu_tensorops",
        "tensorops",
        TOPS,
        (64, 128, 4),
    ),
];

/// A picked kernel. Metal Fused `MFKernelChoice`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Kernel {
    /// The kernel's name in the shaders.
    pub name: &'static str,
    /// "tensorops", "simdgroup" or "common".
    pub family: &'static str,
    /// The output tile of a matrix kernel, for the dispatch.
    pub tile_m: u32,
    /// As `tile_m`, across.
    pub tile_n: u32,
    /// Simdgroups in a threadgroup.
    pub simdgroups: u32,
    /// Why it was picked, for logs.
    pub reason: String,
}

/// Picks the version of `op` for a GPU with `caps`, among those `available` builds. `family`
/// pins the family over `forced` (`MF_KERNELS`); "common" versions are always candidates.
/// Metal Fused `mfSelectKernel`.
///
/// # Errors
///
/// No version can be had, with why.
pub(crate) fn select(
    op: &str,
    caps: u32,
    family: Option<&str>,
    forced: Option<&str>,
    available: &dyn Fn(&'static str) -> bool,
) -> Result<Kernel, String> {
    let forced = family.or(forced).filter(|f| !f.is_empty() && *f != "auto");
    let mut cands: Vec<(&Variant, i32)> = VARIANTS
        .iter()
        .filter(|v| v.op == op && v.required & !caps == 0)
        .filter(|v| forced.is_none_or(|f| v.family == "common" || v.family == f))
        .map(|v| {
            let preferred = v.preferred_with != 0 && v.preferred_with & caps == v.preferred_with;
            (v, v.priority + if preferred { 100 } else { 0 })
        })
        .collect();
    cands.sort_by_key(|&(_, score)| std::cmp::Reverse(score));
    let mut tried = Vec::new();
    let forced_note = forced.map_or_else(String::new, |f| format!(", MF_KERNELS={f}"));
    for (v, score) in cands {
        if !available(v.kernel) {
            tried.push(format!("{} unavailable", v.kernel));
            continue;
        }
        let tried_note = if tried.is_empty() {
            String::new()
        } else {
            format!(" ({})", tried.join(", "))
        };
        return Ok(Kernel {
            name: v.kernel,
            family: v.family,
            tile_m: v.tile_m,
            tile_n: v.tile_n,
            simdgroups: v.simdgroups,
            reason: format!(
                "caps={}{forced_note}, score={score}{tried_note}",
                caps_string(caps)
            ),
        });
    }
    let tried_note = if tried.is_empty() {
        String::new()
    } else {
        format!("; {}", tried.join(", "))
    };
    Err(format!(
        "no usable kernel for {op} (caps={}{forced_note}{tried_note})",
        caps_string(caps)
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all(_: &'static str) -> bool {
        true
    }

    #[test]
    fn tensorops_win_only_with_neural_accelerators() {
        let m4 = cap::SIMDGROUP_MATRIX | cap::TENSOROPS;
        assert_eq!(
            select("conv", m4, None, None, &all).unwrap().name,
            "mf_conv_simdgroup"
        );
        let m5 = m4 | cap::NEURAL_ACCELERATOR;
        assert_eq!(
            select("conv", m5, None, None, &all).unwrap().name,
            "mf_conv_tensorops"
        );
        assert_eq!(
            select("conv", m5, None, Some("simdgroup"), &all)
                .unwrap()
                .name,
            "mf_conv_simdgroup"
        );
        assert_eq!(
            select("pack_input", m5, None, Some("simdgroup"), &all)
                .unwrap()
                .name,
            "mf_pack_input"
        );
    }

    #[test]
    fn missing_kernels_fall_to_the_next() {
        let m5 = cap::SIMDGROUP_MATRIX | cap::TENSOROPS | cap::NEURAL_ACCELERATOR;
        let k = select("conv", m5, None, None, &|k| !k.contains("tensorops")).unwrap();
        assert_eq!(k.name, "mf_conv_simdgroup");
        assert!(
            k.reason.contains("mf_conv_tensorops unavailable"),
            "{}",
            k.reason
        );
        assert!(select("conv", 0, None, None, &all).is_err());
        assert!(select("linear_swiglu", cap::SIMDGROUP_MATRIX, None, None, &all).is_err());
    }
}
