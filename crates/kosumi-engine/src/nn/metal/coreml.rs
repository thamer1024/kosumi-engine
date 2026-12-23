//! The Neural Engine through Core ML, as the Neural Engine threads of KataGo 1.19.0's Metal
//! backend (`metalDeviceToUseThread<N> = 100`, `CoreMLComputeHandle` in
//! `cpp/neuralnet/metalbackend.swift`). KataGo converts the model to Core ML each time it
//! starts (`katagocoreml`, `CoreMLConversion::convertModelToTemp` in `metalbackend.cpp`); here
//! the model is converted and compiled ahead of time (`tools/coreml-convert`) and the engine
//! loads the compiled model, so that the converter, its protobuf and its four thousand lines
//! stay out of the engine and an app ships the compiled model (DIFFERENCES.md).
//!
//! A convolutional net runs here by default where its compiled model is in the folder the
//! config's `coremlModelDir` names, or else `KOSUMI_COREML_DIR` (`metal::metal_backend`). Each
//! evaluator runs 2 server threads unless the config says (`numNNServerThreadsPerModel`).

use std::path::{Path, PathBuf};
use std::sync::Arc;

#[cfg(target_vendor = "apple")]
mod device;

use super::super::backend::ComputeContext;
use super::super::net_header::NetHeader;

/// The environment variable naming the folder of the compiled Core ML models when the config
/// does not, for tools and tests that read no config.
const COREML_DIR_ENV: &str = "KOSUMI_COREML_DIR";

/// The extension of a compiled Core ML model, as `xcrun coremlcompiler compile` writes it.
const COMPILED_EXTENSION: &str = "mlmodelc";

/// The names of the inputs and outputs of KataGo's converter. KataGo 1.19.0
/// `metalbackend.swift` `CoreMLComputeHandle.IONames`.
pub(crate) mod io_names {
    /// The spatial features, `[1, c, y, x]`.
    pub(crate) const SPATIAL: &str = "spatial_input";
    /// The global features, `[1, c]`.
    pub(crate) const GLOBAL: &str = "global_input";
    /// The board's mask, channel 0 of the spatial features, `[1, 1, y, x]`.
    pub(crate) const MASK: &str = "input_mask";
    /// The SGF metadata, `[1, c]`, for a model with a metadata encoder.
    pub(crate) const META: &str = "meta_input";
    /// The policy logits, `[1, c, y, x]`.
    pub(crate) const POLICY: &str = "policy_p2_conv";
    /// The pass logits, `[1, c]`.
    pub(crate) const POLICY_PASS: &str = "policy_pass";
    /// The win, loss and no-result logits, `[1, 3]`.
    pub(crate) const VALUE: &str = "value_v3_bias";
    /// The score values, `[1, c]`.
    pub(crate) const SCORE_VALUE: &str = "value_sv3_bias";
    /// The ownership before `tanh`, `[1, 1, y, x]`.
    pub(crate) const OWNERSHIP: &str = "value_ownership_conv";
}

/// The compiled Core ML model of the model named `name` (its internal name) for nets of
/// `nn_x × nn_y`, as `tools/coreml-convert` names it: with the mask, for boards up to that
/// size, or `exact`, converted without the mask's work for boards that all fill the net
/// (KataGo's `optimize_identity_mask`).
fn model_file(dir: &Path, name: &str, (nn_x, nn_y): (usize, usize), exact: bool) -> PathBuf {
    let kind = if exact { ".exact" } else { "" };
    dir.join(format!("{name}.{nn_x}x{nn_y}{kind}.{COMPILED_EXTENSION}"))
}

/// The model to load: the exact one where every board fills the net and `dir` holds it, else
/// the one with the mask, which computes the same for such boards, a little slower.
fn model_to_load(dir: &Path, name: &str, len: (usize, usize), exact: bool) -> PathBuf {
    let without_mask = model_file(dir, name, len, true);
    if exact && without_mask.exists() {
        without_mask
    } else {
        model_file(dir, name, len, false)
    }
}

/// The values of an array whose element at index `i` is at `storage[Σ i_k × strides[k]]`,
/// in row-major order: Core ML may give its outputs with gaps between rows. KataGo 1.19.0
/// `metalbackend.swift` `CoreMLComputeHandle.copyMultiArray`.
///
/// # Errors
///
/// The storage is shorter than the shape and strides reach.
fn dense(storage: &[f32], shape: &[usize], strides: &[usize]) -> Result<Vec<f32>, String> {
    if shape.len() != strides.len() {
        return Err(format!(
            "an array of {} dimensions with {} strides",
            shape.len(),
            strides.len()
        ));
    }
    let count: usize = shape.iter().product();
    if count == 0 {
        return Ok(Vec::new());
    }
    let reach = shape
        .iter()
        .zip(strides)
        .map(|(&n, &s)| (n - 1) * s)
        .sum::<usize>()
        + 1;
    if storage.len() < reach {
        return Err(format!(
            "an array that reaches {reach} values but holds {}",
            storage.len()
        ));
    }
    let mut out = Vec::with_capacity(count);
    let mut index = vec![0; shape.len()];
    for _ in 0..count {
        let offset: usize = index.iter().zip(strides).map(|(&i, &s)| i * s).sum();
        out.push(storage[offset]);
        for k in (0..shape.len()).rev() {
            index[k] += 1;
            if index[k] < shape[k] {
                break;
            }
            index[k] = 0;
        }
    }
    Ok(out)
}

/// The folder in `KOSUMI_COREML_DIR`, if set.
pub(crate) fn env_dir() -> Option<PathBuf> {
    std::env::var_os(COREML_DIR_ENV)
        .filter(|d| !d.is_empty())
        .map(PathBuf::from)
}

/// Whether `dir` holds the model named `name` (its internal name) compiled for nets of `len`
/// ([`model_to_load`]).
pub(crate) fn has_model(dir: &Path, name: &str, len: (usize, usize), exact: bool) -> bool {
    model_to_load(dir, name, len, exact).exists()
}

/// The Neural Engine's net for the model of `header` at `nn_x × nn_y`, from the compiled model in `dir`
/// ([`model_to_load`]).
///
/// # Errors
///
/// The model is not there, Core ML could not load it, or this is not an Apple system.
pub(crate) fn open(
    header: &NetHeader,
    nn_x: usize,
    nn_y: usize,
    dir: &Path,
    exact: bool,
) -> Result<Arc<dyn ComputeContext>, String> {
    let name = &header.model.name;
    let path = model_to_load(dir, name, (nn_x, nn_y), exact);
    let without_mask = path == model_file(dir, name, (nn_x, nn_y), true);
    open_at(header, (nn_x, nn_y), path, without_mask)
}

#[cfg(target_vendor = "apple")]
fn open_at(
    header: &NetHeader,
    len: (usize, usize),
    path: PathBuf,
    without_mask: bool,
) -> Result<Arc<dyn ComputeContext>, String> {
    Ok(Arc::new(device::CoreMlNet::open(
        header,
        len,
        path,
        without_mask,
    )?))
}

#[cfg(not(target_vendor = "apple"))]
fn open_at(
    _header: &NetHeader,
    _len: (usize, usize),
    _path: PathBuf,
    _without_mask: bool,
) -> Result<Arc<dyn ComputeContext>, String> {
    Err("Core ML is only on Apple's systems".to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_model_is_named_by_the_model_and_the_net_size() {
        let path = model_file(Path::new("models"), "kata1-b10c128", (19, 13), false);
        assert_eq!(
            path,
            Path::new("models").join("kata1-b10c128.19x13.mlmodelc")
        );
        let exact = model_file(Path::new("models"), "kata1-b10c128", (9, 9), true);
        assert_eq!(
            exact,
            Path::new("models").join("kata1-b10c128.9x9.exact.mlmodelc")
        );
    }

    #[test]
    fn the_model_without_the_mask_is_loaded_only_for_exact_boards_where_it_is() {
        let dir = std::env::temp_dir().join(format!("kosumi-coreml-exact-{}", std::process::id()));
        let (name, len) = ("b6c96-test", (19, 19));
        let masked = model_file(&dir, name, len, false);
        let exact = model_file(&dir, name, len, true);
        std::fs::create_dir_all(&masked).unwrap();
        // Without the exact model, the one with the mask runs exact boards too.
        assert_eq!(model_to_load(&dir, name, len, true), masked);
        std::fs::create_dir_all(&exact).unwrap();
        assert_eq!(model_to_load(&dir, name, len, true), exact);
        assert_eq!(model_to_load(&dir, name, len, false), masked);
        // The exact model alone does not run boards that may be smaller.
        std::fs::remove_dir_all(&masked).unwrap();
        assert!(has_model(&dir, name, len, true));
        assert!(!has_model(&dir, name, len, false));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_model_is_found_only_where_it_was_compiled_for_the_net_size() {
        let dir = std::env::temp_dir().join(format!("kosumi-coreml-{}", std::process::id()));
        let name = "b6c96-test";
        std::fs::create_dir_all(model_file(&dir, name, (19, 19), false)).unwrap();
        assert!(has_model(&dir, name, (19, 19), false));
        assert!(!has_model(&dir, name, (13, 13), false));
        assert!(!has_model(&dir.join("elsewhere"), name, (19, 19), false));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn contiguous_values_are_read_as_they_are() {
        let storage = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let out = dense(&storage, &[1, 2, 3], &[6, 3, 1]).unwrap();
        assert_eq!(out, storage);
    }

    #[test]
    fn gaps_between_rows_are_skipped() {
        // Two rows of 3, each padded to 4.
        let storage = [1.0, 2.0, 3.0, -1.0, 4.0, 5.0, 6.0];
        let out = dense(&storage, &[2, 3], &[4, 1]).unwrap();
        assert_eq!(out, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn transposed_strides_give_row_major_values() {
        // Stored column-major: [[1, 2, 3], [4, 5, 6]] as 1, 4, 2, 5, 3, 6.
        let storage = [1.0, 4.0, 2.0, 5.0, 3.0, 6.0];
        let out = dense(&storage, &[2, 3], &[1, 2]).unwrap();
        assert_eq!(out, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn storage_too_short_for_its_strides_is_refused() {
        assert!(dense(&[1.0, 2.0, 3.0], &[2, 3], &[4, 1]).is_err());
        assert!(dense(&[1.0], &[2], &[1, 1]).is_err());
    }

    #[test]
    fn an_empty_array_has_no_values() {
        assert_eq!(
            dense(&[], &[1, 0, 3], &[0, 3, 1]).unwrap(),
            Vec::<f32>::new()
        );
    }
}
