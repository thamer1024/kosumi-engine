//! How the NN server threads' batches are sized for a backend's batch policy: KataGo
//! `Setup::computeFixedShapeMaxBatchSize` (`cpp/program/setup.cpp`), and KataGo 1.19.0's
//! `metalPadBatch` (`cpp/neuralnet/metalbackend.cpp` `metalPadsBatch`, lightvector/KataGo#1270),
//! taken ahead of the rest of 1.19.0 (DIFFERENCES.md), and the GPU backends' server threads.

use crate::config::{Config, ConfigError};
#[cfg(feature = "metal")]
use crate::nn::metal::{Device, NEURAL_ENGINE_DEVICE, PadBatch};

/// The smallest batch size of a backend that pads every batch. KataGo 1.19.0
/// `Setup::computeFixedShapeMaxBatchSize` takes 1 outside its ONNX backend: a floor of 2 would
/// pad every single evaluation to 2 rows when one or two search threads run, which costs much
/// more on Metal. Raising it pads more rows on every evaluation at low thread counts.
const FIXED_SHAPE_MIN_BATCH_SIZE: i32 = 1;

/// The batch size of a backend that pads every batch up to it: about half the evaluations
/// expected at once, so that the padding stays cheap. KataGo 1.19.0
/// `Setup::computeFixedShapeMaxBatchSize` with one device, as this engine uses one GPU.
pub(crate) fn fixed_shape_max_batch_size(expected_concurrent_evals: i32) -> i32 {
    FIXED_SHAPE_MIN_BATCH_SIZE.max(expected_concurrent_evals.saturating_add(1) / 2)
}

/// Whether KataGo's MPSGraph net runs every batch at the max batch size. KataGo 1.19.0
/// `metalPadsBatch`: `metalPadBatch` in the config, or with `auto` (the default) only when the
/// config does not set `nnMaxBatchSize`, which configs size for dynamic batches: padding every
/// batch up to it would multiply the GPU's work.
///
/// # Errors
///
/// `metalPadBatch` is not a bool or `auto`.
#[cfg(feature = "metal")]
pub(crate) fn metal_pad_batch(config: &Config) -> Result<PadBatch, ConfigError> {
    let asked = if config.contains("metalPadBatch") {
        config.get_enabled("metalPadBatch")?
    } else {
        None
    };
    let pads = asked.unwrap_or_else(|| !config.contains("nnMaxBatchSize"));
    Ok(if pads {
        PadBatch::Fixed
    } else {
        PadBatch::Dynamic
    })
}

/// The device of each server thread that the config names, KataGo 1.19.0's
/// `metalDeviceToUseThread<N>` (`cpp/program/setup.cpp`, `cpp/neuralnet/metalbackend.cpp`): 0
/// for the GPU, 100 for the Neural Engine, for threads 0 to `numNNServerThreadsPerModel - 1`, a
/// thread not named on the GPU as in KataGo. `None` where the config names none. Mixing both on
/// an iPad or iPhone is refused, to keep within their memory (decided 2026-12-21).
///
/// # Errors
///
/// A device is not 0 or 100, or both are mixed on iOS.
#[cfg(feature = "metal")]
pub(crate) fn metal_devices(config: &Config) -> Result<Option<Vec<Device>>, ConfigError> {
    let threads = if config.contains("numNNServerThreadsPerModel") {
        config.get_int("numNNServerThreadsPerModel", 1, 1024)?
    } else {
        1
    };
    let keys: Vec<String> = (0..threads)
        .map(|i| format!("metalDeviceToUseThread{i}"))
        .collect();
    if !keys.iter().any(|k| config.contains(k)) {
        return Ok(None);
    }
    let mut devices = Vec::with_capacity(keys.len());
    for key in &keys {
        let number = if config.contains(key) {
            config.get_int(key, 0, NEURAL_ENGINE_DEVICE)?
        } else {
            0
        };
        let device = Device::from_katago(number).ok_or_else(|| {
            ConfigError::Parse(format!(
                "{key} = {number}: a Mac has the GPU (0) and the Neural Engine (100)"
            ))
        })?;
        devices.push(device);
    }
    let mixed = devices.contains(&Device::Gpu) && devices.contains(&Device::NeuralEngine);
    if mixed && cfg!(target_os = "ios") {
        return Err(ConfigError::Parse(
            "metalDeviceToUseThread<N>: the GPU and the Neural Engine are not mixed on iOS, \
             to keep within its memory"
                .to_owned(),
        ));
    }
    Ok(Some(devices))
}

/// Whether the config leaves the server threads to the backend: it names neither how many
/// (`numNNServerThreadsPerModel`) nor the device of the first (`metalDeviceToUseThread0`, the
/// only one [`metal_devices`] reads without the count), so a Mac with room may mix the GPU and
/// the Neural Engine (`nn::metal::mux::mixes_here`, decided 2026-12-21).
#[cfg(feature = "metal")]
pub(crate) fn server_threads_left_to_backend(config: &Config) -> bool {
    !config.contains("numNNServerThreadsPerModel") && !config.contains("metalDeviceToUseThread0")
}

/// A GPU backend's server threads: `numNNServerThreadsPerModel`, else the backend's `default`,
/// which KataGo takes as 1 and the Neural Engine as 2 (`ComputeContext::default_server_threads`).
///
/// # Errors
///
/// `numNNServerThreadsPerModel` is not a number from 1 to 1024.
pub(crate) fn gpu_server_threads(config: &Config, default: usize) -> Result<i32, ConfigError> {
    if config.contains("numNNServerThreadsPerModel") {
        config.get_int("numNNServerThreadsPerModel", 1, 1024)
    } else {
        Ok(i32::try_from(default).unwrap_or(1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fixed_shape_is_about_half_the_concurrent_evaluations() {
        let sizes: Vec<i32> = [0, 1, 2, 3, 4, 8, 16]
            .into_iter()
            .map(fixed_shape_max_batch_size)
            .collect();
        assert_eq!(sizes, [1, 1, 1, 2, 2, 4, 8]);
        assert_eq!(fixed_shape_max_batch_size(i32::MAX), i32::MAX / 2);
    }

    #[test]
    fn server_threads_are_the_configs_else_the_backends() {
        let threads =
            |text: &str, default| gpu_server_threads(&Config::parse_str(text).unwrap(), default);
        assert_eq!(threads("", 1).unwrap(), 1);
        assert_eq!(threads("", 2).unwrap(), 2);
        assert_eq!(threads("numNNServerThreadsPerModel = 3", 2).unwrap(), 3);
        assert!(threads("numNNServerThreadsPerModel = 0", 2).is_err());
    }

    #[cfg(feature = "metal")]
    #[test]
    fn the_devices_of_the_server_threads_are_katagos() {
        let devices = |text: &str| metal_devices(&Config::parse_str(text).unwrap());
        assert_eq!(devices("").unwrap(), None);
        assert_eq!(devices("numNNServerThreadsPerModel = 2").unwrap(), None);
        let ane = "numNNServerThreadsPerModel = 2\nmetalDeviceToUseThread0 = 100\nmetalDeviceToUseThread1 = 100";
        assert_eq!(
            devices(ane).unwrap(),
            Some(vec![Device::NeuralEngine, Device::NeuralEngine])
        );
        // A thread not named runs on the GPU, as in KataGo.
        let one = "numNNServerThreadsPerModel = 2\nmetalDeviceToUseThread1 = 100";
        if cfg!(target_os = "ios") {
            assert!(devices(one).is_err());
        } else {
            assert_eq!(
                devices(one).unwrap(),
                Some(vec![Device::Gpu, Device::NeuralEngine])
            );
        }
        assert!(devices("metalDeviceToUseThread0 = 1").is_err());
        assert!(devices("metalDeviceToUseThread0 = 101").is_err());
    }

    #[cfg(feature = "metal")]
    #[test]
    fn a_config_naming_server_threads_keeps_them() {
        let left = |text: &str| server_threads_left_to_backend(&Config::parse_str(text).unwrap());
        assert!(left(""));
        assert!(left("nnMaxBatchSize = 8"));
        assert!(!left("numNNServerThreadsPerModel = 2"));
        assert!(!left("metalDeviceToUseThread0 = 100"));
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_pads_unless_the_config_sizes_its_batches() {
        let pad = |text: &str| metal_pad_batch(&Config::parse_str(text).unwrap());
        assert_eq!(pad("").unwrap(), PadBatch::Fixed);
        assert_eq!(pad("metalPadBatch = auto").unwrap(), PadBatch::Fixed);
        assert_eq!(pad("nnMaxBatchSize = 16").unwrap(), PadBatch::Dynamic);
        assert_eq!(pad("metalPadBatch = false").unwrap(), PadBatch::Dynamic);
        let both = "metalPadBatch = true\nnnMaxBatchSize = 16";
        assert_eq!(pad(both).unwrap(), PadBatch::Fixed);
        assert!(pad("metalPadBatch = sometimes").is_err());
    }
}
