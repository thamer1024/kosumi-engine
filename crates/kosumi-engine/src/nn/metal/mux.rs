//! Server threads of one model on different devices: the GPU's net on some, the Neural Engine's
//! on the others, as KataGo 1.19.0's Metal backend runs them (`metalDeviceToUseThread<N>`,
//! `METAL_MUX_ANE` in `cpp/neuralnet/metalbackend.h`, `createComputeHandle` in
//! `metalbackend.cpp`). Each server thread takes its batches from the same queue, so the faster
//! device simply takes more of them.

use std::sync::Arc;

use super::super::backend::{
    BackendError, BatchPolicy, ComputeContext, ComputeHandle, HandleParams, ModelHeader,
};

/// KataGo's device number of the Neural Engine in `metalDeviceToUseThread<N>`. `METAL_MUX_ANE`.
pub(crate) const NEURAL_ENGINE_DEVICE: i32 = 100;

/// KataGo's device number of the GPU: a Mac has one.
pub(crate) const GPU_DEVICE: i32 = 0;

/// The devices of the server threads on a Mac with room for both nets, where the config names
/// neither the server threads nor their devices: two on the GPU and two on the Neural Engine,
/// the fastest of those measured on an M5, about 1.25 times the Neural Engine's alone with
/// b10c128 and 1.4 times with the human net (measured 2026-12-21).
pub(crate) const MIXED_BY_DEFAULT: [Device; 4] = [
    Device::Gpu,
    Device::Gpu,
    Device::NeuralEngine,
    Device::NeuralEngine,
];

/// The physical memory a Mac needs to mix both nets by default. The GPU's net adds about 0.8 to
/// 0.9 GB on an M5 (measured 2026-12-21), so Macs with 8 GB keep the Neural Engine's
/// net alone. Lowering it mixes on Macs that may then swap.
pub(crate) const MIX_MIN_MEMORY: u64 = 16 * 1024 * 1024 * 1024;

/// Whether a system mixes both nets by default: a Mac (never an iPad or iPhone, as with
/// `metalDeviceToUseThread<N>`) with at least [`MIX_MIN_MEMORY`].
pub(crate) fn mixes_by_default(macos: bool, physical_memory: u64) -> bool {
    macos && physical_memory >= MIX_MIN_MEMORY
}

/// Whether this system mixes both nets by default ([`mixes_by_default`]).
pub(crate) fn mixes_here() -> bool {
    mixes_by_default(cfg!(target_os = "macos"), physical_memory())
}

/// This system's physical memory in bytes; 0 off Apple's systems, where no Mac mixes.
fn physical_memory() -> u64 {
    #[cfg(target_vendor = "apple")]
    {
        objc2_foundation::NSProcessInfo::processInfo().physicalMemory()
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        0
    }
}

/// Where a server thread runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Device {
    Gpu,
    NeuralEngine,
}

impl Device {
    /// The device of KataGo's number, `None` for a number it is not.
    pub(crate) fn from_katago(number: i32) -> Option<Self> {
        match number {
            GPU_DEVICE => Some(Self::Gpu),
            NEURAL_ENGINE_DEVICE => Some(Self::NeuralEngine),
            _ => None,
        }
    }
}

/// Both nets of one model, each server thread on the device `devices` gives it.
pub(crate) struct Mux {
    gpu: Arc<dyn ComputeContext>,
    neural_engine: Arc<dyn ComputeContext>,
    devices: Vec<Device>,
}

impl Mux {
    /// `devices` has a device for each server thread, both kinds among them.
    pub(crate) fn new(
        gpu: Arc<dyn ComputeContext>,
        neural_engine: Arc<dyn ComputeContext>,
        devices: Vec<Device>,
    ) -> Self {
        Self {
            gpu,
            neural_engine,
            devices,
        }
    }

    /// The device of server thread `index`; threads beyond the list take its last device, as
    /// a config that names fewer threads than run would leave them on its default.
    fn device_of(&self, index: usize) -> Device {
        self.devices
            .get(index)
            .or(self.devices.last())
            .copied()
            .unwrap_or(Device::Gpu)
    }

    /// The server threads on `device`, as "0, 1".
    fn threads_on(&self, device: Device) -> String {
        let on: Vec<String> = (0..self.devices.len())
            .filter(|&i| self.devices[i] == device)
            .map(|i| i.to_string())
            .collect();
        on.join(", ")
    }
}

impl ComputeContext for Mux {
    fn name(&self) -> &'static str {
        "GPU and Neural Engine"
    }

    fn device(&self) -> String {
        format!(
            "{} on server threads {}; {} on server threads {}",
            self.gpu.device(),
            self.threads_on(Device::Gpu),
            self.neural_engine.device(),
            self.threads_on(Device::NeuralEngine)
        )
    }

    /// The GPU's, which sizes the batches; the Neural Engine's net takes any batch.
    fn batch_policy(&self) -> BatchPolicy {
        self.gpu.batch_policy()
    }

    fn default_server_threads(&self) -> usize {
        self.devices.len()
    }

    fn model_header(&self) -> &ModelHeader {
        self.gpu.model_header()
    }

    fn create_handle(
        self: Arc<Self>,
        params: &HandleParams,
    ) -> Result<Box<dyn ComputeHandle>, BackendError> {
        match self.device_of(params.server_thread_idx) {
            Device::Gpu => Arc::clone(&self.gpu).create_handle(params),
            Device::NeuralEngine => Arc::clone(&self.neural_engine).create_handle(params),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::backend::{NetInput, NetOutput};

    /// A context whose handles say which context made them.
    struct Named(&'static str, ModelHeader);

    struct NamedHandle(&'static str);

    impl ComputeContext for Named {
        fn name(&self) -> &'static str {
            self.0
        }
        fn batch_policy(&self) -> BatchPolicy {
            BatchPolicy::Dynamic
        }
        fn model_header(&self) -> &ModelHeader {
            &self.1
        }
        fn create_handle(
            self: Arc<Self>,
            _: &HandleParams,
        ) -> Result<Box<dyn ComputeHandle>, BackendError> {
            Ok(Box::new(NamedHandle(self.0)))
        }
    }

    impl ComputeHandle for NamedHandle {
        fn is_using_fp16(&self) -> bool {
            false
        }
        fn get_output(&mut self, _: &NetInput<'_>) -> Result<NetOutput, BackendError> {
            Err(BackendError(self.0.to_owned()))
        }
    }

    fn mux(devices: Vec<Device>) -> Arc<Mux> {
        let header = ModelHeader::made_up();
        Arc::new(Mux::new(
            Arc::new(Named("gpu", header.clone())),
            Arc::new(Named("ane", header)),
            devices,
        ))
    }

    /// Which context made server thread `index`'s handle.
    fn made_by(mux: &Arc<Mux>, index: usize) -> String {
        let params = HandleParams {
            max_batch_size: 1,
            server_thread_idx: index,
        };
        let mut handle = Arc::clone(mux).create_handle(&params).unwrap();
        let input = NetInput {
            batch: 0,
            x_len: 0,
            y_len: 0,
            spatial: &[],
            global: &[],
            meta: None,
        };
        handle.get_output(&input).unwrap_err().0
    }

    #[test]
    fn each_server_thread_runs_on_its_device() {
        use Device::{Gpu, NeuralEngine};
        let m = mux(vec![Gpu, Gpu, NeuralEngine, NeuralEngine]);
        let made: Vec<String> = (0..4).map(|i| made_by(&m, i)).collect();
        assert_eq!(made, ["gpu", "gpu", "ane", "ane"]);
        // A thread beyond the list takes its last device.
        assert_eq!(made_by(&m, 7), "ane");
        assert_eq!(m.default_server_threads(), 4);
        assert_eq!(m.threads_on(Gpu), "0, 1");
        assert_eq!(m.threads_on(NeuralEngine), "2, 3");
    }

    #[test]
    fn only_a_mac_with_16_gb_mixes_by_default() {
        const GB: u64 = 1024 * 1024 * 1024;
        assert!(mixes_by_default(true, 16 * GB));
        assert!(mixes_by_default(true, 64 * GB));
        assert!(!mixes_by_default(true, 16 * GB - 1));
        assert!(!mixes_by_default(true, 8 * GB));
        assert!(!mixes_by_default(false, 64 * GB));
        let on = |d: Device| MIXED_BY_DEFAULT.iter().filter(|&&x| x == d).count();
        assert_eq!((on(Device::Gpu), on(Device::NeuralEngine)), (2, 2));
        assert_eq!(mux(MIXED_BY_DEFAULT.to_vec()).default_server_threads(), 4);
    }

    #[test]
    fn katagos_device_numbers_are_the_gpu_and_the_neural_engine() {
        assert_eq!(Device::from_katago(0), Some(Device::Gpu));
        assert_eq!(Device::from_katago(100), Some(Device::NeuralEngine));
        assert_eq!(Device::from_katago(1), None);
    }
}
