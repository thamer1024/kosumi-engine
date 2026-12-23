//! KataGo's CUDA kernels, loaded from the PTX that `tools/build_cuda_ptx.py` builds.

use std::collections::HashMap;
use std::sync::Arc;

use cudarc::driver::sys::CUdevice_attribute;
use cudarc::driver::{CudaContext, CudaFunction};
use cudarc::nvrtc::Ptx;

use crate::nn::backend::BackendError;
use crate::nn::backend::err;

/// The kernels for compute capability 7.5 up to 8.0, the first KataGo's CUDA 13 build supports.
const PTX_75: &str = include_str!("kernels/katago_kernels.compute_75.ptx");
/// The kernels for compute capability 8.0 and later, with its faster tensor-core flash attention.
const PTX_80: &str = include_str!("kernels/katago_kernels.compute_80.ptx");
/// Each kernel's C++ name (with its template arguments) and its name in the PTX, a tab apart.
const NAMES: &str = include_str!("kernels/katago_kernels.names.tsv");

/// KataGo's kernels, loaded on one device, found by their C++ names.
pub(crate) struct Kernels {
    funcs: HashMap<&'static str, CudaFunction>,
    num_sms: i32,
}

impl Kernels {
    /// Loads the PTX for the context's device, which the driver compiles for it.
    pub(crate) fn load(ctx: &Arc<CudaContext>) -> Result<Self, BackendError> {
        let (major, _) = ctx.compute_capability().map_err(err)?;
        let ptx = if major >= 8 { PTX_80 } else { PTX_75 };
        let module = ctx.load_module(Ptx::from_src(ptx)).map_err(err)?;
        let mut funcs = HashMap::new();
        for line in NAMES.lines() {
            let (name, lowered) = line
                .split_once('\t')
                .ok_or_else(|| err(format!("bad kernel name line: {line}")))?;
            funcs.insert(name, module.load_function(lowered).map_err(err)?);
        }
        let num_sms = ctx
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
            .unwrap_or(0);
        Ok(Self { funcs, num_sms })
    }

    /// The device's streaming multiprocessors, or 0 if unknown. KataGo 1.19.0
    /// `cudaandrocmhelpers.inc` `currentDeviceNumSMs`.
    pub(crate) fn num_sms(&self) -> i32 {
        self.num_sms
    }

    /// The kernel of this C++ name, such as `swiGLUKernel` or `channelConcatKernel<half>`.
    ///
    /// # Panics
    ///
    /// When no kernel has that name, which is a mistake in this program.
    pub(crate) fn get(&self, name: &str) -> &CudaFunction {
        self.funcs
            .get(name)
            .unwrap_or_else(|| panic!("no CUDA kernel named {name}"))
    }
}

#[cfg(test)]
mod tests {
    use super::NAMES;

    #[test]
    fn every_name_has_a_lowered_name() {
        let mut count = 0;
        for line in NAMES.lines() {
            let (name, lowered) = line.split_once('\t').expect("a tab");
            assert!(!name.is_empty());
            assert!(lowered.starts_with("_Z"), "{lowered}");
            count += 1;
        }
        assert_eq!(count, 147);
    }
}
