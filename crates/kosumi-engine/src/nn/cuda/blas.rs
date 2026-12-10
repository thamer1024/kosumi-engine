//! The cuBLAS functions of KataGo's CUDA backend that cudarc does not bind: `cublasHgemm` and
//! `cublasHgemmStridedBatched` (in `cublas_api.h` behind the `__half` type). They are read from
//! the cuBLAS library cudarc loads, found the same way (`cudarc::get_lib_name_candidates`), so
//! that both use one library and its handles.

use std::ffi::{c_int, c_longlong};
use std::sync::OnceLock;

use cudarc::cublas::sys::{cublasHandle_t, cublasOperation_t, cublasStatus_t};

use crate::nn::backend::BackendError;
use crate::nn::backend::err;

/// `cublasHgemm`; a `__half` is its bits, a `u16`.
type HgemmFn = unsafe extern "C" fn(
    cublasHandle_t,
    cublasOperation_t,
    cublasOperation_t,
    c_int,
    c_int,
    c_int,
    *const u16,
    *const u16,
    c_int,
    *const u16,
    c_int,
    *const u16,
    *mut u16,
    c_int,
) -> cublasStatus_t;

/// `cublasHgemmStridedBatched`.
type HgemmStridedBatchedFn = unsafe extern "C" fn(
    cublasHandle_t,
    cublasOperation_t,
    cublasOperation_t,
    c_int,
    c_int,
    c_int,
    *const u16,
    *const u16,
    c_int,
    c_longlong,
    *const u16,
    c_int,
    c_longlong,
    *const u16,
    *mut u16,
    c_int,
    c_longlong,
    c_int,
) -> cublasStatus_t;

/// The functions, and the library they are in, kept loaded.
pub(crate) struct HalfBlas {
    _lib: libloading::Library,
    /// `cublasHgemm`.
    pub(crate) hgemm: HgemmFn,
    /// `cublasHgemmStridedBatched`.
    pub(crate) hgemm_strided_batched: HgemmStridedBatchedFn,
}

/// Loads the functions once, from the first cuBLAS library that loads, as cudarc does.
pub(crate) fn half_blas() -> Result<&'static HalfBlas, BackendError> {
    static BLAS: OnceLock<Result<HalfBlas, String>> = OnceLock::new();
    BLAS.get_or_init(load)
        .as_ref()
        .map_err(|e| err(format!("cuBLAS half functions: {e}")))
}

fn load() -> Result<HalfBlas, String> {
    for name in cudarc::get_lib_name_candidates("cublas") {
        // SAFETY: cuBLAS's initialization has no requirements of its loader.
        let Ok(lib) = (unsafe { libloading::Library::new(&name) }) else {
            continue;
        };
        // SAFETY: the types are those of `cublas_api.h`.
        let (hgemm, hgemm_strided_batched) = unsafe {
            let h = *lib
                .get::<HgemmFn>(b"cublasHgemm\0")
                .map_err(|e| e.to_string())?;
            let s = *lib
                .get::<HgemmStridedBatchedFn>(b"cublasHgemmStridedBatched\0")
                .map_err(|e| e.to_string())?;
            (h, s)
        };
        return Ok(HalfBlas {
            _lib: lib,
            hgemm,
            hgemm_strided_batched,
        });
    }
    Err("no cuBLAS library could be loaded".to_owned())
}

/// The bits of the half 0 and 1, KataGo's `ScratchBuffers::zeroBuf` and `oneBuf` in fp16.
pub(crate) const HALF_ZERO: u16 = 0x0000;
/// See [`HALF_ZERO`].
pub(crate) const HALF_ONE: u16 = 0x3C00;

/// An error unless `status` is success, KataGo's `CUBLAS_ERR`.
pub(crate) fn check(status: cublasStatus_t, what: &str) -> Result<(), BackendError> {
    if status == cublasStatus_t::CUBLAS_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(err(format!("{what}: cuBLAS error {status:?}")))
    }
}
