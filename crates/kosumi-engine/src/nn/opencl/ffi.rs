//! The part of the OpenCL 1.2 C API that KataGo's OpenCL backend calls, loaded from the
//! system's OpenCL library when the backend starts, as `cudarc` loads CUDA (DIFFERENCES.md).
//! The types and constants are those of the Khronos headers (`CL/cl.h`).

use std::ffi::{c_char, c_void};
use std::sync::OnceLock;

/// `cl_int`.
pub(crate) type ClInt = i32;
/// `cl_uint`.
pub(crate) type ClUint = u32;
/// `cl_ulong`.
pub(crate) type ClUlong = u64;
/// `cl_bool`.
pub(crate) type ClBool = u32;
/// `cl_bitfield`, and so `cl_device_type`, `cl_mem_flags` and `cl_command_queue_properties`.
pub(crate) type ClBitfield = u64;
/// `cl_context_properties`.
pub(crate) type ClContextProperties = isize;

/// `cl_platform_id`.
pub(crate) type ClPlatformId = *mut c_void;
/// `cl_device_id`.
pub(crate) type ClDeviceId = *mut c_void;
/// `cl_context`.
pub(crate) type ClContext = *mut c_void;
/// `cl_command_queue`.
pub(crate) type ClCommandQueue = *mut c_void;
/// `cl_program`.
pub(crate) type ClProgram = *mut c_void;
/// `cl_kernel`.
pub(crate) type ClKernel = *mut c_void;
/// `cl_mem`.
pub(crate) type ClMem = *mut c_void;
/// `cl_event`.
pub(crate) type ClEvent = *mut c_void;

pub(crate) const CL_SUCCESS: ClInt = 0;
pub(crate) const CL_DEVICE_NOT_FOUND: ClInt = -1;
pub(crate) const CL_BUILD_PROGRAM_FAILURE: ClInt = -11;
pub(crate) const CL_FALSE: ClBool = 0;
pub(crate) const CL_TRUE: ClBool = 1;

pub(crate) const CL_PLATFORM_VERSION: ClUint = 0x0901;
pub(crate) const CL_PLATFORM_NAME: ClUint = 0x0902;
pub(crate) const CL_PLATFORM_VENDOR: ClUint = 0x0903;

pub(crate) const CL_DEVICE_TYPE_DEFAULT: ClBitfield = 1 << 0;
pub(crate) const CL_DEVICE_TYPE_CPU: ClBitfield = 1 << 1;
pub(crate) const CL_DEVICE_TYPE_GPU: ClBitfield = 1 << 2;
pub(crate) const CL_DEVICE_TYPE_ACCELERATOR: ClBitfield = 1 << 3;

pub(crate) const CL_DEVICE_TYPE: ClUint = 0x1000;
pub(crate) const CL_DEVICE_VENDOR_ID: ClUint = 0x1001;
pub(crate) const CL_DEVICE_NAME: ClUint = 0x102B;
pub(crate) const CL_DEVICE_VENDOR: ClUint = 0x102C;
pub(crate) const CL_DEVICE_VERSION: ClUint = 0x102F;
pub(crate) const CL_DEVICE_EXTENSIONS: ClUint = 0x1030;

pub(crate) const CL_CONTEXT_PLATFORM: ClContextProperties = 0x1084;

pub(crate) const CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE: ClBitfield = 1 << 0;
pub(crate) const CL_QUEUE_PROFILING_ENABLE: ClBitfield = 1 << 1;

pub(crate) const CL_MEM_READ_WRITE: ClBitfield = 1 << 0;
pub(crate) const CL_MEM_WRITE_ONLY: ClBitfield = 1 << 1;
pub(crate) const CL_MEM_READ_ONLY: ClBitfield = 1 << 2;
pub(crate) const CL_MEM_COPY_HOST_PTR: ClBitfield = 1 << 5;

pub(crate) const CL_PROGRAM_BUILD_LOG: ClUint = 0x1183;

pub(crate) const CL_PROFILING_COMMAND_START: ClUint = 0x1282;
pub(crate) const CL_PROFILING_COMMAND_END: ClUint = 0x1283;

/// The OpenCL functions, from the library loaded once per process.
#[expect(non_snake_case, reason = "the OpenCL C API's names")]
pub(crate) struct Api {
    pub clGetPlatformIDs: unsafe extern "C" fn(ClUint, *mut ClPlatformId, *mut ClUint) -> ClInt,
    pub clGetPlatformInfo:
        unsafe extern "C" fn(ClPlatformId, ClUint, usize, *mut c_void, *mut usize) -> ClInt,
    pub clGetDeviceIDs: unsafe extern "C" fn(
        ClPlatformId,
        ClBitfield,
        ClUint,
        *mut ClDeviceId,
        *mut ClUint,
    ) -> ClInt,
    pub clGetDeviceInfo:
        unsafe extern "C" fn(ClDeviceId, ClUint, usize, *mut c_void, *mut usize) -> ClInt,
    pub clCreateContext: unsafe extern "C" fn(
        *const ClContextProperties,
        ClUint,
        *const ClDeviceId,
        *const c_void,
        *mut c_void,
        *mut ClInt,
    ) -> ClContext,
    pub clReleaseContext: unsafe extern "C" fn(ClContext) -> ClInt,
    pub clCreateCommandQueue:
        unsafe extern "C" fn(ClContext, ClDeviceId, ClBitfield, *mut ClInt) -> ClCommandQueue,
    pub clReleaseCommandQueue: unsafe extern "C" fn(ClCommandQueue) -> ClInt,
    pub clCreateProgramWithSource: unsafe extern "C" fn(
        ClContext,
        ClUint,
        *const *const c_char,
        *const usize,
        *mut ClInt,
    ) -> ClProgram,
    pub clBuildProgram: unsafe extern "C" fn(
        ClProgram,
        ClUint,
        *const ClDeviceId,
        *const c_char,
        *const c_void,
        *mut c_void,
    ) -> ClInt,
    pub clGetProgramBuildInfo: unsafe extern "C" fn(
        ClProgram,
        ClDeviceId,
        ClUint,
        usize,
        *mut c_void,
        *mut usize,
    ) -> ClInt,
    pub clReleaseProgram: unsafe extern "C" fn(ClProgram) -> ClInt,
    pub clCreateKernel: unsafe extern "C" fn(ClProgram, *const c_char, *mut ClInt) -> ClKernel,
    pub clReleaseKernel: unsafe extern "C" fn(ClKernel) -> ClInt,
    pub clSetKernelArg: unsafe extern "C" fn(ClKernel, ClUint, usize, *const c_void) -> ClInt,
    pub clEnqueueNDRangeKernel: unsafe extern "C" fn(
        ClCommandQueue,
        ClKernel,
        ClUint,
        *const usize,
        *const usize,
        *const usize,
        ClUint,
        *const ClEvent,
        *mut ClEvent,
    ) -> ClInt,
    pub clCreateBuffer:
        unsafe extern "C" fn(ClContext, ClBitfield, usize, *mut c_void, *mut ClInt) -> ClMem,
    pub clReleaseMemObject: unsafe extern "C" fn(ClMem) -> ClInt,
    pub clEnqueueFillBuffer: unsafe extern "C" fn(
        ClCommandQueue,
        ClMem,
        *const c_void,
        usize,
        usize,
        usize,
        ClUint,
        *const ClEvent,
        *mut ClEvent,
    ) -> ClInt,
    pub clEnqueueReadBuffer: unsafe extern "C" fn(
        ClCommandQueue,
        ClMem,
        ClBool,
        usize,
        usize,
        *mut c_void,
        ClUint,
        *const ClEvent,
        *mut ClEvent,
    ) -> ClInt,
    pub clEnqueueWriteBuffer: unsafe extern "C" fn(
        ClCommandQueue,
        ClMem,
        ClBool,
        usize,
        usize,
        *const c_void,
        ClUint,
        *const ClEvent,
        *mut ClEvent,
    ) -> ClInt,
    pub clFinish: unsafe extern "C" fn(ClCommandQueue) -> ClInt,
    pub clFlush: unsafe extern "C" fn(ClCommandQueue) -> ClInt,
    pub clWaitForEvents: unsafe extern "C" fn(ClUint, *const ClEvent) -> ClInt,
    pub clGetEventProfilingInfo:
        unsafe extern "C" fn(ClEvent, ClUint, usize, *mut c_void, *mut usize) -> ClInt,
    pub clReleaseEvent: unsafe extern "C" fn(ClEvent) -> ClInt,
    /// Kept so that the function pointers stay valid.
    _lib: libloading::Library,
}

/// The names the OpenCL library goes by: the ICD loader on Windows and Linux, the vendor's
/// library on Android, and the system framework on Apple's systems.
const LIBRARY_NAMES: &[&str] = if cfg!(windows) {
    &["OpenCL.dll"]
} else if cfg!(target_vendor = "apple") {
    &["/System/Library/Frameworks/OpenCL.framework/OpenCL"]
} else {
    &[
        "libOpenCL.so.1",
        "libOpenCL.so",
        "/vendor/lib64/libOpenCL.so",
        "/system/vendor/lib64/libOpenCL.so",
    ]
};

impl Api {
    fn load() -> Result<Self, String> {
        let mut why = Vec::new();
        for name in LIBRARY_NAMES {
            // SAFETY: loading the system's OpenCL library runs only its initializers.
            match unsafe { libloading::Library::new(*name) } {
                Ok(lib) => return Self::from_library(lib),
                Err(e) => why.push(format!("{name}: {e}")),
            }
        }
        Err(format!("OpenCL library not found ({})", why.join("; ")))
    }

    fn from_library(lib: libloading::Library) -> Result<Self, String> {
        macro_rules! sym {
            ($name:ident) => {
                // SAFETY: the symbol has the C signature of the field it is stored in, as the
                // Khronos header declares it.
                *unsafe { lib.get(concat!(stringify!($name), "\0").as_bytes()) }
                    .map_err(|e| format!("OpenCL library lacks {}: {e}", stringify!($name)))?
            };
        }
        Ok(Self {
            clGetPlatformIDs: sym!(clGetPlatformIDs),
            clGetPlatformInfo: sym!(clGetPlatformInfo),
            clGetDeviceIDs: sym!(clGetDeviceIDs),
            clGetDeviceInfo: sym!(clGetDeviceInfo),
            clCreateContext: sym!(clCreateContext),
            clReleaseContext: sym!(clReleaseContext),
            clCreateCommandQueue: sym!(clCreateCommandQueue),
            clReleaseCommandQueue: sym!(clReleaseCommandQueue),
            clCreateProgramWithSource: sym!(clCreateProgramWithSource),
            clBuildProgram: sym!(clBuildProgram),
            clGetProgramBuildInfo: sym!(clGetProgramBuildInfo),
            clReleaseProgram: sym!(clReleaseProgram),
            clCreateKernel: sym!(clCreateKernel),
            clReleaseKernel: sym!(clReleaseKernel),
            clSetKernelArg: sym!(clSetKernelArg),
            clEnqueueNDRangeKernel: sym!(clEnqueueNDRangeKernel),
            clCreateBuffer: sym!(clCreateBuffer),
            clReleaseMemObject: sym!(clReleaseMemObject),
            clEnqueueFillBuffer: sym!(clEnqueueFillBuffer),
            clEnqueueReadBuffer: sym!(clEnqueueReadBuffer),
            clEnqueueWriteBuffer: sym!(clEnqueueWriteBuffer),
            clFinish: sym!(clFinish),
            clFlush: sym!(clFlush),
            clWaitForEvents: sym!(clWaitForEvents),
            clGetEventProfilingInfo: sym!(clGetEventProfilingInfo),
            clReleaseEvent: sym!(clReleaseEvent),
            _lib: lib,
        })
    }
}

static API: OnceLock<Result<Api, String>> = OnceLock::new();

/// The OpenCL functions, loading the library the first time.
///
/// # Errors
///
/// No OpenCL library is installed, or it lacks a function.
pub(crate) fn api() -> Result<&'static Api, String> {
    API.get_or_init(Api::load).as_ref().map_err(Clone::clone)
}

/// The OpenCL functions, once [`api`] has loaded them. For the calls made after the backend
/// started, which only a started backend makes.
pub(crate) fn cl() -> &'static Api {
    match API.get() {
        Some(Ok(api)) => api,
        _ => panic!("OpenCL is called before it was loaded"),
    }
}
