//! KataGo 1.19.0 `cpp/neuralnet/openclhelpers.cpp`: finding the devices, compiling programs,
//! buffers, and enqueueing each kernel with its arguments and work sizes.

use std::ffi::{CString, c_void};
use std::ptr;

use half::f16;

use super::ffi::{
    CL_CONTEXT_PLATFORM, CL_DEVICE_EXTENSIONS, CL_DEVICE_NAME, CL_DEVICE_NOT_FOUND, CL_DEVICE_TYPE,
    CL_DEVICE_TYPE_ACCELERATOR, CL_DEVICE_TYPE_CPU, CL_DEVICE_TYPE_DEFAULT, CL_DEVICE_TYPE_GPU,
    CL_DEVICE_VENDOR, CL_DEVICE_VENDOR_ID, CL_DEVICE_VERSION, CL_MEM_COPY_HOST_PTR,
    CL_MEM_READ_ONLY, CL_MEM_READ_WRITE, CL_PLATFORM_NAME, CL_PLATFORM_VENDOR, CL_PLATFORM_VERSION,
    CL_PROGRAM_BUILD_LOG, CL_QUEUE_PROFILING_ENABLE, CL_TRUE, ClBitfield, ClCommandQueue,
    ClContext, ClContextProperties, ClDeviceId, ClEvent, ClInt, ClKernel, ClMem, ClPlatformId,
    ClProgram, ClUint, cl,
};
use super::tune_params::{OpenCLTuneParams, XGemmParams};
use crate::nn::backend::BackendError;

/// KataGo `OpenCLHelpers::getErrorMessage`.
pub(crate) fn get_error_message(error: ClInt) -> String {
    match error {
        0 => "CL_SUCCESS",
        -1 => "CL_DEVICE_NOT_FOUND",
        -2 => "CL_DEVICE_NOT_AVAILABLE",
        -3 => "CL_COMPILER_NOT_AVAILABLE",
        -4 => "CL_MEM_OBJECT_ALLOCATION_FAILURE (possibly ran out of GPU memory?)",
        -5 => "CL_OUT_OF_RESOURCES (possibly ran out of GPU memory?)",
        -6 => "CL_OUT_OF_HOST_MEMORY",
        -7 => "CL_PROFILING_INFO_NOT_AVAILABLE",
        -8 => "CL_MEM_COPY_OVERLAP",
        -9 => "CL_IMAGE_FORMAT_MISMATCH",
        -10 => "CL_IMAGE_FORMAT_NOT_SUPPORTED",
        -11 => "CL_BUILD_PROGRAM_FAILURE",
        -12 => "CL_MAP_FAILURE",
        -13 => "CL_MISALIGNED_SUB_BUFFER_OFFSET",
        -14 => "CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST",
        -15 => "CL_COMPILE_PROGRAM_FAILURE",
        -16 => "CL_LINKER_NOT_AVAILABLE",
        -17 => "CL_LINK_PROGRAM_FAILURE",
        -18 => "CL_DEVICE_PARTITION_FAILED",
        -19 => "CL_KERNEL_ARG_INFO_NOT_AVAILABLE",
        -30 => "CL_INVALID_VALUE",
        -31 => "CL_INVALID_DEVICE_TYPE",
        -32 => "CL_INVALID_PLATFORM",
        -33 => "CL_INVALID_DEVICE",
        -34 => "CL_INVALID_CONTEXT",
        -35 => "CL_INVALID_QUEUE_PROPERTIES",
        -36 => "CL_INVALID_COMMAND_QUEUE",
        -37 => "CL_INVALID_HOST_PTR",
        -38 => "CL_INVALID_MEM_OBJECT",
        -39 => "CL_INVALID_IMAGE_FORMAT_DESCRIPTOR",
        -40 => "CL_INVALID_IMAGE_SIZE",
        -41 => "CL_INVALID_SAMPLER",
        -42 => "CL_INVALID_BINARY",
        -43 => "CL_INVALID_BUILD_OPTIONS",
        -44 => "CL_INVALID_PROGRAM",
        -45 => "CL_INVALID_PROGRAM_EXECUTABLE",
        -46 => "CL_INVALID_KERNEL_NAME",
        -47 => "CL_INVALID_KERNEL_DEFINITION",
        -48 => "CL_INVALID_KERNEL",
        -49 => "CL_INVALID_ARG_INDEX",
        -50 => "CL_INVALID_ARG_VALUE",
        -51 => "CL_INVALID_ARG_SIZE",
        -52 => "CL_INVALID_KERNEL_ARGS",
        -53 => "CL_INVALID_WORK_DIMENSION",
        -54 => "CL_INVALID_WORK_GROUP_SIZE",
        -55 => "CL_INVALID_WORK_ITEM_SIZE",
        -56 => "CL_INVALID_GLOBAL_OFFSET",
        -57 => "CL_INVALID_EVENT_WAIT_LIST",
        -58 => "CL_INVALID_EVENT",
        -59 => "CL_INVALID_OPERATION",
        -60 => "CL_INVALID_GL_OBJECT",
        -61 => "CL_INVALID_BUFFER_SIZE",
        -62 => "CL_INVALID_MIP_LEVEL",
        -63 => "CL_INVALID_GLOBAL_WORK_SIZE",
        -64 => "CL_INVALID_PROPERTY",
        -65 => "CL_INVALID_IMAGE_DESCRIPTOR",
        -66 => "CL_INVALID_COMPILER_OPTIONS",
        -67 => "CL_INVALID_LINKER_OPTIONS",
        -68 => "CL_INVALID_DEVICE_PARTITION_COUNT",
        -1000 => "CL_INVALID_GL_SHAREGROUP_REFERENCE_KHR",
        -1001 => "CL_PLATFORM_NOT_FOUND_KHR",
        -1002 => "CL_INVALID_D3D10_DEVICE_KHR",
        -1003 => "CL_INVALID_D3D10_RESOURCE_KHR",
        -1004 => "CL_D3D10_RESOURCE_ALREADY_ACQUIRED_KHR",
        -1005 => "CL_D3D10_RESOURCE_NOT_ACQUIRED_KHR",
        _ => return format!("Unknown OpenCL error {error}"),
    }
    .to_owned()
}

/// KataGo `CHECK_ERR` and `OpenCLHelpers::checkErrors`: `what` names the call, as KataGo's
/// file, function and line do.
pub(crate) fn check_err(error: ClInt, what: &str) -> Result<(), BackendError> {
    if error == 0 {
        Ok(())
    } else {
        Err(BackendError(format!(
            "OpenCL error at {what}, error {}",
            get_error_message(error)
        )))
    }
}

/// A `cl_program`, released when dropped. KataGo `CLProgram`.
pub(crate) struct Program(pub ClProgram);

impl Drop for Program {
    fn drop(&mut self) {
        // SAFETY: the program was created by `clCreateProgramWithSource` and is released once.
        unsafe { (cl().clReleaseProgram)(self.0) };
    }
}

/// A `cl_kernel`, released when dropped. KataGo `CLKernel`.
pub(crate) struct Kernel(pub ClKernel);

impl Kernel {
    /// `clCreateKernel(program, name, &err)` with `CHECK_ERR(err)`.
    pub(crate) fn new(program: &Program, name: &str) -> Result<Self, BackendError> {
        Self::try_new(program, name).map_err(|err| {
            BackendError(format!(
                "OpenCL error at clCreateKernel {name}, error {}",
                get_error_message(err)
            ))
        })
    }

    /// `clCreateKernel(program, name, &err)`, the error code as it is, as KataGo's tuner
    /// takes it.
    pub(crate) fn try_new(program: &Program, name: &str) -> Result<Self, ClInt> {
        let cname = CString::new(name).expect("kernel names have no NUL");
        let mut err = 0;
        // SAFETY: the program is built and the name is NUL-terminated.
        let kernel = unsafe { (cl().clCreateKernel)(program.0, cname.as_ptr(), &raw mut err) };
        if err != 0 {
            return Err(err);
        }
        Ok(Self(kernel))
    }
}

impl Drop for Kernel {
    fn drop(&mut self) {
        // SAFETY: the kernel was created by `clCreateKernel` and is released once.
        unsafe { (cl().clReleaseKernel)(self.0) };
    }
}

/// A `cl_command_queue` of one compute handle, finished and released when dropped. KataGo 1.19.0
/// `ComputeHandleInternal::commandQueue`.
pub(crate) struct CommandQueue(pub ClCommandQueue);

impl CommandQueue {
    /// `clCreateCommandQueue(context, device, 0, &err)`.
    pub(crate) fn new(context: ClContext, device: ClDeviceId) -> Result<Self, BackendError> {
        let mut err = 0;
        // SAFETY: the device belongs to the context.
        let queue = unsafe { (cl().clCreateCommandQueue)(context, device, 0, &raw mut err) };
        check_err(err, "clCreateCommandQueue")?;
        Ok(Self(queue))
    }
}

impl Drop for CommandQueue {
    fn drop(&mut self) {
        // SAFETY: the queue was created in `new` and is released once.
        unsafe {
            (cl().clFinish)(self.0);
            (cl().clReleaseCommandQueue)(self.0);
        }
    }
}

/// A `cl_mem`, released when dropped (KataGo's `clReleaseMemObject` in each destructor).
pub(crate) struct Mem(pub ClMem);

impl Drop for Mem {
    fn drop(&mut self) {
        // SAFETY: the buffer was created by `clCreateBuffer` and is released once.
        unsafe { (cl().clReleaseMemObject)(self.0) };
    }
}

// SAFETY: OpenCL objects may be used and released from any thread (OpenCL 1.2 appendix A.2).
// Setting a kernel's arguments is the exception; each compute handle's kernels are used by the
// one thread that holds the handle.
unsafe impl Send for Program {}
// SAFETY: as for `Send`.
unsafe impl Sync for Program {}
// SAFETY: as for `Program`.
unsafe impl Send for Kernel {}
// SAFETY: as for `Program`.
unsafe impl Send for Mem {}
// SAFETY: as for `Program`.
unsafe impl Sync for Mem {}

/// A value passed to a kernel by `clSetKernelArg`.
pub(crate) trait KernelArg {
    /// `clSetKernelArg(kernel, index, sizeof(value), &value)`.
    fn set(&self, kernel: ClKernel, index: ClUint) -> ClInt;
}

macro_rules! by_value {
    ($($t:ty),*) => {$(
        impl KernelArg for $t {
            fn set(&self, kernel: ClKernel, index: ClUint) -> ClInt {
                // SAFETY: the pointer is to a value of the size given.
                unsafe {
                    (cl().clSetKernelArg)(
                        kernel,
                        index,
                        size_of::<$t>(),
                        ptr::from_ref(self).cast::<c_void>(),
                    )
                }
            }
        }
    )*};
}
by_value!(i32, f32, ClMem);

impl KernelArg for Mem {
    fn set(&self, kernel: ClKernel, index: ClUint) -> ClInt {
        self.0.set(kernel, index)
    }
}

/// Local memory of this many bytes: `clSetKernelArg(kernel, index, bytes, NULL)`.
pub(crate) struct Local(pub usize);

impl KernelArg for Local {
    fn set(&self, kernel: ClKernel, index: ClUint) -> ClInt {
        // SAFETY: a null value with a size allocates local memory of that size.
        unsafe { (cl().clSetKernelArg)(kernel, index, self.0, ptr::null()) }
    }
}

/// Sets a kernel's arguments in order, from index 0, ignoring the results as KataGo does.
macro_rules! set_args {
    ($kernel:expr; $($arg:expr),* $(,)?) => {{
        let kernel = $kernel;
        let mut index = 0u32;
        $(
            let _ = $crate::nn::opencl::helpers::KernelArg::set(&$arg, kernel, index);
            index += 1;
        )*
        let _ = index;
    }};
}
pub(crate) use set_args;

/// `clEnqueueNDRangeKernel(queue, kernel, dims, NULL, global, local, 0, NULL, event)`.
pub(crate) fn enqueue(
    queue: ClCommandQueue,
    kernel: ClKernel,
    global: &[usize],
    local: Option<&[usize]>,
    event: Option<&mut ClEvent>,
) -> ClInt {
    debug_assert!(local.is_none_or(|l| l.len() == global.len()));
    // SAFETY: the sizes have `global.len()` entries each, and the event, when given, is
    // written once.
    unsafe {
        (cl().clEnqueueNDRangeKernel)(
            queue,
            kernel,
            global.len() as ClUint,
            ptr::null(),
            global.as_ptr(),
            local.map_or(ptr::null(), <[usize]>::as_ptr),
            0,
            ptr::null(),
            event.map_or(ptr::null_mut(), ptr::from_mut),
        )
    }
}

/// KataGo `OpenCLHelpers::compileProgram`; the error holds the build logs, as KataGo's
/// `CompileError`.
pub(crate) fn compile_program(
    name: &str,
    context: ClContext,
    devices: &[ClDeviceId],
    source: &str,
    options: &str,
) -> Result<Program, BackendError> {
    try_compile_program(name, context, devices, source, options)?.map_err(BackendError)
}

/// KataGo `OpenCLHelpers::tryCompileProgram`: a build that fails is the inner error, with the
/// build logs; other OpenCL errors are the outer one, which KataGo throws.
pub(crate) fn try_compile_program(
    name: &str,
    context: ClContext,
    devices: &[ClDeviceId],
    source: &str,
    options: &str,
) -> Result<Result<Program, String>, BackendError> {
    let api = cl();
    let lines = [source.as_ptr().cast()];
    let sizes = [source.len()];
    let mut err = 0;
    // SAFETY: one source string of the length given.
    let program = unsafe {
        (api.clCreateProgramWithSource)(context, 1, lines.as_ptr(), sizes.as_ptr(), &raw mut err)
    };
    check_err(err, "clCreateProgramWithSource")?;
    let program = Program(program);
    let opts = format!(
        "{options} -cl-mad-enable -cl-fast-relaxed-math -cl-no-signed-zeros -cl-denorms-are-zero"
    );
    let copts = CString::new(opts).expect("options have no NUL");
    // SAFETY: the devices belong to the program's context.
    let err = unsafe {
        (api.clBuildProgram)(
            program.0,
            devices.len() as ClUint,
            devices.as_ptr(),
            copts.as_ptr(),
            ptr::null(),
            ptr::null_mut(),
        )
    };
    if err != 0 {
        let mut s = get_error_message(err) + "\n";
        for (i, &device) in devices.iter().enumerate() {
            let mut buf = vec![0u8; 100_000];
            let mut ret_size = 0;
            // SAFETY: the buffer has the length given.
            let err2 = unsafe {
                (api.clGetProgramBuildInfo)(
                    program.0,
                    device,
                    CL_PROGRAM_BUILD_LOG,
                    buf.len(),
                    buf.as_mut_ptr().cast(),
                    &raw mut ret_size,
                )
            };
            check_err(err2, "clGetProgramBuildInfo")?;
            s += &format!("BUILD LOG FOR {name} ON DEVICE {i}\n");
            s += &c_string(&buf);
            s += "\n";
        }
        return Ok(Err(s));
    }
    Ok(Ok(program))
}

/// The text before the first NUL.
fn c_string(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

/// The least size of a buffer that kernels write, in bytes. KataGo's `createReadWriteBufferBytes`
/// has the same.
const MIN_BUFFER_BYTES: usize = 64;

fn create_buffer(
    context: ClContext,
    flags: ClBitfield,
    bytes: usize,
    host: *mut c_void,
) -> Result<Mem, BackendError> {
    let mut err = 0;
    // SAFETY: `host` is null or points to `bytes` bytes, which OpenCL copies before returning.
    let buf = unsafe { (cl().clCreateBuffer)(context, flags, bytes, host, &raw mut err) };
    check_err(err, "clCreateBuffer")?;
    Ok(Mem(buf))
}

/// KataGo `OpenCLHelpers::createReadOnlyBuffer` for floats.
pub(crate) fn create_read_only_buffer(
    context: ClContext,
    data: &mut [f32],
) -> Result<Mem, BackendError> {
    create_buffer(
        context,
        CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
        size_of_val(data),
        data.as_mut_ptr().cast(),
    )
}

/// KataGo `OpenCLHelpers::createReadOnlyBuffer` for halves.
pub(crate) fn create_read_only_buffer_half(
    context: ClContext,
    data: &mut [f16],
) -> Result<Mem, BackendError> {
    create_buffer(
        context,
        CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
        size_of_val(data),
        data.as_mut_ptr().cast(),
    )
}

/// KataGo `OpenCLHelpers::createReadWriteBuffer` for floats.
pub(crate) fn create_read_write_buffer(
    context: ClContext,
    data: &mut [f32],
) -> Result<Mem, BackendError> {
    create_buffer(
        context,
        CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
        size_of_val(data),
        data.as_mut_ptr().cast(),
    )
}

/// KataGo `OpenCLHelpers::createReadWriteBuffer` for halves.
pub(crate) fn create_read_write_buffer_half(
    context: ClContext,
    data: &mut [f16],
) -> Result<Mem, BackendError> {
    create_buffer(
        context,
        CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
        size_of_val(data),
        data.as_mut_ptr().cast(),
    )
}

/// A read-write buffer of `num_bytes` zero bytes, for the commands that follow on `queue`, which
/// must run them in order. KataGo `OpenCLHelpers::createReadWriteBufferFloat`,
/// `createReadWriteBufferHalf` and `createReadWriteBufferBytes`.
///
/// The buffer starts as zeros rather than with whatever the device memory held. Some kernels never
/// write the padding cells of a spatial plane while later kernels still read them, so the padding
/// must start out finite (KataGo 1.19.0). KataGo copies zeros from the host's memory; here the
/// device writes them, so that neither this process nor the driver holds a copy of every buffer
/// in the computer's memory.
pub(crate) fn create_zeroed_buffer(
    context: ClContext,
    queue: ClCommandQueue,
    num_bytes: usize,
) -> Result<Mem, BackendError> {
    // Minimum allocation size, just in case, to avoid allocations of size 0
    let num_bytes = num_bytes.max(MIN_BUFFER_BYTES);
    let buf = create_buffer(context, CL_MEM_READ_WRITE, num_bytes, ptr::null_mut())?;
    // One byte, since the number of bytes must be a multiple of the pattern's.
    let zero = 0u8;
    // SAFETY: the buffer has `num_bytes` bytes, and the pattern is copied before this returns.
    let err = unsafe {
        (cl().clEnqueueFillBuffer)(
            queue,
            buf.0,
            (&raw const zero).cast(),
            size_of_val(&zero),
            0,
            num_bytes,
            0,
            ptr::null(),
            ptr::null_mut(),
        )
    };
    check_err(err, "clEnqueueFillBuffer")?;
    Ok(buf)
}

/// KataGo `OpenCLHelpers::blockingReadBuffer` into floats.
pub(crate) fn blocking_read_buffer(
    queue: ClCommandQueue,
    src: ClMem,
    dst: &mut [f32],
) -> Result<(), BackendError> {
    read(queue, src, size_of_val(dst), dst.as_mut_ptr().cast())
}

fn read(
    queue: ClCommandQueue,
    src: ClMem,
    bytes: usize,
    dst: *mut c_void,
) -> Result<(), BackendError> {
    // SAFETY: `dst` has room for `bytes` bytes and the read blocks until they are written.
    let err = unsafe {
        (cl().clEnqueueReadBuffer)(
            queue,
            src,
            CL_TRUE,
            0,
            bytes,
            dst,
            0,
            ptr::null(),
            ptr::null_mut(),
        )
    };
    check_err(err, "clEnqueueReadBuffer")
}

/// KataGo `OpenCLHelpers::blockingReadBuffer` with `useFP16`: halves are widened.
pub(crate) fn blocking_read_buffer_maybe_half(
    queue: ClCommandQueue,
    src: ClMem,
    dst: &mut [f32],
    use_fp16: bool,
) -> Result<(), BackendError> {
    if use_fp16 {
        let mut tmp = vec![f16::ZERO; dst.len()];
        read(queue, src, size_of_val(&tmp[..]), tmp.as_mut_ptr().cast())?;
        dst.iter_mut().zip(&tmp).for_each(|(d, h)| *d = h.to_f32());
        Ok(())
    } else {
        blocking_read_buffer(queue, src, dst)
    }
}

/// `clEnqueueWriteBuffer(queue, dst, blocking, 0, bytes, src, 0, NULL, NULL)`.
pub(crate) fn write_buffer<T>(
    queue: ClCommandQueue,
    dst: ClMem,
    blocking: bool,
    src: &[T],
) -> Result<(), BackendError> {
    // SAFETY: `src` holds the bytes written; a non-blocking write's source outlives the queue's
    // next blocking read, as in KataGo, which reads the outputs before the inputs change.
    let err = unsafe {
        (cl().clEnqueueWriteBuffer)(
            queue,
            dst,
            ClUint::from(blocking),
            0,
            size_of_val(src),
            src.as_ptr().cast(),
            0,
            ptr::null(),
            ptr::null_mut(),
        )
    };
    check_err(err, "clEnqueueWriteBuffer")
}

/// KataGo `DeviceInfo`.
#[derive(Debug, Clone)]
pub(crate) struct DeviceInfo {
    /// Indexes whatever order that OpenCL gives us devices, across all platforms.
    pub gpu_idx: i32,
    pub device_id: ClDeviceId,
    pub platform_id: ClPlatformId,
    pub platform_desc: String,
    pub name: String,
    pub vendor: String,
    pub device_type: ClBitfield,
    pub open_cl_version: String,
    pub extensions: String,
    pub default_desirability: i32,
    pub supports_fp16_compute: bool,
    /// Whether the vendor's name or id or the extensions tell of an NVIDIA device.
    pub is_nvidia: bool,
}

// SAFETY: platform and device ids may be used from any thread (OpenCL 1.2 appendix A.2).
unsafe impl Send for DeviceInfo {}
// SAFETY: as for `Send`.
unsafe impl Sync for DeviceInfo {}

/// KataGo `DeviceInfo::MAX_PLATFORMS`.
const MAX_PLATFORMS: usize = 32;
/// KataGo `DeviceInfo::MAX_DEVICES`.
const MAX_DEVICES: usize = 512;
/// The PCI vendor id of NVIDIA, KataGo `NVIDIA_PCI_VENDOR_ID`.
const NVIDIA_PCI_VENDOR_ID: ClUint = 0x10DE;

/// Any one of these signs is enough, so that an unusual vendor string alone does not hide an NVIDIA
/// device. KataGo 1.19.0 `DeviceInfo::isNvidia`.
fn is_nvidia(vendor: &str, vendor_id: ClUint, extensions: &str) -> bool {
    vendor.to_lowercase().contains("nvidia")
        || vendor_id == NVIDIA_PCI_VENDOR_ID
        || extensions.contains("cl_nv_")
}

/// The error when every platform had to be skipped, from `getAllDeviceInfosOnSystem`.
fn no_usable_devices(skipped: &[String]) -> BackendError {
    let mut msg = "OpenCL: found no usable devices. The OpenCL driver reported errors, so updating or reinstalling the GPU driver may help:".to_owned();
    for problem in skipped {
        msg += "\n  ";
        msg += problem;
    }
    BackendError(msg)
}

/// The buffer for each info string, KataGo `bufLen` in `getAllDeviceInfosOnSystem`.
const BUF_LEN: usize = 16384;

fn info_string(
    f: impl Fn(usize, *mut c_void, *mut usize) -> ClInt,
) -> Result<String, BackendError> {
    try_info_string(f)?.map_err(|err| {
        BackendError(format!(
            "OpenCL error at clGetDeviceInfo, error {}",
            get_error_message(err)
        ))
    })
}

/// As [`info_string`], with the driver's error code as the inner error.
fn try_info_string(
    f: impl Fn(usize, *mut c_void, *mut usize) -> ClInt,
) -> Result<Result<String, ClInt>, BackendError> {
    let mut buf = vec![0u8; BUF_LEN];
    let mut size_ret = 0;
    let err = f(BUF_LEN, buf.as_mut_ptr().cast(), &raw mut size_ret);
    if err != 0 {
        return Ok(Err(err));
    }
    if size_ret >= BUF_LEN - 1 {
        return Err(BackendError(
            "OpenCL: platform/device info string unexpectedly long, buffer too small".to_owned(),
        ));
    }
    Ok(Ok(c_string(&buf)))
}

/// Whether a device of this type is a CPU and nothing else.
pub(crate) fn is_only_a_cpu(device_type: ClBitfield) -> bool {
    let others = CL_DEVICE_TYPE_GPU | CL_DEVICE_TYPE_ACCELERATOR;
    device_type & CL_DEVICE_TYPE_CPU != 0 && device_type & others == 0
}

impl DeviceInfo {
    /// KataGo `DeviceInfo::getAllDeviceInfosOnSystem`; `log` takes KataGo's log lines.
    pub(crate) fn get_all_device_infos_on_system(
        log: &mut dyn FnMut(String),
    ) -> Result<Vec<Self>, BackendError> {
        let api = cl();
        // Some opencl headers/implementations are buggy and have more platforms or more devices
        // than they say their maximum is, so just add a buffer.
        let max_platforms = MAX_PLATFORMS + 128;
        let max_devices = MAX_DEVICES + 1024;
        let mut num_platforms: ClUint = 0;
        let mut platform_ids = vec![ptr::null_mut(); max_platforms];
        // SAFETY: the array has the length given.
        let err = unsafe {
            (api.clGetPlatformIDs)(
                platform_ids.len() as ClUint,
                platform_ids.as_mut_ptr(),
                &raw mut num_platforms,
            )
        };
        check_err(err, "clGetPlatformIDs")?;
        if num_platforms as usize > platform_ids.len() {
            return Err(BackendError(format!(
                "OpenCL: more platforms found ({num_platforms}) than expected maximum ({})",
                platform_ids.len()
            )));
        }
        platform_ids.truncate(num_platforms as usize);

        let mut num_devices_total = 0usize;
        let mut device_ids: Vec<ClDeviceId> = vec![ptr::null_mut(); max_devices];
        let mut platform_ids_for_devices = Vec::new();
        let mut platform_descs_for_devices = Vec::new();
        // The errors of platforms that were skipped. A broken platform, such as a leftover driver
        // for other hardware, does not stop devices on other platforms from being used.
        let mut skipped = Vec::new();
        for (platform_idx, &platform_id) in platform_ids.iter().enumerate() {
            if num_devices_total >= device_ids.len() {
                break;
            }
            let platform_info = |param| {
                // SAFETY: the buffer and size pointers come from `info_string`.
                try_info_string(|n, p, s| unsafe {
                    (api.clGetPlatformInfo)(platform_id, param, n, p, s)
                })
            };
            let mut skip = |log: &mut dyn FnMut(String), problem: String| {
                log(format!("Warning: {problem}, skipping it"));
                skipped.push(problem);
            };
            let mut texts = [const { String::new() }; 3];
            let mut failed = None;
            let params = [CL_PLATFORM_NAME, CL_PLATFORM_VENDOR, CL_PLATFORM_VERSION];
            for (text, param) in texts.iter_mut().zip(params) {
                match platform_info(param)? {
                    Ok(t) => *text = t,
                    Err(err) => {
                        failed = Some(err);
                        break;
                    }
                }
            }
            if let Some(err) = failed {
                skip(
                    log,
                    format!(
                        "could not query OpenCL platform {platform_idx} ({})",
                        get_error_message(err)
                    ),
                );
                continue;
            }
            let [name, vendor, version] = texts;
            let desc = format!("{name} ({vendor}) ({version})");
            log(format!("Found OpenCL Platform {platform_idx}: {desc}"));

            let mut num_devices: ClUint = 0;
            // SAFETY: the array has room for the count given past `num_devices_total`.
            let err = unsafe {
                (api.clGetDeviceIDs)(
                    platform_id,
                    CL_DEVICE_TYPE_CPU | CL_DEVICE_TYPE_GPU | CL_DEVICE_TYPE_ACCELERATOR,
                    (device_ids.len() - num_devices_total) as ClUint,
                    device_ids.as_mut_ptr().add(num_devices_total),
                    &raw mut num_devices,
                )
            };
            // Allow there to be 0 devices on this platform, just move on to the next
            if err == CL_DEVICE_NOT_FOUND {
                log(format!(
                    "Found 0 device(s) on platform {platform_idx} with type CPU or GPU or Accelerator, skipping"
                ));
                continue;
            }
            if err != 0 {
                skip(
                    log,
                    format!(
                        "could not list devices on OpenCL platform {platform_idx} {desc} ({})",
                        get_error_message(err)
                    ),
                );
                continue;
            }
            for _ in 0..num_devices {
                platform_ids_for_devices.push(platform_id);
                platform_descs_for_devices.push(desc.clone());
            }
            num_devices_total += num_devices as usize;
            if num_devices_total > device_ids.len() {
                return Err(BackendError(format!(
                    "OpenCL: more devices found ({num_devices_total}) than expected maximum ({})",
                    device_ids.len()
                )));
            }
            log(format!(
                "Found {num_devices} device(s) on platform {platform_idx} with type CPU or GPU or Accelerator"
            ));
        }
        device_ids.truncate(num_devices_total);
        if num_devices_total == 0 && !skipped.is_empty() {
            return Err(no_usable_devices(&skipped));
        }

        let mut all = Vec::new();
        for (gpu_idx, &device_id) in device_ids.iter().enumerate() {
            let device_info = |param| {
                // SAFETY: the buffer and size pointers come from `info_string`.
                info_string(|n, p, s| unsafe { (api.clGetDeviceInfo)(device_id, param, n, p, s) })
            };
            let name = device_info(CL_DEVICE_NAME)?;
            let vendor = device_info(CL_DEVICE_VENDOR)?;
            let vendor_id = device_vendor_id(device_id)?;
            let mut device_type: ClBitfield = 0;
            let mut size_ret = 0;
            // SAFETY: the value has the size given.
            let err = unsafe {
                (api.clGetDeviceInfo)(
                    device_id,
                    CL_DEVICE_TYPE,
                    size_of::<ClBitfield>(),
                    (&raw mut device_type).cast(),
                    &raw mut size_ret,
                )
            };
            if size_ret > size_of::<ClBitfield>() {
                return Err(BackendError(format!(
                    "OpenCL: device type info returned unexpected size {size_ret}"
                )));
            }
            check_err(err, "clGetDeviceInfo")?;
            let open_cl_version = device_info(CL_DEVICE_VERSION)?;
            let extensions = device_info(CL_DEVICE_EXTENSIONS)?;
            let default_desirability = desirability(&vendor, device_type, &open_cl_version);
            log(format!(
                "Found OpenCL Device {gpu_idx}: {name} ({vendor}) (score {default_desirability})"
            ));
            all.push(Self {
                gpu_idx: gpu_idx as i32,
                device_id,
                platform_id: platform_ids_for_devices[gpu_idx],
                platform_desc: platform_descs_for_devices[gpu_idx].clone(),
                supports_fp16_compute: extensions.contains("cl_khr_fp16"),
                is_nvidia: is_nvidia(&vendor, vendor_id, &extensions),
                name,
                vendor,
                device_type,
                open_cl_version,
                extensions,
                default_desirability,
            });
        }
        Ok(all)
    }
}

/// `CL_DEVICE_VENDOR_ID` of a device, from `getAllDeviceInfosOnSystem`.
fn device_vendor_id(device_id: ClDeviceId) -> Result<ClUint, BackendError> {
    let mut vendor_id: ClUint = 0;
    let mut size_ret = 0;
    // SAFETY: the value has the size given.
    let err = unsafe {
        (cl().clGetDeviceInfo)(
            device_id,
            CL_DEVICE_VENDOR_ID,
            size_of::<ClUint>(),
            (&raw mut vendor_id).cast(),
            &raw mut size_ret,
        )
    };
    if size_ret > size_of::<ClUint>() {
        return Err(BackendError(format!(
            "OpenCL: device vendor id info returned unexpected size {size_ret}"
        )));
    }
    check_err(err, "clGetDeviceInfo")?;
    Ok(vendor_id)
}

/// The desirability for this device for default device selection, from
/// `getAllDeviceInfosOnSystem`.
fn desirability(vendor: &str, device_type: ClBitfield, open_cl_version: &str) -> i32 {
    let mut d = 0;
    // We should make sure CPUs don't get ranked above GPUs even if they have good vendor
    let is_cpu = device_type & CL_DEVICE_TYPE_CPU != 0;
    let lowercase_vendor = vendor.to_lowercase();
    // KataGo's three branches for AMD, "amd" and NVIDIA, merged.
    if (lowercase_vendor.contains("advanced micro devices")
        || lowercase_vendor.contains("amd")
        || lowercase_vendor.contains("nvidia"))
        && !is_cpu
    {
        d += 10_000_000;
    } else if lowercase_vendor.contains("intel") && !is_cpu {
        d += 5_000_000;
    }
    if device_type == CL_DEVICE_TYPE_GPU {
        d += 1_000_000;
    } else if device_type == CL_DEVICE_TYPE_ACCELERATOR {
        d += 500_000;
    } else if device_type & CL_DEVICE_TYPE_GPU != 0 {
        d += 200_000;
    } else if device_type & CL_DEVICE_TYPE_ACCELERATOR != 0 {
        d += 100_000;
    } else if device_type == CL_DEVICE_TYPE_DEFAULT {
        d += 50_000;
    }
    let pieces: Vec<&str> = open_cl_version.split_whitespace().collect();
    if pieces.len() >= 2 {
        let major_minor: Vec<&str> = pieces[1].trim().split('.').collect();
        if major_minor.len() == 2
            && let (Ok(major), Ok(minor)) =
                (major_minor[0].parse::<i32>(), major_minor[1].parse::<i32>())
            && (0..100).contains(&major)
            && (0..100).contains(&minor)
        {
            d += major * 100 + minor;
        }
    }
    d
}

/// KataGo `InitializedDevice`.
pub(crate) struct InitializedDevice {
    pub info: DeviceInfo,
    pub context: ClContext,
    pub command_queue: ClCommandQueue,
}

/// KataGo `DevicesContext`: a context per device used, as KataGo makes one per device even on
/// the same platform, and one command queue per device, for the tuner.
pub(crate) struct DevicesContext {
    /// Index of the default device to use if not specified (user-provided gpuIdx == -1)
    pub default_gpu_idx: i32,
    contexts: Vec<ClContext>,
    /// Filtered and initialized subset of allDeviceInfos
    pub devices_to_use: Vec<InitializedDevice>,
    /// All unique names of devices being used
    pub unique_device_names_to_use: Vec<String>,
}

// SAFETY: contexts and command queues may be used from any thread (OpenCL 1.2 appendix A.2).
unsafe impl Send for DevicesContext {}
// SAFETY: as for `Send`.
unsafe impl Sync for DevicesContext {}

impl DevicesContext {
    /// KataGo `DevicesContext::DevicesContext`.
    pub(crate) fn new(
        all_device_infos: &[DeviceInfo],
        g_idxs_to_use: &[i32],
        log: &mut dyn FnMut(String),
        enable_profiling: bool,
    ) -> Result<Self, BackendError> {
        let api = cl();
        let mut default_gpu_idx = 0;
        let mut best_desirability = 0;
        for (gpu_idx, info) in all_device_infos.iter().enumerate() {
            if info.default_desirability > best_desirability {
                default_gpu_idx = gpu_idx as i32;
                best_desirability = info.default_desirability;
            }
        }
        // Sort and ensure no duplicates
        let mut gpu_idxs_to_use = g_idxs_to_use.to_vec();
        gpu_idxs_to_use.sort_unstable();
        if let Some(w) = gpu_idxs_to_use.windows(2).find(|w| w[0] == w[1]) {
            return Err(BackendError(format!(
                "Requested gpuIdx/device more than once: {}",
                w[1]
            )));
        }
        // Handle default gpu idx
        if gpu_idxs_to_use.first() == Some(&-1) {
            if gpu_idxs_to_use.contains(&default_gpu_idx) {
                gpu_idxs_to_use.remove(0);
            } else {
                gpu_idxs_to_use[0] = default_gpu_idx;
            }
            gpu_idxs_to_use.sort_unstable();
        }
        for &gpu_idx in &gpu_idxs_to_use {
            if gpu_idx < 0 || gpu_idx as usize >= all_device_infos.len() {
                if all_device_infos.is_empty() {
                    return Err(BackendError(
                        "No OpenCL devices were found on your system. If you believe you do have a GPU or other device with OpenCL installed, then your OpenCL installation or drivers may be buggy or broken or otherwise failing to detect your device.".to_owned(),
                    ));
                }
                return Err(BackendError(format!(
                    "Requested gpuIdx/device {gpu_idx} was not found, valid devices range from 0 to {}",
                    all_device_infos.len() - 1
                )));
            }
        }

        let mut this = Self {
            default_gpu_idx,
            contexts: Vec::new(),
            devices_to_use: Vec::new(),
            unique_device_names_to_use: Vec::new(),
        };
        // Collect all platforms from all the devices we are actually using, with multiplicity.
        // In practice, one context per platform for NVIDIA introduces a false dependency where
        // only one GPU will get used at a time; separate contexts are a workaround.
        for &gpu_idx in &gpu_idxs_to_use {
            let info = &all_device_infos[gpu_idx as usize];
            let properties: [ClContextProperties; 3] = [
                CL_CONTEXT_PLATFORM,
                info.platform_id as ClContextProperties,
                0,
            ];
            log(format!(
                "Creating context for OpenCL Platform: {}",
                info.platform_desc
            ));
            let mut err = 0;
            // SAFETY: the properties end with 0 and the one device is on the platform given.
            let context = unsafe {
                (api.clCreateContext)(
                    properties.as_ptr(),
                    1,
                    &raw const info.device_id,
                    ptr::null(),
                    ptr::null_mut(),
                    &raw mut err,
                )
            };
            check_err(err, "clCreateContext")?;
            this.contexts.push(context);
        }
        for (i, &gpu_idx) in gpu_idxs_to_use.iter().enumerate() {
            let info = all_device_infos[gpu_idx as usize].clone();
            let context = this.contexts[i];
            let properties = if enable_profiling {
                CL_QUEUE_PROFILING_ENABLE
            } else {
                0
            };
            let mut err = 0;
            // SAFETY: the device belongs to the context.
            let command_queue = unsafe {
                (api.clCreateCommandQueue)(context, info.device_id, properties, &raw mut err)
            };
            check_err(err, "clCreateCommandQueue")?;
            log(format!(
                "Using OpenCL Device {gpu_idx}: {} ({}) {} (Extensions: {})",
                info.name, info.vendor, info.open_cl_version, info.extensions
            ));
            this.devices_to_use.push(InitializedDevice {
                info,
                context,
                command_queue,
            });
        }
        for device in &this.devices_to_use {
            if !this.unique_device_names_to_use.contains(&device.info.name) {
                this.unique_device_names_to_use
                    .push(device.info.name.clone());
            }
        }
        Ok(this)
    }

    /// KataGo `DevicesContext::findGpuExn`.
    pub(crate) fn find_gpu_exn(&self, gpu_idx: i32) -> Result<&InitializedDevice, BackendError> {
        let gpu_idx = if gpu_idx == -1 {
            self.default_gpu_idx
        } else {
            gpu_idx
        };
        self.devices_to_use
            .iter()
            .find(|d| d.info.gpu_idx == gpu_idx)
            .ok_or_else(|| BackendError(format!(
                "BUG? Attempted to create ComputeHandle for a gpuIdx that was not part of the DevicesContext: {gpu_idx}"
            )))
    }
}

impl Drop for DevicesContext {
    fn drop(&mut self) {
        let api = cl();
        for device in &self.devices_to_use {
            // SAFETY: the queue was created in `new` and is released once.
            unsafe {
                (api.clFlush)(device.command_queue);
                (api.clFinish)(device.command_queue);
                (api.clReleaseCommandQueue)(device.command_queue);
            }
        }
        for &context in &self.contexts {
            // SAFETY: the context was created in `new` and is released once.
            unsafe { (api.clReleaseContext)(context) };
        }
    }
}

/// KataGo `OpenCLHelpers::powerOf2ify`.
pub(crate) fn power_of_2ify(size: usize) -> usize {
    if size <= 2 {
        return size;
    }
    if size <= 4 {
        return 4;
    }
    let mut s = 1;
    while s * 4 < size {
        s *= 2;
    }
    if s >= size {
        return s;
    }
    if s * 2 >= size {
        return s * 2;
    }
    if s * 3 >= size {
        return s * 3;
    }
    assert!(s * 4 >= size);
    s * 4
}

/// KataGo `OpenCLHelpers::roundUpToMultiple`.
pub(crate) fn round_up_to_multiple(size: usize, of_this: usize) -> usize {
    size.div_ceil(of_this) * of_this
}

/// KataGo `OpenCLHelpers::roundUpToMultipleInt`.
pub(crate) fn round_up_to_multiple_int(size: usize, of_this: usize) -> i32 {
    let result = round_up_to_multiple(size, of_this);
    // Always check this regardless of ndebug
    assert!(result <= 0x7FFF_FFFF);
    result as i32
}

/// KataGo `OpenCLHelpers::doBatchedXGemm_KM_KN_NM`.
#[expect(clippy::too_many_arguments, reason = "as KataGo's function")]
pub(crate) fn do_batched_xgemm_km_kn_nm(
    kernel: ClKernel,
    queue: ClCommandQueue,
    tune: &XGemmParams,
    m: i32,
    n: i32,
    k: i32,
    a: ClMem,
    b: ClMem,
    c: ClMem,
    num_batch_elts: i32,
    event: Option<&mut ClEvent>,
) -> ClInt {
    set_args!(kernel; m, n, k, a, m, k, b, n, k, c, m, n);
    // Always check these
    assert!(m % tune.MWG == 0);
    assert!(n % tune.NWG == 0);
    assert!(k % tune.KWG == 0);
    let (mdimc, ndimc) = (tune.MDIMC as usize, tune.NDIMC as usize);
    let (mwg, nwg) = (tune.MWG as usize, tune.NWG as usize);
    let global = [
        m as usize * mdimc / mwg,
        n as usize * ndimc / nwg,
        num_batch_elts as usize,
    ];
    let local = [mdimc, ndimc, 1];
    enqueue(queue, kernel, &global, Some(&local), event)
}

/// The warp size the tensor-core kernels assume, KataGo `WARP_SIZE`.
const WARP_SIZE: usize = 32;

/// KataGo `OpenCLHelpers::doBatchedHGemmWmma_KM_KN_NM`.
#[expect(clippy::too_many_arguments, reason = "as KataGo's function")]
pub(crate) fn do_batched_hgemm_wmma_km_kn_nm(
    kernel: ClKernel,
    queue: ClCommandQueue,
    tune: &OpenCLTuneParams,
    m: i32,
    n: i32,
    k: i32,
    a: ClMem,
    b: ClMem,
    c: ClMem,
    num_batch_elts: i32,
    event: Option<&mut ClEvent>,
) -> ClInt {
    set_args!(kernel; m, n, k, a, b, c);
    let p = &tune.h_gemm_wmma;
    // Always check these
    assert!(m % p.MWG == 0);
    assert!(n % p.NWG == 0);
    assert!(k % p.KWG == 0);
    // Guaranteed by HGemmWmmaParams::isValid() which is checked at load time.
    debug_assert!(p.KWG % 16 == 0 && p.MWG % 8 == 0 && p.NWG % 8 == 0);
    let (mwave, nwave) = (p.MWAVE as usize, p.NWAVE as usize);
    let (mwarp, nwarp) = (p.MWARP as usize, p.NWARP as usize);
    let (mwg, nwg) = (p.MWG as usize, p.NWG as usize);
    let global = [
        m as usize * mwave / mwg / mwarp * WARP_SIZE,
        n as usize * nwave / nwg / nwarp,
        num_batch_elts as usize,
    ];
    let local = [mwave / mwarp * WARP_SIZE, nwave / nwarp, 1];
    enqueue(queue, kernel, &global, Some(&local), event)
}

/// KataGo `OpenCLHelpers::doHGemmWmma_NCHW_ICOC`.
#[expect(clippy::too_many_arguments, reason = "as KataGo's function")]
pub(crate) fn do_hgemm_wmma_nchw_icoc(
    kernel: ClKernel,
    queue: ClCommandQueue,
    tune: &OpenCLTuneParams,
    batch_size: i32,
    c_size: i32,
    hw_size: i32,
    oc_size: i32,
    padded_a: ClMem,
    b: ClMem,
    c: ClMem,
    event: Option<&mut ClEvent>,
) -> ClInt {
    let p = &tune.h_gemm_wmma_nchw;
    // Always check these
    assert!(oc_size % p.NWG == 0);
    assert!(c_size % p.KWG == 0);
    assert!(oc_size % p.get_required_c_divisor() == 0);
    assert!(c_size % p.get_required_c_divisor() == 0);
    debug_assert!(p.KWG % 16 == 0 && p.MWG % 8 == 0 && p.NWG % 8 == 0);
    let (mwave, nwave) = (p.MWAVE as usize, p.NWAVE as usize);
    let (mwarp, nwarp) = (p.MWARP as usize, p.NWARP as usize);
    let (mwg, nwg) = (p.MWG as usize, p.NWG as usize);
    let hw_size_padded = round_up_to_multiple(hw_size as usize, mwg);
    set_args!(kernel; c_size, hw_size, oc_size, padded_a, b, c);
    // Dispatch enough workgroups to cover hwSizePadded (rounded up to MWG).
    // The kernel skips WMMA fragments that extend past hwSize.
    let global = [
        hw_size_padded * mwave / mwg / mwarp * WARP_SIZE,
        oc_size as usize * nwave / nwg / nwarp,
        batch_size as usize,
    ];
    let local = [mwave / mwarp * WARP_SIZE, nwave / nwarp, 1];
    enqueue(queue, kernel, &global, Some(&local), event)
}

/// The work sizes of the direct gemm kernels, from `doBatchedXGemmDirect_*`.
fn xgemm_direct_sizes(
    tune: &OpenCLTuneParams,
    m: i32,
    n: i32,
    num_batch_elts: i32,
) -> ([usize; 3], [usize; 3]) {
    let p = &tune.x_gemm_direct;
    let (wgd, mdimcd, ndimcd) = (p.WGD as usize, p.MDIMCD as usize, p.NDIMCD as usize);
    let m_ceiled = round_up_to_multiple(m as usize, wgd);
    let n_ceiled = round_up_to_multiple(n as usize, wgd);
    (
        [
            m_ceiled * mdimcd / wgd,
            n_ceiled * ndimcd / wgd,
            num_batch_elts as usize,
        ],
        [mdimcd, ndimcd, 1],
    )
}

/// KataGo `OpenCLHelpers::doBatchedXGemmDirect_KM_KN_NM`.
#[expect(clippy::too_many_arguments, reason = "as KataGo's function")]
pub(crate) fn do_batched_xgemm_direct_km_kn_nm(
    kernel: ClKernel,
    queue: ClCommandQueue,
    tune: &OpenCLTuneParams,
    m: i32,
    n: i32,
    k: i32,
    a: ClMem,
    b: ClMem,
    c: ClMem,
    num_batch_elts: i32,
    event: Option<&mut ClEvent>,
) -> ClInt {
    let c_transpose = 0i32;
    set_args!(kernel; m, n, k, a, m, b, n, c, m, c_transpose);
    let (global, local) = xgemm_direct_sizes(tune, m, n, num_batch_elts);
    enqueue(queue, kernel, &global, Some(&local), event)
}

/// KataGo `OpenCLHelpers::doStridedBatchedXGemmDirect_KM_KN_NM`.
#[expect(clippy::too_many_arguments, reason = "as KataGo's function")]
pub(crate) fn do_strided_batched_xgemm_direct_km_kn_nm(
    kernel: ClKernel,
    queue: ClCommandQueue,
    tune: &OpenCLTuneParams,
    m: i32,
    n: i32,
    k: i32,
    a_stride: i32,
    b_stride: i32,
    c_stride: i32,
    a: ClMem,
    b: ClMem,
    c: ClMem,
    num_batch_elts: i32,
    event: Option<&mut ClEvent>,
) -> ClInt {
    let c_transpose = 0i32;
    set_args!(kernel; m, n, k, a, m, a_stride, b, n, b_stride, c, m, c_stride, c_transpose);
    let (global, local) = xgemm_direct_sizes(tune, m, n, num_batch_elts);
    enqueue(queue, kernel, &global, Some(&local), event)
}

/// KataGo `OpenCLHelpers::doBatchedXGemmDirect_MK_NK_MN`.
#[expect(clippy::too_many_arguments, reason = "as KataGo's function")]
pub(crate) fn do_batched_xgemm_direct_mk_nk_mn(
    kernel: ClKernel,
    queue: ClCommandQueue,
    tune: &OpenCLTuneParams,
    m: i32,
    n: i32,
    k: i32,
    a: ClMem,
    b: ClMem,
    c: ClMem,
    num_batch_elts: i32,
    event: Option<&mut ClEvent>,
) -> ClInt {
    let c_transpose = 1i32;
    set_args!(kernel; m, n, k, a, k, b, k, c, n, c_transpose);
    let (global, local) = xgemm_direct_sizes(tune, m, n, num_batch_elts);
    enqueue(queue, kernel, &global, Some(&local), event)
}

/// The sizes of a Winograd convolution's tiles, shared by its three kernels.
#[derive(Debug, Clone, Copy)]
pub(crate) struct WinogradShape {
    pub nn_x_len: i32,
    pub nn_y_len: i32,
    pub xy_stride: i32,
    pub batch_size: i32,
    pub num_tiles_x: i32,
    pub num_tiles_y: i32,
    pub batch_num_tiles_pad_multiple: i32,
    pub conv_size: i32,
}

impl WinogradShape {
    fn batch_num_tiles_padded(self) -> i32 {
        round_up_to_multiple_int(
            (self.batch_size * self.num_tiles_x * self.num_tiles_y) as usize,
            self.batch_num_tiles_pad_multiple as usize,
        )
    }

    fn trans_local_sizes(self, tune: &OpenCLTuneParams) -> [usize; 2] {
        if self.conv_size == 3 {
            [
                tune.conv3x3.trans_local_size0 as usize,
                tune.conv3x3.trans_local_size1 as usize,
            ]
        } else {
            [
                tune.conv5x5.trans_local_size0 as usize,
                tune.conv5x5.trans_local_size1 as usize,
            ]
        }
    }
}

/// KataGo `OpenCLHelpers::doWinogradTransform`.
#[expect(clippy::too_many_arguments, reason = "as KataGo's function")]
pub(crate) fn do_winograd_transform(
    kernel: ClKernel,
    queue: ClCommandQueue,
    tune: &OpenCLTuneParams,
    input: ClMem,
    conv_workspace: ClMem,
    s: WinogradShape,
    in_channels: i32,
    in_channels_pad_multiple: i32,
    event: Option<&mut ClEvent>,
) -> ClInt {
    let in_channels_padded =
        round_up_to_multiple_int(in_channels as usize, in_channels_pad_multiple as usize);
    let batch_num_tiles_padded = s.batch_num_tiles_padded();
    set_args!(kernel;
        input, conv_workspace, s.batch_size, s.nn_x_len, s.nn_y_len, s.num_tiles_x,
        s.num_tiles_y, in_channels, in_channels_padded, batch_num_tiles_padded, s.xy_stride);
    let local = s.trans_local_sizes(tune);
    let global = [
        round_up_to_multiple(batch_num_tiles_padded as usize, local[0]),
        round_up_to_multiple(in_channels_padded as usize, local[1]),
    ];
    enqueue(queue, kernel, &global, Some(&local), event)
}

/// KataGo `OpenCLHelpers::doWinogradTransformWithBNAct`.
#[expect(clippy::too_many_arguments, reason = "as KataGo's function")]
pub(crate) fn do_winograd_transform_with_bn_act(
    kernel: ClKernel,
    queue: ClCommandQueue,
    tune: &OpenCLTuneParams,
    input: ClMem,
    conv_workspace: ClMem,
    scale_buf: ClMem,
    bias_buf: ClMem,
    mask: ClMem,
    s: WinogradShape,
    in_channels: i32,
    in_channels_pad_multiple: i32,
    event: Option<&mut ClEvent>,
) -> ClInt {
    let in_channels_padded =
        round_up_to_multiple_int(in_channels as usize, in_channels_pad_multiple as usize);
    let batch_num_tiles_padded = s.batch_num_tiles_padded();
    set_args!(kernel;
        input, conv_workspace, scale_buf, bias_buf, mask, s.batch_size, s.nn_x_len,
        s.nn_y_len, s.num_tiles_x, s.num_tiles_y, in_channels, in_channels_padded,
        batch_num_tiles_padded, s.xy_stride);
    let local = s.trans_local_sizes(tune);
    let global = [
        round_up_to_multiple(batch_num_tiles_padded as usize, local[0]),
        round_up_to_multiple(in_channels_padded as usize, local[1]),
    ];
    enqueue(queue, kernel, &global, Some(&local), event)
}

/// KataGo `OpenCLHelpers::doWinogradUntransform`.
#[expect(clippy::too_many_arguments, reason = "as KataGo's function")]
pub(crate) fn do_winograd_untransform(
    kernel: ClKernel,
    queue: ClCommandQueue,
    tune: &OpenCLTuneParams,
    conv_workspace2: ClMem,
    output: ClMem,
    s: WinogradShape,
    out_channels: i32,
    out_channels_pad_multiple: i32,
    event: Option<&mut ClEvent>,
) -> ClInt {
    let out_channels_padded =
        round_up_to_multiple_int(out_channels as usize, out_channels_pad_multiple as usize);
    let batch_num_tiles_padded = s.batch_num_tiles_padded();
    set_args!(kernel;
        conv_workspace2, output, s.batch_size, s.nn_x_len, s.nn_y_len, s.num_tiles_x,
        s.num_tiles_y, out_channels, out_channels_padded, batch_num_tiles_padded, s.xy_stride);
    let p = if s.conv_size == 3 {
        (
            tune.conv3x3.untrans_local_size0,
            tune.conv3x3.untrans_local_size1,
            tune.conv3x3.untrans_local_size2,
        )
    } else {
        (
            tune.conv5x5.untrans_local_size0,
            tune.conv5x5.untrans_local_size1,
            tune.conv5x5.untrans_local_size2,
        )
    };
    let local = [p.0 as usize, p.1 as usize, p.2 as usize];
    let global = [
        round_up_to_multiple(power_of_2ify(s.num_tiles_x as usize), local[0]),
        round_up_to_multiple(power_of_2ify(s.num_tiles_y as usize), local[1]),
        round_up_to_multiple((s.batch_size * out_channels) as usize, local[2]),
    ];
    enqueue(queue, kernel, &global, Some(&local), event)
}

/// The work sizes of the pooling kernels, from `performGPoolMask`.
fn gpool_sizes(
    tune: &OpenCLTuneParams,
    batch_size: i32,
    channels: i32,
) -> ([usize; 3], [usize; 3]) {
    let p = &tune.g_pool;
    let local = [
        p.XYSTRIDE as usize,
        (p.CHANNELSTRIDE as usize).min(power_of_2ify(channels as usize)),
        (p.BATCHSTRIDE as usize).min(power_of_2ify(batch_size as usize)),
    ];
    let global = [
        p.XYSTRIDE as usize,
        round_up_to_multiple(channels as usize, local[1]),
        round_up_to_multiple(batch_size as usize, local[2]),
    ];
    (global, local)
}

/// KataGo `OpenCLHelpers::performGPoolMask`.
#[expect(clippy::too_many_arguments, reason = "as KataGo's function")]
pub(crate) fn perform_gpool_mask(
    kernel: ClKernel,
    queue: ClCommandQueue,
    tune: &OpenCLTuneParams,
    batch_size: i32,
    gpool_channels: i32,
    nn_xy_len: i32,
    gpool_conv_out: ClMem,
    gpool_concat: ClMem,
    mask: ClMem,
    mask_sum: ClMem,
    event: Option<&mut ClEvent>,
) -> ClInt {
    let (global, local) = gpool_sizes(tune, batch_size, gpool_channels);
    set_args!(kernel;
        gpool_conv_out, gpool_concat, mask, mask_sum, batch_size, gpool_channels, nn_xy_len);
    enqueue(queue, kernel, &global, Some(&local), event)
}

/// KataGo `OpenCLHelpers::performValueHeadPool`.
#[expect(clippy::too_many_arguments, reason = "as KataGo's function")]
pub(crate) fn perform_value_head_pool(
    kernel: ClKernel,
    queue: ClCommandQueue,
    tune: &OpenCLTuneParams,
    batch_size: i32,
    gpool_channels: i32,
    nn_xy_len: i32,
    gpool_conv_out: ClMem,
    gpool_concat: ClMem,
    mask_sum: ClMem,
    event: Option<&mut ClEvent>,
) -> ClInt {
    let (global, local) = gpool_sizes(tune, batch_size, gpool_channels);
    set_args!(kernel;
        gpool_conv_out, gpool_concat, mask_sum, batch_size, gpool_channels, nn_xy_len);
    enqueue(queue, kernel, &global, Some(&local), event)
}

/// KataGo `OpenCLHelpers::computeMaskSums`.
#[expect(clippy::too_many_arguments, reason = "as KataGo's function")]
pub(crate) fn compute_mask_sums(
    kernel: ClKernel,
    queue: ClCommandQueue,
    tune: &OpenCLTuneParams,
    mask: ClMem,
    mask_sum: ClMem,
    batch_size: i32,
    nn_xy_len: i32,
    event: Option<&mut ClEvent>,
) -> ClInt {
    let p = &tune.g_pool;
    let local = [
        p.XYSTRIDE as usize,
        1,
        (p.BATCHSTRIDE as usize).min(power_of_2ify(batch_size as usize)),
    ];
    let global = [
        p.XYSTRIDE as usize,
        1,
        round_up_to_multiple(batch_size as usize, local[2]),
    ];
    let num_channels = 1i32;
    set_args!(kernel; mask, mask_sum, batch_size, num_channels, nn_xy_len);
    enqueue(queue, kernel, &global, Some(&local), event)
}

/// The work sizes of the point-wise kernels, from `doAddPointWise`.
fn point_wise_sizes(tune: &OpenCLTuneParams, total_size: i32) -> ([usize; 1], [usize; 1]) {
    let elts_per_thread = tune.point_wise.ELTS_PER_THREAD as usize;
    let local_size = tune.point_wise.LOCAL_SIZE as usize;
    let num_threads = (total_size as usize).div_ceil(elts_per_thread);
    (
        [round_up_to_multiple(num_threads, local_size)],
        [local_size],
    )
}

/// KataGo `OpenCLHelpers::doAddPointWise`.
pub(crate) fn do_add_point_wise(
    kernel: ClKernel,
    queue: ClCommandQueue,
    tune: &OpenCLTuneParams,
    acc: ClMem,
    value: ClMem,
    total_size: i32,
    event: Option<&mut ClEvent>,
) -> ClInt {
    set_args!(kernel; acc, value, total_size);
    let (global, local) = point_wise_sizes(tune, total_size);
    enqueue(queue, kernel, &global, Some(&local), event)
}

/// KataGo `OpenCLHelpers::doSwiGLU`.
#[expect(clippy::too_many_arguments, reason = "as KataGo's function")]
pub(crate) fn do_swiglu(
    kernel: ClKernel,
    queue: ClCommandQueue,
    tune: &OpenCLTuneParams,
    main_proj: ClMem,
    gate_proj: ClMem,
    output: ClMem,
    total_size: i32,
    event: Option<&mut ClEvent>,
) -> ClInt {
    set_args!(kernel; main_proj, gate_proj, output, total_size);
    let (global, local) = point_wise_sizes(tune, total_size);
    enqueue(queue, kernel, &global, Some(&local), event)
}

/// KataGo `OpenCLHelpers::SpatialRMSNormSizing`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SpatialRmsNormSizing {
    /// workgroups per batch element for pass 1
    pub num_chw_workgroups: i32,
    /// tiles per group for pass 1
    pub tiles_per_group_pass1: i32,
    /// tiles per group for pass 2 (reduces numCHWWorkgroups values -> 1)
    pub tiles_per_group_pass2: i32,
}

/// KataGo `OpenCLHelpers::computeSpatialRMSNormSizing`.
pub(crate) fn compute_spatial_rms_norm_sizing(
    tile_size: i32,
    chw_size: i32,
) -> SpatialRmsNormSizing {
    // numCHWWorkgroups <= tileSize so pass 2 can reduce them in a single workgroup
    let natural_workgroups = (chw_size + tile_size - 1) / tile_size;
    let num_chw_workgroups = natural_workgroups.min(tile_size);
    SpatialRmsNormSizing {
        num_chw_workgroups,
        tiles_per_group_pass1: (chw_size + (num_chw_workgroups * tile_size) - 1)
            / (num_chw_workgroups * tile_size),
        tiles_per_group_pass2: (num_chw_workgroups + tile_size - 1) / tile_size,
    }
}

/// KataGo `OpenCLHelpers::doSpatialRMSNormSumSq`.
#[expect(clippy::too_many_arguments, reason = "as KataGo's function")]
pub(crate) fn do_spatial_rms_norm_sum_sq(
    kernel: ClKernel,
    queue: ClCommandQueue,
    batch_size: i32,
    c_size: i32,
    xy_size: i32,
    tile_size: i32,
    tiles_per_group: i32,
    num_chw_workgroups: i32,
    input: ClMem,
    mask: ClMem,
    output: ClMem,
    event: Option<&mut ClEvent>,
) -> ClInt {
    set_args!(kernel; input, mask, output, batch_size, c_size, xy_size, tiles_per_group);
    let global = [
        (num_chw_workgroups * tile_size) as usize,
        batch_size as usize,
    ];
    let local = [tile_size as usize, 1];
    enqueue(queue, kernel, &global, Some(&local), event)
}

/// KataGo `OpenCLHelpers::doSpatialRMSNormReduce`.
#[expect(clippy::too_many_arguments, reason = "as KataGo's function")]
pub(crate) fn do_spatial_rms_norm_reduce(
    kernel: ClKernel,
    queue: ClCommandQueue,
    batch_size: i32,
    num_partials: i32,
    tile_size: i32,
    tiles_per_group: i32,
    input: ClMem,
    output: ClMem,
    event: Option<&mut ClEvent>,
) -> ClInt {
    set_args!(kernel; input, output, batch_size, num_partials, tiles_per_group);
    // Single workgroup per batch element for pass 2
    let global = [tile_size as usize, batch_size as usize];
    let local = [tile_size as usize, 1];
    enqueue(queue, kernel, &global, Some(&local), event)
}

/// KataGo `OpenCLHelpers::doSpatialRMSNormApply`.
#[expect(clippy::too_many_arguments, reason = "as KataGo's function")]
pub(crate) fn do_spatial_rms_norm_apply(
    kernel: ClKernel,
    queue: ClCommandQueue,
    tune: &OpenCLTuneParams,
    batch_size: i32,
    c_size: i32,
    xy_size: i32,
    epsilon: f32,
    input: ClMem,
    output: ClMem,
    gamma: ClMem,
    beta: ClMem,
    mask: ClMem,
    mask_sum: ClMem,
    sum_sq_buf: ClMem,
    event: Option<&mut ClEvent>,
) -> ClInt {
    set_args!(kernel;
        input, output, gamma, beta, mask, mask_sum, sum_sq_buf, batch_size, c_size, xy_size,
        epsilon);
    let total_elems = (c_size * xy_size) as usize;
    let elts_per_thread = tune.spatial_rms_norm.APPLY_ELTS_PER_THREAD as usize;
    let num_threads = total_elems.div_ceil(elts_per_thread);
    let local_size = 32;
    let num_workgroups = num_threads.div_ceil(local_size);
    let global = [num_workgroups * local_size, batch_size as usize];
    let local = [local_size, 1];
    enqueue(queue, kernel, &global, Some(&local), event)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cpu_is_told_from_a_gpu() {
        assert!(is_only_a_cpu(CL_DEVICE_TYPE_CPU));
        assert!(is_only_a_cpu(CL_DEVICE_TYPE_CPU | CL_DEVICE_TYPE_DEFAULT));
        assert!(!is_only_a_cpu(CL_DEVICE_TYPE_GPU));
        assert!(!is_only_a_cpu(CL_DEVICE_TYPE_CPU | CL_DEVICE_TYPE_GPU));
    }

    #[test]
    fn any_sign_tells_of_an_nvidia_device() {
        assert!(is_nvidia("NVIDIA Corporation", 0, ""));
        assert!(is_nvidia("Microsoft", 0x10DE, ""));
        assert!(is_nvidia("Microsoft", 0, "cl_khr_fp16 cl_nv_pragma_unroll"));
        assert!(!is_nvidia("Advanced Micro Devices", 0x1002, "cl_khr_fp16"));
    }

    #[test]
    fn the_error_names_each_skipped_platform() {
        let e = no_usable_devices(&["one".to_owned(), "two".to_owned()]).0;
        assert!(e.starts_with("OpenCL: found no usable devices."), "{e}");
        assert!(e.ends_with(":\n  one\n  two"), "{e}");
    }

    #[test]
    fn power_of_2ify_matches_katago() {
        let got: Vec<usize> = [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 19, 25, 361]
            .iter()
            .map(|&n| power_of_2ify(n))
            .collect();
        assert_eq!(got, [1, 2, 4, 4, 6, 6, 8, 8, 12, 12, 16, 24, 32, 384]);
    }

    #[test]
    fn desirability_ranks_gpus_by_vendor_and_version() {
        let nvidia = desirability("NVIDIA Corporation", CL_DEVICE_TYPE_GPU, "OpenCL 3.0 CUDA");
        let intel = desirability("Intel(R) Corporation", CL_DEVICE_TYPE_GPU, "OpenCL 3.0 NEO");
        let cpu = desirability("Intel(R) Corporation", CL_DEVICE_TYPE_CPU, "OpenCL 3.0");
        assert_eq!(nvidia, 10_000_000 + 1_000_000 + 300);
        assert_eq!(intel, 5_000_000 + 1_000_000 + 300);
        assert_eq!(cpu, 300);
    }

    #[test]
    fn spatial_rms_norm_sizing_fits_pass2_in_one_group() {
        let s = compute_spatial_rms_norm_sizing(32, 384 * 361);
        assert_eq!(s.num_chw_workgroups, 32);
        assert!(s.num_chw_workgroups * s.tiles_per_group_pass1 * 32 >= 384 * 361);
        assert_eq!(s.tiles_per_group_pass2, 1);
    }
}
