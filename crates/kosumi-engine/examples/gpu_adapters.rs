//! Lists the GPUs that each way of reaching them finds: the adapters of wgpu (Vulkan, DirectX
//! 12, Metal), with the limits they miss that the wgpu backend needs, and the devices of
//! OpenCL, or why its library did not load. Neither starts a net or tunes.
//!
//! Usage: `cargo run --release --example gpu_adapters --features wgpu,opencl`

/// Prints wgpu's adapters.
#[cfg(feature = "wgpu")]
fn list_wgpu() {
    let instance = wgpu::Instance::default();
    let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()));
    if adapters.is_empty() {
        println!("wgpu: no adapter");
    }
    for a in adapters {
        let info = a.get_info();
        println!(
            "wgpu: {:?} {:?} {} ({} {}), shader-f16: {}",
            info.backend,
            info.device_type,
            info.name,
            info.driver,
            info.driver_info,
            a.features().contains(wgpu::Features::SHADER_F16)
        );
        // The limits the backend asks for (`Gpu::new` in src/nn/gpu/wgpu_dev.rs); it raises the
        // sizes of buffers to the adapter's, so those are printed instead.
        let allowed = a.limits();
        println!(
            "  largest buffer {} MiB, bound {} MiB",
            allowed.max_buffer_size >> 20,
            allowed.max_storage_buffer_binding_size >> 20
        );
        let mut wanted = wgpu::Limits::default().using_resolution(allowed.clone());
        wanted.max_buffer_size = allowed.max_buffer_size;
        wanted.max_storage_buffer_binding_size = allowed.max_storage_buffer_binding_size;
        let mut enough = true;
        wanted.check_limits_with_fail_fn(&allowed, false, |name, needs, has| {
            enough = false;
            println!("  MISSING {name}: needs {needs}, has {has}");
        });
        if enough {
            println!("  has the limits the backend needs");
        }
    }
}

/// Prints OpenCL's devices.
#[cfg(feature = "opencl")]
fn list_opencl() {
    match kosumi_engine::selfcheck::opencl_devices() {
        Ok(lines) => lines.iter().for_each(|l| println!("OpenCL: {l}")),
        Err(e) => println!("OpenCL: {e}"),
    }
}

fn main() {
    #[cfg(feature = "wgpu")]
    list_wgpu();
    #[cfg(not(feature = "wgpu"))]
    println!("wgpu: built without the feature");
    #[cfg(feature = "opencl")]
    list_opencl();
    #[cfg(not(feature = "opencl"))]
    println!("OpenCL: built without the feature");
}
