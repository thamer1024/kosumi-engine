//! Lists the GPU adapters wgpu finds. Usage: `cargo run --example gpu_adapters --features wgpu`

fn main() {
    #[cfg(feature = "wgpu")]
    {
        let instance = wgpu::Instance::default();
        for a in pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all())) {
            let info = a.get_info();
            println!(
                "{:?} {:?} {} ({}), shader-f16: {}",
                info.backend,
                info.device_type,
                info.name,
                info.driver,
                a.features().contains(wgpu::Features::SHADER_F16)
            );
        }
    }
    #[cfg(not(feature = "wgpu"))]
    println!("built without the wgpu feature");
}
