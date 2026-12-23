//! Runs [`kosumi_engine::selfcheck::run`]: compares the three models with KataGo's `kata-raw-nn` on
//! one backend and prints the report, as a test app would on a device.
//!
//! Usage: `cargo run --release --example selfcheck -- [f32|f16|wgpu|wgpu16|cuda|cuda16|trt|trt16|opencl|opencl16|metal] [MODEL_DIR] [DATA_DIR] [HOME_DIR]`
//! (by default `reference/model`, `tests/data/rawnn` and, off Windows, `build/trt-home`, where
//! TensorRT's engines and OpenCL's tune files go; on a device without this repository, such as
//! an Android tablet, all three must be given; `trt16` takes fp16 as `useFP16`, `trt` f32;
//! `opencl` reads KataGo's tune file from `KOSUMI_OPENCL_TUNER_FILE`).

use std::path::PathBuf;

use kosumi_engine::BackendKind;
use kosumi_engine::nn::eval::WeightPrecision;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map_or("f32", String::as_str);
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let model_dir = args
        .get(2)
        .map_or_else(|| root.join("reference/model"), PathBuf::from);
    let data_dir = args
        .get(3)
        .map_or_else(|| root.join("tests/data/rawnn"), PathBuf::from);
    // The backend, the weights' precision, and whether the net computes in fp16.
    let (backend, precision, fp16) = match mode {
        "f32" => (BackendKind::Cpu, WeightPrecision::F32, false),
        "f16" => (BackendKind::Cpu, WeightPrecision::F16, true),
        #[cfg(feature = "wgpu")]
        "wgpu" => (BackendKind::Wgpu, WeightPrecision::F32, false),
        #[cfg(feature = "wgpu")]
        "wgpu16" => (BackendKind::Wgpu, WeightPrecision::F16, true),
        #[cfg(feature = "cuda")]
        "cuda" => (BackendKind::Cuda, WeightPrecision::F32, false),
        #[cfg(feature = "cuda")]
        "cuda16" => (BackendKind::Cuda, WeightPrecision::F16, true),
        #[cfg(feature = "tensorrt")]
        "trt" => (BackendKind::TensorRt, WeightPrecision::F32, false),
        #[cfg(feature = "tensorrt")]
        "trt16" => (BackendKind::TensorRt, WeightPrecision::F16, true),
        #[cfg(feature = "opencl")]
        "opencl" => (BackendKind::OpenCl, WeightPrecision::F32, false),
        #[cfg(feature = "opencl")]
        "opencl16" => (BackendKind::OpenCl, WeightPrecision::F16, true),
        #[cfg(feature = "metal")]
        "metal" => (BackendKind::Metal, WeightPrecision::F16, true),
        other => {
            eprintln!("{other}: not f32, f16 or a backend built in");
            std::process::exit(2);
        }
    };
    // Off Windows, KataGo's default directory is ~/.katago, outside this folder: TensorRT's
    // engines and OpenCL's tune files go under build/trt-home instead. On Windows the default
    // is next to the program, in this folder, where the tune files already are.
    let home = args
        .get(4)
        .map(PathBuf::from)
        .or_else(|| (!cfg!(windows)).then(|| root.join("build/trt-home")));
    // On Metal, the models compiled for the Neural Engine, as the engine's `coremlModelDir`.
    let coreml_dir = std::env::var_os("KOSUMI_COREML_DIR").map(PathBuf::from);
    let report = kosumi_engine::selfcheck::run(
        &model_dir,
        &data_dir,
        backend,
        precision,
        fp16,
        (home.as_deref(), coreml_dir.as_deref()),
    );
    print!("{report}");
    if !report.ends_with("all passed\n") {
        std::process::exit(1);
    }
}
