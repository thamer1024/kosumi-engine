//! A model's header in place of the model file (`nn::net_header`, this engine's own,
//! DIFFERENCES.md): only the Neural Engine runs it, so the CPU refuses it by name.

use std::path::{Path, PathBuf};

use kosumi_engine::nn::net_header::write_net_header;
use kosumi_engine::{BackendKind, Engine, EngineArgs};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn a_header_alone_does_not_start_on_the_cpu() {
    let root = repo_root();
    let dir = std::env::temp_dir().join(format!("kosumi-net-header-start-{}", std::process::id()));
    let model = root.join("reference/model/kata1-b10c128-s1141046784-d204142634.txt.gz");
    let header = write_net_header(&model, &dir).unwrap();
    let args = EngineArgs {
        model: header,
        human_model: None,
        configs: vec![root.join("tests/data/config/analysis_threads4.cfg")],
        override_configs: vec!["logDir=build/katago-logs".to_owned()],
        backend: BackendKind::Cpu,
        nvidia_runtime_dir: None,
        retry_stopped_backends: false,
        home_data_dir: None,
    };
    let Err(error) = Engine::start(&args, |_| {}) else {
        panic!("a header alone started on the CPU");
    };
    assert_eq!(
        error.to_string(),
        "b10c128-s1141046784-d204142634: a net header runs on the Neural Engine alone \
         (the Metal backend), not on CPU; start with the model file to run it elsewhere"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}
