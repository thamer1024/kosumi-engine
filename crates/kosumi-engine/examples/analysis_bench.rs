//! Times analysis requests as an app sends them, with the app's config
//! (`tests/data/config/analysis_threads4.cfg`: 4 search threads, `maxVisits` 500): the start,
//! then each request until its final answer, on 19×19 positions of a game at several move
//! numbers, and the human model's policy (1 visit) at the same positions.
//!
//! Usage: `cargo run --release --example analysis_bench -- [cpu|auto|wgpu|cuda|tensorrt|metal] [MODEL_FILE] [MAX_VISITS]`
//! (`auto` tries the backends built in, finding NVIDIA's runtime also in `KOSUMI_NVIDIA_DIR`)
//! (`useFP16` is left at `auto`, as the app leaves it; the model is b10c128 by default; the
//! human model is `reference/model/b18c384nbt-humanv0.bin.gz`). `KOSUMI_BENCH_OVERRIDE` adds
//! config overrides, as `-override-config` does, such as `numNNServerThreadsPerModel=2`.

use std::path::PathBuf;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use kosumi_engine::{BackendKind, Engine, EngineArgs};

/// The environment variable of more config overrides, `key=value` pairs separated by commas.
const OVERRIDE_ENV: &str = "KOSUMI_BENCH_OVERRIDE";

/// The positions timed: a game of `positions.txt` at these move numbers.
const POSITIONS: [&str; 6] = ["n8-0", "n8-46", "n8-92", "n8-138", "n8-207", "n8-299"];

/// `VmHWM` (the peak resident memory) from `/proc/self/status`, in MB, on Linux.
fn peak_mb() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let kb: f64 = status
        .lines()
        .find_map(|l| l.strip_prefix("VmHWM:"))?
        .trim()
        .trim_end_matches("kB")
        .trim()
        .parse()
        .ok()?;
    Some(kb / 1024.0)
}

fn backend(name: &str) -> BackendKind {
    match name {
        "cpu" => BackendKind::Cpu,
        "auto" => BackendKind::Auto,
        #[cfg(feature = "wgpu")]
        "wgpu" => BackendKind::Wgpu,
        #[cfg(feature = "cuda")]
        "cuda" => BackendKind::Cuda,
        #[cfg(feature = "tensorrt")]
        "tensorrt" => BackendKind::TensorRt,
        #[cfg(feature = "metal")]
        "metal" => BackendKind::Metal,
        other => {
            eprintln!("{other}: not cpu or a backend built in");
            std::process::exit(2);
        }
    }
}

/// The moves of `id` in `positions.txt`, as a JSON array of `["B","C3"]`.
fn moves(positions: &str, id: &str) -> String {
    let line = positions
        .lines()
        .find(|l| l.split_whitespace().next() == Some(id))
        .unwrap_or_else(|| panic!("{id} not in positions.txt"));
    let moves: Vec<String> = line
        .split_whitespace()
        .skip(5)
        .map(|m| {
            let (color, loc) = m.split_once(':').expect("a move");
            format!("[\"{color}\",\"{loc}\"]")
        })
        .collect();
    format!("[{}]", moves.join(","))
}

/// Sends `request` and waits for its final answer: the seconds and the root's visits.
fn time_request(
    engine: &Engine,
    answers: &mpsc::Receiver<String>,
    id: &str,
    request: &str,
) -> (f64, i64) {
    let start = Instant::now();
    engine.send(request);
    loop {
        let line = answers
            .recv_timeout(Duration::from_secs(600))
            .unwrap_or_else(|_| panic!("{id}: no answer in 10 minutes"));
        let v: serde_json::Value = serde_json::from_str(&line).expect("JSON");
        if v.get("error").is_some() {
            panic!("{id}: {line}");
        }
        if v["id"] == id && v["isDuringSearch"] != true {
            let visits = v["rootInfo"]["visits"].as_i64().unwrap_or(0);
            return (start.elapsed().as_secs_f64(), visits);
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let name = args.get(1).map_or("cpu", String::as_str);
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let model = args.get(2).map_or_else(
        || root.join("reference/model/kata1-b10c128-s1141046784-d204142634.txt.gz"),
        PathBuf::from,
    );
    let max_visits: u32 = args.get(3).map_or(500, |s| s.parse().expect("MAX_VISITS"));
    let positions =
        std::fs::read_to_string(root.join("tests/data/rawnn/positions.txt")).expect("positions");
    let engine_args = EngineArgs {
        model,
        human_model: Some(root.join("reference/model/b18c384nbt-humanv0.bin.gz")),
        configs: vec![root.join("tests/data/config/analysis_threads4.cfg")],
        override_configs: std::iter::once(format!(
            "logDir={}",
            root.join("build/katago-logs").display()
        ))
        .chain(std::env::var(OVERRIDE_ENV))
        .collect(),
        backend: backend(name),
        nvidia_runtime_dir: std::env::var_os("KOSUMI_NVIDIA_DIR").map(PathBuf::from),
        retry_stopped_backends: std::env::var_os("KOSUMI_RETRY_BACKENDS").is_some(),
        home_data_dir: Some(root.join("build/trt-home")),
    };
    let (tx, answers) = mpsc::channel();
    let start = Instant::now();
    let (engine, info) = Engine::start(&engine_args, move |line| {
        // The receiver lives until the engine is finished.
        let _ = tx.send(line);
    })
    .unwrap_or_else(|e| panic!("{e}"));
    println!("{name}: device {}", info.device);
    for skipped in &info.skipped_backends {
        println!("{name}: skipped {} ({:?})", skipped.backend, skipped.reason);
    }
    println!("{name}: started in {:.1}s", start.elapsed().as_secs_f64());
    let mut total = (0.0, 0);
    for (i, id) in POSITIONS.iter().enumerate() {
        let mv = moves(&positions, id);
        let request = format!(
            r#"{{"id":"{id}","moves":{mv},"rules":"japanese","komi":6.5,"boardXSize":19,"boardYSize":19,"maxVisits":{max_visits},"includeOwnership":true,"includePolicy":true}}"#
        );
        let (secs, visits) = time_request(&engine, &answers, id, &request);
        // The first search fills the cache and compiles what is left: kept apart.
        if i > 0 {
            total.0 += secs;
            total.1 += visits;
        }
        println!("{name}: {id} {visits} visits in {secs:.2}s");
        let hid = format!("{id}-human");
        let request = format!(
            r#"{{"id":"{hid}","moves":{mv},"rules":"japanese","komi":6.5,"boardXSize":19,"boardYSize":19,"maxVisits":1,"includePolicy":true,"overrideSettings":{{"humanSLProfile":"rank_5k"}}}}"#
        );
        let (secs, _) = time_request(&engine, &answers, &hid, &request);
        println!("{name}: {hid} in {:.3}s", secs);
    }
    #[expect(clippy::cast_precision_loss, reason = "a count of visits")]
    let rate = total.1 as f64 / total.0;
    println!(
        "{name}: after the first, {:.2}s per request, {rate:.0} visits per second",
        total.0 / (POSITIONS.len() - 1) as f64
    );
    engine.finish();
    let peak = peak_mb().map_or_else(|| "unknown here".to_owned(), |mb| format!("{mb:.0} MB"));
    println!("{name}: peak memory {peak}");
}
