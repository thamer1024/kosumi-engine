//! The `benchmark` action, this engine's own (DIFFERENCES.md), on the CPU.

use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::Duration;

use kosumi_engine::{BackendKind, Engine, EngineArgs};
use serde_json::Value;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn engine_args() -> EngineArgs {
    let root = repo_root();
    EngineArgs {
        model: root.join("reference/model/kata1-b10c128-s1141046784-d204142634.txt.gz"),
        human_model: None,
        configs: vec![root.join("tests/data/config/analysis_threads4.cfg")],
        override_configs: vec!["logDir=build/katago-logs".to_owned()],
        backend: BackendKind::Cpu,
        nvidia_runtime_dir: None,
        retry_stopped_backends: false,
        home_data_dir: None,
    }
}

/// Starts an engine whose answers arrive on the returned channel.
fn start() -> (Engine, mpsc::Receiver<Value>) {
    let (tx, rx) = mpsc::channel();
    let (engine, _info) = Engine::start(&engine_args(), move |line| {
        let _ = tx.send(serde_json::from_str(&line).unwrap());
    })
    .unwrap();
    (engine, rx)
}

/// The answers until the last one of the benchmark (or an error).
fn answers_until_done(rx: &mpsc::Receiver<Value>) -> Vec<Value> {
    let mut answers = Vec::new();
    loop {
        let v = rx.recv_timeout(Duration::from_secs(600)).unwrap();
        let done =
            v.get("isDuringBenchmark") == Some(&Value::Bool(false)) || v.get("error").is_some();
        answers.push(v);
        if done {
            return answers;
        }
    }
}

#[test]
fn given_thread_counts_are_measured_and_one_is_recommended() {
    let (engine, rx) = start();
    engine.send(
        r#"{"id":"b","action":"benchmark","threads":[1,2],"visits":8,"numPositions":2,"boardSize":9}"#,
    );
    let answers = answers_until_done(&rx);
    engine.finish();
    // One answer after each thread count, then the last.
    assert_eq!(answers.len(), 3, "{answers:?}");
    for (i, a) in answers.iter().take(2).enumerate() {
        assert_eq!(a["isDuringBenchmark"], true);
        assert_eq!(a["results"].as_array().unwrap().len(), i + 1);
    }
    let last = &answers[2];
    assert_eq!(last["id"], "b");
    assert_eq!(last["action"], "benchmark");
    assert_eq!(last["backend"], "CPU");
    assert_eq!(last["visits"], 8);
    assert_eq!(last["numPositions"], 2);
    assert_eq!(last["boardSize"], 9);
    assert_eq!(last["secondsPerGameMove"], 5.0);
    let results = last["results"].as_array().unwrap();
    assert_eq!(results.len(), 2);
    for (r, threads) in results.iter().zip([1, 2]) {
        assert_eq!(r["numSearchThreads"], threads);
        assert_eq!(r["positions"], 2);
        assert!(r["visits"].as_i64().unwrap() >= 16, "{r}");
        assert!(r["visitsPerSecond"].as_f64().unwrap() > 0.0);
        assert!(r["nnEvalsPerSecond"].as_f64().unwrap() > 0.0);
    }
    assert_eq!(results[0]["eloDiff"], 0.0);
    let best = last["recommended"]["numSearchThreadsPerAnalysisThread"]
        .as_i64()
        .unwrap();
    assert!(best == 1 || best == 2);
}

#[test]
fn bad_fields_are_errors_with_the_field() {
    let (engine, rx) = start();
    for (request, field) in [
        (
            r#"{"id":"b","action":"benchmark","threads":[0]}"#,
            "threads",
        ),
        (r#"{"id":"b","action":"benchmark","threads":[]}"#, "threads"),
        (r#"{"id":"b","action":"benchmark","visits":0}"#, "visits"),
        (
            r#"{"id":"b","action":"benchmark","boardSize":10}"#,
            "boardSize",
        ),
        (
            r#"{"id":"b","action":"benchmark","secondsPerGameMove":-1}"#,
            "secondsPerGameMove",
        ),
    ] {
        engine.send(request);
        let v = rx.recv_timeout(Duration::from_secs(60)).unwrap();
        assert_eq!(v["id"], "b", "{v}");
        assert_eq!(v["field"], field, "{v}");
        assert!(v["error"].is_string(), "{v}");
    }
    engine.finish();
}

#[test]
fn terminate_stops_a_benchmark_and_it_answers() {
    let (engine, rx) = start();
    engine.send(r#"{"id":"b","action":"benchmark","visits":100000}"#);
    engine.send(r#"{"id":"t","action":"terminate","terminateId":"b"}"#);
    let mut answers = answers_until_done(&rx);
    let last = answers.pop().unwrap();
    assert_eq!(last["id"], "b", "{last}");
    assert_eq!(last["terminated"], true);
    assert!(last.get("recommended").is_none());
    // The terminate action is echoed as in KataGo.
    assert!(
        answers
            .iter()
            .any(|a| a["id"] == "t" && a["action"] == "terminate")
    );
    engine.finish();
}

#[test]
fn finishing_the_engine_waits_for_a_benchmark() {
    let (engine, rx) = start();
    engine.send(r#"{"id":"b","action":"benchmark","threads":[1],"visits":4,"numPositions":1}"#);
    engine.finish();
    let answers: Vec<Value> = rx.try_iter().collect();
    let last = answers.last().unwrap();
    assert_eq!(last["isDuringBenchmark"], false, "{answers:?}");
    assert!(last["recommended"].is_object(), "{last}");
}
