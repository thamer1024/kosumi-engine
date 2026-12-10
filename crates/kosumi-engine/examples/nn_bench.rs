//! Times evaluations of an empty 19×19 board, one at a time, on the CPU with the weights in
//! fp32 or fp16 or on a GPU, and prints the resident memory after loading (on Linux).
//!
//! Usage: `cargo run --release --example nn_bench -- MODEL_FILE [EVALUATIONS] [f32|f16|wgpu|wgpu16|cuda|cuda16|trt|trt16|metal] [THREADS] [SERVERS]`
//!
//! With `THREADS` above 1, that many threads each evaluate `EVALUATIONS` times at once, so
//! that the evaluator puts them together in batches as a search's threads do, with `SERVERS`
//! server threads (by default as the engine starts them: 1 as KataGo, 2 on wgpu).
//! (`wgpu`, `cuda`, `trt` and `metal` need their features; `trt` keeps its timing cache in
//! `build/trt-home`; `metal` is Metal Fused, or wgpu where it cannot run).

use std::path::Path;
use std::time::Instant;

use kosumi_engine::game::board::{Board, Player};
use kosumi_engine::game::history::{BoardHistory, BoardHistoryModes};
use kosumi_engine::game::rules::Rules;
use kosumi_engine::nn::eval::{BackendKind, NNEvaluator, WeightPrecision};
use kosumi_engine::nn::inputs::MiscNNInputParams;
use kosumi_engine::nn::sgfmetadata::SgfMetadata;

/// `VmRSS` from `/proc/self/status`, in MB, on Linux.
fn resident_mb() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let kb: f64 = status
        .lines()
        .find_map(|l| l.strip_prefix("VmRSS:"))?
        .trim()
        .trim_end_matches("kB")
        .trim()
        .parse()
        .ok()?;
    Some(kb / 1024.0)
}

/// Loads the model; TensorRT takes fp16 from `mode` rather than `precision`.
fn load(model: &Path, mode: &str, backend: BackendKind, precision: WeightPrecision) -> NNEvaluator {
    #[cfg(feature = "tensorrt")]
    if backend == BackendKind::TensorRt {
        let settings = kosumi_engine::nn::trt::TrtSettings {
            fp16: Some(mode == "trt16"),
            home_data_dir: Some(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../build/trt-home")),
            ..kosumi_engine::nn::trt::TrtSettings::new()
        };
        return NNEvaluator::load_tensorrt(model, 19, 19, settings).expect("model");
    }
    let _ = mode;
    NNEvaluator::load_on(model, 19, 19, backend, precision).expect("model")
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model = Path::new(args.get(1).expect("MODEL_FILE"));
    let n: u32 = args.get(2).map_or(20, |s| s.parse().expect("EVALUATIONS"));
    let mode = args.get(3).map_or("f32", String::as_str);
    let threads: u32 = args.get(4).map_or(1, |s| s.parse().expect("THREADS"));
    let servers: Option<usize> = args.get(5).map(|s| s.parse().expect("SERVERS"));
    let (backend, precision) = match mode {
        "f32" => (BackendKind::Cpu, WeightPrecision::F32),
        "f16" => (BackendKind::Cpu, WeightPrecision::F16),
        #[cfg(feature = "wgpu")]
        "wgpu" => (BackendKind::Wgpu, WeightPrecision::F32),
        #[cfg(feature = "wgpu")]
        "wgpu16" => (BackendKind::Wgpu, WeightPrecision::F16),
        #[cfg(feature = "cuda")]
        "cuda" => (BackendKind::Cuda, WeightPrecision::F32),
        #[cfg(feature = "cuda")]
        "cuda16" => (BackendKind::Cuda, WeightPrecision::F16),
        #[cfg(feature = "tensorrt")]
        "trt" | "trt16" => (BackendKind::TensorRt, WeightPrecision::F32),
        #[cfg(feature = "metal")]
        "metal" => (BackendKind::Metal, WeightPrecision::F16),
        other => panic!("{other}: not f32, f16 or a backend built in"),
    };
    let start = Instant::now();
    let mut eval = load(model, mode, backend, precision);
    let servers = servers.unwrap_or(1);
    if threads > 1 {
        // As the engine does for a GPU: one server thread, batches as large as KataGo's
        // benchmark takes for this many search threads.
        let max_batch = usize::try_from(threads.next_multiple_of(4).max(8)).expect("threads");
        eval.prepare(max_batch).expect("prepare");
        eval.start_servers(servers, max_batch).expect("servers");
    }
    println!("{mode}: device {}", eval.device());
    let resident =
        resident_mb().map_or_else(|| "unknown here".to_owned(), |mb| format!("{mb:.0} MB"));
    println!(
        "{mode}: loaded in {:.1}s, resident {resident}",
        start.elapsed().as_secs_f64()
    );
    let board = Board::new(19, 19).expect("board");
    let hist = BoardHistory::new(
        &board,
        Player::Black,
        Rules::parse("japanese").expect("rules"),
        0,
        BoardHistoryModes::default(),
    );
    let meta = SgfMetadata::profile("rank_5k").expect("profile");
    let params = MiscNNInputParams::default();
    // A model that wants metadata takes it; the others ignore it only if given none.
    let meta = eval
        .evaluate(&board, &hist, Player::Black, None, &params, true)
        .is_err()
        .then_some(&meta);
    // The first evaluation compiles a GPU's kernels; time the ones after it.
    eval.evaluate(&board, &hist, Player::Black, meta, &params, true)
        .expect("evaluation");
    let start = Instant::now();
    if threads <= 1 {
        for _ in 0..n {
            eval.evaluate(&board, &hist, Player::Black, meta, &params, true)
                .expect("evaluation");
        }
        println!(
            "{mode}: {:.1} ms per evaluation",
            start.elapsed().as_secs_f64() * 1000.0 / f64::from(n)
        );
    } else {
        let (rows0, batches0) = eval.stats();
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    for _ in 0..n {
                        eval.evaluate_skip_cache(&board, &hist, Player::Black, meta, &params, true)
                            .expect("evaluation");
                    }
                });
            }
        });
        let seconds = start.elapsed().as_secs_f64();
        let (rows, batches) = eval.stats();
        #[expect(clippy::cast_precision_loss, reason = "counts far below 2^52")]
        let per_batch = (rows - rows0) as f64 / (batches - batches0).max(1) as f64;
        println!(
            "{mode}: {threads} threads, {servers} servers, {:.0} evaluations per second, {per_batch:.1} per batch, {:.2} ms per batch",
            f64::from(n * threads) / seconds,
            seconds * 1000.0 / ((batches - batches0).max(1) as f64),
        );
    }
    // Metal's automatic choice is made during the first evaluations.
    println!("{mode}: device at the end {}", eval.device());
}
