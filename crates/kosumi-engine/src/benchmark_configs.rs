//! `benchmark` with `tune: "all"` (round 9): compares the configurations this
//! machine can run the model with (the backend, and on Metal the GPU's net, the Neural
//! Engine's or both, on one or two server threads) under an app's load, picks the fastest, or
//! of those within 5% of it the one known to hold least memory ([`Candidate::memory_order`]),
//! then searches its best number of
//! search threads as `tune: "threads"` does, and with `save` keeps the result for the next
//! start (`tuning`). Each configuration runs twice, in the order A B C ... C B A, and the slower
//! run counts, since a GPU's clock may drop in one run and not the other. Not in KataGo
//! (DIFFERENCES.md).

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use serde_json::{Map, Value, json};

use super::{
    Bench, BenchmarkSetup, Measured, NO_TIME_LIMIT, Request, Stopped, Variant, answer, auto_tune,
    best_threads, fixed_threads, new_bench,
};
use crate::analysis::error_for_id;
use crate::nn::backend::BackendKind;

/// Visits of each search when comparing configurations: an app's analysis (its
/// `maxVisits`).
const CONFIG_VISITS: i64 = 500;
/// Positions of each run when comparing configurations, at most; fewer when time is short.
/// Four left two runs of one configuration up to 6% apart on an M5 Mac, too coarse for
/// [`SPEED_TOLERANCE`] (measured 2026-12-21).
const CONFIG_POSITIONS: usize = 10;
/// Positions of each measurement of the threads, at least.
const MIN_THREAD_POSITIONS: usize = 2;
/// Seconds of search before a configuration is timed, so that the GPU's clock settles:
/// MPSGraph's dropped about a second into small batches (measured 2026-12-20).
const WARMUP_SECONDS: f64 = 2.0;
/// Configurations within this fraction of the fastest count as fast, and the one of them
/// known to hold least memory is chosen (round 9).
const SPEED_TOLERANCE: f64 = 0.05;
/// The share of `maxSeconds` for comparing configurations; the rest is for the threads.
const CONFIG_SHARE: f64 = 0.6;
/// The measurements the threads' search usually takes: KataGo's ternary search from 1 to 32.
const THREAD_MEASUREMENTS: f64 = 8.0;
/// Seconds of timed search a run gets at least, when making its net used up its share of the
/// time (TensorRT may build an engine for minutes): fewer would time too little to compare.
const MIN_TIMED_SECONDS: f64 = 2.0;
/// Why a configuration was left out when the others used up the time.
const NO_TIME_LEFT: &str = "no time left within maxSeconds";
/// The key of the server threads.
const SERVER_THREADS: &str = "numNNServerThreadsPerModel";
/// KataGo's keys of the device of server threads 0 to 3.
const DEVICE_KEYS: [&str; 4] = [
    "metalDeviceToUseThread0",
    "metalDeviceToUseThread1",
    "metalDeviceToUseThread2",
    "metalDeviceToUseThread3",
];
/// KataGo's device number of the Neural Engine (`nn::metal::NEURAL_ENGINE_DEVICE`), as a
/// device key's value.
const NEURAL_ENGINE_DEVICE_VALUE: &str = "100";
/// Not a KataGo key: Metal Fused or KataGo's net (`nn::metal`).
const USE_FUSED: &str = "metalUseFused";

/// One way to run the model.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Candidate {
    name: String,
    backend: BackendKind,
    /// The settings that make it, as config keys; the other keys a configuration sets are
    /// cleared, so that the config's own do not leak into it.
    settings: Vec<(&'static str, String)>,
    /// What its device must name, else it did not run as meant.
    expects: Option<&'static str>,
}

impl Candidate {
    fn new(
        name: impl Into<String>,
        backend: BackendKind,
        settings: Vec<(&'static str, String)>,
        expects: Option<&'static str>,
    ) -> Self {
        Self {
            name: name.into(),
            backend,
            settings,
            expects,
        }
    }

    /// Where it stands among the configurations by the memory it holds, least first: the CPU,
    /// the Neural Engine alone, the GPU's net beside the Neural Engine on one and on two
    /// threads, then the GPU alone, on KataGo's net and on Metal Fused. Measured outside the
    /// engine on an M5 Mac (b10c128: about 430 MB on the Neural Engine, 600 MB mixed, 615 MB
    /// on MPSGraph and 950 MB on Metal Fused; the human net in the same order,
    /// measured 2026-12-21); inside it the memory a net gives back when dropped did
    /// not show, as Metal and Core ML keep it.
    fn memory_order(&self) -> usize {
        const CPU: usize = 0;
        const NEURAL_ENGINE_ALONE: usize = 1;
        /// The threads on the GPU are added to it: 2 and 3.
        const MIXED: usize = 1;
        const GPU_ALONE: usize = 4;
        const METAL_FUSED_ALONE: usize = 5;
        if self.backend == BackendKind::Cpu {
            return CPU;
        }
        let on = |device: &str| {
            self.settings
                .iter()
                .filter(|(k, v)| DEVICE_KEYS.contains(k) && v == device)
                .count()
        };
        let fused = self
            .settings
            .iter()
            .any(|(k, v)| *k == USE_FUSED && v == "true");
        match (on("0"), on(NEURAL_ENGINE_DEVICE_VALUE)) {
            (_, 0) if fused => METAL_FUSED_ALONE,
            (_, 0) => GPU_ALONE,
            (0, _) => NEURAL_ENGINE_ALONE,
            (gpu, _) => MIXED + gpu,
        }
    }

    /// Whether every server thread is on the Neural Engine, the only configurations that run
    /// a model whose header alone is at hand.
    fn is_on_the_neural_engine_alone(&self) -> bool {
        let devices = || {
            self.settings
                .iter()
                .filter(|(k, _)| DEVICE_KEYS.contains(k))
        };
        // Only Metal's configurations name devices.
        devices().count() > 0 && devices().all(|(_, v)| v == NEURAL_ENGINE_DEVICE_VALUE)
    }

    /// The overrides that make it from the engine's config.
    fn variant(&self) -> Variant {
        let all = [SERVER_THREADS, USE_FUSED].into_iter().chain(DEVICE_KEYS);
        let mut parts: Vec<String> = all
            .filter(|k| !self.settings.iter().any(|(s, _)| s == k))
            .map(|k| format!("{k}="))
            .collect();
        parts.extend(self.settings.iter().map(|(k, v)| format!("{k}={v}")));
        Variant {
            backend: self.backend,
            overrides: parts.join(","),
        }
    }
}

/// The configurations to compare: for each backend, one or two server threads; on Metal, the
/// Neural Engine's net (convolutional nets only, `nn::metal`), on a Mac also beside the GPU's
/// (iOS refuses mixing), and Metal Fused's and KataGo's nets on the GPU; the CPU as it is.
#[cfg_attr(
    not(feature = "metal"),
    expect(
        unused_variables,
        reason = "only Metal's configurations depend on them"
    )
)]
fn candidates(backends: &[BackendKind], transformer: bool, macos: bool) -> Vec<Candidate> {
    let mut out = Vec::new();
    for &backend in backends {
        match backend {
            BackendKind::Cpu => out.push(Candidate::new("CPU", backend, Vec::new(), None)),
            #[cfg(feature = "metal")]
            BackendKind::Metal => out.extend(metal_candidates(transformer, macos)),
            _ => {
                for n in [1, 2] {
                    let name = format!("{} x{n}", backend.label());
                    let settings = vec![(SERVER_THREADS, n.to_string())];
                    out.push(Candidate::new(name, backend, settings, None));
                }
            }
        }
    }
    out
}

/// The Metal configurations of [`candidates`].
#[cfg(feature = "metal")]
fn metal_candidates(transformer: bool, macos: bool) -> Vec<Candidate> {
    /// The device a Neural Engine configuration must report, else its net was not compiled
    /// for it.
    const NEURAL_ENGINE: &str = "Apple Neural Engine";
    /// The device a Metal Fused configuration must report, else KataGo's net stood in.
    const METAL_FUSED: &str = "Metal Fused";
    /// KataGo's device numbers of the GPU and the Neural Engine (`nn::metal`).
    const GPU: i32 = crate::nn::metal::GPU_DEVICE;
    const ANE: i32 = crate::nn::metal::NEURAL_ENGINE_DEVICE;
    let on = |devices: &[i32]| {
        let mut settings = vec![(SERVER_THREADS, devices.len().to_string())];
        settings.extend(
            DEVICE_KEYS
                .iter()
                .zip(devices)
                .map(|(k, d)| (*k, d.to_string())),
        );
        settings
    };
    let metal = BackendKind::Metal;
    let mut out = Vec::new();
    if !transformer {
        let ne = Some(NEURAL_ENGINE);
        out.push(Candidate::new("Neural Engine x1", metal, on(&[ANE]), ne));
        out.push(Candidate::new(
            "Neural Engine x2",
            metal,
            on(&[ANE, ANE]),
            ne,
        ));
        if macos {
            let mixed = on(&[GPU, ANE, ANE]);
            out.push(Candidate::new(
                "GPU x1 + Neural Engine x2",
                metal,
                mixed,
                ne,
            ));
            let mixed = on(&[GPU, GPU, ANE, ANE]);
            out.push(Candidate::new(
                "GPU x2 + Neural Engine x2",
                metal,
                mixed,
                ne,
            ));
        }
    }
    for n in [1, 2] {
        let threads = (SERVER_THREADS, n.to_string());
        let fused = vec![threads.clone(), (USE_FUSED, "true".to_owned())];
        out.push(Candidate::new(
            format!("Metal Fused x{n}"),
            metal,
            fused,
            Some(METAL_FUSED),
        ));
        let mps = vec![threads, (USE_FUSED, "false".to_owned())];
        out.push(Candidate::new(format!("MPSGraph x{n}"), metal, mps, None));
    }
    out
}

/// One timed run of a configuration.
#[derive(Debug, Clone, PartialEq)]
struct Run {
    visits_per_second: f64,
    seconds_per_position: f64,
    device: String,
}

/// A configuration and its runs, or why it could not run.
#[derive(Debug, Clone, PartialEq)]
struct Tried {
    candidate: Candidate,
    runs: Vec<Run>,
    skipped: Option<String>,
}

impl Tried {
    /// The slower of its runs, which counts: a clock that dropped in one run may drop in use.
    fn slower(&self) -> Option<&Run> {
        self.runs
            .iter()
            .min_by(|a, b| a.visits_per_second.total_cmp(&b.visits_per_second))
    }

    /// The faster of its runs' speed, which the time of measuring threads is estimated from.
    fn fastest_run(&self) -> Option<f64> {
        self.runs
            .iter()
            .map(|r| r.visits_per_second)
            .reduce(f64::max)
    }

    fn speed(&self) -> Option<f64> {
        self.slower().map(|r| r.visits_per_second)
    }

    fn to_json(&self) -> Value {
        let mut out = json!({
            "name": self.candidate.name,
            "backend": self.candidate.backend.label(),
            "runs": self.runs.iter().map(|r| r.visits_per_second).collect::<Vec<_>>(),
        });
        if let Some(run) = self.slower() {
            out["device"] = run.device.clone().into();
            out["visitsPerSecond"] = run.visits_per_second.into();
            out["secondsPerPosition"] = run.seconds_per_position.into();
        }
        if let Some(why) = &self.skipped {
            out["skipped"] = why.clone().into();
        }
        out
    }
}

/// The configuration chosen: of those within [`SPEED_TOLERANCE`] of the fastest, the first by
/// [`Candidate::memory_order`], then the faster, then the first listed. `None` when none ran.
fn choose(tried: &[Tried]) -> Option<usize> {
    let fastest = tried
        .iter()
        .filter_map(Tried::speed)
        .fold(f64::NEG_INFINITY, f64::max);
    if !fastest.is_finite() {
        return None;
    }
    let fast = |t: &Tried| {
        t.speed()
            .is_some_and(|s| s >= fastest * (1.0 - SPEED_TOLERANCE))
    };
    let speed = |t: &Tried| t.speed().unwrap_or(0.0);
    tried
        .iter()
        .enumerate()
        .filter(|(_, t)| fast(t))
        .min_by(|(_, a), (_, b)| {
            a.candidate
                .memory_order()
                .cmp(&b.candidate.memory_order())
                .then(speed(b).total_cmp(&speed(a)))
        })
        .map(|(i, _)| i)
}

/// Where a benchmark is, for the answers sent while it runs.
struct Progress {
    started: Instant,
    stage: &'static str,
    step: usize,
    steps: usize,
    measuring: String,
    seconds_left: f64,
}

impl Progress {
    fn insert(&self, out: &mut Value) {
        out["tune"] = "all".into();
        out["stage"] = self.stage.into();
        out["step"] = self.step.into();
        out["steps"] = self.steps.into();
        out["measuring"] = self.measuring.clone().into();
        out["elapsedSeconds"] = self.started.elapsed().as_secs_f64().into();
        out["estimatedSecondsLeft"] = self.seconds_left.max(0.0).into();
    }
}

/// What the answers are made from, shared by the callbacks of a measurement.
struct State<'s> {
    setup: &'s BenchmarkSetup,
    request: &'s Request,
    input: &'s Map<String, Value>,
    send: &'s mut dyn FnMut(Value),
    progress: Progress,
    tried: Vec<Tried>,
    threads: Vec<Measured>,
    /// The device of the evaluator measured last (`Bench::device`).
    device: Rc<RefCell<String>>,
}

impl State<'_> {
    /// The answer as it stands, with the configurations so far.
    fn answer(&self, during: bool) -> Value {
        let device = self.device.borrow().clone();
        let on = (self.setup, device.as_str());
        let mut out = answer(self.input, on, self.request, &self.threads, during);
        out["configs"] = self.tried.iter().map(Tried::to_json).collect();
        self.progress.insert(&mut out);
        out
    }

    /// Sends the answer as it stands while the benchmark runs, with `partial`, the
    /// measurement in progress, where there is one.
    fn report(&mut self, partial: Option<&Measured>) {
        let mut out = self.answer(true);
        if let Some(m) = partial {
            out["current"] = json!({
                "positions": m.positions,
                "visitsPerSecond": m.visits_per_second(),
            });
        }
        (self.send)(out);
    }
}

/// Runs `benchmark` with `tune: "all"` and sends its answers.
pub(super) fn run_all(
    setup: &BenchmarkSetup,
    id: &str,
    input: &Map<String, Value>,
    request: &Request,
    stop: &Arc<AtomicBool>,
    send: &mut dyn FnMut(Value),
) {
    let Some(mut bench) = new_bench(setup, id, request, stop, send) else {
        return;
    };
    let transformer = bench.net.has_transformer();
    let mut list = candidates(&setup.backends, transformer, cfg!(target_os = "macos"));
    if bench.net.is_header_only() {
        // The other configurations would need the model's weights (`nn::net_header`).
        list.retain(Candidate::is_on_the_neural_engine_alone);
    }
    let state = RefCell::new(State {
        setup,
        request,
        input,
        send,
        progress: Progress {
            started: Instant::now(),
            stage: "configs",
            step: 0,
            steps: list.len() * 2,
            measuring: String::new(),
            seconds_left: request.max_seconds,
        },
        tried: list
            .iter()
            .map(|c| Tried {
                candidate: c.clone(),
                runs: Vec::new(),
                skipped: None,
            })
            .collect(),
        threads: Vec::new(),
        device: Rc::clone(&bench.device),
    });
    let outcome = compare_configs(&mut bench, &state)
        .and_then(|chosen| tune_threads(&mut bench, &state, chosen).map(|()| chosen));
    drop(bench);
    let state = state.into_inner();
    match outcome {
        Ok(chosen) => {
            let out = finish(&state, chosen);
            (state.send)(out);
        }
        Err(Stopped::Terminated) => {
            let mut out = state.answer(false);
            out["terminated"] = true.into();
            (state.send)(out);
        }
        Err(Stopped::Failed(e)) => (state.send)(error_for_id(id, "", &e)),
    }
}

/// Runs each configuration twice, A B C ... C B A, and picks one ([`choose`]). Each run gets an
/// equal share of the time left; once none is left, the runs still to come are left out.
///
/// # Errors
///
/// Terminated, or no configuration ran.
fn compare_configs(bench: &mut Bench<'_>, state: &RefCell<State<'_>>) -> Result<usize, Stopped> {
    let n = state.borrow().tried.len();
    let order: Vec<usize> = (0..n).chain((0..n).rev()).collect();
    let budget = bench.request.max_seconds * CONFIG_SHARE;
    let mut run_seconds = Vec::new();
    for (step, &i) in order.iter().enumerate() {
        if state.borrow().tried[i].skipped.is_some() {
            continue;
        }
        let runs_left = {
            let s = state.borrow();
            let to_run = |&&j: &&usize| s.tried[j].skipped.is_none();
            order[step..].iter().filter(to_run).count()
        };
        let left = budget - state.borrow().progress.started.elapsed().as_secs_f64();
        if left <= 0.0 && !run_seconds.is_empty() {
            let tried = &mut state.borrow_mut().tried[i];
            if tried.runs.is_empty() {
                tried.skipped = Some(NO_TIME_LEFT.to_owned());
            }
            continue;
        }
        announce_run(
            bench.request,
            state,
            (step, i),
            (runs_left, left),
            &run_seconds,
        );
        let candidate = state.borrow().tried[i].candidate.clone();
        let began = Instant::now();
        match measure_config(bench, &candidate, left / runs_left as f64, state) {
            Ok(run) => {
                state.borrow_mut().tried[i].runs.push(run);
                run_seconds.push(began.elapsed().as_secs_f64());
            }
            Err(Stopped::Failed(why)) => state.borrow_mut().tried[i].skipped = Some(why),
            Err(stopped) => return Err(stopped),
        }
    }
    choose(&state.borrow().tried)
        .ok_or_else(|| Stopped::Failed("No configuration could run the model".to_owned()))
}

/// Reports that the run `step` of configuration `i` begins, with the time expected to be left:
/// the `runs_left` at the average of `run_seconds`, within the `left` seconds they may take,
/// and the threads' search.
fn announce_run(
    request: &Request,
    state: &RefCell<State<'_>>,
    (step, i): (usize, usize),
    (runs_left, left): (usize, f64),
    run_seconds: &[f64],
) {
    let mut s = state.borrow_mut();
    let fastest = (s.tried.iter())
        .filter_map(Tried::fastest_run)
        .fold(0.0, f64::max);
    let threads_left = request.max_seconds * (1.0 - CONFIG_SHARE);
    let average = average(run_seconds).unwrap_or(0.0);
    s.progress.step = step + 1;
    s.progress.measuring = s.tried[i].candidate.name.clone();
    s.progress.seconds_left = (average * runs_left as f64).min(left.max(0.0))
        + thread_seconds(threads_left, fastest, request);
    s.report(None);
}

/// The positions of a run that fit `seconds` at `speed` visits a second, from 1 to
/// [`CONFIG_POSITIONS`].
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a small count, floored at 1"
)]
fn fit_positions(seconds: f64, speed: f64) -> usize {
    let fits = seconds * speed / CONFIG_VISITS as f64;
    (fits.floor().max(1.0) as usize).min(CONFIG_POSITIONS)
}

/// The mean of `values`, `None` for none.
fn average(values: &[f64]) -> Option<f64> {
    (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
}

/// One run of `candidate` in about `seconds`: makes its evaluator, warms it, and times as many
/// positions as fit at an app's visits and search threads. Each configuration gets the positions
/// its own speed allows: the CPU may be 30 times slower than the GPU measured before it. A
/// search still running at the end of its share is cut short, its speed being of the visits it
/// did.
///
/// # Errors
///
/// Terminated, or the configuration cannot run here ([`Stopped::Failed`] says why).
fn measure_config(
    bench: &mut Bench<'_>,
    candidate: &Candidate,
    seconds: f64,
    state: &RefCell<State<'_>>,
) -> Result<Run, Stopped> {
    let began = Instant::now();
    let threads = bench.setup.params.num_threads;
    bench.variant = candidate.variant();
    bench.visits = CONFIG_VISITS;
    bench.search_seconds = NO_TIME_LIMIT;
    bench.allocate(threads)?;
    let device = bench.evaluator().device();
    if let Some(expected) = candidate.expects
        && !device.contains(expected)
    {
        bench.evaluator = None;
        return Err(Stopped::Failed(format!("not run as meant: {device}")));
    }
    let warm_speed = warm(bench, threads)?;
    let timed = (seconds - began.elapsed().as_secs_f64()).max(MIN_TIMED_SECONDS);
    let positions = fit_positions(timed, warm_speed);
    bench.positions = bench.game.positions(positions);
    bench.search_seconds = timed / positions as f64;
    let measured = bench.measure(threads, &mut |m| state.borrow_mut().report(Some(m)))?;
    bench.evaluator = None;
    Ok(Run {
        visits_per_second: measured.visits_per_second(),
        seconds_per_position: measured.seconds / measured.positions.max(1) as f64,
        device,
    })
}

/// Searches one position until [`WARMUP_SECONDS`] have passed, cutting the last search short,
/// and returns the visits a second, which only say how many positions to time.
fn warm(bench: &mut Bench<'_>, threads: i32) -> Result<f64, Stopped> {
    let start = Instant::now();
    bench.positions = bench.game.positions(1);
    let (mut visits, mut seconds) = (0, 0.0);
    loop {
        let left = WARMUP_SECONDS - start.elapsed().as_secs_f64();
        if left <= 0.0 {
            return Ok(visits as f64 / f64::max(seconds, f64::MIN_POSITIVE));
        }
        bench.search_seconds = left;
        let measured = bench.measure(threads, &mut |_| {})?;
        visits += measured.visits;
        seconds += measured.seconds;
    }
}

/// Searches the best number of search threads of the chosen configuration, as
/// `tune: "threads"` does, with as many positions as fit the time left, each search cut short at
/// its share of it.
fn tune_threads(
    bench: &mut Bench<'_>,
    state: &RefCell<State<'_>>,
    chosen: usize,
) -> Result<(), Stopped> {
    let request = bench.request;
    let (candidate, speed) = {
        let s = state.borrow();
        let tried = &s.tried[chosen];
        (tried.candidate.clone(), tried.speed().unwrap_or(1.0))
    };
    let left = request.max_seconds - state.borrow().progress.started.elapsed().as_secs_f64();
    let positions = thread_positions(left, speed, request);
    {
        let mut s = state.borrow_mut();
        s.progress.stage = "threads";
        s.progress.step = 0;
        s.progress.steps = THREAD_MEASUREMENTS as usize;
        s.progress.measuring = format!("search threads of {}", candidate.name);
        s.progress.seconds_left = thread_seconds(left, speed, request);
    }
    bench.variant = candidate.variant();
    bench.visits = request.visits;
    bench.positions = bench.game.positions(positions);
    let share = left.max(0.0) / THREAD_MEASUREMENTS;
    bench.search_seconds = share.max(MIN_TIMED_SECONDS) / positions as f64;
    let per_measurement = thread_seconds(left, speed, request) / THREAD_MEASUREMENTS;
    let mut report = |results: &[Measured]| {
        let mut s = state.borrow_mut();
        s.threads = results.to_vec();
        s.progress.step = results.len();
        s.progress.seconds_left = (THREAD_MEASUREMENTS - results.len() as f64) * per_measurement;
        s.report(None);
    };
    let mut on_position = |m: &Measured| state.borrow_mut().report(Some(m));
    let results = match &request.threads {
        Some(threads) => fixed_threads(bench, threads, &mut report, &mut on_position)?,
        None => auto_tune(bench, &mut report, &mut on_position)?,
    };
    state.borrow_mut().threads = results;
    Ok(())
}

/// The seconds the threads' search is expected to take within `seconds` at `speed` visits a
/// second, `seconds` itself before any speed is known and at most, as the searches are cut short.
fn thread_seconds(seconds: f64, speed: f64, request: &Request) -> f64 {
    if speed <= 0.0 {
        return seconds;
    }
    let positions = thread_positions(seconds, speed, request) as f64;
    let cut = seconds.max(THREAD_MEASUREMENTS * MIN_TIMED_SECONDS);
    (THREAD_MEASUREMENTS * positions * request.visits as f64 / speed).min(cut)
}

/// The positions of each measurement of the threads that keep the search within `seconds` at
/// `speed` visits a second: from [`MIN_THREAD_POSITIONS`] to the request's.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a small count, floored"
)]
fn thread_positions(seconds: f64, speed: f64, request: &Request) -> usize {
    let per_position = request.visits as f64 / speed.max(f64::MIN_POSITIVE);
    let fits = seconds.max(0.0) / THREAD_MEASUREMENTS / per_position;
    (fits.floor() as usize).clamp(
        MIN_THREAD_POSITIONS,
        request.num_positions.max(MIN_THREAD_POSITIONS),
    )
}

/// The settings to recommend: the backend, the chosen configuration's settings, and the
/// search threads with the batch size or CPU threads they need.
fn recommended(
    candidate: &Candidate,
    threads: i32,
    analysis_threads: i32,
) -> Vec<(String, String)> {
    let mut out = vec![("nnBackend".to_owned(), candidate.backend.label().to_owned())];
    out.extend(
        candidate
            .settings
            .iter()
            .map(|(k, v)| ((*k).to_owned(), v.clone())),
    );
    out.push((
        "numSearchThreadsPerAnalysisThread".to_owned(),
        threads.to_string(),
    ));
    let evals = threads.saturating_mul(analysis_threads);
    let batch = if candidate.backend == BackendKind::Cpu {
        (
            "numEigenThreadsPerModel",
            crate::engine::default_eigen_threads(evals),
        )
    } else {
        (
            "nnMaxBatchSize",
            crate::engine::dynamic_max_batch_size(evals),
        )
    };
    out.push((batch.0.to_owned(), batch.1.to_string()));
    out
}

/// The last answer: the configurations, the threads, what is recommended, and with `save`
/// where it was saved.
fn finish(state: &State<'_>, chosen: usize) -> Value {
    let request = state.request;
    let tried = &state.tried[chosen];
    let best = best_threads(&state.threads, request.seconds_per_game_move);
    let settings = recommended(&tried.candidate, best, state.setup.num_analysis_threads);
    let mut out = state.answer(false);
    out["backend"] = tried.candidate.backend.label().into();
    if let Some(run) = tried.slower() {
        out["device"] = run.device.clone().into();
    }
    out["chosen"] = tried.candidate.name.clone().into();
    let fields: Map<String, Value> = settings
        .iter()
        .map(|(k, v)| {
            (
                k.clone(),
                v.parse::<i64>()
                    .map_or_else(|_| v.clone().into(), Value::from),
            )
        })
        .collect();
    out["recommended"] = Value::Object(fields);
    if request.save {
        let comments = comments(state, chosen, best);
        match crate::tuning::save(
            &state.setup.home_data_dir,
            &state.setup.model,
            state.setup.backend_asked,
            &comments,
            &settings,
        ) {
            Ok(path) => out["saved"] = path.display().to_string().into(),
            Err(e) => out["saveError"] = e.to_string().into(),
        }
    }
    out
}

/// The comments of a saved file: what was measured, and the result.
fn comments(state: &State<'_>, chosen: usize, best: i32) -> Vec<String> {
    let mut lines = Vec::new();
    if let Some(run) = state.tried[chosen].slower() {
        lines.push(format!("device: {}", run.device));
    }
    lines.push(format!(
        "configurations ({CONFIG_VISITS} visits, {} search threads; visits/s of the slower run):",
        state.setup.params.num_threads
    ));
    for (i, t) in state.tried.iter().enumerate() {
        let mark = if i == chosen { "  <- chosen" } else { "" };
        let line = match (t.speed(), &t.skipped) {
            (Some(speed), _) => format!("  {}: {speed:.0} visits/s{mark}", t.candidate.name),
            (None, Some(why)) => format!("  {}: not run ({why})", t.candidate.name),
            (None, None) => format!("  {}: not run", t.candidate.name),
        };
        lines.push(line);
    }
    let speeds: Vec<String> = state
        .threads
        .iter()
        .map(|m| format!("{}: {:.0}", m.num_threads, m.visits_per_second()))
        .collect();
    lines.push(format!(
        "search threads (visits/s): {} -> {best}",
        speeds.join(", ")
    ));
    lines
}

#[cfg(test)]
#[path = "benchmark_configs_tests.rs"]
mod tests;
