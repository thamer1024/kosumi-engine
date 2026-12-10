//! The `benchmark` action: measures the search on this machine with different numbers of
//! search threads and recommends one, as KataGo 1.18.1's `benchmark` command does
//! (`cpp/command/benchmark.cpp`, `cpp/program/playutils.cpp`
//! `PlayUtils::benchmarkSearchOnPositionsAndPrint` and `BenchmarkResults::computeEloEffect`).
//! KataGo's analysis engine has no such action; it is this engine's (DIFFERENCES.md), so
//! that an app can measure when it chooses, without a second program.
//!
//! The request and answer are described in `DIFFERENCES.md` ("The `benchmark` action").

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::Instant;

use serde_json::{Map, Value, json};

use crate::analysis::error_for_id;
use crate::core::rand::Rand;
use crate::game::board::{Board, Loc, Player};
use crate::game::history::{BoardHistory, BoardHistoryModes};
use crate::game::rules::Rules;
use crate::json_format::to_katago_json;
use crate::nn::backend::{BackendKind, BatchPolicy};
use crate::nn::desc::ModelDesc;
use crate::nn::eval::NNEvaluator;
use crate::search::params::SearchParams;
use crate::search::searcher::Search;

/// KataGo `defaultMaxVisits` of the Eigen (CPU) build.
const DEFAULT_VISITS_CPU: i64 = 80;
/// KataGo `defaultMaxVisits` of the GPU builds.
const DEFAULT_VISITS_GPU: i64 = 800;
/// KataGo `defaultSecondsPerGameMove`.
const DEFAULT_SECONDS_PER_GAME_MOVE: f64 = 5.0;
/// KataGo's `-numpositions` default.
const DEFAULT_NUM_POSITIONS: usize = 10;
/// KataGo's board size when the config sets none (`TestCommon::DEFAULT_BENCHMARK_SGF_DATA_SIZE`).
const DEFAULT_BOARD_SIZE: usize = 19;
/// KataGo `ternarySearchInitialMax`.
const TERNARY_SEARCH_INITIAL_MAX: i32 = 32;
/// KataGo `eloGainPerDoubling` (`playutils.cpp`), "from some test matches by lightvector".
const ELO_GAIN_PER_DOUBLING: f64 = 250.0;
/// KataGo's limit on `-threads` values.
const MAX_THREADS: i64 = 4096;

/// Makes an evaluator of a model on the engine's backend, for this many evaluations at once and
/// a net of this board size.
pub(crate) type MakeEvaluator =
    dyn Fn(&ModelDesc, i32, usize) -> Result<NNEvaluator, String> + Send + Sync;

/// What a benchmark needs from the engine's start.
pub(crate) struct BenchmarkSetup {
    /// The main model's file.
    pub(crate) model: PathBuf,
    /// The backend the engine started on.
    pub(crate) backend: BackendKind,
    /// The engine's device, as in its start information.
    pub(crate) device: String,
    /// The search parameters of the config.
    pub(crate) params: SearchParams,
    /// The largest board the engine's nets take.
    pub(crate) max_board_len: usize,
    /// Makes the evaluators, as the engine's start does.
    pub(crate) make_evaluator: Box<MakeEvaluator>,
}

impl std::fmt::Debug for BenchmarkSetup {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BenchmarkSetup")
            .field("model", &self.model)
            .field("backend", &self.backend)
            .finish_non_exhaustive()
    }
}

/// The settings of one benchmark, from the request.
#[derive(Debug, Clone, PartialEq)]
struct Request {
    visits: i64,
    /// The thread counts to test, or `None` to search for the best (KataGo `-tune`).
    threads: Option<Vec<i32>>,
    num_positions: usize,
    seconds_per_game_move: f64,
    board_size: usize,
}

/// Reads the request's fields, each optional; a bad one gives its name and the error.
fn parse_request(
    input: &Map<String, Value>,
    setup: &BenchmarkSetup,
) -> Result<Request, (&'static str, String)> {
    let int = |field: &'static str, min: i64, max: i64| -> Result<Option<i64>, _> {
        match input.get(field) {
            None => Ok(None),
            Some(v) => v
                .as_i64()
                .filter(|n| (min..=max).contains(n))
                .map(Some)
                .ok_or((field, format!("Must be an integer from {min} to {max}"))),
        }
    };
    let default_visits = if setup.backend == BackendKind::Cpu {
        DEFAULT_VISITS_CPU
    } else {
        DEFAULT_VISITS_GPU
    };
    let visits = int("visits", 1, 1 << 50)?.unwrap_or(default_visits);
    let num_positions = int("numPositions", 1, 100_000)?.map_or(DEFAULT_NUM_POSITIONS, |n| {
        usize::try_from(n).unwrap_or(DEFAULT_NUM_POSITIONS)
    });
    let board_size = int("boardSize", 1, 19)?.map_or(DEFAULT_BOARD_SIZE, |n| {
        usize::try_from(n).unwrap_or(DEFAULT_BOARD_SIZE)
    });
    if crate::benchmark_games::sgf(board_size).is_none() || board_size > setup.max_board_len {
        return Err((
            "boardSize",
            format!(
                "Must be 9, 13 or 19, and at most the engine's maxBoardSizeForNNBuffer ({})",
                setup.max_board_len
            ),
        ));
    }
    let seconds_per_game_move = match input.get("secondsPerGameMove") {
        None => DEFAULT_SECONDS_PER_GAME_MOVE,
        Some(v) => v.as_f64().filter(|s| *s > 0.0 && *s <= 1e6).ok_or((
            "secondsPerGameMove",
            "Must be a number above 0 and at most 1000000".to_owned(),
        ))?,
    };
    let threads = match input.get("threads") {
        None => None,
        Some(v) => {
            let bad = || {
                (
                    "threads",
                    format!("Must be a non-empty array of integers from 1 to {MAX_THREADS}"),
                )
            };
            let list = v.as_array().filter(|a| !a.is_empty()).ok_or_else(bad)?;
            let threads = list
                .iter()
                .map(|t| {
                    t.as_i64()
                        .filter(|n| (1..=MAX_THREADS).contains(n))
                        .and_then(|n| i32::try_from(n).ok())
                })
                .collect::<Option<Vec<i32>>>()
                .ok_or_else(bad)?;
            Some(threads)
        }
    };
    Ok(Request {
        visits,
        threads,
        num_positions,
        seconds_per_game_move,
        board_size,
    })
}

/// The measurements at one number of threads. KataGo `PlayUtils::BenchmarkResults`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Measured {
    num_threads: i32,
    positions: usize,
    seconds: f64,
    visits: i64,
    nn_rows: u64,
    nn_batches: u64,
}

impl Measured {
    #[expect(clippy::cast_precision_loss, reason = "counts far below 2^52")]
    fn visits_per_second(&self) -> f64 {
        self.visits as f64 / self.seconds
    }

    /// The estimated strength against one thread at the same speed. KataGo
    /// `BenchmarkResults::computeEloEffect`, an "ad-hoc formula that approximately fits noisy
    /// tests": each doubling of speed gains 250 Elo, and each thread costs about 7 Elo at 800
    /// visits a move and 2 at 5000.
    fn elo_effect(&self, seconds_per_game_move: f64) -> f64 {
        let cost = |base_visits: f64| {
            f64::from(self.num_threads) * 7.0 * (1600.0 / (800.0 + base_visits)).powf(0.85)
        };
        let visits_per_second = self.visits_per_second();
        let gain = ELO_GAIN_PER_DOUBLING * visits_per_second.ln() / 2f64.ln();
        gain - cost(visits_per_second * seconds_per_game_move)
    }

    #[expect(clippy::cast_precision_loss, reason = "counts far below 2^52")]
    fn to_json(self, baseline: Self, seconds_per_game_move: f64) -> Value {
        let per_second = |n: u64| n as f64 / self.seconds;
        json!({
            "numSearchThreads": self.num_threads,
            "positions": self.positions,
            "seconds": self.seconds,
            "visits": self.visits,
            "visitsPerSecond": self.visits_per_second(),
            "nnEvalsPerSecond": per_second(self.nn_rows),
            "nnBatchesPerSecond": per_second(self.nn_batches),
            "avgBatchSize": self.nn_rows as f64 / self.nn_batches.max(1) as f64,
            "eloDiff": self.elo_effect(seconds_per_game_move)
                - baseline.elo_effect(seconds_per_game_move),
        })
    }
}

/// Why a benchmark ended early.
enum Stopped {
    /// Terminated by a request, or by the engine finishing.
    Terminated,
    /// A failure, with its message.
    Failed(String),
}

/// The built-in game: its komi and moves.
struct Game {
    size: usize,
    komi: f32,
    moves: Vec<(Player, Loc)>,
}

impl Game {
    /// Reads one of KataGo's built-in games, which have only the root's `SZ` and `KM` and
    /// plain moves.
    fn builtin(size: usize) -> Option<Self> {
        let sgf = crate::benchmark_games::sgf(size)?;
        let komi = sgf
            .split_once("KM[")
            .and_then(|(_, rest)| rest.split_once(']'))
            .and_then(|(k, _)| k.parse().ok())?;
        let mut moves = Vec::new();
        for part in sgf.split(';').skip(2) {
            let pla = match part.as_bytes().first() {
                Some(b'B') => Player::Black,
                Some(b'W') => Player::White,
                _ => return None,
            };
            let coords = part.get(2..4)?.as_bytes();
            let x = usize::from(coords[0].checked_sub(b'a')?);
            let y = usize::from(coords[1].checked_sub(b'a')?);
            if x >= size || y >= size {
                return None;
            }
            moves.push((pla, Loc::new(x, y, size)));
        }
        Some(Self { size, komi, moves })
    }

    /// The indices of the positions to search: `n` of them, chosen from the moves
    /// deterministically, in order. KataGo `benchmarkSearchOnPositionsAndPrint`.
    fn positions(&self, n: usize) -> Vec<usize> {
        let mut seed = "benchmarkPosSeed|".to_owned();
        for (_, loc) in &self.moves {
            seed.push_str(&loc.0.to_string());
            seed.push('|');
        }
        let mut rand = Rand::from_seed(&seed);
        let mut idxs: Vec<usize> = (0..self.moves.len()).collect();
        // KataGo's shuffle stops above index 1 and draws below `i`, not `i + 1`.
        for i in (2..idxs.len()).rev() {
            let r = rand.next_u32_below(u32::try_from(i).expect("short game"));
            idxs.swap(i, usize::try_from(r).expect("fits"));
        }
        idxs.truncate(n);
        idxs.sort_unstable();
        idxs
    }

    /// The start of the game: an empty board, black to move, Tromp-Taylor rules with the
    /// game's komi (KataGo ignores the game's rules except the komi).
    fn start(&self) -> (Board, BoardHistory) {
        let board = Board::new(self.size, self.size).expect("a built-in size");
        let rules = Rules {
            komi: self.komi,
            ..Rules::tromp_taylorish()
        };
        let hist = BoardHistory::new(
            &board,
            Player::Black,
            rules,
            0,
            BoardHistoryModes::default(),
        );
        (board, hist)
    }
}

/// One benchmark run: the model, the evaluator for the current number of threads, and the
/// measurements so far.
struct Bench<'a> {
    setup: &'a BenchmarkSetup,
    request: &'a Request,
    desc: ModelDesc,
    game: Game,
    positions: Vec<usize>,
    evaluator: Option<NNEvaluator>,
    stop: &'a Arc<AtomicBool>,
    seed_rand: Rand,
    searches_begun: u64,
}

impl Bench<'_> {
    fn check_stop(&self) -> Result<(), Stopped> {
        if self.stop.load(Ordering::Acquire) {
            Err(Stopped::Terminated)
        } else {
            Ok(())
        }
    }

    /// Makes an evaluator for up to `max_threads` threads, dropping the last one first.
    /// KataGo `reallocateNNEvalWithEnoughBatchSize` with the backend's default batch size
    /// (`MaxBatchSizeRequest::fromConcurrency`).
    fn allocate(&mut self, max_threads: i32) -> Result<(), Stopped> {
        self.evaluator = None;
        let evaluator =
            (self.setup.make_evaluator)(&self.desc, max_threads, self.request.board_size)
                .map_err(Stopped::Failed)?;
        self.evaluator = Some(evaluator);
        self.warm_start()
    }

    fn evaluator(&self) -> &NNEvaluator {
        self.evaluator.as_ref().expect("allocated before measuring")
    }

    fn params(&self, num_threads: i32, visits: i64) -> SearchParams {
        let mut params = self.setup.params.clone();
        params.num_threads = num_threads;
        params.max_visits = visits;
        params.max_playouts = visits;
        params.max_time = 1e20;
        params.search_factor_after_one_pass = 1.0;
        params.search_factor_after_two_pass = 1.0;
        params
    }

    /// A 5-visit search on the empty board, to get the backend's first-run work out of the
    /// way. KataGo `warmStartNNEval`.
    fn warm_start(&mut self) -> Result<(), Stopped> {
        let board = Board::new(self.game.size, self.game.size).expect("a built-in size");
        let hist = BoardHistory::new(
            &board,
            Player::Black,
            Rules::default(),
            0,
            BoardHistoryModes::default(),
        );
        let params = self.params(1, 5);
        let seed = self.seed_rand.next_u64().to_string();
        let mut search = Search::new(
            params,
            self.evaluator(),
            Player::Black,
            &board,
            &hist,
            false,
        );
        search.set_rand_seed(&seed, 1);
        search.run().map_err(|e| Stopped::Failed(e.to_string()))
    }

    /// Searches the positions with `num_threads` threads. KataGo
    /// `prepareNNEvalForNumThreads` and `benchmarkSearchOnPositionsAndPrint`.
    fn measure(&mut self, num_threads: i32) -> Result<Measured, Stopped> {
        self.check_stop()?;
        // KataGo respawns the Eigen backend's server threads, one per search thread up to
        // the cores (`Setup::computeDefaultEigenBackendThreads`), and warms them again.
        if self.evaluator().batch_policy() == BatchPolicy::CpuLocal {
            let servers =
                usize::try_from(crate::engine::default_eigen_threads(num_threads)).unwrap_or(1);
            self.evaluator
                .as_mut()
                .expect("allocated before measuring")
                .start_servers(servers.max(1), crate::engine::CPU_MAX_BATCH_SIZE)
                .map_err(|e| Stopped::Failed(e.to_string()))?;
            self.warm_start()?;
        }
        let evaluator = self.evaluator();
        evaluator.clear_cache();
        evaluator.clear_stats();
        let params = self.params(num_threads, self.request.visits);
        let bot_seed = self.seed_rand.next_u64().to_string();
        let (mut board, mut hist) = self.game.start();
        let mut next_pla = Player::Black;
        let mut move_num = 0;
        let mut measured = Measured {
            num_threads,
            positions: 0,
            seconds: 0.0,
            visits: 0,
            nn_rows: 0,
            nn_batches: 0,
        };
        for &idx in &self.positions {
            while move_num < idx {
                let (pla, loc) = self.game.moves[move_num];
                if !hist.make_board_move_tolerant(&mut board, loc, pla, false) {
                    return Err(Stopped::Failed(format!(
                        "Illegal move {} in the built-in game",
                        move_num + 1
                    )));
                }
                next_pla = pla.opp();
                move_num += 1;
            }
            self.searches_begun += 1;
            let evaluator = self.evaluator();
            let mut search = Search::new(params.clone(), evaluator, next_pla, &board, &hist, false);
            search.set_rand_seed(&bot_seed, self.searches_begun);
            search.set_stop(Arc::clone(self.stop));
            evaluator.clear_cache();
            let start = Instant::now();
            search.run().map_err(|e| Stopped::Failed(e.to_string()))?;
            measured.seconds += start.elapsed().as_secs_f64();
            measured.positions += 1;
            measured.visits += search.root_visits();
            drop(search);
            self.check_stop()?;
        }
        (measured.nn_rows, measured.nn_batches) = self.evaluator().stats();
        Ok(measured)
    }
}

/// KataGo `doAutoTuneThreads`: a ternary search over 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, ...
/// threads for the best Elo estimate, widened while the best is near the top.
fn auto_tune(
    bench: &mut Bench<'_>,
    report: &mut dyn FnMut(&[Measured]),
) -> Result<Vec<Measured>, Stopped> {
    let seconds = bench.request.seconds_per_game_move;
    let mut possible: Vec<i32> = Vec::new();
    let mut twopow = 1;
    for _ in 0..20 {
        possible.extend([twopow, twopow * 3, twopow * 5]);
        twopow *= 2;
    }
    possible.sort_unstable();
    // One device: KataGo's `getNumGpus()` is 1 here.
    let mut search_min = 1;
    let mut search_max = TERNARY_SEARCH_INITIAL_MAX;
    if search_max < search_min * 4 {
        search_max = search_min * 4;
    }
    let mut cache: BTreeMap<i32, Measured> = BTreeMap::new();
    loop {
        bench.allocate(search_max)?;
        let mut start: i64 = 0;
        let mut end: i64 = i64::try_from(possible.len()).expect("short") - 1;
        for (i, &n) in (0_i64..).zip(&possible) {
            if n < search_min {
                start = i + 1;
            }
            if n > search_max {
                end = i - 1;
                break;
            }
        }
        if start > end {
            start = end;
        }
        let mut result = |bench: &mut Bench<'_>, idx: i64| -> Result<Measured, Stopped> {
            let n = possible[usize::try_from(idx).expect("in range")];
            if let Some(m) = cache.get(&n) {
                return Ok(*m);
            }
            let m = bench.measure(n)?;
            cache.insert(n, m);
            report(&cache.values().copied().collect::<Vec<_>>());
            Ok(m)
        };
        while start <= end {
            let first_mid = start + (end - start) / 3;
            let second_mid = end - (end - start) / 3;
            let effect1 = result(bench, first_mid)?.elo_effect(seconds);
            let effect2 = result(bench, second_mid)?.elo_effect(seconds);
            if effect1 < effect2 {
                start = first_mid + 1;
            } else {
                end = second_mid - 1;
            }
        }
        // KataGo starts the best at 0 Elo and 0 threads here.
        let mut best_elo = 0.0;
        let mut best_threads = 0;
        for m in cache.values() {
            let elo = m.elo_effect(seconds);
            if elo > best_elo {
                best_threads = m.num_threads;
                best_elo = elo;
            }
        }
        if 3 * best_threads > 2 * search_max && search_max < 5000 {
            search_min = search_max / 2;
            search_max = search_max * 2 + 32;
            continue;
        }
        return Ok(cache.into_values().collect());
    }
}

/// KataGo `doFixedTuneThreads`: each given number of threads, in order.
fn fixed_threads(
    bench: &mut Bench<'_>,
    threads: &[i32],
    report: &mut dyn FnMut(&[Measured]),
) -> Result<Vec<Measured>, Stopped> {
    bench.allocate(threads.iter().copied().max().unwrap_or(1))?;
    let mut results = Vec::new();
    for &n in threads {
        results.push(bench.measure(n)?);
        report(&results);
    }
    Ok(results)
}

/// The number of threads with the best Elo estimate, the first on ties. KataGo
/// `MainCmds::benchmark` after the tests.
fn best_threads(results: &[Measured], seconds_per_game_move: f64) -> i32 {
    let mut best = results.first().map_or(1, |m| m.num_threads);
    let mut best_elo = results
        .first()
        .map_or(f64::NEG_INFINITY, |m| m.elo_effect(seconds_per_game_move));
    for m in results.iter().skip(1) {
        let elo = m.elo_effect(seconds_per_game_move);
        if elo > best_elo {
            best_elo = elo;
            best = m.num_threads;
        }
    }
    best
}

/// The answer: the request with the settings used, the backend and the results added.
fn answer(
    input: &Map<String, Value>,
    setup: &BenchmarkSetup,
    request: &Request,
    results: &[Measured],
    during: bool,
) -> Value {
    let mut out = input.clone();
    let seconds = request.seconds_per_game_move;
    out.insert("backend".to_owned(), setup.backend.label().into());
    out.insert("device".to_owned(), setup.device.clone().into());
    out.insert("visits".to_owned(), request.visits.into());
    out.insert("numPositions".to_owned(), request.num_positions.into());
    out.insert("boardSize".to_owned(), request.board_size.into());
    out.insert("secondsPerGameMove".to_owned(), seconds.into());
    let rows = match results.first() {
        Some(baseline) => results
            .iter()
            .map(|m| m.to_json(*baseline, seconds))
            .collect(),
        None => Vec::new(),
    };
    out.insert("results".to_owned(), Value::Array(rows));
    out.insert("isDuringBenchmark".to_owned(), during.into());
    Value::Object(out)
}

/// Runs one benchmark and sends its answers.
fn run(
    setup: &BenchmarkSetup,
    id: &str,
    input: &Map<String, Value>,
    request: &Request,
    stop: &Arc<AtomicBool>,
    send: &mut dyn FnMut(Value),
) {
    let game = Game::builtin(request.board_size).expect("checked with the request");
    let desc = match ModelDesc::load(&setup.model) {
        Ok(d) => d,
        Err(e) => {
            send(error_for_id(id, "", &e.to_string()));
            return;
        }
    };
    let positions = game.positions(request.num_positions);
    let mut bench = Bench {
        setup,
        request,
        desc,
        game,
        positions,
        evaluator: None,
        stop,
        seed_rand: Rand::from_u64_seed(crate::engine::entropy_seed()),
        searches_begun: 0,
    };
    let mut so_far = Vec::new();
    let mut report = |results: &[Measured]| {
        so_far = results.to_vec();
        send(answer(input, setup, request, results, true));
    };
    let outcome = match &request.threads {
        Some(threads) => fixed_threads(&mut bench, threads, &mut report),
        None => auto_tune(&mut bench, &mut report),
    };
    drop(bench);
    match outcome {
        Ok(results) => {
            let mut out = answer(input, setup, request, &results, false);
            let best = best_threads(&results, request.seconds_per_game_move);
            out["recommended"] = json!({ "numSearchThreadsPerAnalysisThread": best });
            send(out);
        }
        Err(Stopped::Terminated) => {
            let mut out = answer(input, setup, request, &so_far, false);
            out["terminated"] = true.into();
            send(out);
        }
        Err(Stopped::Failed(e)) => send(error_for_id(id, "", &e)),
    }
}

/// A benchmark in progress.
struct Running {
    id: String,
    stop: Arc<AtomicBool>,
    thread: JoinHandle<()>,
}

/// Runs benchmarks on their own thread, one at a time, and sends their answers.
pub(crate) struct BenchmarkRunner {
    setup: Arc<BenchmarkSetup>,
    /// Where answers go; taken when the engine finishes.
    responses: Mutex<Option<Sender<String>>>,
    running: Mutex<Option<Running>>,
}

impl std::fmt::Debug for BenchmarkRunner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BenchmarkRunner").finish_non_exhaustive()
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl BenchmarkRunner {
    pub(crate) fn new(setup: BenchmarkSetup, responses: Sender<String>) -> Self {
        Self {
            setup: Arc::new(setup),
            responses: Mutex::new(Some(responses)),
            running: Mutex::new(None),
        }
    }

    /// Starts a benchmark for the request, or answers with an error.
    pub(crate) fn start(
        &self,
        id: &str,
        input: &Map<String, Value>,
        respond: &mut dyn FnMut(Value),
    ) {
        let request = match parse_request(input, &self.setup) {
            Ok(r) => r,
            Err((field, message)) => {
                respond(error_for_id(id, field, &message));
                return;
            }
        };
        let mut running = lock(&self.running);
        if running.as_ref().is_some_and(|r| !r.thread.is_finished()) {
            respond(error_for_id(id, "", "A benchmark is already running"));
            return;
        }
        let Some(tx) = lock(&self.responses).clone() else {
            return;
        };
        let stop = Arc::new(AtomicBool::new(false));
        let setup = Arc::clone(&self.setup);
        let (thread_id, thread_stop, input) = (id.to_owned(), Arc::clone(&stop), input.clone());
        let spawned = std::thread::Builder::new()
            .name("kosumi-engine-benchmark".to_owned())
            .spawn(move || {
                let mut send = |v: Value| {
                    // The writer stops only after this thread is joined.
                    let _ = tx.send(to_katago_json(&v));
                };
                run(
                    &setup,
                    &thread_id,
                    &input,
                    &request,
                    &thread_stop,
                    &mut send,
                );
            });
        match spawned {
            Ok(thread) => {
                if let Some(old) = running.replace(Running {
                    id: id.to_owned(),
                    stop,
                    thread,
                }) {
                    // Finished, as checked above.
                    let _ = old.thread.join();
                }
            }
            Err(e) => respond(error_for_id(id, "", &e.to_string())),
        }
    }

    /// Stops the running benchmark if its id is `id`, or whatever its id when `None`. It
    /// answers with what it measured and `"terminated": true`.
    pub(crate) fn terminate(&self, id: Option<&str>) {
        if let Some(r) = lock(&self.running).as_ref()
            && id.is_none_or(|id| id == r.id)
        {
            r.stop.store(true, Ordering::Release);
        }
    }

    /// Waits for any benchmark to answer, as for the queued queries at the end of KataGo's
    /// stdin, and lets go of the answers' channel. Send `terminate` first to stop it early.
    pub(crate) fn finish(&self) {
        if let Some(r) = lock(&self.running).take() {
            // A panic has already been reported by the panic hook.
            let _ = r.thread.join();
        }
        drop(lock(&self.responses).take());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn measured(num_threads: i32, visits: i64, seconds: f64) -> Measured {
        Measured {
            num_threads,
            positions: 10,
            seconds,
            visits,
            nn_rows: 0,
            nn_batches: 0,
        }
    }

    #[test]
    fn elo_effect_follows_katagos_formula() {
        // 1000 visits a second for 5 seconds: 250 * log2(1000) - 1 * 7 * (1600 / 5800)^0.85.
        let m = measured(1, 10_000, 10.0);
        let expected = 250.0 * 1000f64.log2() - 7.0 * (1600.0f64 / 5800.0).powf(0.85);
        assert!((m.elo_effect(5.0) - expected).abs() < 1e-9);
    }

    #[test]
    fn the_best_is_the_first_on_ties() {
        let a = measured(1, 1000, 1.0);
        let b = measured(2, 4000, 1.0);
        let c = measured(4, 4000, 1.0);
        assert_eq!(best_threads(&[a, b, c], 5.0), 2);
        assert_eq!(best_threads(&[a], 5.0), 1);
    }

    #[test]
    fn builtin_games_replay_and_positions_are_sorted() {
        for size in [9, 13, 19] {
            let game = Game::builtin(size).unwrap();
            let (mut board, mut hist) = game.start();
            for &(pla, loc) in &game.moves {
                assert!(hist.make_board_move_tolerant(&mut board, loc, pla, false));
            }
            let positions = game.positions(10);
            assert_eq!(positions.len(), 10);
            assert!(positions.windows(2).all(|w| w[0] < w[1]));
            assert!(positions.iter().all(|&p| p < game.moves.len()));
            // Deterministic, as KataGo's.
            assert_eq!(positions, game.positions(10));
        }
        assert!((Game::builtin(9).unwrap().komi - 7.0).abs() < f32::EPSILON);
        assert!((Game::builtin(19).unwrap().komi - 7.5).abs() < f32::EPSILON);
    }
}
