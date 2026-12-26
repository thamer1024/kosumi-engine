//! The NN server threads of one model and their queue: evaluations wait in the queue, and
//! each server thread, on a compute handle of its own, takes up to its batch size of them,
//! chooses the symmetry of those that do not give one, runs the net and hands each its
//! outputs. KataGo 1.19.0 `cpp/neuralnet/nneval.cpp` `NNEvaluator::serve`,
//! `spawnServerThreads`, `killServerThreads`, `waitForNextNNEvalIfAny` and its `queryQueue`;
//! for every backend, the CPU's included as KataGo's Eigen backend (`numEigenThreadsPerModel`
//! server threads; KataGo batches up to 2, the engine 1, `engine::CPU_MAX_BATCH_SIZE`).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, mpsc};
use std::thread::JoinHandle;
use std::time::Instant;

use super::backend::{
    BackendError, ComputeContext, ComputeHandle, HandleParams, NetInput, NetOutput, WarmupPasses,
};
use super::inputs::SYMMETRY_NOT_SPECIFIED;
use super::profile::{self, Steps};
use super::symmetry::{NUM_SYMMETRIES, TensorShape, copy_inputs_with_symmetry};
use crate::core::rand::Rand;
use crate::panics;

/// The stack of each NN server thread: 8 MB, which KataGo 1.18.1's server threads get on
/// Windows (the executable's `/STACK:8388608`, `cpp/CMakeLists.txt`) and on Linux (the default
/// `ulimit -s`). The GPU libraries build their plans on these threads; Rust's default is 2 MB.
const SERVER_STACK_BYTES: usize = 8 << 20;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Lets the first server thread make and warm up its handle alone, while the others wait. GPU
/// libraries set up things for the whole process when they first see a net's shapes, which is
/// not always safe from several threads at once. KataGo 1.19.0 `ComputeHandleStartupLatch`.
#[derive(Default)]
struct StartupLatch {
    state: Mutex<LatchState>,
    leader_done: Condvar,
}

#[derive(Default)]
struct LatchState {
    claimed: bool,
    done: bool,
}

impl StartupLatch {
    /// Waits for this thread's turn, which ends when the value is dropped, also by a failure or
    /// a panic. KataGo `ComputeHandleStartupLatch::Turn`.
    fn turn(&self) -> StartupTurn<'_> {
        let mut state = lock(&self.state);
        let is_leader = !state.claimed;
        state.claimed = true;
        while !is_leader && !state.done {
            state = self
                .leader_done
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        StartupTurn {
            latch: self,
            is_leader,
        }
    }
}

struct StartupTurn<'a> {
    latch: &'a StartupLatch,
    is_leader: bool,
}

impl Drop for StartupTurn<'_> {
    fn drop(&mut self) {
        if self.is_leader {
            lock(&self.latch.state).done = true;
            self.latch.leader_done.notify_all();
        }
    }
}

/// What a start's warmup runs on: KataGo 1.19.0 `NNEvaluator::maybeWarmupComputeHandle`'s row.
#[derive(Debug, Clone)]
pub(crate) struct Warmup {
    pub(crate) x_len: usize,
    pub(crate) y_len: usize,
    /// One position's spatial features, NHWC.
    pub(crate) spatial: Vec<f32>,
    pub(crate) global: Vec<f32>,
    pub(crate) meta: Option<Vec<f32>>,
    /// Whether the handles get their fuller warmup before measuring speed. KataGo
    /// `NNEvaluator::setWarmupForTiming`.
    pub(crate) for_timing: bool,
}

impl Warmup {
    /// Runs the passes the handle asks for, up to batches of `max_batch_size`.
    fn run(
        &self,
        handle: &mut dyn ComputeHandle,
        server_thread: usize,
        max_batch_size: usize,
    ) -> Result<(), BackendError> {
        let config = handle.warmup_config();
        let WarmupPasses {
            warmup_mode_max_batch_size,
            ordinary_max_batch_size,
        } = if self.for_timing {
            config.for_timing
        } else {
            config.normal
        };
        let first = warmup_mode_max_batch_size.clamp(1, max_batch_size);
        let second = ordinary_max_batch_size.min(max_batch_size);
        if first.max(second) > 1 {
            let then = if second > 0 {
                format!(", then a second pass over 1..{second}")
            } else {
                String::new()
            };
            crate::messages::note(format!(
                "NN server thread {server_thread}: warming up batch sizes 1..{first}{then}"
            ));
        }
        let was_warmup = handle.set_is_warmup(true);
        let warmed = (1..=first).try_for_each(|n| self.run_batch(handle, n));
        handle.set_is_warmup(was_warmup);
        warmed?;
        (1..=second).try_for_each(|n| self.run_batch(handle, n))
    }

    /// Runs `n` copies of the position and drops the outputs.
    fn run_batch(&self, handle: &mut dyn ComputeHandle, n: usize) -> Result<(), BackendError> {
        let (spatial, global) = (self.spatial.repeat(n), self.global.repeat(n));
        let meta = self.meta.as_ref().map(|m| m.repeat(n));
        handle
            .get_output(&NetInput {
                batch: n,
                x_len: self.x_len,
                y_len: self.y_len,
                spatial: &spatial,
                global: &global,
                meta: meta.as_deref(),
            })
            .map(drop)
    }
}

/// One position waiting for its evaluation. KataGo `NNResultBuf`.
struct Request {
    x_len: usize,
    y_len: usize,
    /// The spatial features, NHWC, without the symmetry. KataGo `rowSpatialBuf`.
    spatial: Vec<f32>,
    global: Vec<f32>,
    meta: Option<Vec<f32>>,
    /// The symmetry asked for, or [`SYMMETRY_NOT_SPECIFIED`] for the server to choose.
    symmetry: i32,
    /// When it was made, for [`profile`].
    queued: Instant,
    /// The outputs with the symmetry they were computed in, and when the server set them (for
    /// [`profile`]). KataGo `result` and `hasResult`.
    result: Mutex<Option<Answer>>,
    done: Condvar,
}

/// A request's outputs, the symmetry they were computed in, and when they were set.
type Answer = (Result<NetOutput, BackendError>, i32, Instant);

#[derive(Default)]
struct Queue {
    waiting: VecDeque<Arc<Request>>,
    closed: bool,
}

/// KataGo's counts under `bufferMutex` for `waitForNextNNEvalIfAny`.
#[derive(Default)]
struct EvalCounts {
    /// KataGo `numOngoingEvals`.
    ongoing: i64,
    /// KataGo `numWaitingEvals`.
    waiting: i64,
    /// KataGo `numEvalsToAwaken`.
    to_awaken: i64,
    /// KataGo `isKilled`.
    killed: bool,
}

struct Shared {
    context: Arc<dyn ComputeContext>,
    max_batch_size: usize,
    queue: Mutex<Queue>,
    ready: Condvar,
    counts: Mutex<EvalCounts>,
    /// KataGo `waitingForFinish`.
    waiting_for_finish: Condvar,
    /// KataGo `currentDoRandomize`.
    do_randomize: AtomicBool,
    /// KataGo `currentDefaultSymmetry`.
    default_symmetry: AtomicI32,
    /// KataGo `handleStartupLatch`.
    startup: StartupLatch,
    /// The batches run, for KataGo `NNEvaluator::numBatchesProcessed`.
    batches: AtomicU64,
    /// The search threads' waits, for [`profile`].
    steps: Mutex<Steps>,
}

/// How the server threads choose the symmetry of evaluations that do not give one. KataGo's
/// `nnRandomize`, `defaultSymmetry` and `randSeed`.
#[derive(Debug, Clone)]
pub(crate) struct SymmetryChoice {
    /// Choose at random, from each server thread's own generator.
    pub(crate) do_randomize: bool,
    /// The symmetry when not at random.
    pub(crate) default_symmetry: i32,
    /// The evaluator's seed, from which each server thread's generator is seeded.
    pub(crate) rand_seed: String,
}

/// The server threads of one model and their queue.
pub(crate) struct Batcher {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
    /// KataGo `NNEvaluator::isAnyThreadUsingFP16`.
    any_using_fp16: bool,
}

impl std::fmt::Debug for Batcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Batcher")
            .field("backend", &self.shared.context.name())
            .field("max_batch_size", &self.shared.max_batch_size)
            .field("threads", &self.threads.len())
            .finish_non_exhaustive()
    }
}

impl Batcher {
    /// Starts `num_threads` server threads that run batches of up to `max_batch_size`
    /// positions, each on a handle it makes from `context` and runs `warmup` on, and waits until
    /// every handle is ready, so that a device that cannot run them all fails here. Their generators are
    /// seeded as KataGo's `spawnServerThreads` does, `first_spawn_index` being how many server
    /// threads the evaluator spawned before (KataGo `numServerThreadsEverSpawned`).
    ///
    /// # Errors
    ///
    /// A thread could not be started, or could not make its handle or run the net on it.
    ///
    /// # Panics
    ///
    /// If `num_threads` or `max_batch_size` is 0.
    pub(crate) fn start(
        context: Arc<dyn ComputeContext>,
        num_threads: usize,
        max_batch_size: usize,
        symmetry: &SymmetryChoice,
        first_spawn_index: u64,
        warmup: Warmup,
    ) -> Result<Self, BackendError> {
        assert!(
            num_threads > 0 && max_batch_size > 0,
            "at least one thread and row"
        );
        let shared = Arc::new(Shared {
            context,
            max_batch_size,
            queue: Mutex::new(Queue::default()),
            ready: Condvar::new(),
            counts: Mutex::new(EvalCounts::default()),
            waiting_for_finish: Condvar::new(),
            do_randomize: AtomicBool::new(symmetry.do_randomize),
            default_symmetry: AtomicI32::new(symmetry.default_symmetry),
            startup: StartupLatch::default(),
            batches: AtomicU64::new(0),
            steps: Mutex::new(Steps::new(
                "search thread (queued to answered back, answer set to awake)",
                &["round trip", "wake"],
            )),
        });
        // Dropping it on a failure below stops the threads already started.
        let mut batcher = Self {
            shared: Arc::clone(&shared),
            threads: Vec::with_capacity(num_threads),
            any_using_fp16: false,
        };
        let warmup = Arc::new(warmup);
        let (started, starts) = mpsc::channel();
        for (i, spawn_index) in (first_spawn_index..).take(num_threads).enumerate() {
            let shared = Arc::clone(&shared);
            let warmup = Arc::clone(&warmup);
            let started = started.clone();
            let seed = format!("{}:NNEvalServerThread:{spawn_index}", symmetry.rand_seed);
            let thread = std::thread::Builder::new()
                .name(format!("kosumi-engine-nn-server-{i}"))
                .stack_size(SERVER_STACK_BYTES)
                .spawn(move || {
                    let handle = match shared.start_handle(&warmup, i) {
                        Ok(handle) => handle,
                        Err(e) => {
                            let _ = started.send(Err(e));
                            return;
                        }
                    };
                    drop(warmup);
                    let _ = started.send(Ok(handle.is_using_fp16()));
                    drop(started);
                    serve(&shared, handle, i, &mut Rand::from_seed(&seed));
                })
                .map_err(|e| BackendError(format!("could not start a server thread: {e}")))?;
            batcher.threads.push(thread);
        }
        drop(started);
        for _ in 0..num_threads {
            // Every sender is gone only when a thread panicked before it told how it started.
            let using_fp16 = starts.recv().unwrap_or_else(|_| {
                Err(BackendError(
                    "a server thread stopped while it started".to_owned(),
                ))
            })?;
            batcher.any_using_fp16 |= using_fp16;
        }
        Ok(batcher)
    }

    /// Whether any server thread's net computes in fp16. KataGo
    /// `NNEvaluator::isAnyThreadUsingFP16`.
    pub(crate) fn is_any_using_fp16(&self) -> bool {
        self.any_using_fp16
    }

    /// Changes how the symmetry is chosen from now on. KataGo `setDoRandomize` and
    /// `setDefaultSymmetry`; the generators keep their seeds.
    pub(crate) fn set_symmetry_choice(&self, do_randomize: bool, default_symmetry: i32) {
        self.shared
            .do_randomize
            .store(do_randomize, Ordering::Release);
        self.shared
            .default_symmetry
            .store(default_symmetry, Ordering::Release);
    }

    /// Queues one position (a batch of 1, its spatial features without the symmetry) and
    /// waits for its outputs and the symmetry they were computed in. KataGo
    /// `NNEvaluator::evaluate` from `numOngoingEvals += 1` to the result.
    ///
    /// # Errors
    ///
    /// The server threads have stopped, or the backend failed.
    pub(crate) fn evaluate(
        &self,
        input: &NetInput<'_>,
        symmetry: i32,
    ) -> Result<(NetOutput, i32), BackendError> {
        assert_eq!(input.batch, 1, "one position at a time");
        let request = Arc::new(Request {
            x_len: input.x_len,
            y_len: input.y_len,
            spatial: input.spatial.to_vec(),
            global: input.global.to_vec(),
            meta: input.meta.map(<[f32]>::to_vec),
            symmetry,
            queued: Instant::now(),
            result: Mutex::new(None),
            done: Condvar::new(),
        });
        lock(&self.shared.counts).ongoing += 1;
        {
            let mut queue = lock(&self.shared.queue);
            if queue.closed {
                drop(queue);
                lock(&self.shared.counts).ongoing -= 1;
                return Err(BackendError(
                    "the net's server threads have stopped".to_owned(),
                ));
            }
            queue.waiting.push_back(Arc::clone(&request));
        }
        self.shared.ready.notify_one();
        let mut result = lock(&request.result);
        loop {
            if let Some((r, symmetry, answered)) = result.take() {
                if profile::enabled() {
                    let now = Instant::now();
                    lock(&self.shared.steps)
                        .add(&[profile::ms(request.queued, now), profile::ms(answered, now)]);
                }
                return r.map(|out| (out, symmetry));
            }
            result = request
                .done
                .wait(result)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Waits until the next batch being run finishes, if any evaluation is under way. KataGo
    /// `NNEvaluator::waitForNextNNEvalIfAny`.
    pub(crate) fn wait_for_next_nn_eval_if_any(&self) {
        let mut counts = lock(&self.shared.counts);
        if counts.ongoing <= 0 {
            return;
        }
        counts.waiting += 1;
        while counts.to_awaken <= 0 && !counts.killed {
            counts = self
                .shared
                .waiting_for_finish
                .wait(counts)
                .unwrap_or_else(PoisonError::into_inner);
        }
        counts.to_awaken -= 1;
    }
}

impl Batcher {
    /// The most positions one batch takes.
    pub(crate) fn max_batch_size(&self) -> usize {
        self.shared.max_batch_size
    }

    /// The batches run since the last [`Self::clear_batches`].
    pub(crate) fn batches(&self) -> u64 {
        self.shared.batches.load(Ordering::Relaxed)
    }

    /// Starts counting batches again. KataGo `NNEvaluator::clearStats`.
    pub(crate) fn clear_batches(&self) {
        self.shared.batches.store(0, Ordering::Relaxed);
    }
}

impl Drop for Batcher {
    /// KataGo `NNEvaluator::killServerThreads`.
    fn drop(&mut self) {
        lock(&self.shared.counts).killed = true;
        lock(&self.shared.queue).closed = true;
        self.shared.waiting_for_finish.notify_all();
        self.shared.ready.notify_all();
        for t in self.threads.drain(..) {
            // `serve` catches the panics of evaluations; the start reports one while starting.
            let _ = t.join();
        }
    }
}

impl Shared {
    /// The handle of server thread `index`, made and warmed up in its turn. KataGo
    /// `NNEvaluator::serve`, before its loop.
    fn start_handle(
        &self,
        warmup: &Warmup,
        index: usize,
    ) -> Result<Box<dyn ComputeHandle>, BackendError> {
        let _turn = self.startup.turn();
        let mut handle = self.create_handle(index)?;
        warmup.run(handle.as_mut(), index, self.max_batch_size)?;
        Ok(handle)
    }

    /// The handle of server thread `index`, the one that calls this.
    fn create_handle(&self, index: usize) -> Result<Box<dyn ComputeHandle>, BackendError> {
        Arc::clone(&self.context).create_handle(&HandleParams {
            max_batch_size: self.max_batch_size,
            server_thread_idx: index,
        })
    }
}

/// Takes up to `max` waiting positions, waiting for one; `None` once closed. KataGo
/// `queryQueue.waitPopUpToN`.
fn take_batch(shared: &Shared) -> Option<Vec<Arc<Request>>> {
    let mut queue = lock(&shared.queue);
    loop {
        if !queue.waiting.is_empty() {
            let n = queue.waiting.len().min(shared.max_batch_size);
            return Some(queue.waiting.drain(..n).collect());
        }
        if queue.closed {
            return None;
        }
        queue = shared
            .ready
            .wait(queue)
            .unwrap_or_else(PoisonError::into_inner);
    }
}

/// Server thread `index`, from its first `handle` on. KataGo `NNEvaluator::serve`. A handle
/// whose run failed or panicked is dropped, and the next batch makes another (KataGo stops the
/// program instead), so the thread always answers its batch and lives until the queue closes.
fn serve(shared: &Shared, handle: Box<dyn ComputeHandle>, index: usize, rand: &mut Rand) {
    let mut handle = Slot {
        handle: Some(handle),
        index,
        spatial: Vec::new(),
    };
    let mut steps = profile::enabled().then(|| {
        Steps::new(
            "server (idle, oldest request's age when taken, run, answer)",
            &["idle", "age", "run", "answer"],
        )
    });
    let mut sizes = profile::enabled().then(profile::BatchSizes::default);
    let mut idle_from = Instant::now();
    while let Some(batch) = take_batch(shared) {
        let taken = Instant::now();
        let do_randomize = shared.do_randomize.load(Ordering::Acquire);
        let default_symmetry = shared.default_symmetry.load(Ordering::Acquire);
        let symmetries: Vec<i32> = batch
            .iter()
            .map(|r| match r.symmetry {
                SYMMETRY_NOT_SPECIFIED if do_randomize => {
                    i32::try_from(rand.next_u32_below(NUM_SYMMETRIES.unsigned_abs()))
                        .expect("below 8")
                }
                SYMMETRY_NOT_SPECIFIED => default_symmetry,
                s => s,
            })
            .collect();
        // A panic drops the handle, which `run_or_drop` had taken out of the slot.
        let results = panics::catch(|| run_batch(shared, &mut handle, &batch, &symmetries))
            .unwrap_or_else(|panic| {
                let error = BackendError(format!("the net's evaluation panicked: {panic}"));
                vec![Err(error); batch.len()]
            });
        shared.batches.fetch_add(1, Ordering::Relaxed);
        let ran = Instant::now();
        for ((request, result), &symmetry) in batch.iter().zip(results).zip(&symmetries) {
            *lock(&request.result) = Some((result, symmetry, Instant::now()));
            request.done.notify_all();
        }
        {
            let mut counts = lock(&shared.counts);
            counts.ongoing -= i64::try_from(batch.len()).unwrap_or(i64::MAX);
            if counts.waiting > 0 {
                counts.to_awaken += counts.waiting;
                counts.waiting = 0;
                shared.waiting_for_finish.notify_all();
            }
        }
        if let Some(steps) = &mut steps {
            let answered = Instant::now();
            steps.add(&[
                profile::ms(idle_from, taken),
                profile::ms(batch[0].queued, taken),
                profile::ms(taken, ran),
                profile::ms(ran, answered),
            ]);
            idle_from = answered;
        }
        if let Some(sizes) = &mut sizes {
            sizes.add(batch.len(), profile::ms(taken, ran));
        }
    }
}

/// A server thread's handle, if its last run did not drop it, and the thread's index.
struct Slot {
    handle: Option<Box<dyn ComputeHandle>>,
    index: usize,
    /// The batches' spatial features, kept between batches as KataGo's `InputBuffers` are:
    /// making it anew for each batch cost the server thread about 2% of the program's cycles
    /// with a fast net. It only grows, and each batch writes all of the part it reads.
    spatial: Vec<f32>,
}

/// Runs one batch, each row's spatial features copied in its symmetry as KataGo's backends'
/// `getOutput` does, and splits the outputs by position.
fn run_batch(
    shared: &Shared,
    handle: &mut Slot,
    batch: &[Arc<Request>],
    symmetries: &[i32],
) -> Vec<Result<NetOutput, BackendError>> {
    let first = &batch[0];
    let concat = |f: &dyn Fn(&Request) -> &[f32]| -> Vec<f32> {
        batch.iter().flat_map(|r| f(r).iter().copied()).collect()
    };
    let row_len = first.spatial.len();
    let area = first.x_len * first.y_len;
    let mut buffer = std::mem::take(&mut handle.spatial);
    if buffer.len() < row_len * batch.len() {
        buffer.resize(row_len * batch.len(), 0.0);
    }
    let spatial = &mut buffer[..row_len * batch.len()];
    for ((r, &symmetry), dst) in batch
        .iter()
        .zip(symmetries)
        .zip(spatial.chunks_exact_mut(row_len))
    {
        let shape = TensorShape {
            n: 1,
            h: r.y_len,
            w: r.x_len,
            c: row_len / area,
        };
        copy_inputs_with_symmetry(&r.spatial, dst, shape, true, symmetry);
    }
    let global = concat(&|r| &r.global);
    let meta = first
        .meta
        .is_some()
        .then(|| concat(&|r| r.meta.as_deref().unwrap_or_default()));
    let input = NetInput {
        batch: batch.len(),
        x_len: first.x_len,
        y_len: first.y_len,
        spatial,
        global: &global,
        meta: meta.as_deref(),
    };
    let out = run_or_drop(shared, handle, &input);
    handle.spatial = buffer;
    match out {
        Ok(out) => split(&out, batch.len()).into_iter().map(Ok).collect(),
        Err(e) => batch.iter().map(|_| Err(e.clone())).collect(),
    }
}

/// Runs `input` on `handle`, made anew if the last run dropped it, and drops it if this run
/// fails.
fn run_or_drop(
    shared: &Shared,
    slot: &mut Slot,
    input: &NetInput<'_>,
) -> Result<NetOutput, BackendError> {
    let mut live = match slot.handle.take() {
        Some(live) => live,
        None => shared.create_handle(slot.index)?,
    };
    let out = live.get_output(input)?;
    slot.handle = Some(live);
    Ok(out)
}

/// The outputs of each position of a batch.
fn split(out: &NetOutput, n: usize) -> Vec<NetOutput> {
    let part = |v: &[f32], i: usize| {
        let len = v.len() / n;
        v[i * len..(i + 1) * len].to_vec()
    };
    (0..n)
        .map(|i| NetOutput {
            policy: part(&out.policy, i),
            policy_pass: part(&out.policy_pass, i),
            value: part(&out.value, i),
            score_value: part(&out.score_value, i),
            ownership: part(&out.ownership, i),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::backend::{BatchPolicy, ModelHeader, WarmupConfig};
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn symmetry_0() -> SymmetryChoice {
        SymmetryChoice {
            do_randomize: false,
            default_symmetry: 0,
            rand_seed: String::new(),
        }
    }

    /// An empty position of `small_input`'s size.
    fn small_warmup() -> Warmup {
        Warmup {
            x_len: 2,
            y_len: 2,
            spatial: vec![0.0; 4],
            global: vec![0.0],
            meta: None,
            for_timing: false,
        }
    }

    /// Outputs that depend on each position's inputs alone, and what its handles went through.
    struct Fake {
        header: ModelHeader,
        /// The largest batch seen.
        largest: AtomicUsize,
        /// The handles made, and those still there.
        made: AtomicUsize,
        live: AtomicUsize,
        /// The handle, counted from 0, that cannot be made.
        fails_to_make: Option<usize>,
        /// A global input of this value fails its batch.
        fails_to_run: Option<f32>,
        /// A global input of this value makes the run of its batch panic.
        panics_to_run: Option<f32>,
        warmup_config: WarmupConfig,
        /// Every batch run: its size, and whether it was in warmup mode.
        runs: Mutex<Vec<(usize, bool)>>,
        /// Handles made or run while another was being made or warmed up.
        startups_at_once: AtomicUsize,
    }

    impl Fake {
        fn new() -> Self {
            Self {
                header: ModelHeader::made_up(),
                largest: AtomicUsize::new(0),
                made: AtomicUsize::new(0),
                live: AtomicUsize::new(0),
                fails_to_make: None,
                fails_to_run: None,
                panics_to_run: None,
                warmup_config: WarmupConfig::default(),
                runs: Mutex::new(Vec::new()),
                startups_at_once: AtomicUsize::new(0),
            }
        }
    }

    impl ComputeContext for Fake {
        fn name(&self) -> &'static str {
            "fake"
        }
        fn batch_policy(&self) -> BatchPolicy {
            BatchPolicy::Dynamic
        }
        fn model_header(&self) -> &ModelHeader {
            &self.header
        }
        fn create_handle(
            self: Arc<Self>,
            _: &HandleParams,
        ) -> Result<Box<dyn ComputeHandle>, BackendError> {
            let index = self.made.fetch_add(1, Ordering::SeqCst);
            if self.fails_to_make == Some(index) {
                return Err(BackendError("no room".to_owned()));
            }
            self.live.fetch_add(1, Ordering::SeqCst);
            if index > 0 && lock(&self.runs).is_empty() {
                self.startups_at_once.fetch_add(1, Ordering::SeqCst);
            }
            Ok(Box::new(FakeHandle {
                fake: self,
                is_warmup: false,
            }))
        }
    }

    struct FakeHandle {
        fake: Arc<Fake>,
        is_warmup: bool,
    }

    impl Drop for FakeHandle {
        fn drop(&mut self) {
            self.fake.live.fetch_sub(1, Ordering::SeqCst);
        }
    }

    impl ComputeHandle for FakeHandle {
        fn is_using_fp16(&self) -> bool {
            true
        }
        fn warmup_config(&self) -> WarmupConfig {
            self.fake.warmup_config
        }
        fn set_is_warmup(&mut self, is_warmup: bool) -> bool {
            std::mem::replace(&mut self.is_warmup, is_warmup)
        }
        fn get_output(&mut self, input: &NetInput<'_>) -> Result<NetOutput, BackendError> {
            self.fake.largest.fetch_max(input.batch, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(5));
            lock(&self.fake.runs).push((input.batch, self.is_warmup));
            if input
                .global
                .iter()
                .any(|&g| Some(g) == self.fake.fails_to_run)
            {
                return Err(BackendError("device lost".to_owned()));
            }
            let panics = |&g: &f32| Some(g) == self.fake.panics_to_run;
            assert!(!input.global.iter().any(panics), "device gone");
            let area = input.x_len * input.y_len;
            let rows = |n: usize| -> Vec<f32> {
                input
                    .global
                    .iter()
                    .flat_map(|g| std::iter::repeat_n(g * 2.0, n))
                    .collect()
            };
            Ok(NetOutput {
                policy: rows(area * 2),
                policy_pass: rows(2),
                value: rows(3),
                score_value: rows(4),
                ownership: rows(area),
            })
        }
    }

    /// `num_threads` servers on `fake` with batches of up to 8.
    fn start(fake: &Arc<Fake>, num_threads: usize) -> Result<Batcher, BackendError> {
        let context = Arc::clone(fake) as Arc<dyn ComputeContext>;
        Batcher::start(context, num_threads, 8, &symmetry_0(), 0, small_warmup())
    }

    #[test]
    fn every_thread_has_its_own_handle_before_start_returns() {
        let fake = Arc::new(Fake::new());
        let batcher = start(&fake, 3).unwrap();
        assert_eq!(fake.made.load(Ordering::SeqCst), 3);
        assert_eq!(fake.live.load(Ordering::SeqCst), 3);
        assert!(batcher.is_any_using_fp16());
        drop(batcher);
        assert_eq!(fake.live.load(Ordering::SeqCst), 0);
        assert_eq!(Arc::strong_count(&fake), 1, "the context is let go");
    }

    #[test]
    fn a_handle_that_cannot_be_made_fails_the_start() {
        for failing in 0..3 {
            let fake = Arc::new(Fake {
                fails_to_make: Some(failing),
                ..Fake::new()
            });
            let error = start(&fake, 3).unwrap_err();
            assert_eq!(error, BackendError("no room".to_owned()));
            assert_eq!(fake.live.load(Ordering::SeqCst), 0, "the others stopped");
        }
    }

    #[test]
    fn the_first_handle_is_warmed_up_before_the_others_are_made() {
        let fake = Arc::new(Fake::new());
        let batcher = start(&fake, 4).unwrap();
        assert_eq!(*lock(&fake.runs), [(1, true); 4], "one batch of 1 each");
        assert_eq!(fake.startups_at_once.load(Ordering::SeqCst), 0);
        assert_eq!(batcher.batches(), 0, "warmups are not counted");
    }

    #[test]
    fn a_handle_gets_the_passes_it_asks_for_up_to_the_max_batch_size() {
        let passes = |first, second| WarmupPasses {
            warmup_mode_max_batch_size: first,
            ordinary_max_batch_size: second,
        };
        for (for_timing, expected) in [
            (false, vec![(1, true), (2, true), (1, false)]),
            (
                true,
                [true, false]
                    .into_iter()
                    .flat_map(|warmup| (1..=8).map(move |n| (n, warmup)))
                    .collect(),
            ),
        ] {
            let fake = Arc::new(Fake {
                warmup_config: WarmupConfig {
                    normal: passes(2, 1),
                    for_timing: passes(usize::MAX, 9),
                },
                ..Fake::new()
            });
            let warmup = Warmup {
                for_timing,
                ..small_warmup()
            };
            let context = Arc::clone(&fake) as Arc<dyn ComputeContext>;
            Batcher::start(context, 1, 8, &symmetry_0(), 0, warmup).unwrap();
            assert_eq!(*lock(&fake.runs), expected);
        }
    }

    #[test]
    fn a_net_that_cannot_run_fails_the_start() {
        let fake = Arc::new(Fake {
            fails_to_run: Some(0.0),
            ..Fake::new()
        });
        let error = start(&fake, 3).unwrap_err();
        assert_eq!(error, BackendError("device lost".to_owned()));
        assert_eq!(fake.live.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn a_handle_whose_run_failed_is_made_anew() {
        let fake = Arc::new(Fake {
            fails_to_run: Some(7.0),
            ..Fake::new()
        });
        let batcher = start(&fake, 1).unwrap();
        let error = batcher.evaluate(&small_input(&[7.0]), 0).unwrap_err();
        assert_eq!(error, BackendError("device lost".to_owned()));
        let (out, _) = batcher.evaluate(&small_input(&[1.0]), 0).unwrap();
        assert_eq!(out.value, vec![2.0; 3]);
        assert_eq!(fake.made.load(Ordering::SeqCst), 2);
        assert_eq!(fake.live.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn a_run_that_panics_answers_its_whole_batch_and_the_thread_goes_on() {
        let fake = Arc::new(Fake {
            panics_to_run: Some(7.0),
            ..Fake::new()
        });
        let batcher = start(&fake, 1).unwrap();
        let panicked = BackendError("the net's evaluation panicked: device gone".to_owned());
        std::thread::scope(|scope| {
            for _ in 0..16 {
                scope.spawn(|| {
                    let error = batcher.evaluate(&small_input(&[7.0]), 0).unwrap_err();
                    assert_eq!(error, panicked);
                });
            }
        });
        assert!(
            fake.largest.load(Ordering::SeqCst) > 1,
            "a batch of several"
        );
        let (out, _) = batcher.evaluate(&small_input(&[1.0]), 0).unwrap();
        assert_eq!(out.value, vec![2.0; 3]);
        assert_eq!(fake.live.load(Ordering::SeqCst), 1, "the old handles freed");
        // Nothing is left under way, for which a search thread would wait.
        batcher.wait_for_next_nn_eval_if_any();
        drop(batcher);
        assert_eq!(fake.live.load(Ordering::SeqCst), 0, "the thread ended");
    }

    #[test]
    fn batches_waiting_positions_and_answers_each() {
        let fake = Arc::new(Fake::new());
        let batcher = start(&fake, 1).unwrap();
        std::thread::scope(|scope| {
            for i in 0..32u8 {
                let batcher = &batcher;
                scope.spawn(move || {
                    let g = f32::from(i);
                    let out = batcher
                        .evaluate(
                            &NetInput {
                                batch: 1,
                                x_len: 2,
                                y_len: 2,
                                spatial: &[0.0; 4],
                                global: &[g],
                                meta: None,
                            },
                            0,
                        )
                        .unwrap()
                        .0;
                    assert_eq!(out.value, vec![g * 2.0; 3]);
                    assert_eq!(out.policy, vec![g * 2.0; 8]);
                });
            }
        });
        let largest = fake.largest.load(Ordering::SeqCst);
        assert!((2..=8).contains(&largest), "{largest}");
    }

    fn small_input(global: &[f32]) -> NetInput<'_> {
        NetInput {
            batch: 1,
            x_len: 2,
            y_len: 2,
            spatial: &[0.0; 4],
            global,
            meta: None,
        }
    }

    #[test]
    fn waits_for_the_next_batch_only_while_one_runs() {
        let batcher = start(&Arc::new(Fake::new()), 1).unwrap();
        // Nothing under way: returns at once.
        batcher.wait_for_next_nn_eval_if_any();
        std::thread::scope(|scope| {
            let evaluating = scope.spawn(|| batcher.evaluate(&small_input(&[1.0]), 0).unwrap());
            // The evaluation may be over before this thread sees it under way; then there is
            // nothing to wait for, and the call returns at once.
            while lock(&batcher.shared.counts).ongoing == 0 && !evaluating.is_finished() {
                std::thread::yield_now();
            }
            batcher.wait_for_next_nn_eval_if_any();
            evaluating.join().unwrap();
        });
        let counts = lock(&batcher.shared.counts);
        assert_eq!((counts.ongoing, counts.waiting), (0, 0));
    }

    #[test]
    fn servers_choose_the_symmetry_not_given() {
        let fake = Arc::new(Fake::new()) as Arc<dyn ComputeContext>;
        let random = SymmetryChoice {
            do_randomize: true,
            default_symmetry: 0,
            rand_seed: "seed".to_owned(),
        };
        let batcher = Batcher::start(fake, 1, 8, &random, 0, small_warmup()).unwrap();
        let symmetry = |s| batcher.evaluate(&small_input(&[1.0]), s).unwrap().1;
        assert_eq!(symmetry(5), 5);
        // As KataGo's server thread 0: its generator seeded "seed:NNEvalServerThread:0".
        let mut rand = Rand::from_seed("seed:NNEvalServerThread:0");
        for _ in 0..8 {
            let expected = i32::try_from(rand.next_u32_below(8)).unwrap();
            assert_eq!(symmetry(SYMMETRY_NOT_SPECIFIED), expected);
        }
        batcher.set_symmetry_choice(false, 3);
        assert_eq!(symmetry(SYMMETRY_NOT_SPECIFIED), 3);
    }

    /// The CPU net gives the same outputs in batches through the servers as alone.
    #[test]
    fn cpu_net_in_batches_matches_one_at_a_time() {
        use super::super::backend::{ContextParams, LoadedModel};
        use super::super::compute::{CpuModel, LayerOptions, WeightPrecision};
        use super::super::desc::ModelDesc;
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let desc = ModelDesc::load(
            &root.join("reference/model/kata1-b10c128-s1141046784-d204142634.txt.gz"),
        )
        .unwrap();
        let model = CpuModel {
            desc: &desc,
            options: LayerOptions {
                precision: WeightPrecision::F32,
                winograd: true,
            },
        };
        let context = model.create_context(&ContextParams::unlogged(9)).unwrap();
        let (x_len, y_len, c) = (9, 9, 22);
        let inputs: Vec<(Vec<f32>, Vec<f32>)> = (0..6u16)
            .map(|i| {
                let spatial = (0..x_len * y_len * c)
                    .map(|j| {
                        if j % c == 0 {
                            1.0
                        } else {
                            f32::from(u16::try_from((j * 7 + usize::from(i) * 13) % 5).unwrap())
                                * 0.25
                        }
                    })
                    .collect();
                let global = (0..19u16).map(|j| f32::from((j + i) % 3) * 0.5).collect();
                (spatial, global)
            })
            .collect();
        fn one((s, g): &(Vec<f32>, Vec<f32>)) -> NetInput<'_> {
            NetInput {
                batch: 1,
                x_len: 9,
                y_len: 9,
                spatial: s,
                global: g,
                meta: None,
            }
        }
        let mut handle = Arc::clone(&context)
            .create_handle(&HandleParams {
                max_batch_size: 1,
                server_thread_idx: 0,
            })
            .unwrap();
        let warmup = Warmup {
            x_len,
            y_len,
            spatial: inputs[0].0.clone(),
            global: inputs[0].1.clone(),
            meta: None,
            for_timing: false,
        };
        let alone: Vec<NetOutput> = inputs
            .iter()
            .map(|i| handle.get_output(&one(i)).unwrap())
            .collect();
        let batcher = Batcher::start(context, 1, 4, &symmetry_0(), 0, warmup).unwrap();
        let batched: Vec<NetOutput> = std::thread::scope(|scope| {
            let handles: Vec<_> = inputs
                .iter()
                .map(|i| {
                    let batcher = &batcher;
                    scope.spawn(move || batcher.evaluate(&one(i), 0).unwrap().0)
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (a, b) in alone.iter().zip(&batched) {
            for (x, y) in [
                (&a.policy, &b.policy),
                (&a.policy_pass, &b.policy_pass),
                (&a.value, &b.value),
                (&a.score_value, &b.score_value),
                (&a.ownership, &b.ownership),
            ] {
                assert_eq!(x.len(), y.len());
                for (x, y) in x.iter().zip(y) {
                    assert!((x - y).abs() <= 1e-4 * x.abs().max(1.0), "{x} {y}");
                }
            }
        }
    }
}
