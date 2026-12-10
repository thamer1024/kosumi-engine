//! The NN server threads of one model and their queue: evaluations wait in the queue, and
//! each server thread takes up to its batch size of them, chooses the symmetry of those that
//! do not give one, runs the backend and hands each its outputs. KataGo 1.18.1
//! `cpp/neuralnet/nneval.cpp` `NNEvaluator::serve`, `spawnServerThreads`, `killServerThreads`,
//! `waitForNextNNEvalIfAny` and its `queryQueue`; for every backend, the CPU's included as
//! KataGo's Eigen backend (`numEigenThreadsPerModel` server threads; KataGo batches up to 2,
//! the engine 1, `engine::CPU_MAX_BATCH_SIZE`).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::Instant;

use super::backend::{Backend, BackendError, NetInput, NetOutput};
use super::inputs::SYMMETRY_NOT_SPECIFIED;
use super::profile::{self, Steps};
use super::symmetry::{NUM_SYMMETRIES, TensorShape, copy_inputs_with_symmetry};
use crate::core::rand::Rand;

/// The stack of each NN server thread: 8 MB, which KataGo 1.18.1's server threads get on
/// Windows (the executable's `/STACK:8388608`, `cpp/CMakeLists.txt`) and on Linux (the default
/// `ulimit -s`). The GPU libraries build their plans on these threads; Rust's default is 2 MB.
const SERVER_STACK_BYTES: usize = 8 << 20;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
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
    backend: Arc<dyn Backend>,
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
}

impl std::fmt::Debug for Batcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Batcher")
            .field("backend", &self.shared.backend.name())
            .field("max_batch_size", &self.shared.max_batch_size)
            .field("threads", &self.threads.len())
            .finish_non_exhaustive()
    }
}

impl Batcher {
    /// Starts `num_threads` server threads that run `backend` on batches of up to
    /// `max_batch_size` positions. Their generators are seeded as KataGo's
    /// `spawnServerThreads` does, `first_spawn_index` being how many server threads the
    /// evaluator spawned before (KataGo `numServerThreadsEverSpawned`).
    ///
    /// # Errors
    ///
    /// A thread could not be started.
    ///
    /// # Panics
    ///
    /// If `num_threads` or `max_batch_size` is 0.
    pub(crate) fn start(
        backend: Arc<dyn Backend>,
        num_threads: usize,
        max_batch_size: usize,
        symmetry: &SymmetryChoice,
        first_spawn_index: u64,
    ) -> std::io::Result<Self> {
        assert!(
            num_threads > 0 && max_batch_size > 0,
            "at least one thread and row"
        );
        let shared = Arc::new(Shared {
            backend,
            max_batch_size,
            queue: Mutex::new(Queue::default()),
            ready: Condvar::new(),
            counts: Mutex::new(EvalCounts::default()),
            waiting_for_finish: Condvar::new(),
            do_randomize: AtomicBool::new(symmetry.do_randomize),
            default_symmetry: AtomicI32::new(symmetry.default_symmetry),
            batches: AtomicU64::new(0),
            steps: Mutex::new(Steps::new(
                "search thread (queued to answered back, answer set to awake)",
                &["round trip", "wake"],
            )),
        });
        let mut threads = Vec::with_capacity(num_threads);
        for (i, spawn_index) in (first_spawn_index..).take(num_threads).enumerate() {
            let shared = Arc::clone(&shared);
            let seed = format!("{}:NNEvalServerThread:{spawn_index}", symmetry.rand_seed);
            threads.push(
                std::thread::Builder::new()
                    .name(format!("kosumi-engine-nn-server-{i}"))
                    .stack_size(SERVER_STACK_BYTES)
                    .spawn(move || serve(&shared, &mut Rand::from_seed(&seed)))?,
            );
        }
        Ok(Self { shared, threads })
    }

    /// How many server threads run.
    pub(crate) fn num_threads(&self) -> usize {
        self.threads.len()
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
            // A server thread that panicked has already answered nobody; nothing to add here.
            let _ = t.join();
        }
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

/// One server thread. KataGo `NNEvaluator::serve`.
fn serve(shared: &Shared, rand: &mut Rand) {
    let mut steps = profile::enabled().then(|| {
        Steps::new(
            "server (idle, oldest request's age when taken, run, answer)",
            &["idle", "age", "run", "answer"],
        )
    });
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
        let results = run_batch(shared.backend.as_ref(), &batch, &symmetries);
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
    }
}

/// Runs one batch, each row's spatial features copied in its symmetry as KataGo's backends'
/// `getOutput` does, and splits the outputs by position.
fn run_batch(
    backend: &dyn Backend,
    batch: &[Arc<Request>],
    symmetries: &[i32],
) -> Vec<Result<NetOutput, BackendError>> {
    let first = &batch[0];
    let concat = |f: &dyn Fn(&Request) -> &[f32]| -> Vec<f32> {
        batch.iter().flat_map(|r| f(r).iter().copied()).collect()
    };
    let row_len = first.spatial.len();
    let area = first.x_len * first.y_len;
    let mut spatial = vec![0.0f32; row_len * batch.len()];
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
        spatial: &spatial,
        global: &global,
        meta: meta.as_deref(),
    };
    match backend.apply(&input) {
        Ok(out) => split(&out, batch.len()).into_iter().map(Ok).collect(),
        Err(e) => batch.iter().map(|_| Err(e.clone())).collect(),
    }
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
    use super::super::backend::BatchPolicy;
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn symmetry_0() -> SymmetryChoice {
        SymmetryChoice {
            do_randomize: false,
            default_symmetry: 0,
            rand_seed: String::new(),
        }
    }

    /// Outputs that depend on each position's inputs alone, and the largest batch seen.
    struct Fake {
        largest: AtomicUsize,
    }

    impl Backend for Fake {
        fn name(&self) -> &'static str {
            "fake"
        }
        fn batch_policy(&self) -> BatchPolicy {
            BatchPolicy::Dynamic
        }
        fn apply(&self, input: &NetInput<'_>) -> Result<NetOutput, BackendError> {
            self.largest.fetch_max(input.batch, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(5));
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

    #[test]
    fn batches_waiting_positions_and_answers_each() {
        let fake = Arc::new(Fake {
            largest: AtomicUsize::new(0),
        });
        let batcher = Batcher::start(
            Arc::clone(&fake) as Arc<dyn Backend>,
            1,
            8,
            &symmetry_0(),
            0,
        )
        .unwrap();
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
        let fake = Arc::new(Fake {
            largest: AtomicUsize::new(0),
        }) as Arc<dyn Backend>;
        let batcher = Batcher::start(fake, 1, 8, &symmetry_0(), 0).unwrap();
        // Nothing under way: returns at once.
        batcher.wait_for_next_nn_eval_if_any();
        std::thread::scope(|scope| {
            let evaluating = scope.spawn(|| batcher.evaluate(&small_input(&[1.0]), 0).unwrap());
            while lock(&batcher.shared.counts).ongoing == 0 {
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
        let fake = Arc::new(Fake {
            largest: AtomicUsize::new(0),
        }) as Arc<dyn Backend>;
        let random = SymmetryChoice {
            do_randomize: true,
            default_symmetry: 0,
            rand_seed: "seed".to_owned(),
        };
        let batcher = Batcher::start(fake, 1, 8, &random, 0).unwrap();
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
        use super::super::compute::{Network, WeightPrecision};
        use super::super::desc::ModelDesc;
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let desc = ModelDesc::load(
            &root.join("reference/model/kata1-b10c128-s1141046784-d204142634.txt.gz"),
        )
        .unwrap();
        let net: Arc<dyn Backend> = Arc::new(Network::new(&desc, WeightPrecision::F32).unwrap());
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
        let alone: Vec<NetOutput> = inputs.iter().map(|i| net.apply(&one(i)).unwrap()).collect();
        let batcher = Batcher::start(net, 1, 4, &symmetry_0(), 0).unwrap();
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
