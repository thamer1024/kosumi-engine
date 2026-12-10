//! The queue of analysis requests and the analysis threads that search them.
//!
//! KataGo 1.18.1 `cpp/command/analysis.cpp`: `toAnalyzeQueue`, `openRequests`,
//! `analysisLoop` and `terminateRequest`.

use std::collections::{BTreeMap, BinaryHeap};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;

use serde_json::Value;

use crate::analysis::Analyzer;
use crate::game::board::Player;
use crate::json_format::to_katago_json;
use crate::query::AnalyzeRequest;
use crate::search::params::SearchParams;

/// The request waits in the queue. KataGo `AnalyzeRequest::STATUS_IN_QUEUE`.
const STATUS_IN_QUEUE: i32 = -1;
/// An analysis thread took the request and has not begun its search.
/// KataGo `AnalyzeRequest::STATUS_POPPED`.
const STATUS_POPPED: i32 = -2;
/// The request was terminated. KataGo `AnalyzeRequest::STATUS_TERMINATED`. A status of 0 or
/// more is the index of the analysis thread searching it.
const STATUS_TERMINATED: i32 = -3;

/// One position to search, with its parameters. KataGo `AnalyzeRequest`.
#[derive(Debug)]
pub(crate) struct Job {
    internal_id: u64,
    pub(crate) request: AnalyzeRequest,
    pub(crate) params: SearchParams,
    pub(crate) perspective: Option<Player>,
    priority: i64,
    status: AtomicI32,
}

/// A queued job, ordered by priority, then earliest first.
#[derive(Debug)]
struct Queued {
    /// KataGo's `(priority, -numRequestsSoFar)`.
    key: (i64, i64),
    job: Arc<Job>,
}

impl PartialEq for Queued {
    fn eq(&self, other: &Self) -> bool {
        self.key == other.key
    }
}

impl Eq for Queued {}

impl PartialOrd for Queued {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Queued {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.key.cmp(&other.key)
    }
}

#[derive(Debug, Default)]
struct Queue {
    heap: BinaryHeap<Queued>,
    closed: bool,
    num_requests_so_far: i64,
    next_internal_id: u64,
}

/// The queue, the open requests and the analysis threads' stop flags, shared by the
/// request thread and the analysis threads.
#[derive(Debug)]
pub(crate) struct Dispatch {
    queue: Mutex<Queue>,
    ready: Condvar,
    open: Mutex<BTreeMap<u64, Arc<Job>>>,
    /// Each analysis thread's flag that stops its search. KataGo `AsyncBot::stopWithoutWait`.
    stops: Vec<Arc<AtomicBool>>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Dispatch {
    fn new(num_threads: usize) -> Self {
        Self {
            queue: Mutex::new(Queue::default()),
            ready: Condvar::new(),
            open: Mutex::new(BTreeMap::new()),
            stops: (0..num_threads)
                .map(|_| Arc::new(AtomicBool::new(false)))
                .collect(),
        }
    }

    /// Opens and queues the jobs of one query, in order. KataGo's request loop, after a
    /// query is read.
    pub(crate) fn push(&self, jobs: Vec<(AnalyzeRequest, SearchParams, Option<Player>)>) {
        let mut queue = lock(&self.queue);
        let jobs: Vec<Arc<Job>> = jobs
            .into_iter()
            .map(|(request, params, perspective)| {
                let internal_id = queue.next_internal_id;
                queue.next_internal_id += 1;
                Arc::new(Job {
                    internal_id,
                    priority: request.priority,
                    request,
                    params,
                    perspective,
                    status: AtomicI32::new(STATUS_IN_QUEUE),
                })
            })
            .collect();
        {
            let mut open = lock(&self.open);
            for job in &jobs {
                open.insert(job.internal_id, Arc::clone(job));
            }
        }
        for job in jobs {
            let key = (job.priority, -queue.num_requests_so_far);
            queue.num_requests_so_far += 1;
            queue.heap.push(Queued { key, job });
        }
        drop(queue);
        self.ready.notify_all();
    }

    /// Terminates the open requests that `matches` picks, answering with `noResults` for
    /// those still queued. KataGo `terminateRequest` over `openRequests`.
    pub(crate) fn terminate(
        &self,
        matches: impl Fn(&AnalyzeRequest) -> bool,
        respond: &mut impl FnMut(Value),
    ) {
        let open = lock(&self.open);
        for job in open.values().filter(|j| matches(&j.request)) {
            match job.status.swap(STATUS_TERMINATED, Ordering::AcqRel) {
                STATUS_IN_QUEUE => respond(no_results(&job.request)),
                STATUS_TERMINATED | STATUS_POPPED => {}
                thread_idx => {
                    let idx = usize::try_from(thread_idx).expect("a thread index");
                    self.stops[idx].store(true, Ordering::Release);
                }
            }
        }
    }

    /// Takes the next job, waiting for one; `None` once closed and empty.
    fn pop(&self) -> Option<Arc<Job>> {
        let mut queue = lock(&self.queue);
        loop {
            if let Some(item) = queue.heap.pop() {
                return Some(item.job);
            }
            if queue.closed {
                return None;
            }
            queue = self
                .ready
                .wait(queue)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Lets the analysis threads end once the queue is empty.
    pub(crate) fn close(&self) {
        lock(&self.queue).closed = true;
        self.ready.notify_all();
    }
}

/// The answer for a request that was terminated before it had results. KataGo
/// `reportNoAnalysis`.
pub(crate) fn no_results(request: &AnalyzeRequest) -> Value {
    serde_json::json!({
        "id": request.id,
        "turnNumber": request.turn_number,
        "isDuringSearch": false,
        "noResults": true,
    })
}

/// Starts `seeds.len()` analysis threads, each with its own search seed as KataGo gives each
/// its own `AsyncBot`.
pub(crate) fn start(
    analyzer: &Arc<Analyzer>,
    seeds: Vec<String>,
    responses: &Sender<String>,
) -> std::io::Result<(Arc<Dispatch>, Vec<JoinHandle<()>>)> {
    let dispatch = Arc::new(Dispatch::new(seeds.len()));
    let mut threads = Vec::new();
    for (thread_idx, seed) in seeds.into_iter().enumerate() {
        let analyzer = Arc::clone(analyzer);
        let dispatch_ = Arc::clone(&dispatch);
        let tx = responses.clone();
        let handle = std::thread::Builder::new()
            .name(format!("kosumi-engine-analysis-{thread_idx}"))
            .spawn(move || analysis_loop(&analyzer, &dispatch_, thread_idx, &seed, &tx))?;
        threads.push(handle);
    }
    Ok((dispatch, threads))
}

/// One analysis thread. KataGo `analysisLoop`.
fn analysis_loop(
    analyzer: &Analyzer,
    dispatch: &Dispatch,
    thread_idx: usize,
    seed: &str,
    tx: &Sender<String>,
) {
    let stop = &dispatch.stops[thread_idx];
    let status_searching = i32::try_from(thread_idx).expect("at most 16384 threads");
    let mut num_searches_begun = 0;
    while let Some(job) = dispatch.pop() {
        let popped = job
            .status
            .compare_exchange(
                STATUS_IN_QUEUE,
                STATUS_POPPED,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok();
        if popped {
            stop.store(false, Ordering::Release);
            // KataGo's `onSearchBegun`: a terminate from now on stops this thread's search.
            if job
                .status
                .compare_exchange(
                    STATUS_POPPED,
                    status_searching,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_err()
            {
                stop.store(true, Ordering::Release);
            }
            num_searches_begun += 1;
            let answer = analyzer.analyze(&job, seed, num_searches_begun, stop, &mut |v| {
                // The writer only stops after the analysis threads, so this cannot fail.
                let _ = tx.send(to_katago_json(&v));
            });
            let answer = answer.or_else(|| {
                // KataGo writes nothing when a search without results was not terminated,
                // which happens only when quitting.
                (job.status.load(Ordering::Acquire) == STATUS_TERMINATED)
                    .then(|| no_results(&job.request))
            });
            if let Some(answer) = answer {
                // The writer only stops after the analysis threads, so this cannot fail.
                let _ = tx.send(to_katago_json(&answer));
            }
        }
        lock(&dispatch.open).remove(&job.internal_id);
    }
}
