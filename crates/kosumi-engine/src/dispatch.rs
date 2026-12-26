//! The queue of analysis requests and the analysis threads that search them.
//!
//! KataGo 1.19.0 `cpp/command/analysis.cpp`: `toAnalyzeQueue`, `openRequests`,
//! `analysisLoop`, `terminateRequest` and `setRequestFocus`.

use std::collections::{BTreeMap, BinaryHeap};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;

use serde_json::Value;

use crate::analysis::{Analyzer, error_for_id};
use crate::focus_request::SetFocus;
use crate::game::board::{Loc, Player};
use crate::game::location;
use crate::json_format::to_katago_json;
use crate::panics;
use crate::query::{AnalyzeRequest, bad_location};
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

    /// Changes the focus of the open requests that the action names, or of none, with the error
    /// text, if a move is off the board of one of them. KataGo's `set_focus` action.
    ///
    /// A request keeps its focus from its queueing to the end of its search, which reads it at
    /// every playout from the root, so a request gets the change wherever it is.
    pub(crate) fn set_focus(&self, action: &SetFocus) -> Result<(), String> {
        let open = lock(&self.open);
        // The board size is known only per request, and all must parse before any changes.
        let mut updates = Vec::new();
        for request in open.values().map(|j| &j.request) {
            if request.id != action.target_id
                || !turn_matches(action.turn_numbers.as_deref(), request.turn_number)
            {
                continue;
            }
            let (x_size, y_size) = (request.board.x_size(), request.board.y_size());
            let moves = action
                .moves
                .iter()
                .zip(&action.weights)
                .map(|(s, &weight)| {
                    let loc = location::parse(s, x_size, y_size).ok_or_else(|| bad_location(s))?;
                    Ok((loc, weight))
                })
                .collect::<Result<Vec<(Loc, f64)>, String>>()?;
            updates.push((&request.focus, moves));
        }
        for (focus, moves) in updates {
            focus.set(&moves, action.prob);
        }
        Ok(())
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

/// Whether an action on these turns, or on every turn if `None`, applies to a turn.
pub(crate) fn turn_matches(turns: Option<&[i32]>, turn_number: usize) -> bool {
    turns.is_none_or(|turns| i32::try_from(turn_number).is_ok_and(|turn| turns.contains(&turn)))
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

/// One analysis thread. KataGo `analysisLoop`. A request whose analysis panics is answered with
/// an error, and the next is searched anew (KataGo stops the program instead).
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
    let mut search = analyzer.new_search();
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
            let answer = panics::catch(|| {
                let search = &mut search;
                analyzer.analyze(search, &job, seed, num_searches_begun, stop, &mut |v| {
                    // The writer only stops after the analysis threads, so this cannot fail.
                    let _ = tx.send(to_katago_json(&v));
                })
            })
            .unwrap_or_else(|panic| {
                // The panic may have left the old search half changed.
                search = analyzer.new_search();
                let message = format!("the analysis panicked: {panic}");
                Some(error_for_id(&job.request.id, "", &message))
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
        // KataGo: "Free up bot resources in case it's a while before we do more search".
        search.clear_search();
        lock(&dispatch.open).remove(&job.internal_id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::RequestHandler;
    use crate::config::Config;
    use crate::nn::faulty_net_tests::{Run, evaluator_9x9};
    use crate::query::QuerySettings;

    /// Sends a query of far more visits than a test can wait for, then `after` small ones, to
    /// one analysis thread with three search threads on a net that runs as `how` says, and
    /// gives the answers once the threads have ended.
    fn answers(how: fn(usize) -> Run, after: usize) -> Vec<Value> {
        let config = Config::parse_str("").unwrap();
        let settings = QuerySettings::from_config(&config, 8).unwrap();
        let analyzer = Arc::new(Analyzer {
            evaluator: evaluator_9x9(how),
            human_evaluator: None,
            config,
            default_params: SearchParams {
                num_threads: 3,
                ..SearchParams::default()
            },
            default_perspective: None,
            has_human_model: false,
            models: Vec::new(),
            prevent_encore: true,
        });
        let (tx, rx) = std::sync::mpsc::channel();
        let (dispatch, threads) = start(&analyzer, vec!["seed".to_owned()], &tx).unwrap();
        let with = Some((analyzer, Arc::clone(&dispatch)));
        let mut handler = RequestHandler::new(Vec::new(), settings, with, None);
        let visits = std::iter::once(1_i64 << 50).chain(std::iter::repeat_n(5, after));
        for (id, visits) in visits.enumerate() {
            let query = format!(
                r#"{{"id":"{id}","moves":[],"rules":"japanese","komi":6.5,"boardXSize":9,"boardYSize":9,"maxVisits":{visits}}}"#
            );
            handler.handle_line(&query, &mut |v| panic!("refused: {v}"));
        }
        dispatch.close();
        for thread in threads {
            thread.join().unwrap();
        }
        assert!(lock(&dispatch.open).is_empty());
        drop(tx);
        rx.iter()
            .map(|line| serde_json::from_str(&line).unwrap())
            .collect()
    }

    #[test]
    fn a_request_whose_analysis_panics_gets_an_error_and_the_next_its_answer() {
        let answers = answers(
            |run| match run {
                20 => Run::GivesNothing,
                _ => Run::Well,
            },
            2,
        );
        assert_eq!(answers.len(), 3, "{answers:?}");
        assert_eq!(answers[0]["id"], "0");
        let error = answers[0]["error"].as_str().unwrap();
        assert!(error.starts_with("the analysis panicked: "), "{error}");
        for (answer, id) in answers[1..].iter().zip(["1", "2"]) {
            assert_eq!(answer["id"], id);
            assert!(answer["rootInfo"]["visits"].as_i64().unwrap() >= 5);
        }
    }

    #[test]
    fn every_request_gets_an_error_when_the_net_panics_from_then_on() {
        let answers = answers(
            |run| match run {
                0..20 => Run::Well,
                _ => Run::Panics,
            },
            2,
        );
        assert_eq!(answers.len(), 3, "{answers:?}");
        for (answer, id) in answers.iter().zip(["0", "1", "2"]) {
            assert_eq!(answer["id"], id);
            assert_eq!(
                answer["error"],
                "the net's evaluation panicked: the device is gone"
            );
        }
    }
}
