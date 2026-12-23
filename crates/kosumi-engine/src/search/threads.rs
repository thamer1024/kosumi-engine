//! The search's additional threads, kept between searches and tasks. KataGo 1.19.0
//! `cpp/search/searchmultithreadhelpers.cpp` (`threadTaskLoop`, `Search::spawnThreadsIfNeeded`,
//! `Search::killThreads`, `Search::performTaskWithThreads`) with the `ThreadSafeQueue` of each
//! thread and the `ThreadSafeCounter` of the tasks not yet done (`cpp/core/threadsafequeue.h`,
//! `threadsafecounter.h`).
//!
//! A search wakes these threads instead of making new ones, so they all start a task at about
//! the same time; making a thread takes long enough, on Windows above all, that threads made
//! one after another start one after another.

use std::any::Any;
use std::collections::VecDeque;
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;

/// A task: called with the index of the thread that runs it, 0 for the calling thread.
type Task<'t> = dyn Fn(usize) + Sync + 't;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A task handed to a thread. KataGo's `std::function<void(int)>*`, owned by the caller of
/// `performTaskWithThreads`.
struct TaskPtr(*const Task<'static>);

// SAFETY: the task is `Sync`, and `SearchThreads::perform` keeps it alive until every thread
// that was handed it has finished with it.
unsafe impl Send for TaskPtr {}

/// The tasks waiting for one thread. KataGo `ThreadSafeQueue<std::function<void(int)>*>`.
#[derive(Default)]
struct TaskQueue {
    state: Mutex<QueueState>,
    not_empty: Condvar,
}

#[derive(Default)]
struct QueueState {
    tasks: VecDeque<TaskPtr>,
    closed: bool,
}

impl TaskQueue {
    /// KataGo `ThreadSafeQueue::forcePush`.
    fn force_push(&self, task: TaskPtr) {
        lock(&self.state).tasks.push_back(task);
        self.not_empty.notify_one();
    }

    /// Waits for a task; `None` once closed. KataGo `ThreadSafeQueue::waitPop`.
    fn wait_pop(&self) -> Option<TaskPtr> {
        let mut state = lock(&self.state);
        loop {
            if state.closed {
                return None;
            }
            if let Some(task) = state.tasks.pop_front() {
                return Some(task);
            }
            state = self
                .not_empty
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// KataGo `ThreadSafeQueue::close`.
    fn close(&self) {
        lock(&self.state).closed = true;
        self.not_empty.notify_all();
    }
}

/// The tasks handed out and not yet done. KataGo `ThreadSafeCounter`, with the panic of a task,
/// which KataGo rethrows on the thread (ending the program) and which here goes to the caller.
#[derive(Default)]
struct Remaining {
    count: Mutex<usize>,
    zero: Condvar,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
}

impl Remaining {
    /// KataGo `ThreadSafeCounter::add` of a positive number.
    fn add(&self, n: usize) {
        *lock(&self.count) += n;
    }

    /// KataGo `ThreadSafeCounter::add(-1)`.
    fn done_one(&self) {
        let mut count = lock(&self.count);
        *count -= 1;
        if *count == 0 {
            self.zero.notify_all();
        }
    }

    /// KataGo `ThreadSafeCounter::waitUntilZero`.
    fn wait_until_zero(&self) {
        let mut count = lock(&self.count);
        while *count != 0 {
            count = self
                .zero
                .wait(count)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

/// Waits for the tasks handed out when dropped, so that the task outlives its use by the
/// threads also when the calling thread's own part panics.
struct WaitForThreads<'a>(&'a Remaining);

impl Drop for WaitForThreads<'_> {
    fn drop(&mut self) {
        self.0.wait_until_zero();
    }
}

/// The additional threads of one search. KataGo `Search::threads`, `threadTasks`,
/// `threadTasksRemaining` and `numThreadsSpawned`.
#[derive(Default)]
pub(crate) struct SearchThreads {
    queues: Vec<Arc<TaskQueue>>,
    handles: Vec<JoinHandle<()>>,
    remaining: Arc<Remaining>,
}

impl fmt::Debug for SearchThreads {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SearchThreads")
            .field("num_spawned", &self.handles.len())
            .finish()
    }
}

/// The loop of additional thread `thread_idx` (1 or more). KataGo `threadTaskLoop`.
fn thread_task_loop(queue: &TaskQueue, remaining: &Remaining, thread_idx: usize) {
    while let Some(task) = queue.wait_pop() {
        // SAFETY: `perform` waits for `remaining` to reach zero before the task it handed out
        // ends, and this thread only counts down after its last use of the task.
        let run = || unsafe { (*task.0)(thread_idx) };
        if let Err(panic) = catch_unwind(AssertUnwindSafe(run)) {
            lock(&remaining.panic).get_or_insert(panic);
        }
        remaining.done_one();
    }
}

impl SearchThreads {
    /// No threads yet. KataGo's `numThreadsSpawned(0)`.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// The additional threads there are. KataGo `Search::numThreadsSpawned`.
    #[cfg(test)]
    pub(crate) fn num_spawned(&self) -> usize {
        self.handles.len()
    }

    /// Makes sure there are at least `desired` additional threads, replacing all of them if
    /// there are fewer. KataGo `Search::spawnThreadsIfNeeded`.
    ///
    /// # Panics
    ///
    /// The system could not start a thread.
    pub(crate) fn spawn_if_needed(&mut self, desired: usize) {
        if self.handles.len() >= desired {
            return;
        }
        self.kill();
        for i in 0..desired {
            let queue = Arc::new(TaskQueue::default());
            let remaining = Arc::clone(&self.remaining);
            let thread_queue = Arc::clone(&queue);
            let handle = std::thread::Builder::new()
                .name(format!("search-{}", i + 1))
                .spawn(move || thread_task_loop(&thread_queue, &remaining, i + 1))
                .expect("the system starts a search thread");
            self.queues.push(queue);
            self.handles.push(handle);
        }
    }

    /// Ends the additional threads. KataGo `Search::killThreads`.
    pub(crate) fn kill(&mut self) {
        for queue in &self.queues {
            queue.close();
        }
        for handle in self.handles.drain(..) {
            // The loop catches the panics of tasks, so a thread only ends by its queue closing.
            let _ = handle.join();
        }
        self.queues.clear();
    }

    /// Runs `task(i)` on additional thread `i` for `i` in `1..=num_additional`, and `task(0)`
    /// on this thread, and returns when all are done. KataGo `Search::performTaskWithThreads`
    /// after its `spawnThreadsIfNeeded`.
    ///
    /// # Panics
    ///
    /// There are fewer than `num_additional` threads ([`SearchThreads::spawn_if_needed`]), or
    /// the task panicked on a thread.
    pub(crate) fn perform(&self, num_additional: usize, task: &Task<'_>) {
        assert!(
            num_additional <= self.queues.len(),
            "more threads asked for than spawned"
        );
        if num_additional == 0 {
            task(0);
            return;
        }
        // SAFETY: only the lifetime changes. `WaitForThreads` returns from this function, by
        // return or by unwinding, only after every thread handed the task has finished it.
        let erased: *const Task<'static> =
            unsafe { std::mem::transmute::<*const Task<'_>, *const Task<'static>>(task) };
        // A panic kept from a task whose calling thread panicked too, and so never took it.
        drop(lock(&self.remaining.panic).take());
        self.remaining.add(num_additional);
        {
            let _wait = WaitForThreads(&self.remaining);
            for queue in &self.queues[..num_additional] {
                queue.force_push(TaskPtr(erased));
            }
            task(0);
        }
        if let Some(panic) = lock(&self.remaining.panic).take() {
            resume_unwind(panic);
        }
    }
}

impl Drop for SearchThreads {
    fn drop(&mut self) {
        self.kill();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn every_thread_runs_the_task_once_with_its_index() {
        let mut threads = SearchThreads::new();
        threads.spawn_if_needed(3);
        let seen: Vec<AtomicUsize> = (0..4).map(|_| AtomicUsize::new(0)).collect();
        for _ in 0..50 {
            threads.perform(3, &|i| {
                seen[i].fetch_add(1, Ordering::Relaxed);
            });
        }
        let counts: Vec<usize> = seen.iter().map(|c| c.load(Ordering::Relaxed)).collect();
        assert_eq!(counts, [50, 50, 50, 50]);
    }

    #[test]
    fn fewer_threads_than_spawned_can_be_used() {
        let mut threads = SearchThreads::new();
        threads.spawn_if_needed(3);
        let seen: Vec<AtomicUsize> = (0..4).map(|_| AtomicUsize::new(0)).collect();
        threads.perform(1, &|i| {
            seen[i].fetch_add(1, Ordering::Relaxed);
        });
        threads.perform(0, &|i| {
            seen[i].fetch_add(1, Ordering::Relaxed);
        });
        let counts: Vec<usize> = seen.iter().map(|c| c.load(Ordering::Relaxed)).collect();
        assert_eq!(counts, [2, 1, 0, 0]);
    }

    #[test]
    fn threads_are_kept_until_more_are_needed() {
        let mut threads = SearchThreads::new();
        threads.spawn_if_needed(2);
        let first: Vec<_> = threads.handles.iter().map(|h| h.thread().id()).collect();
        threads.spawn_if_needed(1);
        threads.spawn_if_needed(2);
        let kept: Vec<_> = threads.handles.iter().map(|h| h.thread().id()).collect();
        assert_eq!(first, kept);
        threads.spawn_if_needed(3);
        assert_eq!(threads.num_spawned(), 3);
        threads.kill();
        assert_eq!(threads.num_spawned(), 0);
    }

    #[test]
    #[should_panic(expected = "the task failed on thread 2")]
    fn a_panic_on_a_thread_reaches_the_caller_after_the_others_finish() {
        let mut threads = SearchThreads::new();
        threads.spawn_if_needed(2);
        threads.perform(2, &|i| {
            assert!(i != 2, "the task failed on thread 2");
        });
    }

    #[test]
    fn the_threads_work_again_after_a_task_panicked() {
        let mut threads = SearchThreads::new();
        threads.spawn_if_needed(2);
        let failed = catch_unwind(AssertUnwindSafe(|| {
            threads.perform(2, &|i| assert!(i != 1, "once"));
        }));
        assert!(failed.is_err());
        let ran = AtomicUsize::new(0);
        threads.perform(2, &|_| {
            ran.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(ran.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn a_panic_not_taken_does_not_reach_a_later_task() {
        let mut threads = SearchThreads::new();
        threads.spawn_if_needed(1);
        // Both threads panic: the caller unwinds with its own, and the other's is kept.
        let failed = catch_unwind(AssertUnwindSafe(|| {
            threads.perform(1, &|_| panic!("both"));
        }));
        assert!(failed.is_err());
        threads.perform(1, &|_| {});
    }

    #[test]
    #[should_panic(expected = "more threads asked for than spawned")]
    fn asking_for_more_threads_than_spawned_panics() {
        let threads = SearchThreads::new();
        threads.perform(1, &|_| {});
    }
}
