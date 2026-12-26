//! The search over one position: KataGo's multithreaded graph search, translated as it is.
//! KataGo 1.18.1 `cpp/search/search.cpp`, `searchnnhelpers.cpp`, `searchhelpers.cpp` and
//! `searchupdatehelpers.cpp`. Choosing children is in `explore.rs`, updating values in
//! `update.rs` and the results in `results.rs`; the nodes are in `searchnode.rs`.

use std::collections::HashSet;
use std::fmt;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

use super::focus::{RootFocus, root_sym_representative_locs};
use super::mutexpool::MutexPool;
use super::params::{INVALID_VISIT_CAP, SearchParams};
use super::score_value;
use super::searchnode::{AtomicF64, MoreNodeStats, SearchNode, SearchNodeState, free_old_output};
use super::searchnodetable::SearchNodeTable;
use super::subtree_value_bias::SubtreeValueBiasTable;
use super::threads::SearchThreads;
use super::update::LeafValue;
use crate::core::hash::Hash128;
use crate::core::rand::Rand;
use crate::game::board::{Board, Color, ColorMap, Loc, MAX_ARR_SIZE, Player};
use crate::game::graphhash::{graph_hash, graph_hash_from_scratch};
use crate::game::history::{BoardHistory, BoardHistoryModes};
use crate::nn::eval::{EvalError, NNEvaluator, NNOutput};
use crate::nn::inputs::MiscNNInputParams;
use crate::nn::symmetry::{NUM_SYMMETRIES, mark_duplicate_move_locs};

/// The values a node has gathered from its evaluations. KataGo `NodeStats`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct NodeStats {
    /// Visits.
    pub visits: i64,
    /// Average of white's win minus loss probability.
    pub win_loss_value_avg: f64,
    /// Average no-result probability.
    pub no_result_value_avg: f64,
    /// Average of white's selfplay score.
    pub score_mean_avg: f64,
    /// Average of its square.
    pub score_mean_sq_avg: f64,
    /// Average of white's lead.
    pub lead_avg: f64,
    /// Average utility for white.
    pub utility_avg: f64,
    /// Average square of the utility.
    pub utility_sq_avg: f64,
    /// Sum of the weights.
    pub weight_sum: f64,
    /// Sum of the squares of the weights.
    pub weight_sq_sum: f64,
}

/// The values reported for a node. KataGo `ReportedSearchValues`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReportedSearchValues {
    /// White's win probability.
    pub win_value: f64,
    /// White's loss probability.
    pub loss_value: f64,
    /// No-result probability.
    pub no_result_value: f64,
    /// Expected static score value.
    pub static_score_value: f64,
    /// Expected dynamic score value.
    pub dynamic_score_value: f64,
    /// White's expected selfplay score.
    pub expected_score: f64,
    /// Its standard deviation.
    pub expected_score_stdev: f64,
    /// White's lead.
    pub lead: f64,
    /// White's win minus loss probability.
    pub win_loss_value: f64,
    /// Utility for white.
    pub utility: f64,
    /// Total weight.
    pub weight: f64,
    /// Total visits.
    pub visits: i64,
}

/// What [`Search::run_with_reports`] calls while searching.
pub struct DuringSearchReports<'r> {
    /// Seconds after the root is evaluated before the first call.
    pub first_after: f64,
    /// Seconds after each call before the next.
    pub period: f64,
    /// Called with the search so far, on a thread made for the calls of one search (KataGo
    /// `AsyncBot`'s `callbackLoopThread`).
    pub report: &'r mut (dyn FnMut(&Search<'_>) + Send),
}

impl fmt::Debug for DuringSearchReports<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DuringSearchReports")
            .field("first_after", &self.first_after)
            .field("period", &self.period)
            .finish_non_exhaustive()
    }
}

/// A report time, negative for none. KataGo `AsyncBot` takes 1e7 seconds or more as none,
/// since `wait_for` can hang on larger times.
fn report_period(seconds: f64) -> f64 {
    if seconds >= 10_000_000.0 {
        -1.0
    } else {
        seconds
    }
}

/// The shortest wait between two looks for the first report. Without it, report times of 0
/// would keep the reporting thread looking without a pause. KataGo `AsyncBot`'s 0.001.
const MIN_SECONDS_TO_WAIT_FOR_ROOT_VALUES: f64 = 0.001;
/// The search time before visits per second is taken as known. KataGo
/// `Search::computeUpperBoundVisitsLeftDueToTime`.
const MIN_SECONDS_TO_ESTIMATE_VISITS: f64 = 0.1;

/// What `getAnalysisJson` includes. The analysis request's options.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnalysisOptions {
    /// The side the values are for; `None` for the side to move.
    pub perspective: Option<Player>,
    /// Longest principal variation. `analysisPVLen`.
    pub analysis_pv_len: usize,
    /// Cut principal variations where they would leave the phase. `preventCleanupPhase`.
    pub prevent_encore: bool,
    /// `includePolicy`.
    pub include_policy: bool,
    /// `includeOwnership`.
    pub include_ownership: bool,
    /// `includeOwnershipStdev`.
    pub include_ownership_stdev: bool,
    /// `includeMovesOwnership`.
    pub include_moves_ownership: bool,
    /// `includeMovesOwnershipStdev`.
    pub include_moves_ownership_stdev: bool,
    /// `includePVVisits`.
    pub include_pv_visits: bool,
    /// `includeNoResultValue`.
    pub include_no_result_value: bool,
}

impl Default for AnalysisOptions {
    fn default() -> Self {
        Self {
            perspective: None,
            analysis_pv_len: 15,
            prevent_encore: true,
            include_policy: false,
            include_ownership: false,
            include_ownership_stdev: false,
            include_moves_ownership: false,
            include_moves_ownership_stdev: false,
            include_pv_visits: false,
            include_no_result_value: false,
        }
    }
}

/// Added to the graph hash of a node searched although the game is over there. KataGo
/// `FORCE_NON_TERMINAL_HASH` in `search.cpp`.
const FORCE_NON_TERMINAL_HASH: Hash128 = Hash128::new(0xd4c3_1800_cb88_09e2, 0xf75f_9d20_83f2_ffca);

/// Per-thread state of the search. KataGo `SearchThread`.
#[derive(Debug)]
pub(super) struct SearchThread {
    pub pla: Player,
    pub board: Board,
    pub hist: BoardHistory,
    pub graph_hash: Hash128,
    /// The path traced down the graph in this playout, to stop at cycles.
    pub graph_path: HashSet<*const SearchNode>,
    /// Whether this thread did something that counts as a playout for the playout limits.
    pub should_count_playout: bool,
    pub rand: Rand,
    pub stats_buf: Vec<MoreNodeStats>,
    pub upper_bound_visits_left: f64,
    /// Outputs this thread swapped out of nodes, kept until the search ends so that other
    /// threads may still read them.
    pub old_nn_outputs_to_clean_up: Vec<*mut Arc<NNOutput>>,
}

/// Outputs swapped out of nodes, freed when a new search begins or the search is dropped.
/// KataGo `Search::oldNNOutputsToCleanUp`.
#[derive(Debug, Default)]
struct OldNNOutputs(Vec<*mut Arc<NNOutput>>);

// SAFETY: the pointers are owned boxes of `Arc<NNOutput>`, which is `Send`.
unsafe impl Send for OldNNOutputs {}

/// What the search threads of one search share. The locals of KataGo
/// `Search::runWholeSearch` that its `searchLoop` captures.
#[derive(Debug)]
struct SearchLoopShared {
    timer: Instant,
    num_playouts_shared: AtomicI64,
    should_stop_now: AtomicBool,
    num_non_playout_visits: i64,
    max_visits: i64,
    max_playouts: i64,
    max_time: f64,
    has_max_time: bool,
    /// An estimate of the visits left in `maxTime`, by thread 0.
    upper_bound_visits_left_due_to_time: AtomicF64,
}

/// Whether the search threads are done, for the thread that calls the reports. KataGo
/// `callbackLoopShouldStop` and `callbackLoopWaiting`.
#[derive(Default)]
struct SearchDone {
    done: Mutex<bool>,
    changed: Condvar,
}

/// Tells the reports' thread that the search threads are done, when dropped.
struct SetDoneOnDrop<'a>(&'a SearchDone);

impl Drop for SetDoneOnDrop<'_> {
    fn drop(&mut self) {
        *self.0.done.lock().unwrap_or_else(PoisonError::into_inner) = true;
        self.0.changed.notify_all();
    }
}

/// Stops the search threads when dropped by a panic, whose search gives no answer, instead of
/// letting the others go on to the search's limits. Not in KataGo, where it ends the program.
struct StopOnPanic<'a>(&'a AtomicBool);

impl Drop for StopOnPanic<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.store(true, Ordering::Relaxed);
        }
    }
}

/// The child chosen to descend to. The outputs of KataGo `Search::selectBestChildToDescend`.
#[derive(Debug, Clone, Copy)]
pub(super) struct Selection {
    pub num_children_found: usize,
    /// Index into the children; equal to `num_children_found` for a new child; `None` when
    /// no move can be chosen (KataGo's -1).
    pub best_child_idx: Option<usize>,
    pub best_child_move_loc: Loc,
    pub count_edge_visit: bool,
}

/// A search, kept between positions as KataGo's analysis threads keep theirs
/// ([`Search::set_position`]). KataGo `Search`. Only the analysis engine's use is supported:
/// every search starts from an empty graph.
#[derive(Debug)]
pub struct Search<'a> {
    pub(super) params: SearchParams,
    pub(super) evaluator: &'a NNEvaluator,
    /// The human model's evaluator. KataGo `Search::humanEvaluator`.
    pub(super) human_evaluator: Option<&'a NNEvaluator>,
    /// For each player, the depth from the root before which each point may not be played,
    /// or empty. KataGo `avoidMoveUntilByLocBlack` and `avoidMoveUntilByLocWhite`.
    pub(super) avoid_move_until_by_loc: [Vec<i32>; 2],
    /// When set, the search stops. KataGo `AsyncBot::shouldStopNow`, read through
    /// `runWholeSearch`'s `shouldStopEarly`.
    stop: Option<Arc<AtomicBool>>,
    /// Moves to search more at the root. KataGo `Search::rootFocus`.
    pub(super) root_focus: Option<Arc<RootFocus>>,
    pub(super) root_board: Board,
    pub(super) root_hist: BoardHistory,
    pub(super) root_pla: Player,
    pub(super) recent_score_center: f64,
    pub(super) always_include_owner_map: bool,
    pub(super) nn_x_len: usize,
    pub(super) nn_y_len: usize,
    /// KataGo `Search::rootNode`, kept out of the node table.
    root_node: Option<Box<SearchNode>>,
    /// KataGo `Search::nodeTable`.
    node_table: SearchNodeTable,
    /// KataGo `Search::mutexPool`, for adding children to a node.
    mutex_pool: MutexPool,
    /// KataGo `Search::subtreeValueBiasTable`.
    pub(super) subtree_value_bias_table: Option<SubtreeValueBiasTable>,
    /// KataGo `Search::searchNodeAge`.
    search_node_age: u32,
    /// KataGo `Search::oldNNOutputsToCleanUp` and its mutex.
    old_nn_outputs_to_clean_up: Mutex<OldNNOutputs>,
    /// Pass-alive areas of the root. KataGo `rootSafeArea`.
    pub(super) root_safe_area: ColorMap,
    /// Moves left out of the root as duplicates under the root's symmetries.
    pub(super) root_sym_dup_loc: Vec<bool>,
    /// The location searched at the root for each location. KataGo
    /// `Search::rootSymRepresentativeLoc`.
    pub(super) root_sym_representative_loc: Vec<Loc>,
    /// The root's symmetries, always including 0.
    pub(super) root_symmetries: Vec<i32>,
    root_graph_hash: Hash128,
    rand_seed: String,
    /// The additional search threads, kept between searches. KataGo `Search::threads`.
    threads: SearchThreads,
}

// SAFETY: the nodes behind the raw pointers of the table and the root are `Sync`, and the
// pointers to old outputs sit behind a mutex; KataGo's `Search` is shared by its threads the
// same way.
unsafe impl Sync for Search<'_> {}

impl<'a> Search<'a> {
    /// A search of the position with `pla` to move. KataGo `Search::Search` and
    /// `Search::setPosition`, which also applies the history modes the parameters and the
    /// model ask for, and `setAlwaysIncludeOwnerMap`.
    #[must_use]
    pub fn new(
        params: SearchParams,
        evaluator: &'a NNEvaluator,
        pla: Player,
        board: &Board,
        hist: &BoardHistory,
        always_include_owner_map: bool,
    ) -> Self {
        let mut root_hist = hist.clone();
        root_hist.modes = resolve_history_modes(&params, evaluator);
        let (nn_x_len, nn_y_len) = evaluator.nn_len();
        let node_table = SearchNodeTable::new(
            u32::try_from(params.node_table_shards_power_of_two).unwrap_or(16),
        );
        let mutex_pool = MutexPool::new(node_table.num_shards);
        Self {
            params,
            evaluator,
            human_evaluator: None,
            avoid_move_until_by_loc: [Vec::new(), Vec::new()],
            stop: None,
            root_focus: None,
            root_board: board.clone(),
            root_hist,
            root_pla: pla,
            recent_score_center: 0.0,
            always_include_owner_map,
            nn_x_len,
            nn_y_len,
            root_node: None,
            node_table,
            mutex_pool,
            subtree_value_bias_table: None,
            search_node_age: 0,
            old_nn_outputs_to_clean_up: Mutex::new(OldNNOutputs::default()),
            root_safe_area: [Color::Empty; MAX_ARR_SIZE],
            root_sym_dup_loc: vec![false; MAX_ARR_SIZE],
            root_sym_representative_loc: vec![Loc::NULL; MAX_ARR_SIZE],
            root_symmetries: vec![0],
            root_graph_hash: Hash128::ZERO,
            rand_seed: String::new(),
            threads: SearchThreads::new(),
        }
    }

    /// Sets the position to search, with `pla` to move, and forgets the search so far, the
    /// avoided moves and the root focus. KataGo `Search::setPosition`.
    pub fn set_position(&mut self, pla: Player, board: &Board, hist: &BoardHistory) {
        self.clear_search();
        self.root_pla = pla;
        self.root_board.clone_from(board);
        self.root_hist.clone_from(hist);
        self.apply_history_modes_to_root_history();
        self.avoid_move_until_by_loc = [Vec::new(), Vec::new()];
        self.root_focus = None;
    }

    /// Sets the parameters and forgets the search so far. KataGo `Search::setParams`. The node
    /// table keeps the shards it was made with, as KataGo's does.
    pub fn set_params(&mut self, params: SearchParams) {
        self.clear_search();
        self.params = params;
        self.apply_history_modes_to_root_history();
    }

    /// Sets whether every evaluation computes the ownership map, forgetting the search so far
    /// when it turns on. KataGo `Search::setAlwaysIncludeOwnerMap`.
    pub fn set_always_include_owner_map(&mut self, always_include_owner_map: bool) {
        if !self.always_include_owner_map && always_include_owner_map {
            self.clear_search();
        }
        self.always_include_owner_map = always_include_owner_map;
    }

    /// Gives the root history the modes the parameters and the model ask for. KataGo
    /// `Search::applyHistoryModesToRootHistory`.
    fn apply_history_modes_to_root_history(&mut self) {
        let modes = resolve_history_modes(&self.params, self.evaluator);
        if self.root_hist.modes != modes {
            // The modes change graph hashes and in-tree adjudication: no state can be kept.
            self.clear_search();
            self.root_hist.modes = modes;
        }
    }

    /// Forgets the search so far, freeing its nodes on the search threads. KataGo
    /// `Search::clearSearch`.
    pub fn clear_search(&mut self) {
        if self.root_node.is_some() {
            self.delete_all_table_nodes_multithreaded();
            // The root is not stored in the node table.
            self.root_node = None;
        }
        self.clear_old_nn_outputs();
        self.search_node_age = 0;
    }

    /// KataGo `Search::numAdditionalThreadsToUseForTasks`.
    fn num_additional_threads_to_use_for_tasks(&self) -> usize {
        usize::try_from(self.params.num_threads - 1).unwrap_or(0)
    }

    /// Frees every node of the table, each thread a share of the shards. KataGo
    /// `Search::deleteAllTableNodesMulithreaded`.
    ///
    /// Unlike KataGo, the nodes of a search that made few are freed on this thread, from the
    /// shards they are in, without waking the threads to look at every shard.
    fn delete_all_table_nodes_multithreaded(&mut self) {
        if self.node_table.delete_few() {
            return;
        }
        let num_additional = self.num_additional_threads_to_use_for_tasks();
        self.threads.spawn_if_needed(num_additional);
        let table = &self.node_table;
        let num_shards = table.entries.len();
        let parts = num_additional + 1;
        self.threads.perform(num_additional, &|thread_idx| {
            let shards = thread_idx * num_shards / parts..(thread_idx + 1) * num_shards / parts;
            // SAFETY: the search is borrowed mutably, so nothing reads the nodes, and each
            // thread has its own shards.
            unsafe { table.delete_shards(shards) };
        });
    }

    /// Sets the depths before which each player may not play each point, each empty or
    /// indexed by [`Loc`]. KataGo `Search::setAvoidMoveUntilByLoc`.
    pub fn set_avoid_move_until_by_loc(&mut self, black: Vec<i32>, white: Vec<i32>) {
        self.avoid_move_until_by_loc = [black, white];
    }

    /// The avoided-move depths of `pla`, empty if none.
    pub(super) fn avoid_move_until(&self, pla: Player) -> &[i32] {
        &self.avoid_move_until_by_loc[usize::from(pla == Player::White)]
    }

    /// Whether the root player may not play `loc` at the root.
    pub(super) fn is_avoided_at_root(&self, loc: Loc) -> bool {
        self.avoid_move_until(self.root_pla)
            .get(loc.i())
            .is_some_and(|&until| until > 0)
    }

    /// Gives the search a flag that stops it before its next playout when set. KataGo
    /// `Search::shouldStopNow`, set by `AsyncBot::stopWithoutWait`.
    pub fn set_stop(&mut self, stop: Arc<AtomicBool>) {
        self.stop = Some(stop);
    }

    /// Gives the search the moves to focus on at the root, which may be set again while it
    /// runs. KataGo `AsyncBot::setRootFocus`.
    pub fn set_root_focus(&mut self, focus: Arc<RootFocus>) {
        self.root_focus = Some(focus);
    }

    /// Gives the search the human model's evaluator. KataGo's `humanEval` argument of
    /// `Search::Search`.
    pub fn set_human_evaluator(&mut self, human_evaluator: Option<&'a NNEvaluator>) {
        self.human_evaluator = human_evaluator;
    }

    /// Whether the root needs the human model's evaluation. KataGo
    /// `Search::needsHumanOutputAtRoot`.
    pub(super) fn needs_human_output_at_root(&self) -> bool {
        self.human_evaluator
            .is_some_and(|h| self.params.human_sl_profile.initialized || !h.requires_sgf_metadata())
    }

    /// Whether every node needs the human model's evaluation. KataGo
    /// `Search::needsHumanOutputInTree`.
    pub(super) fn needs_human_output_in_tree(&self) -> bool {
        let p = &self.params;
        self.needs_human_output_at_root()
            && (p.human_sl_pla_explore_prob_weightless > 0.0
                || p.human_sl_pla_explore_prob_weightful > 0.0
                || p.human_sl_opp_explore_prob_weightless > 0.0
                || p.human_sl_opp_explore_prob_weightful > 0.0)
    }

    /// The input parameters for the human model, with the history modes that it prefers.
    /// KataGo `Search::paramsForHumanEvaluator`.
    fn params_for_human_evaluator(
        &self,
        params: &MiscNNInputParams,
        human: &NNEvaluator,
    ) -> MiscNNInputParams {
        let modes = resolve_history_modes(&self.params, human);
        MiscNNInputParams {
            pass_alive_suicide_rules_override: i32::from(
                modes.always_compute_pass_alive_under_suicide_rules,
            ),
            exclude_territory_adj_atari_override: i32::from(
                modes.exclude_territory_adjacent_to_atari,
            ),
            ..*params
        }
    }

    /// Seeds the search's random draws (wide root noise, `graphSearchCatchUpLeakProb`).
    /// KataGo `makeSeed` (here for search thread 0, other threads put their index in place
    /// of the 0): the bot's seed, the root's position hash and
    /// number of moves, and the number of searches the bot has begun, this one included.
    pub fn set_rand_seed(&mut self, bot_seed: &str, num_searches_begun: u64) {
        let hash = self.root_board.pos_hash();
        self.rand_seed = format!(
            "{bot_seed}$searchThread$0${:016X}{:016X}${}${num_searches_begun}",
            hash.hash1,
            hash.hash0,
            self.root_hist.move_history.len()
        );
    }

    /// The root, once the search has begun. KataGo `Search::rootNode`.
    pub(super) fn root(&self) -> Option<&SearchNode> {
        self.root_node.as_deref()
    }

    /// Whether `node` is the root. KataGo's `&node == rootNode`.
    pub(super) fn is_root_node(&self, node: &SearchNode) -> bool {
        self.root().is_some_and(|r| ptr::eq(r, node))
    }

    /// The visits of the root, 0 before the search. KataGo `Search::getRootVisits`.
    #[must_use]
    pub fn root_visits(&self) -> i64 {
        self.root()
            .map_or(0, |n| n.stats.visits.load(Ordering::Acquire))
    }

    /// Searches until `maxVisits`, `maxPlayouts` or `maxTime`, or until stopped.
    ///
    /// KataGo `Search::runWholeSearch` without time controls or pondering, on
    /// `numSearchThreads` threads.
    ///
    /// # Errors
    ///
    /// The net could not evaluate a position.
    pub fn run(&mut self) -> Result<(), EvalError> {
        self.run_with_reports(None)
    }

    /// [`Search::run`], also calling `reports` while searching: `first_after` seconds after
    /// the search begins, then every `period` seconds after each call. A time of 1e7 seconds
    /// or more, or a negative one, means none. KataGo `AsyncBot::internalSearchThreadLoop`:
    /// the calling thread is search thread 0, and the reports are called on a thread made for
    /// this search.
    ///
    /// # Errors
    ///
    /// The net could not evaluate a position.
    pub fn run_with_reports(
        &mut self,
        reports: Option<DuringSearchReports<'_>>,
    ) -> Result<(), EvalError> {
        let timer = Instant::now();
        self.begin_search()?;
        let num_non_playout_visits = self.root_visits();
        let (max_visits, max_playouts, max_time) = self.search_limits();
        let cap_threads = self.cap_threads(max_visits - num_non_playout_visits, max_playouts);
        let shared = SearchLoopShared {
            timer,
            num_playouts_shared: AtomicI64::new(0),
            should_stop_now: AtomicBool::new(false),
            num_non_playout_visits,
            max_visits,
            max_playouts,
            max_time,
            has_max_time: max_time < 1.0e12,
            upper_bound_visits_left_due_to_time: AtomicF64::new(
                self.upper_bound_visits_left_due_to_time(
                    num_non_playout_visits,
                    timer.elapsed().as_secs_f64(),
                    max_time,
                ),
            ),
        };
        // KataGo `Search::performTaskWithThreads`.
        let num_additional = self
            .num_additional_threads_to_use_for_tasks()
            .min(usize::try_from(cap_threads - 1).unwrap_or(0));
        self.threads
            .spawn_if_needed(self.num_additional_threads_to_use_for_tasks());
        let this = &*self;
        let error: Mutex<Option<EvalError>> = Mutex::new(None);
        let run_thread = |thread_idx: usize| {
            let _stop = StopOnPanic(&shared.should_stop_now);
            let idx = i32::try_from(thread_idx).expect("few threads");
            if let Err(e) = this.search_loop(idx, &shared) {
                // KataGo's search threads rethrow, ending the program; here the first error
                // stops the other threads and is returned.
                shared.should_stop_now.store(true, Ordering::Relaxed);
                error
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .get_or_insert(e);
            }
        };
        match reports {
            None => this.threads.perform(num_additional, &run_thread),
            Some(mut reports) => {
                let search_done = SearchDone::default();
                std::thread::scope(|scope| {
                    let done = &search_done;
                    let should_stop_now = &shared.should_stop_now;
                    scope.spawn(move || {
                        let _stop = StopOnPanic(should_stop_now);
                        this.callback_loop(&mut reports, done);
                    });
                    // Also when a search thread panics, so that the reports' thread ends.
                    let _set_done = SetDoneOnDrop(done);
                    this.threads.perform(num_additional, &run_thread);
                });
            }
        }
        if let Some(e) = error.into_inner().unwrap_or_else(PoisonError::into_inner) {
            return Err(e);
        }
        // If the search did nothing, the root may still need its update.
        if let Some(root) = self.root()
            && root.node_age.load(Ordering::Acquire) != self.search_node_age
            && root.get_nn_output().is_some()
        {
            let mut thread = self.new_thread(0);
            let recomputed = self.maybe_recompute_existing_nn_output(&mut thread, root, true)?;
            self.transfer_old_nn_outputs(&mut thread);
            // The next playout through the root would update its stats, but there was none.
            if recomputed && root.get_children().iterate_and_count_children() > 0 {
                self.recompute_node_stats(root, &mut thread, 0, true);
            }
        }
        Ok(())
    }

    /// Calls the reports until the search is done. KataGo `AsyncBot`'s `callbackLoop`, from
    /// after `searchBegun`.
    fn callback_loop(&self, reports: &mut DuringSearchReports<'_>, done: &SearchDone) {
        let first_after = report_period(reports.first_after);
        let callback_period = if first_after < 0.0 {
            -1.0
        } else {
            report_period(reports.period)
        };
        let mut period_to_wait = first_after;
        let mut got_report_yet = false;
        let mut lock = done.done.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if period_to_wait < 0.0 {
                return;
            }
            lock = done
                .changed
                .wait_timeout_while(lock, Duration::from_secs_f64(period_to_wait), |d| !*d)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
            if *lock {
                return;
            }
            // If the root has no values yet, wait a little more.
            if !got_report_yet {
                if self.root_values_exist() {
                    got_report_yet = true;
                    period_to_wait = callback_period;
                } else {
                    period_to_wait = period_to_wait * 1.25 + 0.001;
                    let cap = first_after.max(if callback_period < 0.0 {
                        1.0
                    } else {
                        callback_period
                    });
                    period_to_wait = period_to_wait
                        .min(cap)
                        .max(MIN_SECONDS_TO_WAIT_FOR_ROOT_VALUES);
                    continue;
                }
            }
            drop(lock);
            (reports.report)(self);
            lock = done.done.lock().unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Whether the root has values to report. KataGo `Search::getRootValues` succeeding.
    fn root_values_exist(&self) -> bool {
        self.root()
            .is_some_and(|r| r.stats.weight_sum.load(Ordering::Acquire) > 0.0)
    }

    /// `maxVisits`, `maxPlayouts` and `maxTime`, scaled down after a pass by
    /// `searchFactorAfterOnePass` or `searchFactorAfterTwoPass`. Part of KataGo
    /// `Search::runWholeSearch`.
    fn search_limits(&self) -> (i64, i64, f64) {
        let p = &self.params;
        let moves = &self.root_hist.move_history;
        let passed =
            |back: usize| moves.len() >= back && moves[moves.len() - back].loc == Loc::PASS;
        let mut factor = 1.0;
        if passed(1) {
            factor *= if passed(3) {
                p.search_factor_after_two_pass
            } else {
                p.search_factor_after_one_pass
            };
        }
        if factor == 1.0 {
            return (p.max_visits, p.max_playouts, p.max_time);
        }
        let cap = (1_i64 << 62) as f64;
        let scale = |n: i64| (n as f64 * factor).min(cap).ceil() as i64;
        (
            scale(p.max_visits),
            scale(p.max_playouts),
            p.max_time * factor,
        )
    }

    /// `capThreads` of KataGo `Search::runWholeSearch`: so that each thread has at least
    /// `minPlayoutsPerThread` playouts.
    fn cap_threads(&self, visits_left: i64, max_playouts: i64) -> i32 {
        let mut cap = 0x3fff_ffff_i32;
        if self.params.min_playouts_per_thread > 0.0 {
            let new_playouts = visits_left.min(max_playouts);
            let c = new_playouts as f64 / self.params.min_playouts_per_thread;
            if !c.is_nan() && c < f64::from(0x3fff_ffff_i32) {
                cap = (c.floor() as i32).max(1);
            }
        }
        cap
    }

    /// A thread at the root. KataGo `SearchThread::SearchThread`, seeded by `makeSeed`.
    fn new_thread(&self, thread_idx: i32) -> SearchThread {
        SearchThread {
            pla: self.root_pla,
            board: self.root_board.clone(),
            hist: self.root_hist.clone(),
            graph_hash: self.root_graph_hash,
            graph_path: HashSet::new(),
            should_count_playout: false,
            rand: Rand::from_seed(&self.rand_seed.replacen(
                "$searchThread$0$",
                &format!("$searchThread${thread_idx}$"),
                1,
            )),
            stats_buf: Vec::new(),
            upper_bound_visits_left: 1e30,
            old_nn_outputs_to_clean_up: Vec::new(),
        }
    }

    /// One search thread's loop. KataGo `searchLoop` in `Search::runWholeSearch`, without
    /// time controls.
    fn search_loop(&self, thread_idx: i32, shared: &SearchLoopShared) -> Result<(), EvalError> {
        let mut thread = self.new_thread(thread_idx);
        let mut num_playouts = shared.num_playouts_shared.load(Ordering::Relaxed);
        let result = loop {
            let time_used = if shared.has_max_time {
                shared.timer.elapsed().as_secs_f64()
            } else {
                0.0
            };
            let mut should_stop = num_playouts >= shared.max_playouts
                || num_playouts + shared.num_non_playout_visits >= shared.max_visits;
            // Time limits cannot stop the search before a little of it.
            if shared.has_max_time && num_playouts >= 2 && time_used >= shared.max_time {
                should_stop = true;
            }
            if self
                .stop
                .as_ref()
                .is_some_and(|s| s.load(Ordering::Acquire))
            {
                should_stop = true;
            }
            // But an explicit stop signal can stop the search before any of it.
            if should_stop || shared.should_stop_now.load(Ordering::Relaxed) {
                shared.should_stop_now.store(true, Ordering::Relaxed);
                break Ok(());
            }
            // KataGo means to do this 10 times a second, but does it every time, as here.
            if shared.has_max_time && thread_idx == 0 {
                shared.upper_bound_visits_left_due_to_time.store(
                    self.upper_bound_visits_left_due_to_time(
                        num_playouts + shared.num_non_playout_visits,
                        time_used,
                        shared.max_time,
                    ),
                    Ordering::Release,
                );
            }
            let mut upper_bound_visits_left = if shared.has_max_time {
                shared
                    .upper_bound_visits_left_due_to_time
                    .load(Ordering::Acquire)
            } else {
                1e30
            };
            upper_bound_visits_left =
                upper_bound_visits_left.min(shared.max_playouts as f64 - num_playouts as f64);
            upper_bound_visits_left = upper_bound_visits_left.min(
                shared.max_visits as f64
                    - num_playouts as f64
                    - shared.num_non_playout_visits as f64,
            );
            match self.run_single_playout(&mut thread, upper_bound_visits_left) {
                Ok(true) => {
                    num_playouts = shared.num_playouts_shared.fetch_add(1, Ordering::Relaxed) + 1;
                }
                // Let other threads run, so that this one more likely gets unstuck.
                Ok(false) => std::thread::yield_now(),
                Err(e) => break Err(e),
            }
        };
        self.transfer_old_nn_outputs(&mut thread);
        result
    }

    /// About how many more visits fit in `max_time`, or 1e30 if it is too early to say. KataGo
    /// `Search::computeUpperBoundVisitsLeftDueToTime`, with no time carried over from an
    /// earlier search.
    fn upper_bound_visits_left_due_to_time(
        &self,
        root_visits: i64,
        time_used: f64,
        max_time: f64,
    ) -> f64 {
        if root_visits <= 1 || time_used < MIN_SECONDS_TO_ESTIMATE_VISITS {
            return 1e30;
        }
        let proportion_of_time_left = (max_time - time_used) / time_used;
        (proportion_of_time_left * root_visits as f64 + f64::from(self.params.num_threads) - 1.0)
            .ceil()
    }

    /// KataGo `Search::runSinglePlayout`.
    fn run_single_playout(
        &self,
        thread: &mut SearchThread,
        upper_bound_visits_left: f64,
    ) -> Result<bool, EvalError> {
        thread.upper_bound_visits_left = upper_bound_visits_left;
        thread.should_count_playout = true;
        let root = self.root().expect("the search has begun");
        self.playout_descend(thread, root, true)?;
        thread.pla = self.root_pla;
        thread.board.clone_from(&self.root_board);
        thread.hist.clone_from(&self.root_hist);
        thread.graph_hash = self.root_graph_hash;
        thread.graph_path.clear();
        Ok(thread.should_count_playout)
    }

    /// Prepares the root. KataGo `Search::beginSearch` and `computeRootValues` for a search
    /// from an empty graph (the analysis engine sets the position for every query).
    fn begin_search(&mut self) -> Result<(), EvalError> {
        // KataGo `Search::applyVisitCapsForSearch`.
        if !self.params.visit_cap_is_valid() {
            return Err(EvalError(INVALID_VISIT_CAP.to_owned()));
        }
        self.clear_old_nn_outputs();
        let multi_stone_suicide = self.root_hist.suicide_legal_for_pass_alive();
        self.root_safe_area =
            self.root_board
                .calculate_area(false, false, false, multi_stone_suicide);
        let params = self.nn_input_params(self.root_pla, true, 0);
        let output = self.evaluator.evaluate(
            &self.root_board,
            &self.root_hist,
            self.root_pla,
            Some(&self.params.human_sl_profile),
            &params,
            true,
        )?;
        self.set_recent_score_center(f64::from(output.white_score_mean));
        if self.params.subtree_value_bias_factor != 0.0 && self.subtree_value_bias_table.is_none() {
            let shards =
                u32::try_from(self.params.subtree_value_bias_table_num_shards).unwrap_or(1);
            self.subtree_value_bias_table = Some(SubtreeValueBiasTable::new(shards));
        }
        (self.root_sym_dup_loc, self.root_symmetries) = if self.params.root_symmetry_pruning {
            mark_duplicate_move_locs(
                &self.root_board,
                &self.root_hist,
                self.avoid_move_until(self.root_pla),
            )
        } else {
            (vec![false; MAX_ARR_SIZE], vec![0])
        };
        self.root_sym_representative_loc = root_sym_representative_locs(
            &self.params,
            &self.root_board,
            &self.root_sym_dup_loc,
            &self.root_symmetries,
        );
        let mut dummy_thread = self.new_thread(-1);
        self.root_graph_hash = if self.params.use_graph_search {
            graph_hash_from_scratch(
                &self.root_hist,
                self.root_pla,
                self.rep_bound(),
                self.params.draw_equivalent_wins_for_white,
            )
        } else {
            Hash128::ZERO
        };
        // Every search starts from an empty graph: KataGo's analysis sets the position, which
        // clears the search, before each.
        self.clear_search();
        let force_non_terminal = self.root_hist.is_game_finished;
        let mutex_idx = self.create_mutex_idx_for_node(&mut dummy_thread);
        self.root_node = Some(Box::new(SearchNode::new(
            self.root_pla,
            force_non_terminal,
            mutex_idx,
            self.root_graph_hash,
        )));
        if let Some(table) = &mut self.subtree_value_bias_table {
            table.clear_unused_synchronous();
        }
        self.search_node_age += 1;
        Ok(())
    }

    /// KataGo `Search::createMutexIdxForNode`.
    fn create_mutex_idx_for_node(&self, thread: &mut SearchThread) -> u32 {
        thread.rand.next_u32() & (self.mutex_pool.get_num_mutexes() - 1)
    }

    /// KataGo `Search::clearOldNNOutputs`.
    fn clear_old_nn_outputs(&mut self) {
        let old = self
            .old_nn_outputs_to_clean_up
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        for p in old.0.drain(..) {
            // SAFETY: the search is borrowed mutably, so no thread reads these any more.
            unsafe { free_old_output(p) };
        }
    }

    /// KataGo `Search::transferOldNNOutputs`.
    fn transfer_old_nn_outputs(&self, thread: &mut SearchThread) {
        let mut old = self
            .old_nn_outputs_to_clean_up
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        old.0.append(&mut thread.old_nn_outputs_to_clean_up);
    }

    /// KataGo `graphSearchRepBound`.
    fn rep_bound(&self) -> usize {
        usize::try_from(self.params.graph_search_rep_bound).unwrap_or(0)
    }

    /// The evaluation settings for `pla` to move with `hist_len` moves in the history.
    /// KataGo `Search::computeRootNNEvaluation` and `initNodeNNOutput`.
    fn nn_input_params(&self, pla: Player, is_root: bool, hist_len: usize) -> MiscNNInputParams {
        let p = &self.params;
        let mut nn = MiscNNInputParams {
            draw_equivalent_wins_for_white: p.draw_equivalent_wins_for_white,
            conservative_pass_and_is_root: p.conservative_pass && is_root,
            enable_passing_hacks: p.enable_passing_hacks,
            nn_policy_temperature: p.nn_policy_temperature,
            avoid_myt_dagger_hack: p.avoid_myt_dagger_hack_pla == Some(pla),
            policy_optimism: if is_root {
                p.root_policy_optimism
            } else {
                p.policy_optimism
            },
            ..MiscNNInputParams::default()
        };
        if p.playout_doubling_advantage != 0.0 {
            // getPlayoutDoublingAdvantagePla: the analysis engine searches for the root player.
            let advantage_pla = p.playout_doubling_advantage_pla.unwrap_or(self.root_pla);
            nn.playout_doubling_advantage = if pla.opp() == advantage_pla {
                -p.playout_doubling_advantage
            } else {
                p.playout_doubling_advantage
            };
        }
        if p.ignore_all_history {
            nn.max_history = 0;
        } else if p.ignore_pre_root_history {
            let since_root = hist_len.saturating_sub(self.root_hist.move_history.len());
            nn.max_history = if is_root {
                0
            } else {
                i32::try_from(since_root).unwrap_or(i32::MAX)
            };
        }
        nn
    }

    /// KataGo `Search::computeRootValues`, the part that sets `recentScoreCenter`.
    fn set_recent_score_center(&mut self, expected_score: f64) {
        let p = &self.params;
        let mut center = expected_score * (1.0 - p.dynamic_score_center_zero_weight);
        let area = (self.root_board.x_size() * self.root_board.y_size()) as f64;
        let cap = area.sqrt() * p.dynamic_score_center_scale;
        if center > expected_score + cap {
            center = expected_score + cap;
        }
        if center < expected_score - cap {
            center = expected_score - cap;
        }
        self.recent_score_center = center;
    }
    /// One step of a playout at `node`, and below it. Returns whether the parent should count
    /// the playout. KataGo `Search::playoutDescend`.
    fn playout_descend(
        &self,
        thread: &mut SearchThread,
        node: &SearchNode,
        is_root: bool,
    ) -> Result<bool, EvalError> {
        // A finished game ends the playout, unless the node is forced non-terminal.
        if thread.hist.is_game_finished && !node.force_non_terminal {
            // Keeps this thread from running far ahead of the others stuck on the net.
            self.evaluator.wait_for_next_nn_eval_if_any();
            let v = self.terminal_value(&thread.hist);
            self.add_leaf_value(node, v, false);
            return Ok(true);
        }

        let mut node_state = node.state.load(Ordering::Acquire);
        if node_state == SearchNode::STATE_UNEVALUATED {
            // Always try to set a new output, so a slow evaluation elsewhere does not block.
            // Only the thread that first set it updates the state.
            if !self.init_node_nn_output(thread, node, is_root, false, false)? {
                thread.should_count_playout = false;
                return Ok(false);
            }
            if node
                .state
                .compare_exchange(
                    node_state,
                    SearchNode::STATE_EVALUATING,
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                )
                .is_err()
            {
                // Someone else got there first: give up on this playout.
                thread.should_count_playout = false;
                return Ok(false);
            }
            node.initialize_children();
            node.state
                .store(SearchNode::STATE_EXPANDED0, Ordering::SeqCst);
            return Ok(true);
        } else if node_state == SearchNode::STATE_EVALUATING {
            thread.should_count_playout = false;
            return Ok(false);
        }

        self.maybe_recompute_existing_nn_output(thread, node, is_root)?;

        let (child, sel) = loop {
            let sel = self.select_best_child_to_descend(thread, node, node_state, is_root);
            let best_child_move_loc = sel.best_child_move_loc;

            // The rare case of an illegal chosen move (a hash collision, or a transposition
            // with a different history): evaluate again and count the visit.
            if sel.best_child_idx.is_some()
                && !thread
                    .hist
                    .is_legal(&thread.board, best_child_move_loc, thread.pla)
            {
                self.init_node_nn_output(thread, node, is_root, true, true)?;
                return Ok(true);
            }

            let Some(best_child_idx) = sel.best_child_idx else {
                // Every move may be forbidden: count visits without expanding.
                self.add_current_nn_output_as_leaf_value(node, false);
                return Ok(true);
            };

            if best_child_idx >= sel.num_children_found {
                debug_assert_eq!(best_child_idx, sel.num_children_found);
                if !node.maybe_expand_children_capacity_for_new_child(
                    &mut node_state,
                    sel.num_children_found + 1,
                ) {
                    // Someone else is expanding: choose again.
                    std::thread::yield_now();
                    node_state = node.state.load(Ordering::Acquire);
                    continue;
                }
                let children = node.get_children_at(node_state);

                // Only testable before the move is made.
                let can_force_non_terminal_due_to_friendly_pass = best_child_move_loc == Loc::PASS
                    && thread
                        .hist
                        .should_suppress_end_game_from_friendly_pass(&thread.board, thread.pla);

                self.play(thread, best_child_move_loc);

                let force_non_terminal = best_child_move_loc == Loc::PASS
                    && thread.hist.is_game_finished
                    && ((self.params.conservative_pass && self.is_root_node(node))
                        || can_force_non_terminal_due_to_friendly_pass);
                let child = self.allocate_or_find_node(
                    thread,
                    thread.pla,
                    best_child_move_loc,
                    force_non_terminal,
                    thread.graph_hash,
                );
                child.virtual_losses.fetch_add(1, Ordering::Release);

                {
                    // Store the child and its move together.
                    let _lock = self
                        .mutex_pool
                        .get_mutex(node.mutex_idx)
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner);
                    let slot = children.get(best_child_idx);
                    if slot.get_if_allocated().is_null() {
                        // The move first, then the child with release, so that whoever reads
                        // the child sees the move.
                        slot.set_move_loc_relaxed(best_child_move_loc);
                        slot.store(ptr::from_ref(child).cast_mut());
                    } else {
                        // Someone got there first, and the move is already made: fail this
                        // playout. The table keeps the node for later.
                        child.virtual_losses.fetch_add(-1, Ordering::Release);
                        thread.should_count_playout = false;
                        return Ok(false);
                    }
                }

                if sel.count_edge_visit
                    && self.maybe_catch_up_edge_visits(
                        thread,
                        node,
                        child,
                        node_state,
                        best_child_idx,
                    )
                {
                    self.update_stats_after_playout(node, thread, is_root);
                    child.virtual_losses.fetch_add(-1, Ordering::Release);
                    return Ok(true);
                }
                break (child, sel);
            }

            // An existing child.
            let children = node.get_children_at(node_state);
            let child = self.node_at(children.get(best_child_idx).get_if_allocated());
            child.virtual_losses.fetch_add(1, Ordering::Release);

            if sel.count_edge_visit
                && self.maybe_catch_up_edge_visits(thread, node, child, node_state, best_child_idx)
            {
                self.update_stats_after_playout(node, thread, is_root);
                child.virtual_losses.fetch_add(-1, Ordering::Release);
                return Ok(true);
            }

            self.play(thread, best_child_move_loc);
            break (child, sel);
        };
        let best_child_idx = sel.best_child_idx.expect("a child was chosen");

        // In a cycle, count the edge visit and end the playout. Child visits at least edge
        // visits is then not an invariant.
        if !thread.graph_path.insert(ptr::from_ref(child)) {
            if sel.count_edge_visit {
                node.get_children_at(node_state)
                    .get(best_child_idx)
                    .add_edge_visits(1);
                self.update_stats_after_playout(node, thread, is_root);
            }
            child.virtual_losses.fetch_add(-1, Ordering::Release);
            return Ok(sel.count_edge_visit);
        }

        let result = self.playout_descend(thread, child, false);
        let should_update_child_ancestors = match result {
            Ok(b) => b && sel.count_edge_visit,
            Err(e) => {
                child.virtual_losses.fetch_add(-1, Ordering::Release);
                return Err(e);
            }
        };
        if should_update_child_ancestors {
            node_state = node.state.load(Ordering::Acquire);
            node.get_children_at(node_state)
                .get(best_child_idx)
                .add_edge_visits(1);
            self.update_stats_after_playout(node, thread, is_root);
        }
        child.virtual_losses.fetch_add(-1, Ordering::Release);
        Ok(should_update_child_ancestors)
    }

    /// The node behind a child pointer.
    ///
    /// # Panics
    ///
    /// `p` is null.
    pub(super) fn node_at(&self, p: *mut SearchNode) -> &SearchNode {
        assert!(!p.is_null(), "a child that was read as allocated");
        // SAFETY: child pointers point at nodes of the table, which frees them only when the
        // search is borrowed mutably.
        unsafe { &*p }
    }

    /// Adds a visit to the edge to a child that has more visits than the edge, instead of
    /// descending. KataGo `Search::maybeCatchUpEdgeVisits`.
    fn maybe_catch_up_edge_visits(
        &self,
        thread: &mut SearchThread,
        node: &SearchNode,
        child: &SearchNode,
        node_state: SearchNodeState,
        best_child_idx: usize,
    ) -> bool {
        let child_pointer = node.get_children_at(node_state).get(best_child_idx);
        let child_visits = child.stats.visits.load(Ordering::Acquire);
        let mut edge_visits = child_pointer.get_edge_visits();
        let leak = self.params.graph_search_catch_up_leak_prob;
        if leak > 0.0 && edge_visits < child_visits && thread.rand.next_bool(leak) {
            return false;
        }
        const NUM_TO_ADD: i64 = 1;
        loop {
            if edge_visits >= child_visits {
                return false;
            }
            let desired = edge_visits + NUM_TO_ADD;
            if child_pointer.compexweak_edge_visits(&mut edge_visits, desired) {
                return true;
            }
        }
    }

    /// Plays a move on the thread and updates its graph hash.
    fn play(&self, thread: &mut SearchThread, loc: Loc) {
        thread
            .hist
            .make_board_move_assume_legal(&mut thread.board, loc, thread.pla, false);
        thread.pla = thread.pla.opp();
        if self.params.use_graph_search {
            thread.graph_hash = graph_hash(
                thread.graph_hash,
                &thread.hist,
                thread.pla,
                self.rep_bound(),
                self.params.draw_equivalent_wins_for_white,
            );
        }
    }

    /// The value of a finished game. Part of KataGo `Search::playoutDescend`.
    fn terminal_value(&self, hist: &BoardHistory) -> LeafValue {
        let p = &self.params;
        let weight = if p.use_uncertainty && self.evaluator.supports_shortterm_error() {
            p.uncertainty_max_weight
        } else {
            1.0
        };
        if hist.is_no_result {
            return LeafValue {
                win_loss: 0.0,
                no_result: 1.0,
                score_mean: 0.0,
                score_mean_sq: 0.0,
                lead: 0.0,
                weight,
                is_terminal: true,
            };
        }
        let draw = p.draw_equivalent_wins_for_white;
        // KataGo ScoreValue::whiteWinsOfWinner, whiteScoreDrawAdjust and
        // whiteScoreMeanSqOfScoreGridded.
        let white_wins = match hist.winner {
            Some(Player::White) => 1.0,
            Some(Player::Black) => 0.0,
            None => draw,
        };
        let final_score = f64::from(hist.final_white_minus_black_score);
        let score_mean = final_score + f64::from(hist.white_komi_adjustment_for_draws(draw));
        let score_mean_sq = if final_score.fract() == 0.0 {
            let (lower, upper) = (final_score - 0.5, final_score + 0.5);
            lower * lower + (upper * upper - lower * lower) * draw
        } else {
            final_score * final_score
        };
        LeafValue {
            win_loss: 2.0 * white_wins - 1.0,
            no_result: 0.0,
            score_mean,
            score_mean_sq,
            lead: score_mean,
            weight,
            is_terminal: true,
        }
    }

    /// Evaluates a node and stores the evaluation; unless re-evaluating, adds it as the
    /// node's first visit. Returns whether this thread stored the first output. KataGo
    /// `Search::initNodeNNOutput`, without anti-mirror.
    fn init_node_nn_output(
        &self,
        thread: &mut SearchThread,
        node: &SearchNode,
        is_root: bool,
        skip_cache: bool,
        is_reinit: bool,
    ) -> Result<bool, EvalError> {
        let include_owner_map = is_root || self.always_include_owner_map;
        let params = self.nn_input_params(thread.pla, is_root, thread.hist.move_history.len());
        let mut result = self.evaluate_node(
            self.evaluator,
            thread,
            &params,
            include_owner_map,
            is_root,
            skip_cache,
        )?;
        let human_result = match self.human_evaluator {
            Some(human)
                if self.needs_human_output_in_tree()
                    || (is_root && self.needs_human_output_at_root()) =>
            {
                let human_params = self.params_for_human_evaluator(&params, human);
                Some(self.evaluate_node(
                    human,
                    thread,
                    &human_params,
                    include_owner_map,
                    is_root,
                    skip_cache,
                )?)
            }
            _ => None,
        };
        debug_assert!(result.noised_policy_probs.is_none());
        if let Some(noised) = self.maybe_add_policy_noise_and_temp(thread, is_root, &result) {
            result = noised;
        }

        node.node_age.store(self.search_node_age, Ordering::Release);
        // A re-evaluation adds no visits and leaves the stats to the next update.
        if is_reinit {
            if let Some(h) = human_result {
                node.store_human_output(Arc::new(h), &mut thread.old_nn_outputs_to_clean_up);
            }
            return Ok(
                node.store_nn_output(Arc::new(result), &mut thread.old_nn_outputs_to_clean_up)
            );
        }
        // The human output first, so that the main output's presence guarantees it.
        if let Some(h) = human_result {
            node.store_human_output_if_null(Arc::new(h));
        }
        let suc = node.store_nn_output_if_null(Arc::new(result));
        if suc {
            self.add_current_nn_output_as_leaf_value(node, true);
        }
        Ok(suc)
    }

    /// Evaluates the root again if it was evaluated with other settings than the root's, or
    /// adds the root's noise and temperature. KataGo `Search::maybeRecomputeExistingNNOutput`.
    fn maybe_recompute_existing_nn_output(
        &self,
        thread: &mut SearchThread,
        node: &SearchNode,
        is_root: bool,
    ) -> Result<bool, EvalError> {
        let mut recompute_happened = false;
        // Only the root ever needs it, and only if it is old.
        if is_root && node.node_age.load(Ordering::Acquire) != self.search_node_age {
            // The first thread here does it; others go on with the old output meanwhile.
            let old_age = node.node_age.swap(self.search_node_age, Ordering::AcqRel);
            if old_age < self.search_node_age {
                let nn_output = node.get_nn_output().expect("the root was evaluated");
                let p = &self.params;
                #[expect(clippy::float_cmp, reason = "KataGo compares exactly")]
                let optimism_differs = p.root_policy_optimism != p.policy_optimism;
                if nn_output.white_owner_map.is_none()
                    || (p.conservative_pass
                        && thread.hist.pass_would_end_game(&thread.board, thread.pla))
                    || p.root_num_symmetries_to_sample > 1
                    || optimism_differs
                    || (p.ignore_pre_root_history && !p.ignore_all_history)
                    || (node.get_human_output().is_none() && self.needs_human_output_at_root())
                {
                    self.init_node_nn_output(thread, node, is_root, false, true)?;
                    recompute_happened = true;
                } else if let Some(result) =
                    self.maybe_add_policy_noise_and_temp(thread, is_root, nn_output)
                {
                    node.store_nn_output(Arc::new(result), &mut thread.old_nn_outputs_to_clean_up);
                    recompute_happened = true;
                }
            }
        }
        Ok(recompute_happened)
    }

    /// One evaluation of the thread's position by `evaluator`: at the root, the mean over
    /// `rootNumSymmetriesToSample` symmetries if more than one. Part of KataGo
    /// `Search::initNodeNNOutput`.
    fn evaluate_node(
        &self,
        evaluator: &NNEvaluator,
        thread: &mut SearchThread,
        params: &MiscNNInputParams,
        include_owner_map: bool,
        is_root: bool,
        skip_cache: bool,
    ) -> Result<NNOutput, EvalError> {
        if is_root && self.params.root_num_symmetries_to_sample > 1 {
            return self.average_root_symmetries(evaluator, thread, params, include_owner_map);
        }
        let evaluate = if skip_cache {
            NNEvaluator::evaluate_skip_cache
        } else {
            NNEvaluator::evaluate
        };
        evaluate(
            evaluator,
            &thread.board,
            &thread.hist,
            thread.pla,
            Some(&self.params.human_sl_profile),
            params,
            include_owner_map,
        )
    }

    /// The mean of the root's evaluations in `rootNumSymmetriesToSample` symmetries drawn
    /// without replacement. KataGo `NNEvaluator::averageMultipleSymmetries`, which skips the
    /// cache for each symmetry.
    fn average_root_symmetries(
        &self,
        evaluator: &NNEvaluator,
        thread: &mut SearchThread,
        params: &MiscNNInputParams,
        include_owner_map: bool,
    ) -> Result<NNOutput, EvalError> {
        let mut symmetries: [i32; NUM_SYMMETRIES as usize] = std::array::from_fn(|i| i as i32);
        let count = usize::try_from(self.params.root_num_symmetries_to_sample).unwrap_or(1);
        let mut outputs = Vec::with_capacity(count);
        for i in 0..count {
            // KataGo `rand.nextInt(i, NUM_SYMMETRIES - 1)`.
            let span = u32::try_from(symmetries.len() - i).expect("at most 8");
            let j = i + thread.rand.next_u32_below(span) as usize;
            symmetries.swap(i, j);
            let mut sym_params = *params;
            sym_params.symmetry = symmetries[i];
            outputs.push(evaluator.evaluate_skip_cache(
                &thread.board,
                &thread.hist,
                thread.pla,
                Some(&self.params.human_sl_profile),
                &sym_params,
                include_owner_map,
            )?);
        }
        Ok(NNOutput::average(&outputs))
    }

    /// A copy of the output with the root's policy temperature and Dirichlet noise, or `None`
    /// if neither applies or it has them already. KataGo `Search::maybeAddPolicyNoiseAndTemp`
    /// without hint moves or `avoidMoveUntilRescaleRoot`.
    fn maybe_add_policy_noise_and_temp(
        &self,
        thread: &mut SearchThread,
        is_root: bool,
        old: &NNOutput,
    ) -> Option<NNOutput> {
        if !is_root {
            return None;
        }
        let p = &self.params;
        #[expect(clippy::float_cmp, reason = "KataGo tests for exactly 1")]
        let has_temperature =
            p.root_policy_temperature != 1.0 || p.root_policy_temperature_early != 1.0;
        if !p.root_noise_enabled && !has_temperature {
            return None;
        }
        if old.noised_policy_probs.is_some() {
            return None;
        }
        let mut new = old.clone();
        let mut probs = new.policy_probs.clone();
        if has_temperature {
            self.apply_root_temperature(&mut probs);
        }
        if p.root_noise_enabled {
            add_dirichlet_noise(
                p.root_dirichlet_noise_total_concentration,
                p.root_dirichlet_noise_weight,
                &mut thread.rand,
                &mut probs,
            );
        }
        new.noised_policy_probs = Some(probs);
        Some(new)
    }

    /// Raises the policy to the power of one over the root temperature. Part of KataGo
    /// `Search::maybeAddPolicyNoiseAndTemp`.
    fn apply_root_temperature(&self, probs: &mut [f32]) {
        let p = &self.params;
        let temperature = self.interpolate_early(
            p.chosen_move_temperature_halflife,
            p.root_policy_temperature_early,
            p.root_policy_temperature,
        );
        let max_value = probs.iter().map(|&x| f64::from(x)).fold(0.0, f64::max);
        let log_max = max_value.ln();
        let inv_temp = 1.0 / temperature;
        let mut sum = 0.0;
        for x in probs.iter_mut() {
            if *x > 0.0 {
                // Raises to the power and normalizes in a numerically stable way.
                let q = ((f64::from(*x).ln() - log_max) * inv_temp).exp() as f32;
                *x = q;
                sum += f64::from(q);
            }
        }
        for x in probs.iter_mut() {
            if *x >= 0.0 {
                *x = (f64::from(*x) / sum) as f32;
            }
        }
    }

    /// KataGo `Search::interpolateEarly`.
    fn interpolate_early(&self, halflife: f64, early_value: f64, value: f64) -> f64 {
        let raw_halflives = self.root_hist.current_turn_number() as f64 / halflife;
        let area = (self.root_board.x_size() * self.root_board.y_size()) as f64;
        let halflives = raw_halflives * 19.0 / area.sqrt();
        value + (early_value - value) * 0.5f64.powf(halflives)
    }

    /// The node reached by the move just played on the thread, made if new. KataGo
    /// `Search::allocateOrFindNode` without the eval cache or pattern bonus table.
    fn allocate_or_find_node(
        &self,
        thread: &mut SearchThread,
        next_pla: Player,
        best_child_move_loc: Loc,
        force_non_terminal: bool,
        graph_hash: Hash128,
    ) -> &SearchNode {
        let random_hash = |thread: &mut SearchThread| {
            let (h0, h1) = (thread.rand.next_u64(), thread.rand.next_u64());
            thread.board.pos_hash() ^ Hash128::new(h0, h1)
        };
        // The node's key in the table, to find transpositions.
        let mut child_hash = if self.params.use_graph_search {
            if force_non_terminal {
                graph_hash ^ FORCE_NON_TERMINAL_HASH
            } else {
                graph_hash
            }
        } else {
            random_hash(thread)
        };
        let node_table_idx = self.node_table.get_index(child_hash.hash0) as usize;
        let mut node_map = self.node_table.entries[node_table_idx]
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        loop {
            if let Some(&found) = node_map.get(&child_hash) {
                let found = self.node_at(found);
                // A transposition to a node of the other player: store this node under a
                // random hash instead.
                if found.next_pla != next_pla {
                    child_hash = random_hash(thread);
                    continue;
                }
                return found;
            }
            let mut child = SearchNode::new(
                next_pla,
                force_non_terminal,
                self.create_mutex_idx_for_node(thread),
                graph_hash,
            );
            // Set up under the mutex, before any other thread can find the node.
            if self.params.subtree_value_bias_factor != 0.0
                && let Some(table) = &self.subtree_value_bias_table
            {
                let moves = &thread.hist.move_history;
                if moves.len() >= 2 {
                    let prev_move_loc = moves[moves.len() - 2].loc;
                    if prev_move_loc != Loc::NULL && best_child_move_loc != Loc::PASS {
                        child.subtree_value_bias_table_entry = Some(table.get(
                            thread.pla.opp(),
                            prev_move_loc,
                            best_child_move_loc,
                            thread.hist.recent_board(1),
                        ));
                    }
                }
            }
            let child = Box::into_raw(Box::new(child));
            node_map.insert(child_hash, child);
            self.node_table
                .note_filled(u32::try_from(node_table_idx).expect("an index of a shard"));
            return self.node_at(child);
        }
    }

    /// KataGo `Search::getResultUtility`.
    pub(super) fn result_utility(&self, win_loss: f64, no_result: f64) -> f64 {
        win_loss * self.params.win_loss_utility_factor
            + no_result * self.params.no_result_utility_for_white
    }

    /// KataGo `Search::getUtilityFromNN`.
    pub(super) fn utility_from_nn(&self, nn: &NNOutput) -> f64 {
        self.result_utility(
            f64::from(nn.white_win_prob) - f64::from(nn.white_loss_prob),
            f64::from(nn.white_no_result_prob),
        ) + self.score_utility(
            f64::from(nn.white_score_mean),
            f64::from(nn.white_score_mean_sq),
        )
    }

    /// KataGo `Search::getScoreUtility`.
    pub(super) fn score_utility(&self, score_mean: f64, score_mean_sq: f64) -> f64 {
        let stdev = score_value::score_stdev(score_mean, score_mean_sq);
        let sqrt_area = self.root_board.sqrt_board_area();
        let static_value =
            score_value::expected_white_score_value(score_mean, stdev, 0.0, 2.0, sqrt_area);
        let dynamic_value = score_value::expected_white_score_value(
            score_mean,
            stdev,
            self.recent_score_center,
            self.params.dynamic_score_center_scale,
            sqrt_area,
        );
        static_value * self.params.static_score_utility_factor
            + dynamic_value * self.params.dynamic_score_utility_factor
    }

    /// KataGo `Search::getApproxScoreUtilityDerivative`.
    fn approx_score_utility_derivative(&self, score_mean: f64) -> f64 {
        let sqrt_area = self.root_board.sqrt_board_area();
        let static_d = score_value::white_d_score_value_d_score_smooth_no_draw_adjust(
            score_mean, 0.0, 2.0, sqrt_area,
        );
        let dynamic_d = score_value::white_d_score_value_d_score_smooth_no_draw_adjust(
            score_mean,
            self.recent_score_center,
            self.params.dynamic_score_center_scale,
            sqrt_area,
        );
        static_d * self.params.static_score_utility_factor
            + dynamic_d * self.params.dynamic_score_utility_factor
    }

    /// The weight of an evaluation, lower when the net is unsure. KataGo
    /// `Search::computeWeightFromNNOutput`.
    pub(super) fn weight_from_nn_output(&self, nn: &NNOutput) -> f64 {
        let p = &self.params;
        if !p.use_uncertainty || !self.evaluator.supports_shortterm_error() {
            return 1.0;
        }
        let score_mean = f64::from(nn.white_score_mean);
        let uncertainty_wl = p.win_loss_utility_factor * f64::from(nn.shortterm_winloss_error);
        let uncertainty_score =
            self.approx_score_utility_derivative(score_mean) * f64::from(nn.shortterm_score_error);
        let uncertainty = uncertainty_wl + uncertainty_score;
        #[expect(clippy::float_cmp, reason = "KataGo tests for these exact exponents")]
        let powered = if p.uncertainty_exponent == 1.0 {
            uncertainty
        } else if p.uncertainty_exponent == 0.5 {
            uncertainty.sqrt()
        } else {
            uncertainty.powf(p.uncertainty_exponent)
        };
        let baseline = p.uncertainty_coeff / p.uncertainty_max_weight;
        p.uncertainty_coeff / (powered + baseline)
    }

    /// KataGo `ReportedSearchValues::ReportedSearchValues`.
    pub(super) fn reported_values(&self, s: &NodeStats) -> ReportedSearchValues {
        let stdev = score_value::score_stdev(s.score_mean_avg, s.score_mean_sq_avg);
        let sqrt_area = self.root_board.sqrt_board_area();
        let mut win_loss = s.win_loss_value_avg.clamp(-1.0, 1.0);
        let mut no_result = s.no_result_value_avg.max(0.0);
        if no_result > 1.0 - win_loss.abs() {
            no_result = 1.0 - win_loss.abs();
        }
        win_loss = win_loss.clamp(-1.0, 1.0);
        ReportedSearchValues {
            win_value: (0.5 * (win_loss + (1.0 - no_result))).clamp(0.0, 1.0),
            loss_value: (0.5 * (-win_loss + (1.0 - no_result))).clamp(0.0, 1.0),
            no_result_value: no_result,
            static_score_value: score_value::expected_white_score_value(
                s.score_mean_avg,
                stdev,
                0.0,
                2.0,
                sqrt_area,
            ),
            dynamic_score_value: score_value::expected_white_score_value(
                s.score_mean_avg,
                stdev,
                self.recent_score_center,
                self.params.dynamic_score_center_scale,
                sqrt_area,
            ),
            expected_score: s.score_mean_avg,
            expected_score_stdev: stdev,
            lead: s.lead_avg,
            win_loss_value: win_loss,
            utility: s.utility_avg,
            weight: s.weight_sum,
            visits: s.visits,
        }
    }
}

/// KataGo `Search::resolveHistoryModes`: `auto` follows the model's preference.
fn resolve_history_modes(params: &SearchParams, evaluator: &NNEvaluator) -> BoardHistoryModes {
    BoardHistoryModes {
        always_compute_pass_alive_under_suicide_rules: params
            .always_compute_pass_alive_under_suicide_rules
            .unwrap_or_else(|| evaluator.prefer_pass_alive_under_suicide_rules()),
        exclude_territory_adjacent_to_atari: params
            .exclude_territory_adjacent_to_atari
            .unwrap_or_else(|| evaluator.prefer_exclude_territory_adjacent_to_atari()),
    }
}

/// KataGo `Global::roundStatic`.
pub(super) fn round_static(x: f64, inverse_scale: f64) -> f64 {
    (x * inverse_scale).round() / inverse_scale
}

/// Rounds to `precision` significant digits past the leading one. KataGo
/// `Global::roundDynamic`.
pub(super) fn round_dynamic(x: f64, precision: i32) -> f64 {
    let abs = x.abs();
    if abs <= 1e-60 {
        return x;
    }
    let order_of_magnitude = abs.log10().floor() as i32;
    let rounding_magnitude = order_of_magnitude - precision;
    if rounding_magnitude >= 0 {
        return x.round();
    }
    round_static(x, 10f64.powf(f64::from(-rounding_magnitude)))
}

/// The shares of the noise's total concentration for each legal move: half uniform, half
/// by how far the log of the policy (capped at 0.01) is above its mean. KataGo
/// `Search::computeDirichletAlphaDistribution`.
fn dirichlet_alpha_distribution(probs: &[f32]) -> Vec<f64> {
    let legal = probs.iter().filter(|&&p| p >= 0.0).count();
    assert!(
        legal > 0,
        "no move with nonnegative policy value - can't even pass?"
    );
    let mut alpha = vec![0.0; probs.len()];
    let mut log_sum = 0.0;
    for (a, &p) in alpha.iter_mut().zip(probs) {
        if p >= 0.0 {
            *a = (f64::from(p).min(0.01) + 1e-20).ln();
            log_sum += *a;
        }
    }
    #[expect(clippy::cast_precision_loss, reason = "at most the policy size")]
    let legal = legal as f64;
    let log_mean = log_sum / legal;
    let mut prop_sum = 0.0;
    for (a, &p) in alpha.iter_mut().zip(probs) {
        if p >= 0.0 {
            *a = (*a - log_mean).max(0.0);
            prop_sum += *a;
        }
    }
    let uniform = 1.0 / legal;
    for (a, &p) in alpha.iter_mut().zip(probs) {
        if p >= 0.0 {
            *a = if prop_sum <= 0.0 {
                uniform
            } else {
                0.5 * (*a / prop_sum + uniform)
            };
        }
    }
    alpha
}

/// Mixes a Dirichlet draw into the legal moves' policy. KataGo `Search::addDirichletNoise`.
fn add_dirichlet_noise(total_concentration: f64, weight: f64, rand: &mut Rand, probs: &mut [f32]) {
    let mut r = dirichlet_alpha_distribution(probs);
    let mut r_sum = 0.0;
    for (x, &p) in r.iter_mut().zip(probs.iter()) {
        if p >= 0.0 {
            *x = rand.next_gamma(*x * total_concentration);
            r_sum += *x;
        } else {
            *x = 0.0;
        }
    }
    for (p, x) in probs.iter_mut().zip(&r) {
        if *p >= 0.0 {
            *p = (x / r_sum * weight + f64::from(*p) * (1.0 - weight)) as f32;
        }
    }
}

impl Drop for Search<'_> {
    /// KataGo `Search::~Search`: `clearSearch`, and the threads end when dropped
    /// (`killThreads`).
    fn drop(&mut self) {
        self.clear_search();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_dynamic_keeps_nine_digits() {
        assert!((round_dynamic(0.474_446_237_123, 8) - 0.474_446_237).abs() < 1e-15);
        assert!((round_dynamic(10.812_132_94, 8) - 10.812_132_9).abs() < 1e-12);
        assert!((round_dynamic(8.040_832_654e-6, 8) - 8.040_832_65e-6).abs() < 1e-20);
        assert_eq!(round_dynamic(-1.0, 8), -1.0);
        assert_eq!(round_dynamic(0.0, 8), 0.0);
        assert_eq!(round_dynamic(1.234_567_891_234e9, 8), 1_234_567_891.0);
    }

    /// The b10c128 model on the CPU, for 9x9.
    fn evaluator_9x9() -> NNEvaluator {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let desc = crate::nn::desc::ModelDesc::load(
            &root.join("reference/model/kata1-b10c128-s1141046784-d204142634.txt.gz"),
        )
        .unwrap();
        NNEvaluator::new(
            &desc,
            9,
            9,
            crate::nn::backend::BackendKind::Cpu,
            crate::nn::compute::WeightPrecision::F32,
        )
        .unwrap()
    }

    /// The empty 9x9 board with `pla` to move.
    fn empty_9x9(pla: Player) -> (Board, BoardHistory) {
        let board = Board::new(9, 9).unwrap();
        let rules = crate::game::rules::Rules::parse("japanese").unwrap();
        let hist = BoardHistory::new(&board, pla, rules, 0, BoardHistoryModes::default());
        (board, hist)
    }

    fn params(num_threads: i32, max_visits: i64) -> SearchParams {
        SearchParams {
            num_threads,
            max_visits,
            ..SearchParams::default()
        }
    }

    #[test]
    fn a_kept_search_answers_as_a_new_one_after_the_position_is_set() {
        let evaluator = evaluator_9x9();
        let (board, black_first) = empty_9x9(Player::Black);
        let (_, white_first) = empty_9x9(Player::White);
        let answer = |search: &mut Search<'_>| {
            search.set_rand_seed("seed", 1);
            search.run().unwrap();
            search.analysis_json(AnalysisOptions::default()).unwrap()
        };
        let p = params(1, 12);
        let mut new = Search::new(
            p.clone(),
            &evaluator,
            Player::White,
            &board,
            &white_first,
            false,
        );
        let expected = answer(&mut new);
        // Another position, with other parameters, then the same as above.
        let other = params(1, 5);
        let mut kept = Search::new(
            other,
            &evaluator,
            Player::Black,
            &board,
            &black_first,
            false,
        );
        answer(&mut kept);
        kept.set_position(Player::White, &board, &white_first);
        kept.set_always_include_owner_map(false);
        kept.set_params(p);
        assert_eq!(answer(&mut kept), expected);
    }

    /// Without it the other threads would go on to the visits asked for, far more than a test
    /// can wait for.
    #[test]
    fn a_panic_on_one_thread_stops_the_others() {
        use crate::nn::faulty_net_tests::{Run, evaluator_9x9 as faulty_9x9};
        let (board, hist) = empty_9x9(Player::Black);
        let run = |evaluator: &NNEvaluator, reports: Option<DuringSearchReports<'_>>| {
            let p = params(3, 1 << 50);
            let mut search = Search::new(p, evaluator, Player::Black, &board, &hist, false);
            crate::panics::catch(|| search.run_with_reports(reports))
        };
        let on_a_search_thread = faulty_9x9(|run| match run {
            20 => Run::GivesNothing,
            _ => Run::Well,
        });
        assert!(run(&on_a_search_thread, None).is_err());
        let in_a_report = faulty_9x9(|_| Run::Well);
        let reports = DuringSearchReports {
            first_after: 0.001,
            period: 0.001,
            report: &mut |_| panic!("the report failed"),
        };
        assert!(run(&in_a_report, Some(reports)).is_err());
    }

    #[test]
    fn clearing_the_search_frees_the_nodes_and_keeps_the_threads() {
        let evaluator = evaluator_9x9();
        let (board, hist) = empty_9x9(Player::Black);
        let mut search = Search::new(
            params(3, 12),
            &evaluator,
            Player::Black,
            &board,
            &hist,
            false,
        );
        search.run().unwrap();
        assert_eq!(search.threads.num_spawned(), 2);
        let nodes = |search: &Search<'_>| -> usize {
            let shards = search.node_table.entries.iter();
            shards.map(|s| s.lock().unwrap().len()).sum()
        };
        assert!(nodes(&search) > 0);
        search.clear_search();
        assert!(search.root().is_none());
        assert_eq!(nodes(&search), 0);
        assert_eq!(search.root_visits(), 0);
        assert_eq!(search.threads.num_spawned(), 2);
        // And it searches again.
        search.run().unwrap();
        // Threads may each finish a playout past the cap.
        assert!(search.root_visits() >= 12);
    }

    /// Clearing a search of a few visits, which frees the nodes from the shards they were
    /// noted in, leaves no node in the table.
    #[test]
    fn clearing_a_short_search_empties_the_table() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let desc = crate::nn::desc::ModelDesc::load(
            &root.join("reference/model/kata1-b10c128-s1141046784-d204142634.txt.gz"),
        )
        .unwrap();
        let evaluator = NNEvaluator::new(
            &desc,
            9,
            9,
            crate::nn::backend::BackendKind::Cpu,
            crate::nn::compute::WeightPrecision::F32,
        )
        .unwrap();
        let params = SearchParams {
            max_visits: 20,
            ..SearchParams::default()
        };
        let board = Board::new(9, 9).unwrap();
        let hist = BoardHistory::new(
            &board,
            Player::Black,
            crate::game::rules::Rules::parse("japanese").unwrap(),
            0,
            BoardHistoryModes::default(),
        );
        let mut search = Search::new(params, &evaluator, Player::Black, &board, &hist, false);
        let nodes = |search: &Search<'_>| -> usize {
            let len = |shard: &Mutex<crate::search::searchnodetable::NodeMap>| {
                shard.lock().unwrap().len()
            };
            search.node_table.entries.iter().map(len).sum()
        };
        search.run().unwrap();
        assert!(nodes(&search) > 0);
        search.clear_search();
        assert_eq!(nodes(&search), 0);
        search.run().unwrap();
        assert_eq!(search.root_visits(), 20);
    }

    #[test]
    fn visits_left_are_estimated_from_the_time_used() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let desc = crate::nn::desc::ModelDesc::load(
            &root.join("reference/model/kata1-b10c128-s1141046784-d204142634.txt.gz"),
        )
        .unwrap();
        let evaluator = NNEvaluator::new(
            &desc,
            9,
            9,
            crate::nn::backend::BackendKind::Cpu,
            crate::nn::compute::WeightPrecision::F32,
        )
        .unwrap();
        let params = SearchParams {
            num_threads: 4,
            ..SearchParams::default()
        };
        let board = Board::new(9, 9).unwrap();
        let hist = BoardHistory::new(
            &board,
            Player::Black,
            crate::game::rules::Rules::parse("japanese").unwrap(),
            0,
            BoardHistoryModes::default(),
        );
        let search = Search::new(params, &evaluator, Player::Black, &board, &hist, false);
        // 100 visits in 0.5 of 2 seconds: 300 more, and those of the 3 other threads.
        assert_eq!(
            search.upper_bound_visits_left_due_to_time(100, 0.5, 2.0),
            303.0
        );
        // Too few visits, or too little time, to say.
        assert_eq!(
            search.upper_bound_visits_left_due_to_time(1, 0.5, 2.0),
            1e30
        );
        assert_eq!(
            search.upper_bound_visits_left_due_to_time(100, 0.09, 2.0),
            1e30
        );
    }
}
