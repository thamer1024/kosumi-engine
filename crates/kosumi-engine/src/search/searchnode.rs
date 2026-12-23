//! Nodes of the search graph, shared by the search threads. KataGo 1.18.1
//! `cpp/search/searchnode.h` and `searchnode.cpp`, translated as they are: atomics for KataGo's atomics, raw pointers for its pointers. A node and the arrays
//! of its children stay where they are until the search frees them (`SearchNodeTable`), as in
//! KataGo, so that threads may hold pointers to them without locks.

#![expect(
    dead_code,
    reason = "the literal port of the search is wired in step by step"
)]

use std::ptr;
use std::sync::atomic::{
    AtomicBool, AtomicI32, AtomicI64, AtomicPtr, AtomicU16, AtomicU32, AtomicU64, Ordering,
};
use std::sync::{Arc, OnceLock};

use super::searcher::NodeStats;
use super::subtree_value_bias::SubtreeValueBiasEntry;
use super::visitcap::VisitCapSnapshot;
use crate::core::hash::Hash128;
use crate::game::board::{Loc, Player};
use crate::nn::eval::NNOutput;

/// An `f64` that threads read and write at once, as C++'s `std::atomic<double>`.
#[derive(Debug, Default)]
pub(crate) struct AtomicF64(AtomicU64);

impl AtomicF64 {
    pub(crate) fn new(v: f64) -> Self {
        Self(AtomicU64::new(v.to_bits()))
    }

    pub(crate) fn load(&self, order: Ordering) -> f64 {
        f64::from_bits(self.0.load(order))
    }

    pub(crate) fn store(&self, v: f64, order: Ordering) {
        self.0.store(v.to_bits(), order);
    }
}

/// KataGo `NodeStatsAtomic`.
#[derive(Debug, Default)]
pub(crate) struct NodeStatsAtomic {
    pub visits: AtomicI64,
    pub win_loss_value_avg: AtomicF64,
    pub no_result_value_avg: AtomicF64,
    pub score_mean_avg: AtomicF64,
    pub score_mean_sq_avg: AtomicF64,
    pub lead_avg: AtomicF64,
    pub utility_avg: AtomicF64,
    pub utility_sq_avg: AtomicF64,
    pub weight_sum: AtomicF64,
    pub weight_sq_sum: AtomicF64,
}

impl NodeStatsAtomic {
    /// KataGo `NodeStatsAtomic::NodeStatsAtomic(const NodeStatsAtomic&)`.
    pub(crate) fn copy_of(other: &Self) -> Self {
        let a = Ordering::Acquire;
        Self {
            visits: AtomicI64::new(other.visits.load(a)),
            win_loss_value_avg: AtomicF64::new(other.win_loss_value_avg.load(a)),
            no_result_value_avg: AtomicF64::new(other.no_result_value_avg.load(a)),
            score_mean_avg: AtomicF64::new(other.score_mean_avg.load(a)),
            score_mean_sq_avg: AtomicF64::new(other.score_mean_sq_avg.load(a)),
            lead_avg: AtomicF64::new(other.lead_avg.load(a)),
            utility_avg: AtomicF64::new(other.utility_avg.load(a)),
            utility_sq_avg: AtomicF64::new(other.utility_sq_avg.load(a)),
            weight_sum: AtomicF64::new(other.weight_sum.load(a)),
            weight_sq_sum: AtomicF64::new(other.weight_sq_sum.load(a)),
        }
    }

    /// KataGo `NodeStatsAtomic::getChildWeight(int64_t edgeVisits)`.
    pub(crate) fn get_child_weight(&self, edge_visits: i64) -> f64 {
        NodeStats::child_weight(
            edge_visits,
            self.visits.load(Ordering::Acquire),
            self.weight_sum.load(Ordering::Acquire),
        )
    }

    /// KataGo `NodeStatsAtomic::getChildWeight(int64_t edgeVisits, int64_t childVisits)`.
    pub(crate) fn get_child_weight_with(&self, edge_visits: i64, child_visits: i64) -> f64 {
        NodeStats::child_weight(
            edge_visits,
            child_visits,
            self.weight_sum.load(Ordering::Acquire),
        )
    }

    /// KataGo `NodeStatsAtomic::getChildWeightSq(int64_t edgeVisits)`.
    pub(crate) fn get_child_weight_sq(&self, edge_visits: i64) -> f64 {
        NodeStats::child_weight_sq(
            edge_visits,
            self.visits.load(Ordering::Acquire),
            self.weight_sq_sum.load(Ordering::Acquire),
        )
    }

    /// KataGo `NodeStatsAtomic::getChildWeightSq(int64_t edgeVisits, int64_t childVisits)`.
    pub(crate) fn get_child_weight_sq_with(&self, edge_visits: i64, child_visits: i64) -> f64 {
        NodeStats::child_weight_sq(
            edge_visits,
            child_visits,
            self.weight_sq_sum.load(Ordering::Acquire),
        )
    }
}

impl NodeStats {
    /// KataGo `NodeStats::NodeStats(const NodeStatsAtomic&)`.
    pub(crate) fn from_atomic(other: &NodeStatsAtomic) -> Self {
        let a = Ordering::Acquire;
        Self {
            visits: other.visits.load(a),
            win_loss_value_avg: other.win_loss_value_avg.load(a),
            no_result_value_avg: other.no_result_value_avg.load(a),
            score_mean_avg: other.score_mean_avg.load(a),
            score_mean_sq_avg: other.score_mean_sq_avg.load(a),
            lead_avg: other.lead_avg.load(a),
            utility_avg: other.utility_avg.load(a),
            utility_sq_avg: other.utility_sq_avg.load(a),
            weight_sum: other.weight_sum.load(a),
            weight_sq_sum: other.weight_sq_sum.load(a),
        }
    }

    /// KataGo `NodeStats::childWeight`.
    #[expect(clippy::cast_precision_loss, reason = "as KataGo's (double) casts")]
    pub(crate) fn child_weight(edge_visits: i64, child_visits: i64, raw_child_weight: f64) -> f64 {
        raw_child_weight * (edge_visits as f64 / child_visits.max(1) as f64)
    }

    /// KataGo `NodeStats::childWeightSq`.
    #[expect(clippy::cast_precision_loss, reason = "as KataGo's (double) casts")]
    pub(crate) fn child_weight_sq(
        edge_visits: i64,
        child_visits: i64,
        raw_child_weight_sq: f64,
    ) -> f64 {
        let share = edge_visits as f64 / child_visits.max(1) as f64;
        raw_child_weight_sq * share * share
    }

    /// KataGo `NodeStats::getChildWeight`.
    pub(crate) fn get_child_weight(&self, edge_visits: i64) -> f64 {
        Self::child_weight(edge_visits, self.visits, self.weight_sum)
    }

    /// The square weight of a child reached `edge_visits` times, as
    /// [`NodeStatsAtomic::get_child_weight_sq`] on a snapshot.
    pub(crate) fn get_child_weight_sq(&self, edge_visits: i64) -> f64 {
        Self::child_weight_sq(edge_visits, self.visits, self.weight_sq_sum)
    }
}

/// KataGo `MoreNodeStats`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MoreNodeStats {
    pub stats: NodeStats,
    pub self_utility: f64,
    pub weight_adjusted: f64,
    pub prev_move_loc: Loc,
}

impl Default for MoreNodeStats {
    fn default() -> Self {
        Self {
            stats: NodeStats::default(),
            self_utility: 0.0,
            weight_adjusted: 0.0,
            prev_move_loc: Loc::NULL,
        }
    }
}

/// KataGo `SearchChildPointer`.
#[derive(Debug)]
pub(crate) struct SearchChildPointer {
    data: AtomicPtr<SearchNode>,
    edge_visits: AtomicI64,
    move_loc: AtomicU16,
}

impl Default for SearchChildPointer {
    fn default() -> Self {
        Self {
            data: AtomicPtr::new(ptr::null_mut()),
            edge_visits: AtomicI64::new(0),
            move_loc: AtomicU16::new(Loc::NULL.0),
        }
    }
}

impl SearchChildPointer {
    /// KataGo `SearchChildPointer::storeAll`.
    pub(crate) fn store_all(&self, other: &Self) {
        let d = other.data.load(Ordering::Acquire);
        let e = other.edge_visits.load(Ordering::Acquire);
        let m = other.move_loc.load(Ordering::Acquire);
        self.move_loc.store(m, Ordering::Release);
        self.edge_visits.store(e, Ordering::Release);
        self.data.store(d, Ordering::Release);
    }

    pub(crate) fn get_if_allocated(&self) -> *mut SearchNode {
        self.data.load(Ordering::Acquire)
    }

    pub(crate) fn get_if_allocated_relaxed(&self) -> *mut SearchNode {
        self.data.load(Ordering::Relaxed)
    }

    pub(crate) fn store(&self, node: *mut SearchNode) {
        self.data.store(node, Ordering::Release);
    }

    pub(crate) fn store_relaxed(&self, node: *mut SearchNode) {
        self.data.store(node, Ordering::Relaxed);
    }

    /// KataGo `SearchChildPointer::storeIfNull`.
    pub(crate) fn store_if_null(&self, node: *mut SearchNode) -> bool {
        self.data
            .compare_exchange(ptr::null_mut(), node, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    pub(crate) fn get_edge_visits(&self) -> i64 {
        self.edge_visits.load(Ordering::Acquire)
    }

    pub(crate) fn get_edge_visits_relaxed(&self) -> i64 {
        self.edge_visits.load(Ordering::Relaxed)
    }

    pub(crate) fn set_edge_visits(&self, x: i64) {
        self.edge_visits.store(x, Ordering::Release);
    }

    pub(crate) fn set_edge_visits_relaxed(&self, x: i64) {
        self.edge_visits.store(x, Ordering::Relaxed);
    }

    pub(crate) fn add_edge_visits(&self, delta: i64) {
        self.edge_visits.fetch_add(delta, Ordering::AcqRel);
    }

    /// KataGo `SearchChildPointer::compexweakEdgeVisits`: on failure, `expected` takes the
    /// value found.
    pub(crate) fn compexweak_edge_visits(&self, expected: &mut i64, desired: i64) -> bool {
        match self.edge_visits.compare_exchange_weak(
            *expected,
            desired,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => true,
            Err(found) => {
                *expected = found;
                false
            }
        }
    }

    pub(crate) fn get_move_loc(&self) -> Loc {
        Loc(self.move_loc.load(Ordering::Acquire))
    }

    pub(crate) fn get_move_loc_relaxed(&self) -> Loc {
        Loc(self.move_loc.load(Ordering::Relaxed))
    }

    pub(crate) fn set_move_loc(&self, loc: Loc) {
        self.move_loc.store(loc.0, Ordering::Release);
    }

    pub(crate) fn set_move_loc_relaxed(&self, loc: Loc) {
        self.move_loc.store(loc.0, Ordering::Relaxed);
    }
}

/// KataGo `SearchChildrenSizes`.
pub(crate) mod children_sizes {
    use crate::nn::inputs::MAX_NN_POLICY_SIZE;

    pub const SIZE0TOTAL: usize = 8;
    pub const SIZE1TOTAL: usize = 64;
    pub const SIZE2TOTAL: usize = MAX_NN_POLICY_SIZE;
    pub const SIZE0OVERFLOW: usize = SIZE0TOTAL;
    pub const SIZE1OVERFLOW: usize = SIZE1TOTAL - SIZE0TOTAL;
    pub const SIZE2OVERFLOW: usize = SIZE2TOTAL - SIZE1TOTAL;
}
use children_sizes::{
    SIZE0OVERFLOW, SIZE0TOTAL, SIZE1OVERFLOW, SIZE1TOTAL, SIZE2OVERFLOW, SIZE2TOTAL,
};

/// KataGo `SearchNodeState`.
pub(crate) type SearchNodeState = i32;

/// The children of a node as one array, for the state they were read at. KataGo
/// `SearchNodeChildrenReference` and `ConstSearchNodeChildrenReference`.
#[derive(Clone, Copy)]
pub(crate) struct ChildrenRef<'a> {
    pub snapshotted_state: SearchNodeState,
    pub node: &'a SearchNode,
}

impl<'a> ChildrenRef<'a> {
    /// KataGo `SearchNodeChildrenReference::operator[]`.
    ///
    /// # Panics
    ///
    /// The array for `i` is not allocated, which the state read rules out.
    pub(crate) fn get(&self, i: usize) -> &'a SearchChildPointer {
        let (arr, j) = if i < SIZE0TOTAL {
            (&self.node.children0, i)
        } else if i < SIZE1TOTAL {
            (&self.node.children1, i - SIZE0TOTAL)
        } else {
            (&self.node.children2, i - SIZE1TOTAL)
        };
        let base = arr.load(Ordering::Acquire);
        assert!(
            !base.is_null(),
            "children array read before it was allocated"
        );
        // SAFETY: `base` is an array that `SearchNode` allocated with the length of its level
        // and frees only when the node is dropped or collapsed, which no thread does while
        // others search; `j` is below that length by the branches above.
        unsafe { &*base.add(j) }
    }

    /// The allocated children in order, up to the first empty slot, with their slots: KataGo's
    /// `for(int i = 0; i<childrenCapacity; i++) { ... if(child == NULL) break; ... }`.
    pub(crate) fn iter(
        &self,
    ) -> impl Iterator<Item = (&'a SearchChildPointer, &'a SearchNode)> + 'a {
        let this = *self;
        (0..this.get_capacity())
            .map(move |i| this.get(i))
            .map_while(|slot| {
                let child = slot.get_if_allocated();
                // SAFETY: a child stored in a slot is a node of the search's table, freed only
                // with the search borrowed mutably, after every thread has stopped.
                (!child.is_null()).then(|| (slot, unsafe { &*child }))
            })
    }

    /// KataGo `SearchNodeChildrenReference::getCapacity`.
    pub(crate) fn get_capacity(&self) -> usize {
        get_children_capacity(self.snapshotted_state)
    }

    /// KataGo `SearchNodeChildrenReference::iterateAndCountChildren`.
    pub(crate) fn iterate_and_count_children(&self) -> usize {
        let (offset, capacity) = if self.snapshotted_state < SearchNode::STATE_EXPANDED0 {
            return 0;
        } else if self.snapshotted_state < SearchNode::STATE_EXPANDED1 {
            (0, SIZE0OVERFLOW)
        } else if self.snapshotted_state < SearchNode::STATE_EXPANDED2 {
            (SIZE0TOTAL, SIZE1OVERFLOW)
        } else {
            (SIZE1TOTAL, SIZE2OVERFLOW)
        };
        for i in 0..capacity {
            if self.get(offset + i).get_if_allocated().is_null() {
                return offset + i;
            }
        }
        offset + capacity
    }
}

/// KataGo `getChildrenCapacity` in `searchnode.cpp`.
fn get_children_capacity(state_value: SearchNodeState) -> usize {
    if state_value < SearchNode::STATE_EXPANDED0 {
        0
    } else if state_value < SearchNode::STATE_EXPANDED1 {
        SIZE0TOTAL
    } else if state_value < SearchNode::STATE_EXPANDED2 {
        SIZE1TOTAL
    } else {
        SIZE2TOTAL
    }
}

/// An array of `n` empty children, owned by a raw pointer as KataGo's `new SearchChildPointer[n]`.
fn new_children(n: usize) -> *mut SearchChildPointer {
    let array: Box<[SearchChildPointer]> = (0..n).map(|_| SearchChildPointer::default()).collect();
    Box::into_raw(array).cast()
}

/// Frees an array from [`new_children`] of `n` children, as KataGo's `delete[]`.
///
/// # Safety
///
/// `p` is null or came from `new_children(n)`, and no one uses it after.
unsafe fn delete_children(p: *mut SearchChildPointer, n: usize) {
    if !p.is_null() {
        // SAFETY: as the function's contract.
        drop(unsafe { Box::from_raw(ptr::slice_from_raw_parts_mut(p, n)) });
    }
}

/// KataGo `SearchNode`.
#[derive(Debug)]
pub(crate) struct SearchNode {
    /// KataGo `statsLock`, an `std::atomic_flag` the search spins on.
    pub stats_lock: AtomicBool,

    pub next_pla: Player,
    pub force_non_terminal: bool,
    /// For lookup into the mutex pool.
    pub mutex_idx: u32,

    pub state: AtomicI32,

    /// KataGo `std::atomic<std::shared_ptr<NNOutput>*>`: null until set; an old value stays
    /// valid until the search ends (`old_nn_outputs_to_clean_up`).
    pub nn_output: AtomicPtr<Arc<NNOutput>>,
    pub human_output: AtomicPtr<Arc<NNOutput>>,

    pub node_age: AtomicU32,

    children0: AtomicPtr<SearchChildPointer>,
    children1: AtomicPtr<SearchChildPointer>,
    children2: AtomicPtr<SearchChildPointer>,

    pub stats: NodeStatsAtomic,
    pub virtual_losses: AtomicI32,

    /// Set once, under the stats lock, when the node of a capped player reaches the visit cap.
    /// KataGo `visitCapSnapshot`.
    pub visit_cap_snapshot: OnceLock<VisitCapSnapshot>,

    /// Guarded by the entry's lock, as KataGo's.
    pub last_subtree_value_bias_delta_sum: std::cell::UnsafeCell<f64>,
    pub last_subtree_value_bias_weight: std::cell::UnsafeCell<f64>,
    /// Set when the node is made, constant after.
    pub subtree_value_bias_table_entry: Option<Arc<SubtreeValueBiasEntry>>,

    pub graph_hash: Hash128,

    pub dirty_counter: AtomicI32,
}

// SAFETY: every field that threads write at once is atomic, or (the subtree value bias sums)
// written only under the lock of their entry, as in KataGo.
unsafe impl Sync for SearchNode {}
// SAFETY: as for `Sync`; the raw pointers are owned by the node.
unsafe impl Send for SearchNode {}

impl SearchNode {
    pub const STATE_UNEVALUATED: SearchNodeState = 0;
    pub const STATE_EVALUATING: SearchNodeState = 1;
    pub const STATE_EXPANDED0: SearchNodeState = 2;
    pub const STATE_GROWING1: SearchNodeState = 3;
    pub const STATE_EXPANDED1: SearchNodeState = 4;
    pub const STATE_GROWING2: SearchNodeState = 5;
    pub const STATE_EXPANDED2: SearchNodeState = 6;

    /// KataGo `SearchNode::SearchNode(Player, bool, uint32_t, Hash128)`.
    pub(crate) fn new(
        pla: Player,
        force_non_terminal: bool,
        mutex_idx: u32,
        graph_hash: Hash128,
    ) -> Self {
        Self {
            stats_lock: AtomicBool::new(false),
            next_pla: pla,
            force_non_terminal,
            mutex_idx,
            state: AtomicI32::new(Self::STATE_UNEVALUATED),
            nn_output: AtomicPtr::new(ptr::null_mut()),
            human_output: AtomicPtr::new(ptr::null_mut()),
            node_age: AtomicU32::new(0),
            children0: AtomicPtr::new(ptr::null_mut()),
            children1: AtomicPtr::new(ptr::null_mut()),
            children2: AtomicPtr::new(ptr::null_mut()),
            stats: NodeStatsAtomic::default(),
            virtual_losses: AtomicI32::new(0),
            visit_cap_snapshot: OnceLock::new(),
            last_subtree_value_bias_delta_sum: std::cell::UnsafeCell::new(0.0),
            last_subtree_value_bias_weight: std::cell::UnsafeCell::new(0.0),
            subtree_value_bias_table_entry: None,
            graph_hash,
            dirty_counter: AtomicI32::new(0),
        }
    }

    /// KataGo `SearchNode::SearchNode(const SearchNode&, bool, bool)` with
    /// `copySubtreeValueBias` false (KataGo does not implement it true).
    pub(crate) fn copy_of(other: &Self, force_non_terminal: bool) -> Self {
        let a = Ordering::Acquire;
        let copy_output = |p: &AtomicPtr<Arc<NNOutput>>| {
            let v = p.load(a);
            if v.is_null() {
                ptr::null_mut()
            } else {
                // SAFETY: a non-null output pointer is a live `Box<Arc<NNOutput>>`.
                Box::into_raw(Box::new(Arc::clone(unsafe { &*v })))
            }
        };
        let copy_children = |p: &AtomicPtr<SearchChildPointer>, n: usize| {
            let v = p.load(a);
            if v.is_null() {
                return ptr::null_mut();
            }
            let new = new_children(n);
            for i in 0..n {
                // SAFETY: both arrays hold `n` children.
                unsafe { (*new.add(i)).store_all(&*v.add(i)) };
            }
            new
        };
        Self {
            stats_lock: AtomicBool::new(false),
            next_pla: other.next_pla,
            force_non_terminal,
            mutex_idx: other.mutex_idx,
            state: AtomicI32::new(other.state.load(a)),
            nn_output: AtomicPtr::new(copy_output(&other.nn_output)),
            human_output: AtomicPtr::new(copy_output(&other.human_output)),
            node_age: AtomicU32::new(other.node_age.load(a)),
            children0: AtomicPtr::new(copy_children(&other.children0, SIZE0OVERFLOW)),
            children1: AtomicPtr::new(copy_children(&other.children1, SIZE1OVERFLOW)),
            children2: AtomicPtr::new(copy_children(&other.children2, SIZE2OVERFLOW)),
            stats: NodeStatsAtomic::copy_of(&other.stats),
            virtual_losses: AtomicI32::new(other.virtual_losses.load(a)),
            visit_cap_snapshot: other.visit_cap_snapshot.clone(),
            last_subtree_value_bias_delta_sum: std::cell::UnsafeCell::new(0.0),
            last_subtree_value_bias_weight: std::cell::UnsafeCell::new(0.0),
            subtree_value_bias_table_entry: None,
            graph_hash: other.graph_hash,
            dirty_counter: AtomicI32::new(other.dirty_counter.load(a)),
        }
    }

    /// KataGo `SearchNode::getChildren()`.
    pub(crate) fn get_children(&self) -> ChildrenRef<'_> {
        ChildrenRef {
            snapshotted_state: self.state.load(Ordering::Acquire),
            node: self,
        }
    }

    /// KataGo `SearchNode::getChildren(SearchNodeState)`.
    pub(crate) fn get_children_at(&self, state_value: SearchNodeState) -> ChildrenRef<'_> {
        ChildrenRef {
            snapshotted_state: state_value,
            node: self,
        }
    }

    /// KataGo `SearchNode::maybeExpandChildrenCapacityForNewChild`.
    pub(crate) fn maybe_expand_children_capacity_for_new_child(
        &self,
        state_value: &mut SearchNodeState,
        num_children_full_plus_one: usize,
    ) -> bool {
        let capacity = get_children_capacity(*state_value);
        if capacity < num_children_full_plus_one {
            debug_assert_eq!(capacity, num_children_full_plus_one - 1);
            return self.try_expanding_children_capacity_assume_full(state_value);
        }
        true
    }

    /// KataGo `SearchNode::initializeChildren`.
    pub(crate) fn initialize_children(&self) {
        debug_assert!(self.children0.load(Ordering::Relaxed).is_null());
        self.children0
            .store(new_children(SIZE0OVERFLOW), Ordering::Release);
    }

    /// KataGo `SearchNode::tryExpandingChildrenCapacityAssumeFull`.
    fn try_expanding_children_capacity_assume_full(
        &self,
        state_value: &mut SearchNodeState,
    ) -> bool {
        let (expanded, growing, next, array, n) = if *state_value < Self::STATE_EXPANDED1 {
            (
                Self::STATE_EXPANDED0,
                Self::STATE_GROWING1,
                Self::STATE_EXPANDED1,
                &self.children1,
                SIZE1OVERFLOW,
            )
        } else if *state_value < Self::STATE_EXPANDED2 {
            (
                Self::STATE_EXPANDED1,
                Self::STATE_GROWING2,
                Self::STATE_EXPANDED2,
                &self.children2,
                SIZE2OVERFLOW,
            )
        } else {
            unreachable!("children grown past their last level");
        };
        if *state_value == growing {
            return false;
        }
        debug_assert_eq!(*state_value, expanded);
        if let Err(found) =
            self.state
                .compare_exchange(*state_value, growing, Ordering::AcqRel, Ordering::Acquire)
        {
            *state_value = found;
            return false;
        }
        *state_value = growing;
        debug_assert!(array.load(Ordering::Relaxed).is_null());
        array.store(new_children(n), Ordering::Release);
        self.state.store(next, Ordering::Release);
        *state_value = next;
        true
    }

    /// KataGo `SearchNode::collapseChildrenCapacity`. Not thread-safe.
    pub(crate) fn collapse_children_capacity(&self, num_good_children: usize) {
        let mut state_value = self.state.load(Ordering::Acquire);
        if num_good_children <= SIZE1TOTAL && state_value > Self::STATE_EXPANDED1 {
            debug_assert_eq!(state_value, Self::STATE_EXPANDED2);
            let p = self.children2.swap(ptr::null_mut(), Ordering::AcqRel);
            // SAFETY: `children2` came from `new_children(SIZE2OVERFLOW)`; KataGo calls this
            // only with no other thread in the search, and its slots are empty.
            unsafe { delete_children(p, SIZE2OVERFLOW) };
            state_value = Self::STATE_EXPANDED1;
            self.state.store(state_value, Ordering::Release);
        }
        if num_good_children <= SIZE0TOTAL && state_value > Self::STATE_EXPANDED0 {
            debug_assert_eq!(state_value, Self::STATE_EXPANDED1);
            let p = self.children1.swap(ptr::null_mut(), Ordering::AcqRel);
            // SAFETY: as above, for `children1`.
            unsafe { delete_children(p, SIZE1OVERFLOW) };
            state_value = Self::STATE_EXPANDED0;
            self.state.store(state_value, Ordering::Release);
        }
    }

    /// KataGo `SearchNode::getNNOutput`.
    pub(crate) fn get_nn_output(&self) -> Option<&NNOutput> {
        let p = self.nn_output.load(Ordering::Acquire);
        // SAFETY: a non-null output pointer is a live `Box<Arc<NNOutput>>`, kept alive until
        // the search ends even if replaced (`store_nn_output`).
        (!p.is_null()).then(|| unsafe { (*p).as_ref() })
    }

    /// KataGo `SearchNode::getHumanOutput`.
    pub(crate) fn get_human_output(&self) -> Option<&NNOutput> {
        let p = self.human_output.load(Ordering::Acquire);
        // SAFETY: as `get_nn_output`.
        (!p.is_null()).then(|| unsafe { (*p).as_ref() })
    }

    /// KataGo `SearchNode::storeNNOutput`: always replaces the output; the old one goes to
    /// `to_clean_up` so that readers holding it stay valid. Returns whether there was none.
    pub(crate) fn store_nn_output(
        &self,
        new_output: Arc<NNOutput>,
        to_clean_up: &mut Vec<*mut Arc<NNOutput>>,
    ) -> bool {
        store_output(&self.nn_output, new_output, to_clean_up)
    }

    /// KataGo `SearchNode::storeHumanOutput`.
    pub(crate) fn store_human_output(
        &self,
        new_output: Arc<NNOutput>,
        to_clean_up: &mut Vec<*mut Arc<NNOutput>>,
    ) -> bool {
        store_output(&self.human_output, new_output, to_clean_up)
    }

    /// KataGo `SearchNode::storeNNOutputIfNull`.
    pub(crate) fn store_nn_output_if_null(&self, new_output: Arc<NNOutput>) -> bool {
        store_output_if_null(&self.nn_output, new_output)
    }

    /// KataGo `SearchNode::storeHumanOutputIfNull`.
    pub(crate) fn store_human_output_if_null(&self, new_output: Arc<NNOutput>) -> bool {
        store_output_if_null(&self.human_output, new_output)
    }
}

fn store_output(
    slot: &AtomicPtr<Arc<NNOutput>>,
    new_output: Arc<NNOutput>,
    to_clean_up: &mut Vec<*mut Arc<NNOutput>>,
) -> bool {
    let old = slot.swap(Box::into_raw(Box::new(new_output)), Ordering::AcqRel);
    if old.is_null() {
        return true;
    }
    to_clean_up.push(old);
    false
}

fn store_output_if_null(slot: &AtomicPtr<Arc<NNOutput>>, new_output: Arc<NNOutput>) -> bool {
    let new = Box::into_raw(Box::new(new_output));
    match slot.compare_exchange(ptr::null_mut(), new, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => true,
        Err(_) => {
            // SAFETY: `new` was not stored, so it is still ours.
            drop(unsafe { Box::from_raw(new) });
            false
        }
    }
}

/// Frees an output that [`SearchNode::store_nn_output`] put aside. KataGo deletes them when
/// the search is cleared or begins anew.
///
/// # Safety
///
/// `p` came from `store_nn_output`'s `to_clean_up` and no thread still reads it.
pub(crate) unsafe fn free_old_output(p: *mut Arc<NNOutput>) {
    // SAFETY: as the function's contract.
    drop(unsafe { Box::from_raw(p) });
}

impl Drop for SearchNode {
    /// KataGo `SearchNode::~SearchNode`: the children arrays and outputs (not the children,
    /// which the node table owns).
    fn drop(&mut self) {
        // SAFETY: the node owns these arrays and outputs, and `&mut self` means no one else
        // reads them.
        unsafe {
            delete_children(*self.children0.get_mut(), SIZE0OVERFLOW);
            delete_children(*self.children1.get_mut(), SIZE1OVERFLOW);
            delete_children(*self.children2.get_mut(), SIZE2OVERFLOW);
            for p in [*self.nn_output.get_mut(), *self.human_output.get_mut()] {
                if !p.is_null() {
                    drop(Box::from_raw(p));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_edge_keeps_its_childs_effective_sample_size() {
        let stats = NodeStats {
            visits: 8,
            weight_sum: 8.0,
            weight_sq_sum: 16.0,
            ..NodeStats::default()
        };
        // Half of the visits: half of the weight and a quarter of the squares.
        assert_eq!(stats.get_child_weight(4), 4.0);
        assert_eq!(stats.get_child_weight_sq(4), 4.0);
        let ess = |w: f64, sq: f64| w * w / sq;
        assert_eq!(
            ess(stats.get_child_weight(4), stats.get_child_weight_sq(4)),
            ess(stats.weight_sum, stats.weight_sq_sum)
        );
    }

    #[test]
    fn children_grow_through_the_three_arrays() {
        let node = SearchNode::new(Player::Black, false, 0, Hash128::default());
        node.initialize_children();
        node.state
            .store(SearchNode::STATE_EXPANDED0, Ordering::Release);
        let mut dummies: Vec<Box<SearchNode>> = Vec::new();
        for n in 0..SIZE2TOTAL.min(100) {
            let mut state = node.state.load(Ordering::Acquire);
            assert!(node.maybe_expand_children_capacity_for_new_child(&mut state, n + 1));
            let children = node.get_children_at(state);
            assert_eq!(children.iterate_and_count_children(), n);
            dummies.push(Box::new(SearchNode::new(
                Player::White,
                false,
                0,
                Hash128::default(),
            )));
            let child: *mut SearchNode = &raw mut **dummies.last_mut().unwrap();
            assert!(children.get(n).store_if_null(child));
            assert!(!children.get(n).store_if_null(child));
        }
        assert_eq!(
            node.state.load(Ordering::Acquire),
            SearchNode::STATE_EXPANDED2
        );
        assert_eq!(node.get_children().iterate_and_count_children(), 100);
    }

    fn output() -> Arc<NNOutput> {
        Arc::new(NNOutput {
            nn_x_len: 1,
            nn_y_len: 1,
            policy_probs: vec![1.0, 0.0],
            white_win_prob: 0.5,
            white_loss_prob: 0.5,
            white_no_result_prob: 0.0,
            white_score_mean: 0.0,
            white_score_mean_sq: 0.0,
            white_lead: 0.0,
            var_time_left: -1.0,
            shortterm_winloss_error: -1.0,
            shortterm_score_error: -1.0,
            white_owner_map: None,
            policy_optimism_used: 0.0,
            noised_policy_probs: None,
        })
    }

    #[test]
    fn a_replaced_output_is_kept_for_clean_up() {
        let node = SearchNode::new(Player::Black, false, 0, Hash128::default());
        assert!(node.get_nn_output().is_none());
        let mut old = Vec::new();
        assert!(node.store_nn_output(output(), &mut old));
        assert!(!node.store_nn_output_if_null(output()));
        assert!(!node.store_nn_output(output(), &mut old));
        assert_eq!(old.len(), 1);
        for p in old {
            // SAFETY: no one else reads it.
            unsafe { free_old_output(p) };
        }
    }
}
