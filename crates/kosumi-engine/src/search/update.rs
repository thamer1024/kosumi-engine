//! Updating a node's values from its children and its own evaluation.
//! KataGo 1.18.1 `cpp/search/searchupdatehelpers.cpp`.

use std::sync::OnceLock;
use std::sync::atomic::Ordering;

use super::distribution_table::DistributionTable;
use super::searcher::{NodeStats, Search, SearchThread};
use super::searchnode::{AtomicF64, MoreNodeStats, SearchNode};
use super::visitcap::VisitCapSnapshot;
use crate::core::fancymath::{tdist_cdf, tdist_pdf};
use crate::game::board::{Loc, Player};
use crate::nn::eval::NNOutput;

/// Degrees of freedom of the t distribution that weights children by their values. KataGo
/// `VALUE_WEIGHT_DEGREES_OF_FREEDOM` in `search.cpp`.
const VALUE_WEIGHT_DEGREES_OF_FREEDOM: f64 = 3.0;

/// The t distribution table. KataGo `Search::valueWeightDistribution`.
fn value_weight_distribution() -> &'static DistributionTable {
    static TABLE: OnceLock<DistributionTable> = OnceLock::new();
    TABLE.get_or_init(|| {
        DistributionTable::new(
            |z| tdist_pdf(z, VALUE_WEIGHT_DEGREES_OF_FREEDOM),
            |z| tdist_cdf(z, VALUE_WEIGHT_DEGREES_OF_FREEDOM),
            -50.0,
            50.0,
            2000,
        )
    })
}

/// One evaluation to add to a node. The arguments of KataGo `Search::addLeafValue`.
#[derive(Debug, Clone, Copy)]
pub(super) struct LeafValue {
    pub win_loss: f64,
    pub no_result: f64,
    pub score_mean: f64,
    pub score_mean_sq: f64,
    pub lead: f64,
    pub weight: f64,
    pub is_terminal: bool,
}

/// Weighted sums of the values a node averages.
#[derive(Debug, Clone, Copy, Default)]
struct ValueSums {
    win_loss: f64,
    no_result: f64,
    score_mean: f64,
    score_mean_sq: f64,
    lead: f64,
    utility: f64,
    utility_sq: f64,
    weight_sq: f64,
    weight: f64,
}

impl Search<'_> {
    /// The value of an evaluation as a leaf, for white. KataGo `addCurrentNNOutputAsLeafValue`'s
    /// reading of the `NNOutput`, without the eval cache.
    pub(super) fn leaf_value_of(&self, nn: &NNOutput) -> LeafValue {
        LeafValue {
            win_loss: f64::from(nn.white_win_prob) - f64::from(nn.white_loss_prob),
            no_result: f64::from(nn.white_no_result_prob),
            score_mean: f64::from(nn.white_score_mean),
            score_mean_sq: f64::from(nn.white_score_mean_sq),
            lead: f64::from(nn.white_lead),
            weight: self.weight_from_nn_output(nn),
            is_terminal: false,
        }
    }

    /// Runs `f` with the node's `statsLock` held. KataGo's
    /// `while(node.statsLock.test_and_set(std::memory_order_acquire));` ...
    /// `node.statsLock.clear(std::memory_order_release);`.
    fn with_stats_lock<R>(node: &SearchNode, f: impl FnOnce() -> R) -> R {
        while node.stats_lock.swap(true, Ordering::Acquire) {
            std::hint::spin_loop();
        }
        let r = f();
        node.stats_lock.store(false, Ordering::Release);
        r
    }

    /// Adds one evaluation to a node. KataGo `Search::addLeafValue`, without a pattern bonus
    /// table (KataGo has one only with `avoidRepeatedPatternUtility`).
    pub(super) fn add_leaf_value(
        &self,
        node: &SearchNode,
        v: LeafValue,
        assume_no_existing_weight: bool,
    ) {
        let mut utility = self.result_utility(v.win_loss, v.no_result)
            + self.score_utility(v.score_mean, v.score_mean_sq);
        if self.params.subtree_value_bias_factor != 0.0
            && !v.is_terminal
            && let Some(entry) = &node.subtree_value_bias_table_entry
        {
            let e = entry.with_lock(|e| *e);
            let bias_factor = self.params.subtree_value_bias_factor;
            if e.weight_sum > 0.001 {
                utility += bias_factor * e.delta_utility_sum / e.weight_sum;
            }
        }
        let utility_sq = utility * utility;
        let weight_sq = v.weight * v.weight;
        let s = &node.stats;
        let r = Ordering::Release;
        let rx = Ordering::Relaxed;
        if assume_no_existing_weight {
            Self::with_stats_lock(node, || {
                s.win_loss_value_avg.store(v.win_loss, r);
                s.no_result_value_avg.store(v.no_result, r);
                s.score_mean_avg.store(v.score_mean, r);
                s.score_mean_sq_avg.store(v.score_mean_sq, r);
                s.lead_avg.store(v.lead, r);
                s.utility_avg.store(utility, r);
                s.utility_sq_avg.store(utility_sq, r);
                s.weight_sq_sum.store(weight_sq, r);
                s.weight_sum.store(v.weight, r);
                s.visits.fetch_add(1, r);
            });
            // A visit already there means a bad transposition to a terminal node, which
            // KataGo only logs.
            return;
        }
        Self::with_stats_lock(node, || {
            let old_weight_sum = s.weight_sum.load(rx);
            let new_weight_sum = old_weight_sum + v.weight;
            let mix = |avg: &AtomicF64, x: f64| {
                avg.store(
                    (avg.load(rx) * old_weight_sum + x * v.weight) / new_weight_sum,
                    r,
                );
            };
            mix(&s.win_loss_value_avg, v.win_loss);
            mix(&s.no_result_value_avg, v.no_result);
            mix(&s.score_mean_avg, v.score_mean);
            mix(&s.score_mean_sq_avg, v.score_mean_sq);
            mix(&s.lead_avg, v.lead);
            mix(&s.utility_avg, utility);
            mix(&s.utility_sq_avg, utility_sq);
            s.weight_sq_sum
                .store(s.weight_sq_sum.load(rx) + weight_sq, r);
            s.weight_sum.store(new_weight_sum, r);
            s.visits.fetch_add(1, r);
        });
    }

    /// Adds the node's own evaluation again. KataGo `Search::addCurrentNNOutputAsLeafValue`,
    /// without the eval cache.
    pub(super) fn add_current_nn_output_as_leaf_value(
        &self,
        node: &SearchNode,
        assume_no_existing_weight: bool,
    ) {
        let nn = node.get_nn_output().expect("node was evaluated");
        let v = self.leaf_value_of(nn);
        self.add_leaf_value(node, v, assume_no_existing_weight);
    }

    /// Recomputes a node's values after a playout through it; when other threads finish
    /// playouts meanwhile, one thread adds them all. KataGo `Search::updateStatsAfterPlayout`.
    pub(super) fn update_stats_after_playout(
        &self,
        node: &SearchNode,
        thread: &mut SearchThread,
        is_root: bool,
    ) {
        // The thread that takes a 0 does the work.
        let mut old_dirty_counter = node.dirty_counter.fetch_add(1, Ordering::AcqRel);
        debug_assert!(old_dirty_counter >= 0);
        if old_dirty_counter > 0 {
            return;
        }
        let mut num_visits_completed = 1;
        loop {
            self.recompute_node_stats(node, thread, i64::from(num_visits_completed), is_root);
            old_dirty_counter = node
                .dirty_counter
                .fetch_add(-num_visits_completed, Ordering::AcqRel);
            let new_dirty_counter = old_dirty_counter - num_visits_completed;
            // Others added visits meanwhile: add theirs too.
            if new_dirty_counter <= 0 {
                debug_assert_eq!(new_dirty_counter, 0);
                break;
            }
            num_visits_completed = new_dirty_counter;
        }
    }

    /// Recomputes a node's values from its children and its own evaluation, and adds
    /// `num_visits_to_add` visits. KataGo `Search::recomputeNodeStats`, without the eval
    /// cache, the pattern bonus or anti-mirror.
    pub(super) fn recompute_node_stats(
        &self,
        node: &SearchNode,
        thread: &mut SearchThread,
        num_visits_to_add: i64,
        is_root: bool,
    ) {
        let stats_buf = &mut thread.stats_buf;
        stats_buf.clear();
        let mut orig_total_child_weight = 0.0;
        for (child_pointer, child) in node.get_children().iter() {
            let move_loc = child_pointer.get_move_loc_relaxed();
            let edge_visits = child_pointer.get_edge_visits();
            let stats = NodeStats::from_atomic(&child.stats);
            if stats.visits <= 0 || stats.weight_sum <= 0.0 || edge_visits <= 0 {
                continue;
            }
            let child_utility = stats.utility_avg;
            let weight_adjusted = stats.get_child_weight(edge_visits);
            stats_buf.push(MoreNodeStats {
                stats,
                self_utility: if node.next_pla == Player::White {
                    child_utility
                } else {
                    -child_utility
                },
                weight_adjusted,
                prev_move_loc: move_loc,
            });
            orig_total_child_weight += weight_adjusted;
        }
        let new_snapshot = self.visit_cap_snapshot_at_cap(
            node,
            stats_buf,
            orig_total_child_weight,
            num_visits_to_add,
        );
        let buf = stats_buf.as_mut_slice();
        let mut current_total = orig_total_child_weight;
        let nn = node.get_nn_output().expect("node was evaluated");
        if self.params.use_noise_pruning && !buf.is_empty() {
            let policy = nn.get_policy_probs_maybe_noised();
            let policy_buf: Vec<f64> = buf
                .iter()
                .map(|s| f64::from(policy[self.pos(s.prev_move_loc)]).max(1e-30))
                .collect();
            current_total = self.prune_noise_weight(buf, current_total, &policy_buf);
        }
        let (mut subtract, mut prune) = (0.0, 0.0);
        if is_root && self.params.root_noise_enabled && !self.params.use_noise_pruning {
            let max_child_weight = buf.iter().map(|s| s.weight_adjusted).fold(0.0, f64::max);
            subtract = self
                .params
                .chosen_move_subtract
                .min(max_child_weight / 64.0);
            prune = self.params.chosen_move_prune.min(max_child_weight / 64.0);
        }
        self.downweight_bad_children_and_normalize_weight(
            buf,
            current_total,
            current_total,
            subtract,
            prune,
        );

        let mut sums = ValueSums {
            weight: current_total,
            ..ValueSums::default()
        };
        for s in buf.iter() {
            let w = s.weight_adjusted;
            let scaling = w / s.stats.weight_sum;
            sums.win_loss += w * s.stats.win_loss_value_avg;
            sums.no_result += w * s.stats.no_result_value_avg;
            sums.score_mean += w * s.stats.score_mean_avg;
            sums.score_mean_sq += w * s.stats.score_mean_sq_avg;
            sums.lead += w * s.stats.lead_avg;
            sums.utility += w * s.stats.utility_avg;
            sums.utility_sq += w * s.stats.utility_sq_avg;
            sums.weight_sq += scaling * scaling * s.stats.weight_sq_sum;
        }
        self.add_own_evaluation(node, nn, &mut sums, current_total, orig_total_child_weight);

        let w = sums.weight;
        // KataGo adds the pattern bonus here, and with it the difference to the square
        // average; without a pattern bonus table both are no-ops.
        let s = &node.stats;
        let r = Ordering::Release;
        Self::with_stats_lock(node, || {
            s.win_loss_value_avg.store(sums.win_loss / w, r);
            s.no_result_value_avg.store(sums.no_result / w, r);
            s.score_mean_avg.store(sums.score_mean / w, r);
            s.score_mean_sq_avg.store(sums.score_mean_sq / w, r);
            s.lead_avg.store(sums.lead / w, r);
            s.utility_avg.store(sums.utility / w, r);
            s.utility_sq_avg.store(sums.utility_sq / w, r);
            s.weight_sq_sum.store(sums.weight_sq, r);
            s.weight_sum.store(w, r);
            s.visits.fetch_add(num_visits_to_add, r);
            if let Some(snapshot) = new_snapshot {
                // The updates of a node are serialized, so it is not set yet.
                let _ = node.visit_cap_snapshot.set(snapshot);
            }
        });
    }

    /// The snapshot to take if adding `num_visits_to_add` visits brings a node of the capped
    /// player to its cap, from the children's weights before noise pruning and downweighting.
    /// Part of KataGo `Search::recomputeNodeStats`.
    fn visit_cap_snapshot_at_cap(
        &self,
        node: &SearchNode,
        buf: &[MoreNodeStats],
        total_child_weight: f64,
        num_visits_to_add: i64,
    ) -> Option<VisitCapSnapshot> {
        let visit_cap = self.visit_cap(node.next_pla)?;
        if buf.is_empty()
            || node.visit_cap_snapshot.get().is_some()
            || node.stats.visits.load(Ordering::Acquire) + num_visits_to_add < visit_cap
        {
            return None;
        }
        Some(VisitCapSnapshot::new(
            buf.iter()
                .map(|s| {
                    (
                        self.pos(s.prev_move_loc),
                        s.weight_adjusted / total_child_weight,
                    )
                })
                .collect(),
        ))
    }

    /// Adds the node's own evaluation to `sums`, after updating its subtree value bias entry
    /// with how far its children are from it. Part of KataGo `Search::recomputeNodeStats`.
    fn add_own_evaluation(
        &self,
        node: &SearchNode,
        nn: &NNOutput,
        sums: &mut ValueSums,
        current_total: f64,
        orig_total: f64,
    ) {
        let v = self.leaf_value_of(nn);
        let mut utility = self.result_utility(v.win_loss, v.no_result)
            + self.score_utility(v.score_mean, v.score_mean_sq);
        if self.params.subtree_value_bias_factor != 0.0
            && let Some(entry) = &node.subtree_value_bias_table_entry
        {
            let e = if current_total > 1e-10 {
                let utility_children = sums.utility / current_total;
                let bias_weight = orig_total.powf(self.params.subtree_value_bias_weight_exponent);
                let bias_delta_sum = (utility_children - utility) * bias_weight;
                entry.with_lock(|e| {
                    // SAFETY: KataGo guards these two fields of the node by the entry's lock,
                    // which is held here.
                    let (last_delta, last_weight) = unsafe {
                        (
                            &mut *node.last_subtree_value_bias_delta_sum.get(),
                            &mut *node.last_subtree_value_bias_weight.get(),
                        )
                    };
                    e.delta_utility_sum += bias_delta_sum - *last_delta;
                    e.weight_sum += bias_weight - *last_weight;
                    *last_delta = bias_delta_sum;
                    *last_weight = bias_weight;
                    *e
                })
            } else {
                entry.with_lock(|e| *e)
            };
            let bias_factor = self.params.subtree_value_bias_factor;
            if e.weight_sum > 0.001 {
                utility += bias_factor * e.delta_utility_sum / e.weight_sum;
            }
        }
        let w = v.weight;
        sums.win_loss += v.win_loss * w;
        sums.no_result += v.no_result * w;
        sums.score_mean += v.score_mean * w;
        sums.score_mean_sq += v.score_mean_sq * w;
        sums.lead += v.lead * w;
        sums.utility += utility * w;
        sums.utility_sq += utility * utility * w;
        sums.weight_sq += w * w;
        sums.weight += w;
    }

    /// Lowers the weight of children worse than the average, and scales the weights to sum
    /// to `desired_total`. KataGo `Search::downweightBadChildrenAndNormalizeWeight`.
    pub(super) fn downweight_bad_children_and_normalize_weight(
        &self,
        buf: &mut [MoreNodeStats],
        mut current_total: f64,
        desired_total: f64,
        amount_to_subtract: f64,
        amount_to_prune: f64,
    ) {
        if buf.is_empty() || current_total <= 0.0 {
            return;
        }
        let subtract_and_prune = |s: &mut MoreNodeStats, current_total: &mut f64| -> bool {
            if s.weight_adjusted < amount_to_prune {
                *current_total -= s.weight_adjusted;
                s.weight_adjusted = 0.0;
                return false;
            }
            let new_weight = s.weight_adjusted - amount_to_subtract;
            if new_weight <= 0.0 {
                *current_total -= s.weight_adjusted;
                s.weight_adjusted = 0.0;
            } else {
                *current_total -= amount_to_subtract;
                s.weight_adjusted = new_weight;
            }
            true
        };
        if self.params.value_weight_exponent == 0.0 {
            for s in buf.iter_mut() {
                subtract_and_prune(s, &mut current_total);
            }
            #[expect(clippy::float_cmp, reason = "KataGo compares exactly")]
            if current_total != desired_total {
                let factor = desired_total / current_total;
                for s in buf.iter_mut() {
                    s.weight_adjusted *= factor;
                }
            }
            return;
        }
        // Minimum variance for stability. KataGo `minVariance`.
        const MIN_VARIANCE: f64 = 0.000_000_01;
        let stdevs: Vec<f64> = buf
            .iter()
            .map(|s| (MIN_VARIANCE + 1.0 / (1.5 * s.weight_adjusted.sqrt())).sqrt())
            .collect();
        let simple_value_sum: f64 = buf
            .iter()
            .filter(|s| s.stats.visits != 0)
            .map(|s| s.self_utility * s.weight_adjusted)
            .sum();
        let simple_value = simple_value_sum / current_total;
        let mut total_new_unnorm_weight = 0.0;
        let table = value_weight_distribution();
        for (s, stdev) in buf.iter_mut().zip(&stdevs) {
            if s.stats.visits == 0 || !subtract_and_prune(s, &mut current_total) {
                continue;
            }
            let z = (s.self_utility - simple_value) / stdev;
            // A tiny minimum keeps every weight positive.
            let p = table.cdf(z) + 0.0001;
            s.weight_adjusted *= p.powf(self.params.value_weight_exponent);
            total_new_unnorm_weight += s.weight_adjusted;
        }
        let factor = desired_total / total_new_unnorm_weight;
        for s in buf.iter_mut() {
            s.weight_adjusted *= factor;
        }
    }

    /// Lowers the weight of a child whose utility is below that of the children before it
    /// and whose weight is more than double its policy's share. Returns the new total.
    /// KataGo `Search::pruneNoiseWeight`.
    pub(super) fn prune_noise_weight(
        &self,
        buf: &mut [MoreNodeStats],
        total: f64,
        policy: &[f64],
    ) -> f64 {
        if buf.len() <= 1 || total <= 0.000_01 {
            return total;
        }
        let (mut utility_sum, mut weight_sum, mut raw_policy_sum) = (0.0, 0.0, 0.0);
        for (s, &raw_policy) in buf.iter_mut().zip(policy) {
            let utility = s.self_utility;
            let old_weight = s.weight_adjusted;
            let mut new_weight = old_weight;
            if weight_sum > 0.0 && raw_policy_sum > 0.0 {
                let utility_gap = utility_sum / weight_sum - utility;
                if utility_gap > 0.0 {
                    let share = weight_sum * raw_policy / raw_policy_sum;
                    let lenient_share = 2.0 * share;
                    if old_weight > lenient_share {
                        let excess = old_weight - lenient_share;
                        let to_subtract = (excess
                            * (1.0 - (-utility_gap / self.params.noise_prune_utility_scale).exp()))
                        .min(self.params.noise_pruning_cap);
                        new_weight = old_weight - to_subtract;
                        s.weight_adjusted = new_weight;
                    }
                }
            }
            utility_sum += utility * new_weight;
            weight_sum += new_weight;
            raw_policy_sum += raw_policy;
        }
        weight_sum
    }

    /// The policy index of a move on the root's board. KataGo `Search::getPos`.
    pub(super) fn pos(&self, loc: Loc) -> usize {
        crate::nn::inputs::loc_to_pos(loc, self.root_board.x_size(), self.nn_x_len, self.nn_y_len)
    }
}
