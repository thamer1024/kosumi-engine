//! Choosing the child to descend to: PUCT, first play urgency and the root's adjustments.
//! KataGo 1.18.1 `cpp/search/searchexplorehelpers.cpp` and parts of `searchhelpers.cpp`.

use std::sync::atomic::Ordering;

use super::score_value;
use super::searcher::{NodeStats, Search, SearchThread, Selection};
use super::searchnode::{SearchNode, SearchNodeState};
use crate::game::board::{Color, Loc, Player};
use crate::game::rules::ScoringRule;
use crate::nn::inputs::pos_to_loc;

/// Keeps the exploration term positive with no visits. KataGo `TOTALCHILDWEIGHT_PUCT_OFFSET`.
const TOTALCHILDWEIGHT_PUCT_OFFSET: f64 = 0.01;
/// The selection value of an illegal move. KataGo `Search::POLICY_ILLEGAL_SELECTION_VALUE`.
pub(super) const POLICY_ILLEGAL_SELECTION_VALUE: f64 = -1e50;
/// The selection value of a root move that cannot catch up. KataGo
/// `Search::FUTILE_VISITS_PRUNE_VALUE`.
const FUTILE_VISITS_PRUNE_VALUE: f64 = -1e40;
/// The selection value of a focus target, above any other. KataGo
/// `Search::ROOT_FOCUS_SELECTION_VALUE`.
const ROOT_FOCUS_SELECTION_VALUE: f64 = 1e30;

/// The parent's side of the selection values. KataGo passes these as separate arguments.
#[derive(Debug, Clone, Copy)]
pub(super) struct ParentContext {
    pub explore_scaling: f64,
    pub total_child_weight: f64,
    pub fpu_value: f64,
    pub parent_weight_per_visit: f64,
    pub max_child_weight: f64,
    pub count_edge_visit: bool,
    pub is_during_search: bool,
}

/// First play urgency and what goes with it. The outputs of KataGo
/// `Search::getFpuValueForChildrenAssumeVisited`.
#[derive(Debug, Clone, Copy)]
pub(super) struct Fpu {
    pub value: f64,
    pub parent_utility: f64,
    pub parent_weight_per_visit: f64,
    pub parent_utility_stdev_factor: f64,
}

impl Search<'_> {
    /// KataGo `cpuctExploration`.
    fn cpuct_exploration(&self, total_child_weight: f64) -> f64 {
        let p = &self.params;
        p.cpuct_exploration
            + p.cpuct_exploration_log
                * ((total_child_weight + p.cpuct_exploration_base) / p.cpuct_exploration_base).ln()
    }

    /// KataGo `Search::getExploreScaling`.
    pub(super) fn explore_scaling(&self, total_child_weight: f64, stdev_factor: f64) -> f64 {
        self.cpuct_exploration(total_child_weight)
            * (total_child_weight + TOTALCHILDWEIGHT_PUCT_OFFSET).sqrt()
            * stdev_factor
    }

    /// The scaling of exploration when following the human model's policy. KataGo
    /// `Search::getExploreScalingHuman`.
    fn explore_scaling_human(&self, total_child_weight: f64) -> f64 {
        let p = &self.params;
        (p.human_sl_cpuct_exploration + p.human_sl_cpuct_permanent * total_child_weight.sqrt())
            * (total_child_weight + TOTALCHILDWEIGHT_PUCT_OFFSET).sqrt()
    }

    /// Whether this visit follows the human model's policy, and whether it counts the edge
    /// visit (a weightless visit does not), drawn with the `humanSL*ExploreProb*` parameters.
    /// Part of KataGo `Search::selectBestChildToDescend`.
    fn human_sl_draw(
        &self,
        thread: &mut SearchThread,
        node: &SearchNode,
        is_root: bool,
    ) -> (bool, bool) {
        if !self.needs_human_output_at_root() || node.get_human_output().is_none() {
            return (false, true);
        }
        let p = &self.params;
        let (weightless, weightful) = if is_root {
            (
                p.human_sl_root_explore_prob_weightless,
                p.human_sl_root_explore_prob_weightful,
            )
        } else if thread.pla == self.root_pla {
            (
                p.human_sl_pla_explore_prob_weightless,
                p.human_sl_pla_explore_prob_weightful,
            )
        } else {
            (
                p.human_sl_opp_explore_prob_weightless,
                p.human_sl_opp_explore_prob_weightful,
            )
        };
        if weightless + weightful <= 0.0 {
            return (false, true);
        }
        let r = thread.rand.next_f64();
        if r < weightless {
            (true, false)
        } else {
            (r < weightless + weightful, true)
        }
    }

    /// KataGo `Search::getExploreSelectionValue`.
    fn explore_selection_value(
        &self,
        scaling: f64,
        prob: f64,
        child_weight: f64,
        child_utility: f64,
        pla: Player,
    ) -> f64 {
        if prob < 0.0 {
            return POLICY_ILLEGAL_SELECTION_VALUE;
        }
        let explore = scaling * prob / (1.0 + child_weight);
        let value = if pla == Player::White {
            child_utility
        } else {
            -child_utility
        };
        explore + value
    }

    /// The child weight at which a child would have `selection_value`. KataGo
    /// `Search::getExploreSelectionValueInverse`.
    fn explore_selection_value_inverse(
        &self,
        selection_value: f64,
        scaling: f64,
        prob: f64,
        child_utility: f64,
        pla: Player,
    ) -> f64 {
        if prob < 0.0 {
            return 0.0;
        }
        let value = if pla == Player::White {
            child_utility
        } else {
            -child_utility
        };
        let explore = selection_value - value;
        if explore <= 0.0 {
            return 1e100;
        }
        (scaling * prob / explore - 1.0).max(0.0)
    }

    /// A child's utility for white with the root's ending bonus. Part of KataGo
    /// `Search::getExploreSelectionValueOfChild` and `getReducedPlaySelectionWeight`.
    fn child_utility_with_bonus(
        &self,
        parent: &SearchNode,
        move_loc: Loc,
        utility_avg: f64,
        score_mean_avg: f64,
        score_mean_sq_avg: f64,
    ) -> f64 {
        let bonus = self.ending_white_score_bonus(parent, move_loc);
        let mut utility = utility_avg;
        if bonus != 0.0 {
            utility += self.score_utility_diff(score_mean_avg, score_mean_sq_avg, bonus);
        }
        utility
    }

    /// KataGo `maybeApplyWideRootNoise`.
    fn apply_wide_root_noise(
        &self,
        utility: &mut f64,
        prob: &mut f32,
        parent_pla: Player,
        thread: &mut SearchThread,
    ) {
        let w = self.params.wide_root_noise;
        *prob = f64::from(*prob).powf(1.0 / (4.0 * w + 1.0)) as f32;
        if thread.rand.next_bool(0.5) {
            let bonus = w * thread.rand.next_gaussian().abs();
            if parent_pla == Player::White {
                *utility += bonus;
            } else {
                *utility -= bonus;
            }
        }
    }

    /// The selection value of an existing child. KataGo
    /// `Search::getExploreSelectionValueOfChild`, without hint moves or anti-mirror.
    #[expect(clippy::too_many_arguments, reason = "as KataGo's")]
    pub(super) fn explore_selection_value_of_child(
        &self,
        parent: &SearchNode,
        policy: &[f32],
        child: &SearchNode,
        move_loc: Loc,
        child_edge_visits: i64,
        ctx: &ParentContext,
        thread: Option<&mut SearchThread>,
    ) -> f64 {
        let parent_pla = parent.next_pla;
        let mut prob = policy[self.pos(move_loc)];
        let a = Ordering::Acquire;
        let child_virtual_losses = child.virtual_losses.load(a);
        let child_visits = child.stats.visits.load(a);
        let utility_avg = child.stats.utility_avg.load(a);
        let score_mean_avg = child.stats.score_mean_avg.load(a);
        let score_mean_sq_avg = child.stats.score_mean_sq_avg.load(a);
        let mut child_weight = if ctx.count_edge_visit {
            child
                .stats
                .get_child_weight_with(child_edge_visits, child_visits)
        } else {
            child.stats.weight_sum.load(a)
        };
        // With threads, visits may be 0 or the weight not yet positive here.
        let mut child_utility = if child_visits <= 0 || child_weight <= 0.0 {
            ctx.fpu_value
        } else {
            self.child_utility_with_bonus(
                parent,
                move_loc,
                utility_avg,
                score_mean_avg,
                score_mean_sq_avg,
            )
        };
        // Virtual losses send threads down different paths.
        if child_virtual_losses > 0 {
            let vl_weight =
                f64::from(child_virtual_losses) * self.params.num_virtual_losses_per_thread;
            let radius = self.utility_radius();
            let vl_utility = if parent_pla == Player::White {
                -radius
            } else {
                radius
            };
            let frac = vl_weight / (vl_weight + child_weight.max(0.25));
            child_utility += (vl_utility - child_utility) * frac;
            child_weight += vl_weight;
        }
        if ctx.is_during_search && self.is_root_node(parent) && ctx.count_edge_visit {
            let p = &self.params;
            let thread = thread.expect("a thread during search");
            if p.futile_visits_threshold > 0.0 {
                let required = p.futile_visits_threshold * ctx.max_child_weight;
                let visits_per_weight =
                    (child_edge_visits as f64 + 1.0) / (child_weight + ctx.parent_weight_per_visit);
                if child_visits as f64 + thread.upper_bound_visits_left
                    < required * visits_per_weight
                {
                    return FUTILE_VISITS_PRUNE_VALUE;
                }
            }
            if p.root_desired_per_child_visits_coeff > 0.0
                && prob > 0.0
                && child_weight
                    < (f64::from(prob)
                        * ctx.total_child_weight
                        * p.root_desired_per_child_visits_coeff)
                        .sqrt()
            {
                return 1e20;
            }
            if p.wide_root_noise > 0.0 && prob >= 0.0 {
                self.apply_wide_root_noise(&mut child_utility, &mut prob, parent_pla, thread);
            }
        }
        self.explore_selection_value(
            ctx.explore_scaling,
            f64::from(prob),
            child_weight,
            child_utility,
            parent_pla,
        )
    }

    /// The selection value of a move without a child. KataGo
    /// `Search::getNewExploreSelectionValue`.
    fn new_explore_selection_value(
        &self,
        parent: &SearchNode,
        mut prob: f32,
        ctx: &ParentContext,
        thread: &mut SearchThread,
    ) -> f64 {
        let parent_pla = parent.next_pla;
        let mut child_utility = ctx.fpu_value;
        if self.is_root_node(parent) && ctx.count_edge_visit {
            let p = &self.params;
            if p.futile_visits_threshold > 0.0 {
                let required = p.futile_visits_threshold * ctx.max_child_weight;
                if thread.upper_bound_visits_left < required / ctx.parent_weight_per_visit {
                    return FUTILE_VISITS_PRUNE_VALUE;
                }
            }
            if p.wide_root_noise > 0.0 {
                self.apply_wide_root_noise(&mut child_utility, &mut prob, parent_pla, thread);
            }
        }
        self.explore_selection_value(
            ctx.explore_scaling,
            f64::from(prob),
            0.0,
            child_utility,
            parent_pla,
        )
    }

    /// A root child's weight lowered to what the best child's selection value says it
    /// should have had. KataGo `Search::getReducedPlaySelectionWeight`.
    #[expect(clippy::too_many_arguments, reason = "as KataGo's")]
    pub(super) fn reduced_play_selection_weight(
        &self,
        parent: &SearchNode,
        policy: &[f32],
        child: &SearchNode,
        move_loc: Loc,
        explore_scaling: f64,
        child_edge_visits: i64,
        best_selection_value: f64,
    ) -> f64 {
        let prob = f64::from(policy[self.pos(move_loc)]);
        let a = Ordering::Acquire;
        let child_visits = child.stats.visits.load(a);
        let child_weight = child
            .stats
            .get_child_weight_with(child_edge_visits, child_visits);
        // Possible with threads, as in `explore_selection_value_of_child`.
        if child_visits <= 0 || child_weight <= 0.0 {
            return 0.0;
        }
        let utility = self.child_utility_with_bonus(
            parent,
            move_loc,
            child.stats.utility_avg.load(a),
            child.stats.score_mean_avg.load(a),
            child.stats.score_mean_sq_avg.load(a),
        );
        let wanted = self.explore_selection_value_inverse(
            best_selection_value,
            explore_scaling,
            prob,
            utility,
            parent.next_pla,
        );
        child_weight.min(wanted)
    }

    /// The whole range of the utility. KataGo's `utilityRadius`.
    pub(super) fn utility_radius(&self) -> f64 {
        let p = &self.params;
        p.win_loss_utility_factor + p.static_score_utility_factor + p.dynamic_score_utility_factor
    }

    /// The value assumed for children not yet visited, and the parent's values that go with
    /// it. KataGo `Search::getFpuValueForChildrenAssumeVisited`.
    pub(super) fn fpu_value_for_children(
        &self,
        node: &SearchNode,
        pla: Player,
        is_root: bool,
        mass_visited: f64,
    ) -> Fpu {
        let p = &self.params;
        let s = NodeStats::from_atomic(&node.stats);
        let parent_weight_per_visit = s.weight_sum / s.visits as f64;
        let parent_utility = s.utility_avg;
        let variance_prior = p.cpuct_utility_stdev_prior * p.cpuct_utility_stdev_prior;
        let prior_weight = p.cpuct_utility_stdev_prior_weight;
        let stdev = if s.visits <= 0 || s.weight_sum <= 1.0 {
            p.cpuct_utility_stdev_prior
        } else {
            let utility_sq = parent_utility * parent_utility;
            let utility_sq_avg = s.utility_sq_avg.max(utility_sq);
            (((utility_sq + variance_prior) * prior_weight + utility_sq_avg * s.weight_sum)
                / (prior_weight + s.weight_sum - 1.0)
                - utility_sq)
                .max(0.0)
                .sqrt()
        };
        let stdev_factor =
            1.0 + p.cpuct_utility_stdev_scale * (stdev / p.cpuct_utility_stdev_prior - 1.0);
        let nn = node.get_nn_output().expect("node was evaluated");
        let mut utility_for_fpu = parent_utility;
        if p.fpu_parent_weight_by_visited_policy {
            let avg_weight = mass_visited
                .powf(p.fpu_parent_weight_by_visited_policy_pow)
                .min(1.0);
            utility_for_fpu =
                avg_weight * parent_utility + (1.0 - avg_weight) * self.utility_from_nn(nn);
        } else if p.fpu_parent_weight > 0.0 {
            utility_for_fpu = p.fpu_parent_weight * self.utility_from_nn(nn)
                + (1.0 - p.fpu_parent_weight) * parent_utility;
        }
        let (reduction_max, loss_prop) = if is_root {
            (p.root_fpu_reduction_max, p.root_fpu_loss_prop)
        } else {
            (p.fpu_reduction_max, p.fpu_loss_prop)
        };
        let radius = self.utility_radius();
        let reduction = reduction_max * mass_visited.sqrt();
        let mut value = if pla == Player::White {
            utility_for_fpu - reduction
        } else {
            utility_for_fpu + reduction
        };
        let loss_value = if pla == Player::White {
            -radius
        } else {
            radius
        };
        value += (loss_value - value) * loss_prop;
        Fpu {
            value,
            parent_utility,
            parent_weight_per_visit,
            parent_utility_stdev_factor: stdev_factor,
        }
    }

    /// Chooses the child to descend to. KataGo `Search::selectBestChildToDescend`, without
    /// the eval cache or anti-mirror.
    pub(super) fn select_best_child_to_descend(
        &self,
        thread: &mut SearchThread,
        node: &SearchNode,
        node_state: SearchNodeState,
        is_root: bool,
    ) -> Selection {
        debug_assert_eq!(thread.pla, node.next_pla);
        let mut max_selection_value = POLICY_ILLEGAL_SELECTION_VALUE;
        let mut sel = Selection {
            num_children_found: 0,
            best_child_idx: None,
            best_child_move_loc: Loc::NULL,
            count_edge_visit: true,
        };
        let focus_target = if is_root {
            self.draw_focus_target(thread)
        } else {
            None
        };
        if focus_target.is_some() {
            // These playouts do not count for the limits.
            thread.should_count_playout = false;
        }
        let children = node.get_children_at(node_state);

        let (mut mass_visited, mut max_child_weight, mut total_child_weight) = (0.0, 0.0, 0.0);
        let mut total_child_edge_visits = 0;
        let nn_output = node.get_nn_output().expect("node was evaluated");
        let mut policy = nn_output.get_policy_probs_maybe_noised();

        // A capped node with a snapshot keeps its distribution instead of following PUCT.
        if self.visit_cap(node.next_pla).is_some()
            && let Some(snapshot) = node.visit_cap_snapshot.get()
        {
            let visits = node.stats.visits.load(Ordering::Acquire);
            let weight_sum = node.stats.weight_sum.load(Ordering::Acquire);
            return self.select_child_to_match_visit_cap_snapshot(
                snapshot,
                children,
                policy,
                weight_sum / visits.max(1) as f64,
                focus_target,
            );
        }

        for (child_pointer, child) in children.iter() {
            let move_loc = child_pointer.get_move_loc_relaxed();
            let prob = policy[self.pos(move_loc)];
            if prob < 0.0 {
                continue;
            }
            mass_visited += f64::from(prob);
            let edge_visits = child_pointer.get_edge_visits();
            let child_weight = child.stats.get_child_weight(edge_visits);
            total_child_weight += child_weight;
            if child_weight > max_child_weight {
                max_child_weight = child_weight;
            }
            total_child_edge_visits += edge_visits;
        }

        let (use_human_sl, count_edge_visit) = self.human_sl_draw(thread, node, is_root);
        sel.count_edge_visit = count_edge_visit && focus_target.is_none();
        if use_human_sl {
            // Swap in the human policy and recompute the policy mass visited.
            let human = node
                .get_human_output()
                .expect("drawn only with a human output");
            policy = human.get_policy_probs_maybe_noised();
            mass_visited = 0.0;
            for (child_pointer, _) in children.iter() {
                let prob = policy[self.pos(child_pointer.get_move_loc_relaxed())];
                if prob >= 0.0 {
                    mass_visited += f64::from(prob);
                }
            }
        }

        // A weightless visit runs PUCT on the children's node weights.
        if !sel.count_edge_visit {
            total_child_weight = 0.0;
            max_child_weight = 0.0;
            for (child_pointer, child) in children.iter() {
                if policy[self.pos(child_pointer.get_move_loc_relaxed())] < 0.0 {
                    continue;
                }
                let child_weight = child.stats.weight_sum.load(Ordering::Acquire);
                total_child_weight += child_weight;
                if child_weight > max_child_weight {
                    max_child_weight = child_weight;
                }
            }
        }

        let fpu = self.fpu_value_for_children(node, thread.pla, is_root, mass_visited);
        let mut poses_with_child = vec![false; policy.len()];
        let explore_scaling = if use_human_sl {
            self.explore_scaling_human(total_child_weight)
        } else {
            self.explore_scaling(total_child_weight, fpu.parent_utility_stdev_factor)
        };
        let ctx = ParentContext {
            explore_scaling,
            total_child_weight,
            fpu_value: fpu.value,
            parent_weight_per_visit: fpu.parent_weight_per_visit,
            max_child_weight,
            count_edge_visit: sel.count_edge_visit,
            is_during_search: true,
        };

        // All existing children, counting them.
        for (i, (child_pointer, child)) in children.iter().enumerate() {
            sel.num_children_found += 1;
            let child_edge_visits = child_pointer.get_edge_visits();
            let move_loc = child_pointer.get_move_loc_relaxed();
            let mut selection_value = self.explore_selection_value_of_child(
                node,
                policy,
                child,
                move_loc,
                child_edge_visits,
                &ctx,
                Some(thread),
            );
            if focus_target == Some(move_loc) && selection_value > POLICY_ILLEGAL_SELECTION_VALUE {
                selection_value = ROOT_FOCUS_SELECTION_VALUE;
            }
            if selection_value > max_selection_value {
                max_selection_value = selection_value;
                sel.best_child_idx = Some(i);
                sel.best_child_move_loc = move_loc;
            }
            poses_with_child[self.pos(move_loc)] = true;
        }

        // A focus target without a child beats every child and every other new move.
        if let Some(target) = focus_target
            && self.searchable_new_move(
                thread,
                policy,
                &poses_with_child,
                is_root,
                self.pos(target),
            ) == Some(target)
        {
            max_selection_value = ROOT_FOCUS_SELECTION_VALUE;
            sel.best_child_idx = Some(sel.num_children_found);
            sel.best_child_move_loc = target;
        }

        // The new child with the best policy.
        let best_new = self.best_new_move(thread, policy, &poses_with_child, is_root);
        if let Some((loc, prob)) = best_new {
            let selection_value = self.new_explore_selection_value(node, prob, &ctx, thread);
            if selection_value > max_selection_value {
                sel.best_child_idx = Some(sel.num_children_found);
                sel.best_child_move_loc = loc;
            }
        }

        // Focus playouts are already forced to a move.
        if focus_target.is_none() {
            self.apply_more_passing_hacks(
                thread,
                node,
                node_state,
                total_child_edge_visits,
                best_new.map(|b| b.0),
                &mut sel,
            );
        }
        sel
    }

    /// The legal move without a child that has the highest policy. Part of KataGo
    /// `Search::selectBestChildToDescend`.
    fn best_new_move(
        &self,
        thread: &SearchThread,
        policy: &[f32],
        poses_with_child: &[bool],
        is_root: bool,
    ) -> Option<(Loc, f32)> {
        let mut best: Option<(Loc, f32)> = None;
        for (pos, &prob) in policy.iter().enumerate() {
            // Only a move above the best so far can replace it, so the others are not looked at:
            // most positions end here, before their location is worked out. KataGo checks every
            // position and picks the same move.
            if best.is_some_and(|(_, p)| prob <= p) {
                continue;
            }
            if let Some(loc) =
                self.searchable_new_move(thread, policy, poses_with_child, is_root, pos)
                && best.is_none_or(|(_, p)| prob > p)
            {
                best = Some((loc, prob));
            }
        }
        best
    }

    /// The move at a policy position, if it has no child and may be searched. Part of KataGo
    /// `Search::selectBestChildToDescend`.
    #[inline]
    fn searchable_new_move(
        &self,
        thread: &SearchThread,
        policy: &[f32],
        poses_with_child: &[bool],
        is_root: bool,
        pos: usize,
    ) -> Option<Loc> {
        if poses_with_child[pos] || policy[pos] < 0.0 {
            return None;
        }
        let (x_size, y_size) = (thread.board.x_size(), thread.board.y_size());
        let loc = pos_to_loc(pos, x_size, y_size, self.nn_x_len, self.nn_y_len);
        if loc == Loc::NULL || (is_root && !self.is_allowed_root_move(loc)) {
            return None;
        }
        let depth = thread.hist.move_history.len() - self.root_hist.move_history.len();
        let avoided = self
            .avoid_move_until(thread.pla)
            .get(loc.i())
            .is_some_and(|&until| i64::try_from(depth).unwrap_or(i64::MAX) < i64::from(until));
        (!avoided).then_some(loc)
    }

    /// When passing would end the phase, makes sure both a pass and a non-pass move get
    /// searched, with playouts that do not count. Part of KataGo
    /// `Search::selectBestChildToDescend`.
    fn apply_more_passing_hacks(
        &self,
        thread: &mut SearchThread,
        node: &SearchNode,
        node_state: SearchNodeState,
        total_child_edge_visits: i64,
        best_new_loc: Option<Loc>,
        sel: &mut Selection,
    ) {
        if total_child_edge_visits < 2
            || !self.params.enable_more_passing_hacks
            || !thread.hist.pass_would_end_phase(&thread.board, thread.pla)
            // KataGo does not force an avoided move.
            || !self.avoid_move_until(thread.pla).is_empty()
        {
            return;
        }
        let (mut has_pass, mut has_non_pass) = (false, false);
        for (child_pointer, _) in node.get_children_at(node_state).iter() {
            if child_pointer.get_move_loc_relaxed() == Loc::PASS {
                has_pass = true;
            } else {
                has_non_pass = true;
            }
        }
        let m = sel.best_child_move_loc;
        let forced = if !has_pass && m != Loc::PASS && m != Loc::NULL {
            Some(Loc::PASS)
        } else if !has_non_pass && m == Loc::PASS {
            best_new_loc.filter(|&l| l != Loc::PASS)
        } else {
            None
        };
        if let Some(loc) = forced {
            sel.best_child_idx = Some(sel.num_children_found);
            sel.best_child_move_loc = loc;
            sel.count_edge_visit = false;
            // These playouts do not count for the limits.
            thread.should_count_playout = false;
        }
    }

    /// Whether the root may search a move. KataGo `Search::isAllowedRootMove`.
    pub(super) fn is_allowed_root_move(&self, loc: Loc) -> bool {
        let moves = &self.root_hist.move_history;
        if self.params.root_prune_useless_moves && !moves.is_empty() && loc != Loc::PASS {
            let last = moves.len() - 1;
            let opp = self.root_pla.opp();
            if last >= 6
                && [0, 2, 4, 6]
                    .iter()
                    .all(|&k| moves[last - k].loc == Loc::PASS && moves[last - k].pla == opp)
            {
                let area = self.root_safe_area[loc.i()];
                if area == Color::from(opp) || area == Color::from(self.root_pla) {
                    return false;
                }
            }
        }
        !(self.params.root_symmetry_pruning && loc != Loc::PASS && self.root_sym_dup_loc[loc.i()])
    }

    /// Score bonus for white that discourages pointless moves at the end of the game, for a
    /// move from the root. KataGo `Search::getEndingWhiteScoreBonus`.
    pub(super) fn ending_white_score_bonus(&self, parent: &SearchNode, loc: Loc) -> f64 {
        if !self.is_root_node(parent) || loc == Loc::NULL {
            return 0.0;
        }
        let Some(owner) = parent
            .get_nn_output()
            .and_then(|nn| nn.white_owner_map.as_ref())
        else {
            return 0.0;
        };
        let hist = &self.root_hist;
        let board = &self.root_board;
        let points = self.params.root_ending_bonus_points;
        let is_area_ish = hist.rules.scoring_rule == ScoringRule::Area
            || (hist.rules.scoring_rule == ScoringRule::Territory && hist.encore_phase >= 2);
        const EXTREME: f64 = 0.95;
        const TAIL: f64 = 0.05;
        let ownership_penalty = || {
            if board.ko_loc() != Loc::NULL || loc == Loc::PASS {
                return 0.0;
            }
            let own = f64::from(owner[self.pos(loc)]);
            let pla_own = if self.root_pla == Player::White {
                own
            } else {
                -own
            };
            if pla_own <= -EXTREME {
                if is_area_ish && board.would_be_capture(loc, self.root_pla) {
                    return 0.0;
                }
                return points * ((-EXTREME - pla_own) / TAIL);
            }
            if pla_own >= EXTREME
                && !board.is_adjacent_to_pla(loc, self.root_pla.opp())
                && !board.is_non_pass_alive_self_connection(
                    loc,
                    self.root_pla,
                    &self.root_safe_area,
                )
            {
                return points * ((pla_own - EXTREME) / TAIL);
            }
            0.0
        };
        let mut extra_root_points = -ownership_penalty();
        if loc == Loc::PASS {
            if !is_area_ish {
                extra_root_points -= points * (2.0 / 3.0);
            } else if hist.scoring_state.has_button {
                extra_root_points -= points * 0.5;
            }
        }
        if self.root_pla == Player::White {
            extra_root_points
        } else {
            -extra_root_points
        }
    }

    /// The change in utility from adding `delta` to white's score. KataGo
    /// `Search::getScoreUtilityDiff`.
    pub(super) fn score_utility_diff(
        &self,
        score_mean: f64,
        score_mean_sq: f64,
        delta: f64,
    ) -> f64 {
        let stdev = score_value::score_stdev(score_mean, score_mean_sq);
        let sqrt_area = self.root_board.sqrt_board_area();
        let value = |center: f64, scale: f64, mean: f64| {
            score_value::expected_white_score_value(mean, stdev, center, scale, sqrt_area)
        };
        let static_diff = value(0.0, 2.0, score_mean + delta) - value(0.0, 2.0, score_mean);
        let (center, scale) = (
            self.recent_score_center,
            self.params.dynamic_score_center_scale,
        );
        let dynamic_diff =
            value(center, scale, score_mean + delta) - value(center, scale, score_mean);
        static_diff * self.params.static_score_utility_factor
            + dynamic_diff * self.params.dynamic_score_utility_factor
    }
}
