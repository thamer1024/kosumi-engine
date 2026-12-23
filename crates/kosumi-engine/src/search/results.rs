//! Reading results from the search: the values of the root and its moves, the principal
//! variations, the tree's ownership, and the analysis engine's JSON.
//! KataGo 1.18.1 `cpp/search/searchresults.cpp`, `analysisdata.cpp` and parts of
//! `searchhelpers.cpp`.

use std::cmp::Ordering;
use std::collections::HashSet;
use std::ptr;

use serde_json::{Map, Value, json};

use super::explore::{POLICY_ILLEGAL_SELECTION_VALUE, ParentContext};
use super::score_value;
use super::searcher::{
    AnalysisOptions, NodeStats, ReportedSearchValues, Search, round_dynamic, round_static,
};
use super::searchnode::SearchNode;
use crate::game::board::{Loc, Player};
use crate::game::location;
use crate::nn::eval::NNOutput;
use crate::nn::inputs::{loc_to_pos, pos_to_loc, xy_to_pos};
use crate::nn::symmetry::{NUM_SYMMETRIES, sym_board, sym_loc, sym_loc_xy};

/// Digits kept in the analysis output. KataGo `OUTPUT_PRECISION` in `Search::getAnalysisJson`.
const OUTPUT_PRECISION: i32 = 8;

/// How much each move would be chosen to play. The outputs of KataGo
/// `Search::getPlaySelectionValues`.
#[derive(Debug, Clone, Default)]
struct PlaySelection {
    locs: Vec<Loc>,
    values: Vec<f64>,
    /// Lower confidence bound of each child's utility for the player to move, when asked.
    lcb: Vec<f64>,
    radius: Vec<f64>,
}

/// A child as the results read it: KataGo's `childPointer.getMoveLoc()`,
/// `getEdgeVisits()` and `getIfAllocated()`.
#[derive(Debug, Clone, Copy)]
struct Child<'n> {
    move_loc: Loc,
    edge_visits: i64,
    node: &'n SearchNode,
}

impl Child<'_> {
    /// KataGo `NodeStats(child->stats)`.
    fn stats(&self) -> NodeStats {
        NodeStats::from_atomic(&self.node.stats)
    }
}

/// The allocated children of `node`, in order.
fn children_of(node: &SearchNode) -> Vec<Child<'_>> {
    node.get_children()
        .iter()
        .map(|(p, c)| Child {
            move_loc: p.get_move_loc(),
            edge_visits: p.get_edge_visits(),
            node: c,
        })
        .collect()
}

/// The values of one move from the root. KataGo `AnalysisData`.
#[derive(Debug, Clone)]
struct AnalysisData<'n> {
    move_loc: Loc,
    num_visits: i64,
    play_selection_value: f64,
    lcb: f64,
    radius: f64,
    utility: f64,
    win_loss_value: f64,
    no_result_value: f64,
    score_mean: f64,
    score_stdev: f64,
    lead: f64,
    weight_sum: f64,
    child_visits: i64,
    child_weight_sum: f64,
    policy_prior: f64,
    order: usize,
    is_symmetry_of: Loc,
    symmetry: i32,
    pv: Vec<Loc>,
    pv_visits: Vec<i64>,
    pv_edge_visits: Vec<i64>,
    node: Option<&'n SearchNode>,
}

/// The parent's values that fill in for a child without visits.
#[derive(Debug, Clone, Copy)]
struct ParentValues {
    fpu_value: f64,
    utility: f64,
    win_loss_value: f64,
    score_mean: f64,
    score_stdev: f64,
    lead: f64,
}

/// KataGo `operator<` on `AnalysisData`: moves with visits first, then by play selection
/// value, visits and policy.
fn analysis_order(a: &AnalysisData<'_>, b: &AnalysisData<'_>) -> Ordering {
    (b.num_visits > 0)
        .cmp(&(a.num_visits > 0))
        .then(
            b.play_selection_value
                .partial_cmp(&a.play_selection_value)
                .unwrap_or(Ordering::Equal),
        )
        .then(b.num_visits.cmp(&a.num_visits))
        .then(
            b.policy_prior
                .partial_cmp(&a.policy_prior)
                .unwrap_or(Ordering::Equal),
        )
}

impl Search<'_> {
    /// The root's values, computed from its children's with their play selection weights.
    /// KataGo `Search::getPrunedRootValues`.
    #[must_use]
    pub fn pruned_root_values(&self) -> Option<ReportedSearchValues> {
        self.pruned_node_values(self.root()?)
    }

    /// KataGo `Search::getPrunedNodeValues`.
    fn pruned_node_values(&self, node: &SearchNode) -> Option<ReportedSearchValues> {
        let Some(sel) = self.play_selection_values(node, false, false, true) else {
            return self.node_values(node);
        };
        let (mut wl, mut nr, mut sm, mut smsq, mut lead, mut util, mut weight) =
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for (c, &w) in children_of(node).iter().zip(&sel.values) {
            let s = &c.stats();
            if s.visits <= 0 || s.weight_sum <= 0.0 || c.edge_visits <= 0 {
                continue;
            }
            wl += w * s.win_loss_value_avg;
            nr += w * s.no_result_value_avg;
            sm += w * s.score_mean_avg;
            smsq += w * s.score_mean_sq_avg;
            lead += w * s.lead_avg;
            util += w * s.utility_avg;
            weight += w;
        }
        let nn = node.get_nn_output()?;
        let v = self.leaf_value_of(nn);
        let utility = self.result_utility(v.win_loss, v.no_result)
            + self.score_utility(v.score_mean, v.score_mean_sq);
        let w = v.weight;
        wl += v.win_loss * w;
        nr += v.no_result * w;
        sm += v.score_mean * w;
        smsq += v.score_mean_sq * w;
        lead += v.lead * w;
        util += utility * w;
        weight += w;
        let node_stats = NodeStats::from_atomic(&node.stats);
        let stats = NodeStats {
            visits: node_stats.visits,
            win_loss_value_avg: wl / weight,
            no_result_value_avg: nr / weight,
            score_mean_avg: sm / weight,
            score_mean_sq_avg: smsq / weight,
            lead_avg: lead / weight,
            utility_avg: util / weight,
            utility_sq_avg: 0.0,
            weight_sum: node_stats.weight_sum,
            weight_sq_sum: 0.0,
        };
        Some(self.reported_values(&stats))
    }

    /// KataGo `Search::getNodeValues`.
    fn node_values(&self, node: &SearchNode) -> Option<ReportedSearchValues> {
        let s = NodeStats::from_atomic(&node.stats);
        (s.weight_sum > 0.0).then(|| self.reported_values(&s))
    }

    /// KataGo `Search::shouldSuppressPass`.
    fn should_suppress_pass(&self, node: &SearchNode) -> bool {
        if !self.params.fill_dame_before_pass || !self.is_root_node(node) {
            return false;
        }
        let hist = &self.root_hist;
        if hist.rules.scoring_rule != crate::game::rules::ScoringRule::Territory
            || hist.encore_phase > 0
        {
            return false;
        }
        let Some(owner) = node
            .get_nn_output()
            .and_then(|nn| nn.white_owner_map.as_ref())
        else {
            return false;
        };
        let children = children_of(node);
        let Some(pass) = children.iter().find(|c| c.move_loc == Loc::PASS) else {
            return false;
        };
        let ps = &pass.stats();
        let pass_weight = ps.get_child_weight(pass.edge_visits);
        if ps.visits <= 0 || pass_weight <= 1e-10 {
            return false;
        }
        const EXTREME: f64 = 0.95;
        let board = &self.root_board;
        let pla_own = |loc: Loc| {
            let o = f64::from(owner[self.pos(loc)]);
            if self.root_pla == Player::White {
                o
            } else {
                -o
            }
        };
        children
            .iter()
            .filter(|c| c.move_loc != Loc::PASS)
            .any(|c| {
                let opp_owned = pla_own(c.move_loc) < -EXTREME;
                let adj_to_pla_owned = board
                    .adj4(c.move_loc)
                    .into_iter()
                    .any(|adj| board.is_on_board(adj) && pla_own(adj) > EXTREME);
                if opp_owned && !adj_to_pla_owned {
                    return false;
                }
                let s = &c.stats();
                let w = s.get_child_weight(c.edge_visits);
                if (c.edge_visits <= 500 && w <= 2.0 * pass_weight.sqrt()) || w <= 1e-10 {
                    return false;
                }
                if self.root_pla == Player::White {
                    s.utility_avg > ps.utility_avg - 0.1
                        && s.score_mean_avg > ps.score_mean_avg - 0.5
                        && s.lead_avg > ps.lead_avg - 0.5
                } else {
                    s.utility_avg < ps.utility_avg + 0.1
                        && s.score_mean_avg < ps.score_mean_avg + 0.5
                        && s.lead_avg < ps.lead_avg + 0.5
                }
            })
    }

    /// How much to choose each child: its weight, reduced at the root to what the best
    /// child's selection value says it should have, adjusted by the lower confidence bound,
    /// with small values pruned. KataGo `Search::getPlaySelectionValues` with
    /// `scaleMaxToAtLeast` 1.
    fn play_selection_values(
        &self,
        node: &SearchNode,
        allow_direct_policy_moves: bool,
        always_compute_lcb: bool,
        never_use_lcb: bool,
    ) -> Option<PlaySelection> {
        let nn = node.get_nn_output();
        let policy = nn.map(|nn| nn.get_policy_probs_maybe_noised());
        let suppress_pass = self.should_suppress_pass(node);
        let is_root = self.is_root_node(node);
        let children = children_of(node);
        let mut sel = PlaySelection::default();
        let mut total_child_weight = 0.0;
        for c in &children {
            let weight = c.stats().get_child_weight(c.edge_visits);
            sel.locs.push(c.move_loc);
            total_child_weight += weight;
            let illegal = policy.is_some_and(|p| p[self.pos(c.move_loc)] < 0.0);
            let suppressed = suppress_pass && c.move_loc == Loc::PASS;
            sel.values
                .push(if suppressed || illegal { 0.0 } else { weight });
        }
        let num_children = children.len();
        let (mut best_idx, mut best_weight, mut max_goodness) = (0, -1e30, -1e30);
        for (i, c) in children.iter().enumerate() {
            let w = sel.values[i];
            let edge_visits = c.edge_visits as f64;
            let prob = policy.map_or(0.0, |p| f64::from(p[self.pos(c.move_loc)]));
            let g = w * (edge_visits - 1.0).max(0.0) / edge_visits.max(1.0) + 2.0 * prob;
            if g > max_goodness {
                max_goodness = g;
                best_weight = w;
                best_idx = i;
            }
        }
        if is_root && num_children > 0 {
            self.reduce_root_play_selection_values(
                node,
                &children,
                &mut sel,
                total_child_weight,
                best_idx,
                best_weight,
                suppress_pass,
            );
        }
        if !never_use_lcb
            && (always_compute_lcb || (self.params.use_lcb_for_selection && num_children > 0))
        {
            self.apply_lcb(node, &children, &mut sel, best_weight);
        }
        if num_children == 0 {
            if !is_root || !allow_direct_policy_moves {
                return None;
            }
            self.add_direct_policy_moves(policy?, &mut sel, suppress_pass);
        }
        if sel.values.is_empty() {
            return None;
        }
        let mut max_value = sel.values.iter().copied().fold(0.0, f64::max);
        if max_value <= 1e-50 {
            let policy = policy?;
            for (v, &loc) in sel.values.iter_mut().zip(&sel.locs) {
                *v = f64::from(policy[self.pos(loc)]).max(0.0);
            }
            max_value = sel.values.iter().copied().fold(0.0, f64::max);
            if max_value <= 1e-50 {
                return None;
            }
        }
        let subtract = self.params.chosen_move_subtract.min(max_value / 64.0);
        let prune = self.params.chosen_move_prune.min(max_value / 64.0);
        for v in &mut sel.values {
            *v = if *v < prune {
                0.0
            } else {
                (*v - subtract).max(0.0)
            };
        }
        self.average_in_human_policy(
            node,
            &children,
            allow_direct_policy_moves,
            suppress_pass,
            &mut sel,
        );
        let max_value = sel.values.iter().copied().fold(0.0, f64::max);
        if max_value < 1.0 {
            for v in &mut sel.values {
                *v *= 1.0 / max_value;
            }
        }
        Some(sel)
    }

    /// Mixes the human model's policy, shifted toward the children's utilities, into the
    /// selection values by `humanSLChosenMoveProp`. Part of KataGo
    /// `Search::getPlaySelectionValues`.
    fn average_in_human_policy(
        &self,
        node: &SearchNode,
        children: &[Child<'_>],
        allow_direct_policy_moves: bool,
        suppress_pass: bool,
        sel: &mut PlaySelection,
    ) {
        let p = &self.params;
        if !self.needs_human_output_at_root() || p.human_sl_chosen_move_prop <= 0.0 {
            return;
        }
        let Some(human) = node.get_human_output() else {
            return;
        };
        let probs = &human.policy_probs;
        let human_prob = |loc: Loc| {
            let prob = f64::from(probs[self.pos(loc)]);
            if (suppress_pass && loc == Loc::PASS) || prob < 0.0 {
                0.0
            } else {
                prob
            }
        };
        if self.is_root_node(node) && allow_direct_policy_moves {
            let (x_size, y_size) = (self.root_board.x_size(), self.root_board.y_size());
            for (pos, &prob) in probs.iter().enumerate() {
                let loc = pos_to_loc(pos, x_size, y_size, self.nn_x_len, self.nn_y_len);
                if loc == Loc::NULL
                    || prob < 0.0
                    || !self
                        .root_hist
                        .is_legal(&self.root_board, loc, self.root_pla)
                    || !self.is_allowed_root_move(loc)
                    || self.is_avoided_at_root(loc)
                    || sel.locs.contains(&loc)
                {
                    continue;
                }
                sel.locs.push(loc);
                sel.values.push(0.0);
            }
        }
        // The children's utilities for the player to move at the node; other moves take their mean.
        let sign = if node.next_pla == Player::White {
            1.0
        } else {
            -1.0
        };
        let child_utilities: Vec<(Loc, f64)> = children
            .iter()
            .map(|c| (c.move_loc, sign * c.stats().utility_avg))
            .collect();
        let utility_sum: f64 = child_utilities.iter().map(|&(_, u)| u).sum();
        let utility_avg = utility_sum / child_utilities.len().max(1) as f64;
        let utility_max = child_utilities
            .iter()
            .map(|&(_, u)| u)
            .fold(-1e10, f64::max)
            .max(utility_avg);
        let mut shifted: Vec<f64> = sel
            .locs
            .iter()
            .map(|&loc| {
                let utility = child_utilities
                    .iter()
                    .find(|&&(l, _)| l == loc)
                    .map_or(utility_avg, |&(_, u)| u);
                human_prob(loc)
                    * ((utility - utility_max) / p.human_sl_chosen_move_pikl_lambda).exp()
            })
            .collect();
        let shifted_sum: f64 = shifted.iter().sum();
        if shifted_sum <= 0.0 {
            return;
        }
        for x in &mut shifted {
            *x /= shifted_sum;
        }
        let value_sum: f64 = sel.values.iter().sum();
        let value_non_pass_sum: f64 = sel
            .locs
            .iter()
            .zip(&sel.values)
            .filter(|&(&l, _)| l != Loc::PASS)
            .map(|(_, &v)| v)
            .sum();
        if p.human_sl_chosen_move_ignore_pass {
            let shifted_non_pass_sum: f64 = sel
                .locs
                .iter()
                .zip(&shifted)
                .filter(|&(&l, _)| l != Loc::PASS)
                .map(|(_, &x)| x)
                .sum();
            if shifted_non_pass_sum > 0.0 {
                for (x, &loc) in shifted.iter_mut().zip(&sel.locs) {
                    *x = if loc == Loc::PASS {
                        (value_sum - value_non_pass_sum) / value_sum
                    } else {
                        *x / shifted_non_pass_sum * value_non_pass_sum / value_sum
                    };
                }
            }
        }
        for (v, &x) in sel.values.iter_mut().zip(&shifted) {
            *v += p.human_sl_chosen_move_prop * (value_sum * x - *v);
        }
    }

    /// Lowers each root child but the best to the weight at which its selection value would
    /// have equalled the best's. Part of KataGo `Search::getPlaySelectionValues`.
    #[expect(
        clippy::too_many_arguments,
        reason = "the parts of KataGo's function it uses"
    )]
    fn reduce_root_play_selection_values(
        &self,
        node: &SearchNode,
        children: &[Child<'_>],
        sel: &mut PlaySelection,
        total_child_weight: f64,
        best_idx: usize,
        best_weight: f64,
        suppress_pass: bool,
    ) {
        let nn = node.get_nn_output().expect("the root was evaluated");
        let policy = nn.get_policy_probs_maybe_noised();
        // The policy mass does not matter: the FPU value is not used here.
        let fpu = self.fpu_value_for_children(node, self.root_pla, true, 1.0);
        let ctx = ParentContext {
            explore_scaling: self
                .explore_scaling(total_child_weight, fpu.parent_utility_stdev_factor),
            total_child_weight,
            fpu_value: fpu.value,
            parent_weight_per_visit: fpu.parent_weight_per_visit,
            max_child_weight: best_weight,
            count_edge_visit: true,
            is_during_search: false,
        };
        let best = children[best_idx];
        let best_value = self.explore_selection_value_of_child(
            node,
            policy,
            best.node,
            best.move_loc,
            best.edge_visits,
            &ctx,
            None,
        );
        for (i, c) in children.iter().enumerate() {
            if suppress_pass && c.move_loc == Loc::PASS {
                sel.values[i] = 0.0;
            } else if i != best_idx {
                sel.values[i] = self
                    .reduced_play_selection_weight(
                        node,
                        policy,
                        c.node,
                        c.move_loc,
                        ctx.explore_scaling,
                        c.edge_visits,
                        best_value,
                    )
                    .ceil();
            }
        }
    }

    /// Raises the child with the best lower confidence bound to the weight it needs to be
    /// chosen. Part of KataGo `Search::getPlaySelectionValues`.
    fn apply_lcb(
        &self,
        node: &SearchNode,
        children: &[Child<'_>],
        sel: &mut PlaySelection,
        best_weight: f64,
    ) {
        let p = &self.params;
        let (mut best_lcb, mut best_lcb_idx) = (-1e10, None);
        for (i, c) in children.iter().enumerate() {
            let (lcb, radius) = self.self_utility_lcb_and_radius(node, c);
            sel.lcb.push(lcb);
            sel.radius.push(radius);
            let w = sel.values[i];
            if w > 0.0 && w >= p.min_visit_prop_for_lcb * best_weight && lcb > best_lcb {
                best_lcb = lcb;
                best_lcb_idx = Some(i);
            }
        }
        let Some(best) = best_lcb_idx else {
            return;
        };
        if !p.use_lcb_for_selection || (!p.use_non_buggy_lcb && best == 0) {
            return;
        }
        let mut adjusted = sel.values[best];
        for i in 0..sel.values.len() {
            if i == best {
                continue;
            }
            let excess = best_lcb - sel.lcb[i];
            if excess < 0.0 {
                continue;
            }
            let radius = sel.radius[i];
            let factor = (radius + excess) / (radius + 0.20 * excess);
            adjusted = adjusted.max(factor * factor * sel.values[i]);
        }
        sel.values[best] = adjusted;
    }

    /// With no children, the legal root moves by their policy. Part of KataGo
    /// `Search::getPlaySelectionValues`.
    fn add_direct_policy_moves(
        &self,
        policy: &[f32],
        sel: &mut PlaySelection,
        suppress_pass: bool,
    ) {
        let (x_size, y_size) = (self.root_board.x_size(), self.root_board.y_size());
        for obey_allowed_root_move in [true, false] {
            for (pos, &prob) in policy.iter().enumerate() {
                let loc = pos_to_loc(pos, x_size, y_size, self.nn_x_len, self.nn_y_len);
                if loc == Loc::NULL
                    || prob < 0.0
                    || !self
                        .root_hist
                        .is_legal(&self.root_board, loc, self.root_pla)
                    || (obey_allowed_root_move && !self.is_allowed_root_move(loc))
                    || self.is_avoided_at_root(loc)
                {
                    continue;
                }
                sel.locs.push(loc);
                sel.values.push(if suppress_pass && loc == Loc::PASS {
                    0.0
                } else {
                    f64::from(prob)
                });
            }
            if !sel.locs.is_empty() {
                return;
            }
        }
    }

    /// The lower confidence bound of a child's utility for the parent's player, and its
    /// radius. KataGo `Search::getSelfUtilityLCBAndRadius`.
    fn self_utility_lcb_and_radius(&self, parent: &SearchNode, c: &Child<'_>) -> (f64, f64) {
        let s = &c.stats();
        let radius_max = 2.0 * self.utility_radius() * self.params.lcb_stdevs;
        let mut weight_sum = s.get_child_weight(c.edge_visits);
        let mut weight_sq_sum = s.get_child_weight_sq(c.edge_visits);
        if s.visits <= 0 || weight_sum <= 0.0 || weight_sq_sum <= 0.0 {
            return (-radius_max, radius_max);
        }
        let utility_range_radius = self.utility_radius();
        let ess = weight_sum * weight_sum / weight_sq_sum;
        // A prior of small weight that the variance is the largest it can be.
        let prior_weight = weight_sum / (ess * ess * ess);
        let mut utility_sq_avg = s.utility_sq_avg.max(s.utility_avg * s.utility_avg + 1e-8);
        utility_sq_avg = (utility_sq_avg * weight_sum
            + (utility_sq_avg + utility_range_radius * utility_range_radius) * prior_weight)
            / (weight_sum + prior_weight);
        weight_sum += prior_weight;
        weight_sq_sum += prior_weight * prior_weight;
        let ess = weight_sum * weight_sum / weight_sq_sum;
        let bonus = self.ending_white_score_bonus(parent, c.move_loc);
        let utility_with_bonus =
            s.utility_avg + self.score_utility_diff(s.score_mean_avg, s.score_mean_sq_avg, bonus);
        let self_utility = if parent.next_pla == Player::White {
            utility_with_bonus
        } else {
            -utility_with_bonus
        };
        let variance = utility_sq_avg - s.utility_avg * s.utility_avg;
        let radius = (variance / ess).sqrt() * self.params.lcb_stdevs;
        (self_utility - radius, radius)
    }

    /// The values of each root move, in the order to show them, with each move repeated for
    /// the root's symmetries. KataGo `Search::getAnalysisData` with `minMovesToTryToGet` 0
    /// and `duplicateForSymmetries`.
    fn analysis_data(&self, max_pv_depth: usize) -> Vec<AnalysisData<'_>> {
        let Some(node) = self.root() else {
            return Vec::new();
        };
        let children = children_of(node);
        if children.is_empty() {
            return Vec::new();
        }
        let sel = self
            .play_selection_values(node, false, true, false)
            .unwrap_or_else(|| {
                let radius = 2.0 * self.utility_radius() * self.params.lcb_stdevs;
                let n = children.len();
                PlaySelection {
                    locs: children.iter().map(|c| c.move_loc).collect(),
                    values: vec![0.0; n],
                    lcb: vec![-radius; n],
                    radius: vec![radius; n],
                }
            });
        let nn = node.get_nn_output().expect("the root was evaluated");
        let policy = nn.get_policy_probs_maybe_noised();
        let mass_visited: f64 = children
            .iter()
            .map(|c| f64::from(policy[self.pos(c.move_loc)]).max(0.0))
            .sum();
        let s = &NodeStats::from_atomic(&node.stats);
        let fpu = self.fpu_value_for_children(node, node.next_pla, true, mass_visited);
        let parent = ParentValues {
            fpu_value: fpu.value,
            utility: fpu.parent_utility,
            win_loss_value: s.win_loss_value_avg,
            score_mean: s.score_mean_avg,
            score_stdev: score_value::score_stdev(s.score_mean_avg, s.score_mean_sq_avg),
            lead: s.lead_avg,
        };
        let mut buf: Vec<AnalysisData<'_>> = children
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let mut data = self.analysis_data_of_child(
                    c,
                    f64::from(policy[self.pos(c.move_loc)]),
                    &parent,
                    max_pv_depth,
                );
                data.play_selection_value = sel.values[i];
                data.lcb = if node.next_pla == Player::Black {
                    -sel.lcb[i]
                } else {
                    sel.lcb[i]
                };
                data.radius = sel.radius[i];
                data
            })
            .collect();
        buf.sort_by(analysis_order);
        if self.params.root_symmetry_pruning && self.root_symmetries.len() > 1 {
            buf = self.duplicate_for_symmetries(buf);
        }
        for (i, data) in buf.iter_mut().enumerate() {
            data.order = i;
        }
        buf
    }

    /// Each move under each of the root's symmetries, once. Part of KataGo
    /// `Search::getAnalysisData`.
    fn duplicate_for_symmetries<'n>(&self, buf: Vec<AnalysisData<'n>>) -> Vec<AnalysisData<'n>> {
        let (x_size, y_size) = (self.root_board.x_size(), self.root_board.y_size());
        let mut done = HashSet::new();
        let mut out = Vec::new();
        for data in &buf {
            for &symmetry in &self.root_symmetries {
                let sym_move = sym_loc(data.move_loc, x_size, y_size, symmetry);
                if done.contains(&sym_move) || self.is_avoided_at_root(sym_move) {
                    continue;
                }
                done.insert(sym_move);
                let mut d = data.clone();
                d.move_loc = sym_move;
                if symmetry != 0 {
                    d.is_symmetry_of = data.move_loc;
                }
                d.symmetry = symmetry;
                for loc in &mut d.pv {
                    *loc = sym_loc(*loc, x_size, y_size, symmetry);
                }
                out.push(d);
            }
        }
        out
    }

    /// KataGo `Search::getAnalysisDataOfSingleChild`.
    fn analysis_data_of_child<'n>(
        &self,
        c: &Child<'n>,
        policy_prior: f64,
        parent: &ParentValues,
        max_pv_depth: usize,
    ) -> AnalysisData<'n> {
        let s = &c.stats();
        let mut data = AnalysisData {
            move_loc: c.move_loc,
            num_visits: c.edge_visits,
            play_selection_value: 0.0,
            lcb: 0.0,
            radius: 0.0,
            utility: s.utility_avg,
            win_loss_value: s.win_loss_value_avg,
            no_result_value: s.no_result_value_avg,
            score_mean: s.score_mean_avg,
            score_stdev: score_value::score_stdev(s.score_mean_avg, s.score_mean_sq_avg),
            lead: s.lead_avg,
            weight_sum: s.get_child_weight(c.edge_visits),
            child_visits: s.visits,
            child_weight_sum: s.weight_sum,
            policy_prior,
            order: 0,
            is_symmetry_of: Loc::NULL,
            symmetry: 0,
            pv: vec![c.move_loc],
            pv_visits: vec![s.visits],
            pv_edge_visits: vec![c.edge_visits],
            node: Some(c.node),
        };
        if s.visits <= 0 || s.weight_sum <= 1e-30 {
            data.utility = parent.fpu_value;
            #[expect(clippy::float_cmp, reason = "KataGo tests for exactly 1")]
            let win_loss = if self.params.win_loss_utility_factor == 1.0 {
                parent.win_loss_value + (parent.fpu_value - parent.utility)
            } else {
                0.0
            };
            data.win_loss_value = win_loss.clamp(-1.0, 1.0);
            data.no_result_value = 0.0;
            data.score_mean = parent.score_mean;
            data.score_stdev = parent.score_stdev;
            data.lead = parent.lead;
            data.weight_sum = 0.0;
        }
        self.append_pv(&mut data, c.node, max_pv_depth);
        data
    }

    /// Follows the most chosen moves from `node`. KataGo `Search::appendPV`.
    fn append_pv(&self, data: &mut AnalysisData<'_>, mut node: &SearchNode, max_depth: usize) {
        for _ in 0..max_depth {
            let Some(sel) = self.play_selection_values(node, true, false, false) else {
                return;
            };
            let mut best: Option<usize> = None;
            let mut max_value = POLICY_ILLEGAL_SELECTION_VALUE;
            for (i, &v) in sel.values.iter().enumerate() {
                if v > max_value {
                    max_value = v;
                    best = Some(i);
                }
            }
            let Some(best) = best else {
                return;
            };
            let loc = sel.locs[best];
            if loc == Loc::NULL {
                return;
            }
            let Some(child) = children_of(node).get(best).copied() else {
                data.pv.push(loc);
                data.pv_visits.push(0);
                data.pv_edge_visits.push(0);
                return;
            };
            node = child.node;
            data.pv.push(loc);
            data.pv_visits
                .push(node.stats.visits.load(std::sync::atomic::Ordering::Acquire));
            data.pv_edge_visits.push(child.edge_visits);
        }
    }

    /// The length of a principal variation up to and including the move that leaves the root's
    /// phase.
    /// KataGo `AnalysisData::getPVLenUpToPhaseEnd`.
    fn pv_len_up_to_phase_end(&self, pv: &[Loc]) -> usize {
        let mut board = self.root_board.clone();
        let mut hist = self.root_hist.clone();
        let mut pla = self.root_pla;
        for (j, &loc) in pv.iter().enumerate() {
            hist.make_board_move_assume_legal(&mut board, loc, pla, false);
            pla = pla.opp();
            if hist.encore_phase != self.root_hist.encore_phase {
                return j + 1;
            }
        }
        pv.len()
    }

    /// White's ownership averaged over the tree below `node`, and its standard deviation,
    /// by net position. KataGo `Search::getAverageAndStandardDeviationTreeOwnership`.
    fn tree_ownership(&self, node: &SearchNode) -> (Vec<f64>, Vec<f64>) {
        let len = self.nn_x_len * self.nn_y_len;
        let mut avg = vec![0.0; len];
        let mut sq = vec![0.0; len];
        let visits = node.stats.visits.load(std::sync::atomic::Ordering::Acquire);
        let min_prop = 0.5 / (visits.max(1) as f64).powf(0.75);
        let prune_prop = min_prop * 0.01;
        let mut accumulate = |owner: &[f32], prop: f64| {
            for ((a, s), &o) in avg.iter_mut().zip(sq.iter_mut()).zip(owner) {
                let o = f64::from(o);
                *a += prop * o;
                *s += prop * o * o;
            }
        };
        let mut graph_path = HashSet::new();
        self.traverse_for_ownership(
            min_prop,
            prune_prop,
            1.0,
            node,
            &mut graph_path,
            &mut accumulate,
        );
        let stdev = avg
            .iter()
            .zip(&sq)
            .map(|(&a, &s)| (s - a * a).max(0.0).sqrt())
            .collect();
        (avg, stdev)
    }

    /// KataGo `Search::traverseTreeForOwnership`. Returns whether anything was added.
    fn traverse_for_ownership(
        &self,
        min_prop: f64,
        prune_prop: f64,
        desired_prop: f64,
        node: &SearchNode,
        graph_path: &mut HashSet<*const SearchNode>,
        accumulate: &mut dyn FnMut(&[f32], f64),
    ) -> bool {
        let Some(nn) = node.get_nn_output() else {
            return false;
        };
        let children = children_of(node);
        let owner = nn
            .white_owner_map
            .as_deref()
            .expect("the search keeps ownership");
        if desired_prop < min_prop || children.is_empty() || !graph_path.insert(ptr::from_ref(node))
        {
            accumulate(owner, desired_prop);
            return true;
        }
        let weights: Vec<f64> = children
            .iter()
            .map(|c| c.stats().get_child_weight(c.edge_visits))
            .collect();
        let relative_sum: f64 = weights.iter().map(|w| w * w).sum();
        let children_sum: f64 = weights.iter().sum();
        let parent_weight = self.weight_from_nn_output(nn).max(1e-10);
        let desired_from_children = desired_prop * children_sum / (children_sum + parent_weight);
        let mut self_prop = desired_prop * parent_weight / (children_sum + parent_weight);
        if desired_from_children <= 0.0 || relative_sum <= 0.0 {
            self_prop += desired_from_children;
        } else {
            for (c, w) in children.iter().zip(&weights) {
                let from_child = w * w / relative_sum * desired_from_children;
                if from_child < prune_prop
                    || !self.traverse_for_ownership(
                        min_prop, prune_prop, from_child, c.node, graph_path, accumulate,
                    )
                {
                    self_prop += from_child;
                }
            }
        }
        graph_path.remove(&ptr::from_ref(node));
        accumulate(owner, self_prop);
        true
    }

    /// The tree ownership on the board for the perspective, under `symmetry`, rounded. KataGo
    /// `Search::getAverageAndStandardDeviationTreeOwnership(perspective, node, symmetry)`.
    fn ownership_output(&self, node: &SearchNode, symmetry: i32, flip: f64) -> (Value, Value) {
        let (avg, stdev) = self.tree_ownership(node);
        let (x_size, y_size) = (self.root_board.x_size(), self.root_board.y_size());
        let mut out = vec![0.0; x_size * y_size];
        let mut out_stdev = vec![0.0; x_size * y_size];
        for y in 0..y_size {
            for x in 0..x_size {
                let pos = xy_to_pos(x, y, self.nn_x_len);
                let sym = sym_loc_xy(x, y, x_size, y_size, symmetry);
                let sym_pos = sym.y(x_size) as usize * x_size + sym.x(x_size) as usize;
                out[sym_pos] = round_static(avg[pos] * flip, 1_000_000.0);
                out_stdev[sym_pos] = round_static(stdev[pos], 1_000_000.0);
            }
        }
        (json!(out), json!(out_stdev))
    }

    /// The analysis engine's answer fields: `moveInfos`, `rootInfo`, and if asked, `policy`
    /// and `ownership`. `None` before the root is evaluated. KataGo `Search::getAnalysisJson`.
    #[must_use]
    pub fn analysis_json(&self, options: AnalysisOptions) -> Option<Map<String, Value>> {
        let root = self.root()?;
        let nn = root.get_nn_output()?;
        let flip = if options.perspective.unwrap_or(self.root_pla) == Player::Black {
            -1.0
        } else {
            1.0
        };
        let move_infos = self
            .analysis_data(options.analysis_pv_len)
            .iter()
            .map(|d| self.move_info(d, &options, flip))
            .collect();
        let values = self.pruned_root_values()?;
        let mut ret = Map::new();
        ret.insert("moveInfos".to_owned(), Value::Array(move_infos));
        let human = root.get_human_output();
        ret.insert(
            "rootInfo".to_owned(),
            self.root_info(nn, human, &values, flip),
        );
        if options.include_policy {
            ret.insert("policy".to_owned(), self.policy_json(nn));
            if let Some(human) = human {
                ret.insert("humanPolicy".to_owned(), self.policy_json(human));
            }
        }
        if options.include_ownership || options.include_ownership_stdev {
            let (ownership, stdev) = self.ownership_output(root, 0, flip);
            if options.include_ownership {
                ret.insert("ownership".to_owned(), ownership);
            }
            if options.include_ownership_stdev {
                ret.insert("ownershipStdev".to_owned(), stdev);
            }
        }
        Some(ret)
    }

    /// One entry of `moveInfos`. Part of KataGo `Search::getAnalysisJson`.
    fn move_info(&self, d: &AnalysisData<'_>, options: &AnalysisOptions, flip: f64) -> Value {
        let r = |x: f64| round_dynamic(x, OUTPUT_PRECISION);
        let mut winrate = 0.5 * (1.0 + d.win_loss_value);
        // KataGo PlayUtils::getHackedLCBForWinrate: the utility's radius on the winrate scale.
        let radius_scale =
            self.params.win_loss_utility_factor / (self.utility_radius() + 1.0e-20) * 0.5;
        let mut lcb = if self.root_pla == Player::White {
            winrate - d.radius * radius_scale
        } else {
            winrate + d.radius * radius_scale
        };
        if flip < 0.0 {
            winrate = 1.0 - winrate;
            lcb = 1.0 - lcb;
        }
        let (x_size, y_size) = (self.root_board.x_size(), self.root_board.y_size());
        let name = |l: Loc| location::to_string(l, x_size, y_size);
        let pv_len = if options.prevent_encore && d.pv.contains(&Loc::PASS) {
            self.pv_len_up_to_phase_end(&d.pv)
        } else {
            d.pv.len()
        };
        let mut info = Map::new();
        let mut put = |k: &str, v: Value| {
            info.insert(k.to_owned(), v);
        };
        put("move", json!(name(d.move_loc)));
        put("visits", json!(d.child_visits));
        put("weight", json!(r(d.child_weight_sum)));
        put("utility", json!(r(d.utility * flip)));
        put("winrate", json!(r(winrate)));
        put("scoreMean", json!(r(d.lead * flip)));
        put("scoreSelfplay", json!(r(d.score_mean * flip)));
        put("scoreLead", json!(r(d.lead * flip)));
        put("scoreStdev", json!(r(d.score_stdev)));
        if options.include_no_result_value {
            put("noResultValue", json!(r(d.no_result_value)));
        }
        put("prior", json!(r(d.policy_prior)));
        if let Some(human) = self.root().and_then(SearchNode::get_human_output) {
            let prob = f64::from(human.policy_probs[self.pos(d.move_loc)]).max(0.0);
            put("humanPrior", json!(r(prob)));
        }
        put("lcb", json!(r(lcb)));
        put("utilityLcb", json!(r(d.lcb * flip)));
        put("order", json!(d.order));
        if d.is_symmetry_of != Loc::NULL {
            put("isSymmetryOf", json!(name(d.is_symmetry_of)));
        }
        put("edgeVisits", json!(d.num_visits));
        put("edgeWeight", json!(r(d.weight_sum)));
        put("playSelectionValue", json!(r(d.play_selection_value)));
        put(
            "pv",
            json!(d.pv[..pv_len].iter().map(|&l| name(l)).collect::<Vec<_>>()),
        );
        if options.include_pv_visits {
            put("pvVisits", json!(d.pv_visits[..pv_len]));
            put("pvEdgeVisits", json!(d.pv_edge_visits[..pv_len]));
        }
        if (options.include_moves_ownership || options.include_moves_ownership_stdev)
            && let Some(node) = d.node
        {
            let (ownership, stdev) = self.ownership_output(node, d.symmetry, flip);
            if options.include_moves_ownership {
                put("ownership", ownership);
            }
            if options.include_moves_ownership_stdev {
                put("ownershipStdev", stdev);
            }
        }
        Value::Object(info)
    }

    /// The `rootInfo` object of `Search::getAnalysisJson`.
    fn root_info(
        &self,
        nn: &NNOutput,
        human: Option<&NNOutput>,
        v: &ReportedSearchValues,
        flip: f64,
    ) -> Value {
        let r = |x: f64| round_dynamic(x, OUTPUT_PRECISION);
        let f = f64::from;
        let wsm = f(nn.white_score_mean);
        let (this_hash, sym_hash) = self.root_hashes();
        let mut info = json!({
            "visits": v.visits,
            "weight": v.weight,
            "winrate": r(0.5 + 0.5 * v.win_loss_value * flip),
            "scoreSelfplay": r(v.expected_score * flip),
            "scoreLead": r(v.lead * flip),
            "scoreStdev": r(v.expected_score_stdev),
            "utility": r(v.utility * flip),
            "rawWinrate": r(0.5 + 0.5 * (f(nn.white_win_prob) - f(nn.white_loss_prob)) * flip),
            "rawLead": r(f(nn.white_lead) * flip),
            "rawScoreSelfplay": r(wsm * flip),
            "rawScoreSelfplayStdev": r((f(nn.white_score_mean_sq) - wsm * wsm).max(0.0).sqrt()),
            "rawNoResultProb": r(f(nn.white_no_result_prob)),
            "rawStWrError": r(f(nn.shortterm_winloss_error) * 0.5),
            "rawStScoreError": r(f(nn.shortterm_score_error)),
            "rawVarTimeLeft": r(f(nn.var_time_left)),
            "thisHash": this_hash,
            "symHash": sym_hash,
            "currentPlayer": self.root_pla.short_name(),
        });
        if let (Some(h), Value::Object(info)) = (human, &mut info) {
            let hsm = f(h.white_score_mean);
            let mut put = |k: &str, x: f64| {
                info.insert(k.to_owned(), json!(r(x)));
            };
            put(
                "humanWinrate",
                0.5 + 0.5 * (f(h.white_win_prob) - f(h.white_loss_prob)) * flip,
            );
            put("humanScoreMean", hsm * flip);
            put(
                "humanScoreStdev",
                (f(h.white_score_mean_sq) - hsm * hsm).max(0.0).sqrt(),
            );
            put("humanStWrError", f(h.shortterm_winloss_error) * 0.5);
            put("humanStScoreError", f(h.shortterm_score_error));
        }
        info
    }

    /// The hash of the root with the simple ko, and the smallest over the symmetries.
    fn root_hashes(&self) -> (String, String) {
        let this_hash = self.root_board.sit_hash_with_simple_ko(self.root_pla);
        let sym_hash = (1..NUM_SYMMETRIES)
            .map(|s| sym_board(&self.root_board, s).sit_hash_with_simple_ko(self.root_pla))
            .fold(this_hash, std::cmp::min);
        (this_hash.to_string(), sym_hash.to_string())
    }

    /// The raw policy, row by row, then pass. KataGo `Search::getPolicy`.
    fn policy_json(&self, nn: &NNOutput) -> Value {
        let (x_size, y_size) = (self.root_board.x_size(), self.root_board.y_size());
        let (nn_x_len, nn_y_len) = (nn.nn_x_len, nn.nn_y_len);
        let mut policy: Vec<Value> = (0..y_size)
            .flat_map(|y| (0..x_size).map(move |x| xy_to_pos(x, y, nn_x_len)))
            .map(|pos| round_dynamic(f64::from(nn.policy_probs[pos]), OUTPUT_PRECISION).into())
            .collect();
        let pass_pos = loc_to_pos(Loc::PASS, x_size, nn_x_len, nn_y_len);
        policy.push(round_dynamic(f64::from(nn.policy_probs[pass_pos]), OUTPUT_PRECISION).into());
        Value::Array(policy)
    }
}
