//! The opponent modeled with few visits (`visitCapContempt`): once a node of the capped player
//! reaches the cap, its later visits keep the distribution it had then.
//! KataGo 1.19.0 `VisitCapSnapshot` (`cpp/search/searchnode.h`), and parts of `search.cpp` and
//! `searchexplorehelpers.cpp`.

use std::sync::atomic::Ordering;

use super::params::SearchParams;
use super::searcher::{Search, Selection};
use super::searchnode::ChildrenRef;
use crate::game::board::{Loc, Player};

/// The shares of the children's weight at a node of the capped player, taken when the node
/// reaches the cap. With threads it may include about one more visit per thread. KataGo
/// `VisitCapSnapshot`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct VisitCapSnapshot {
    /// The policy position and share of each child that had weight, by position. The shares
    /// sum to 1.
    entries: Vec<(usize, f64)>,
}

impl VisitCapSnapshot {
    pub(crate) fn new(mut entries: Vec<(usize, f64)>) -> Self {
        entries.sort_unstable_by_key(|&(pos, _)| pos);
        Self { entries }
    }

    /// The share of the child at `pos`, 0 if it had no weight. KataGo `getWeightFrac`.
    pub(crate) fn weight_frac(&self, pos: usize) -> f64 {
        self.entries
            .binary_search_by_key(&pos, |&(p, _)| p)
            .map_or(0.0, |i| self.entries[i].1)
    }
}

/// The player capped in a search for `pla`, or `None` without a cap. KataGo
/// `Search::getVisitCappedPla`, where the analysis engine searches for the root player.
pub(super) fn visit_capped_pla(params: &SearchParams, pla: Player) -> Option<Player> {
    (params.visit_cap_contempt > 0).then(|| params.visit_cap_contempt_pla.unwrap_or(pla.opp()))
}

impl Search<'_> {
    /// The cap on the visits of a node with `pla` to move, if any. KataGo
    /// `Search::getVisitCap`.
    pub(super) fn visit_cap(&self, pla: Player) -> Option<i64> {
        (visit_capped_pla(&self.params, self.root_pla) == Some(pla))
            .then_some(self.params.visit_cap_contempt)
    }

    /// Selects the child furthest behind its share of the snapshot, counting virtual losses as
    /// weight as PUCT does. Never makes a new child, except for a focus target. Selects none
    /// if no child has a share. KataGo `Search::selectChildToMatchVisitCapSnapshot`.
    pub(super) fn select_child_to_match_visit_cap_snapshot(
        &self,
        snapshot: &VisitCapSnapshot,
        children: ChildrenRef<'_>,
        policy: &[f32],
        parent_weight_per_visit: f64,
        focus_target: Option<Loc>,
    ) -> Selection {
        let mut sel = Selection {
            num_children_found: 0,
            best_child_idx: None,
            best_child_move_loc: Loc::NULL,
            count_edge_visit: focus_target.is_none(),
        };
        let mut shares: Vec<(Loc, f64, f64)> = Vec::new();
        let (mut total_weight, mut total_frac) = (0.0, 0.0);
        for (child_pointer, child) in children.iter() {
            let move_loc = child_pointer.get_move_loc_relaxed();
            let pos = self.pos(move_loc);
            let mut weight = if sel.count_edge_visit {
                child
                    .stats
                    .get_child_weight(child_pointer.get_edge_visits())
            } else {
                child.stats.weight_sum.load(Ordering::Acquire)
            };
            weight += f64::from(child.virtual_losses.load(Ordering::Acquire))
                * self.params.num_virtual_losses_per_thread;
            // Illegal moves get no share.
            let frac = if policy[pos] < 0.0 {
                0.0
            } else {
                snapshot.weight_frac(pos)
            };
            total_weight += weight;
            total_frac += frac;
            shares.push((move_loc, weight, frac));
        }
        sel.num_children_found = shares.len();

        if let Some(target) = focus_target {
            let Some(idx) = shares.iter().position(|&(loc, _, _)| loc == target) else {
                sel.best_child_idx = Some(sel.num_children_found);
                sel.best_child_move_loc = target;
                return sel;
            };
            if policy[self.pos(target)] >= 0.0 {
                sel.best_child_idx = Some(idx);
                sel.best_child_move_loc = target;
                return sel;
            }
            // The target is now illegal: choose as without a focus.
        }
        if total_frac <= 0.0 {
            return sel;
        }
        let new_total_weight = total_weight + parent_weight_per_visit;
        let mut max_deficit = -1e100;
        for (i, &(loc, weight, frac)) in shares.iter().enumerate() {
            if frac <= 0.0 {
                continue;
            }
            let deficit = frac / total_frac * new_total_weight - weight;
            if deficit > max_deficit {
                max_deficit = deficit;
                sel.best_child_idx = Some(i);
                sel.best_child_move_loc = loc;
            }
        }
        sel
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_snapshot_gives_the_share_of_each_position() {
        let s = VisitCapSnapshot::new(vec![(7, 0.25), (2, 0.5), (80, 0.25)]);
        assert_eq!([2, 7, 80].map(|pos| s.weight_frac(pos)), [0.5, 0.25, 0.25]);
        assert_eq!([0, 3, 81].map(|pos| s.weight_frac(pos)), [0.0; 3]);
    }

    #[test]
    fn the_opponent_is_capped_unless_a_player_is_named() {
        let mut params = SearchParams::default();
        assert_eq!(visit_capped_pla(&params, Player::Black), None);
        params.visit_cap_contempt_pla = Some(Player::Black);
        assert_eq!(visit_capped_pla(&params, Player::Black), None);
        params.visit_cap_contempt = 2;
        assert_eq!(
            visit_capped_pla(&params, Player::Black),
            Some(Player::Black)
        );
        params.visit_cap_contempt_pla = None;
        assert_eq!(
            visit_capped_pla(&params, Player::Black),
            Some(Player::White)
        );
    }
}
