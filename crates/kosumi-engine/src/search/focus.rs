//! Root focus: moves at the root that get extra search, which may change while the search
//! runs. KataGo 1.19.0 `Search::FocusMoves` (`cpp/search/search.h`) and the focus parts of
//! `search.cpp`, `searchhelpers.cpp` and `searchexplorehelpers.cpp`.

use std::sync::{Arc, PoisonError, RwLock};

use super::params::SearchParams;
use super::searcher::{Search, SearchThread};
use crate::game::board::{Board, Loc, MAX_ARR_SIZE};
use crate::nn::symmetry::sym_loc;

/// The highest probability of a focus playout, so that the limits on visits and playouts are
/// still reached. KataGo `Search::MAX_ROOT_FOCUS_PROB`.
const MAX_ROOT_FOCUS_PROB: f64 = 0.99;
/// The highest weight of one move, so that the sum stays finite. KataGo
/// `Search::MAX_ROOT_FOCUS_WEIGHT`.
const MAX_ROOT_FOCUS_WEIGHT: f64 = 1e30;

/// The moves to focus on. KataGo `Search::FocusMoves`.
#[derive(Debug, Clone, PartialEq)]
struct FocusMoves {
    /// Each move with its weight.
    moves: Vec<(Loc, f64)>,
    prob: f64,
}

/// Moves at the root that get extra search. With the given probability, each playout from the
/// root goes into one of them instead, chosen at random by weight, as a visit that counts
/// neither for the root's value nor for the limits on visits and playouts.
///
/// It may be set at any time, also while a search that was given it runs. KataGo
/// `Search::rootFocus`.
#[derive(Debug, Default)]
pub struct RootFocus {
    // KataGo swaps an atomic pointer and frees the old structs after the search; here each
    // playout holds the moves it read.
    current: RwLock<Option<Arc<FocusMoves>>>,
}

impl RootFocus {
    /// Focuses on `moves`, each with a positive weight, with probability `prob`. No moves or a
    /// probability of 0 cancels the focus. KataGo `Search::setRootFocus`.
    pub fn set(&self, moves: &[(Loc, f64)], prob: f64) {
        let focus = (!moves.is_empty() && prob > 0.0).then(|| {
            Arc::new(FocusMoves {
                moves: moves
                    .iter()
                    .map(|&(loc, weight)| (loc, weight.min(MAX_ROOT_FOCUS_WEIGHT)))
                    .collect(),
                prob: prob.min(MAX_ROOT_FOCUS_PROB),
            })
        });
        *self.current.write().unwrap_or_else(PoisonError::into_inner) = focus;
    }

    fn load(&self) -> Option<Arc<FocusMoves>> {
        self.current
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

/// For each location, the one that the search explores for a move there at the root: itself,
/// or its copy that is not pruned as a duplicate under the root's symmetries, or
/// [`Loc::NULL`] if there is none. KataGo `Search::computeRootSymRepresentativeLocs`.
pub(super) fn root_sym_representative_locs(
    params: &SearchParams,
    board: &Board,
    root_sym_dup_loc: &[bool],
    root_symmetries: &[i32],
) -> Vec<Loc> {
    let mut representative = vec![Loc::NULL; MAX_ARR_SIZE];
    representative[Loc::PASS.i()] = Loc::PASS;
    for loc in board.locs() {
        representative[loc.i()] = if params.root_symmetry_pruning && root_sym_dup_loc[loc.i()] {
            root_symmetries
                .iter()
                .map(|&symmetry| sym_loc(loc, board.x_size(), board.y_size(), symmetry))
                .find(|l| !root_sym_dup_loc[l.i()])
                .unwrap_or(Loc::NULL)
        } else {
            loc
        };
    }
    representative
}

impl Search<'_> {
    /// The root child that this playout from the root is redirected into, if it is. Focus
    /// moves that cannot be searched at the root get no weight; if none can, the playout is a
    /// normal one. Part of KataGo `Search::selectBestChildToDescend`.
    pub(super) fn draw_focus_target(&self, thread: &mut SearchThread) -> Option<Loc> {
        // No random number is drawn without a focus.
        let focus = self.root_focus.as_ref()?.load()?;
        if thread.rand.next_f64() >= focus.prob {
            return None;
        }
        let mut cum_weight = 0.0;
        let cum_weights: Vec<f64> = focus
            .moves
            .iter()
            .map(|&(loc, weight)| {
                if self.root_focus_target_of(loc).is_some() {
                    cum_weight += weight;
                }
                cum_weight
            })
            .collect();
        if cum_weight <= 0.0 {
            return None;
        }
        let idx = thread.rand.next_index_cumulative(&cum_weights);
        self.root_focus_target_of(focus.moves[idx].0)
    }

    /// The move that the search explores at the root for a focus on `loc`. KataGo's
    /// `rootFocusTargetOf`.
    fn root_focus_target_of(&self, loc: Loc) -> Option<Loc> {
        if !self
            .root_hist
            .is_legal(&self.root_board, loc, self.root_pla)
            || self.is_avoided_at_root(loc)
        {
            return None;
        }
        let target = self.root_sym_representative_loc[loc.i()];
        (target != Loc::NULL && self.is_allowed_root_move(target)).then_some(target)
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::atomic::Ordering;

    use super::*;
    use crate::game::board::Player;
    use crate::game::history::{BoardHistory, BoardHistoryModes};
    use crate::game::rules::Rules;
    use crate::nn::backend::BackendKind;
    use crate::nn::compute::WeightPrecision;
    use crate::nn::desc::ModelDesc;
    use crate::nn::eval::NNEvaluator;
    use crate::search::searcher::DuringSearchReports;

    const MAX_VISITS: i64 = 30;

    fn evaluator() -> NNEvaluator {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let desc = ModelDesc::load(
            &root.join("reference/model/kata1-b10c128-s1141046784-d204142634.txt.gz"),
        )
        .unwrap();
        NNEvaluator::new(&desc, 9, 9, BackendKind::Cpu, WeightPrecision::F32).unwrap()
    }

    /// A search of the empty 9x9 board with black to move.
    fn empty_board_search(evaluator: &NNEvaluator, symmetry_pruning: bool) -> Search<'_> {
        let params = SearchParams {
            max_visits: MAX_VISITS,
            root_symmetry_pruning: symmetry_pruning,
            ..SearchParams::default()
        };
        let board = Board::new(9, 9).unwrap();
        let rules = Rules::parse("tromp-taylor").unwrap();
        let hist = BoardHistory::new(
            &board,
            Player::Black,
            rules,
            0,
            BoardHistoryModes::default(),
        );
        let mut search = Search::new(params, evaluator, Player::Black, &board, &hist, false);
        search.set_rand_seed("focus", 1);
        search
    }

    /// The visits of the root's child at `loc` and of the edge to it.
    fn visits_of(search: &Search<'_>, loc: Loc) -> Option<(i64, i64)> {
        let root = search.root().unwrap();
        root.get_children()
            .iter()
            .find(|(p, _)| p.get_move_loc() == loc)
            .map(|(p, c)| (c.stats.visits.load(Ordering::Acquire), p.get_edge_visits()))
    }

    #[test]
    fn a_focus_is_bounded_and_can_be_cancelled() {
        let focus = RootFocus::default();
        assert_eq!(focus.load(), None);
        focus.set(&[(Loc::PASS, 1e40)], 1.0);
        assert_eq!(
            focus.load().as_deref(),
            Some(&FocusMoves {
                moves: vec![(Loc::PASS, MAX_ROOT_FOCUS_WEIGHT)],
                prob: MAX_ROOT_FOCUS_PROB,
            })
        );
        focus.set(&[(Loc::PASS, 1.0)], 0.0);
        assert_eq!(focus.load(), None);
        focus.set(&[(Loc::PASS, 1.0)], 0.5);
        focus.set(&[], 0.5);
        assert_eq!(focus.load(), None);
    }

    #[test]
    fn focus_visits_go_to_the_move_without_counting() {
        let evaluator = evaluator();
        let corner = Loc::new(0, 0, 9);
        let mut plain = empty_board_search(&evaluator, false);
        plain.run().unwrap();
        assert_eq!(visits_of(&plain, corner), None);

        let focus = Arc::new(RootFocus::default());
        // The search ends although focus playouts do not count for `maxVisits`.
        focus.set(&[(corner, 1.0)], 1.0);
        let mut search = empty_board_search(&evaluator, false);
        search.set_root_focus(focus);
        search.run().unwrap();
        assert_eq!(search.root_visits(), MAX_VISITS);
        let (visits, edge_visits) = visits_of(&search, corner).unwrap();
        assert!(visits > MAX_VISITS, "{visits}");
        assert_eq!(edge_visits, 0);
    }

    #[test]
    fn a_focus_on_moves_not_searchable_changes_nothing() {
        let evaluator = evaluator();
        let corner = Loc::new(0, 0, 9);
        // With the focus, or without one: each child's move and visits.
        let children = |focus: Option<Arc<RootFocus>>| -> Vec<(Loc, i64, i64)> {
            let mut search = empty_board_search(&evaluator, false);
            let mut avoid = vec![0; MAX_ARR_SIZE];
            avoid[corner.i()] = 1;
            search.set_avoid_move_until_by_loc(avoid, Vec::new());
            if let Some(focus) = focus {
                search.set_root_focus(focus);
            }
            search.run().unwrap();
            search
                .root()
                .unwrap()
                .get_children()
                .iter()
                .map(|(p, c)| {
                    let visits = c.stats.visits.load(Ordering::Acquire);
                    (p.get_move_loc(), visits, p.get_edge_visits())
                })
                .collect()
        };
        let focus = Arc::new(RootFocus::default());
        focus.set(&[(corner, 1.0)], 0.9);
        assert_eq!(children(Some(focus)), children(None));
    }

    #[test]
    fn a_focus_on_an_illegal_move_changes_nothing() {
        let evaluator = evaluator();
        let search = empty_board_search(&evaluator, false);
        let mut board = search.root_board.clone();
        let mut hist = search.root_hist.clone();
        let stone = Loc::new(4, 4, 9);
        hist.make_board_move_assume_legal(&mut board, stone, Player::Black, false);
        let params = SearchParams {
            max_visits: 2,
            ..SearchParams::default()
        };
        let mut search = Search::new(params, &evaluator, Player::White, &board, &hist, false);
        search.run().unwrap();
        assert_eq!(search.root_focus_target_of(stone), None);
        let empty = Loc::new(0, 0, 9);
        assert_eq!(search.root_focus_target_of(empty), Some(empty));
    }

    #[test]
    fn focus_visits_go_to_the_move_past_the_visit_cap() {
        let evaluator = evaluator();
        let corner = Loc::new(0, 0, 9);
        let focus = Arc::new(RootFocus::default());
        focus.set(&[(corner, 1.0)], 0.7);
        let mut search = empty_board_search(&evaluator, false);
        search.params.visit_cap_contempt = 2;
        search.params.visit_cap_contempt_pla = Some(Player::Black);
        search.set_root_focus(focus);
        search.run().unwrap();
        assert!(search.root().unwrap().visit_cap_snapshot.get().is_some());
        assert_eq!(search.root_visits(), MAX_VISITS);
        let (visits, edge_visits) = visits_of(&search, corner).unwrap();
        assert!(visits > MAX_VISITS / 2, "{visits}");
        assert_eq!(edge_visits, 0);
    }

    #[test]
    fn a_visit_cap_of_one_is_refused() {
        let evaluator = evaluator();
        let mut search = empty_board_search(&evaluator, false);
        search.params.visit_cap_contempt = 1;
        assert_eq!(
            search.run().unwrap_err().0,
            "visitCapContempt must be 0 or at least 2"
        );
    }

    #[test]
    fn a_focus_on_a_pruned_duplicate_searches_its_copy() {
        let evaluator = evaluator();
        let corners = [(0, 0), (8, 0), (0, 8), (8, 8)].map(|(x, y)| Loc::new(x, y, 9));
        for corner in corners {
            let focus = Arc::new(RootFocus::default());
            focus.set(&[(corner, 1.0)], 0.5);
            let mut search = empty_board_search(&evaluator, true);
            search.set_root_focus(focus);
            search.run().unwrap();
            let searched: Vec<Loc> = corners
                .into_iter()
                .filter(|&l| visits_of(&search, l).is_some())
                .collect();
            assert_eq!(searched.len(), 1);
            assert_eq!(search.root_sym_representative_loc[corner.i()], searched[0]);
        }
    }

    #[test]
    fn a_focus_set_during_a_search_takes_effect() {
        let evaluator = evaluator();
        let corner = Loc::new(0, 0, 9);
        let focus = Arc::new(RootFocus::default());
        let mut search = empty_board_search(&evaluator, false);
        // Ended by the report below, or by the time if the focus never takes effect.
        search.params.max_visits = i64::MAX / 2;
        search.params.max_time = 60.0;
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        search.set_stop(Arc::clone(&stop));
        search.set_root_focus(Arc::clone(&focus));
        let mut was_searched_before = false;
        let mut report = |s: &Search<'_>| {
            let found = visits_of(s, corner).is_some();
            if focus.load().is_none() {
                was_searched_before = found;
                focus.set(&[(corner, 1.0)], 0.9);
            } else if found {
                stop.store(true, Ordering::Release);
            }
        };
        search
            .run_with_reports(Some(DuringSearchReports {
                first_after: 0.0,
                period: 0.001,
                report: &mut report,
            }))
            .unwrap();
        assert!(!was_searched_before);
        assert!(visits_of(&search, corner).is_some());
    }
}
