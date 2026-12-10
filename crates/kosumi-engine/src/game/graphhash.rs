//! Hashes that identify a position with what can still happen from it, for sharing search
//! nodes between move orders. KataGo 1.18.1 `cpp/game/graphhash.cpp`.

use super::board::{Loc, Player};
use super::history::BoardHistory;
use crate::core::hash::{Hash128, nasam, split_mix64};

/// KataGo `CONSECPASS_MULT0` and `CONSECPASS_MULT1` in `GraphHash::getStateHash`.
const CONSEC_PASS_MULT0: u64 = 2_862_933_555_777_941_757;
const CONSEC_PASS_MULT1: u64 = 3_202_034_522_624_059_733;

/// The hash of the situation, with whether a pass ends the phase, whether the game is over and
/// the consecutive passes. KataGo `GraphHash::getStateHash`.
#[must_use]
pub fn state_hash(
    hist: &BoardHistory,
    next_player: Player,
    draw_equivalent_wins_for_white: f64,
) -> Hash128 {
    let board = hist.recent_board(0);
    let z = crate::game::board::zobrist();
    let mut hash = BoardHistory::situation_rules_and_ko_hash(
        board,
        hist,
        next_player,
        draw_equivalent_wins_for_white,
        hist.modes,
    );
    if hist.pass_would_end_phase(board, next_player) {
        hash ^= z.pass_ends_phase;
    }
    if hist.is_game_finished {
        hash ^= z.game_is_over;
    }
    // A negative count is converted as C++ converts it to `uint64_t`.
    let passes = i64::from(hist.consecutive_ending_passes) as u64;
    hash.hash0 = hash
        .hash0
        .wrapping_add(CONSEC_PASS_MULT0.wrapping_mul(passes));
    hash.hash1 = hash
        .hash1
        .wrapping_add(CONSEC_PASS_MULT1.wrapping_mul(passes));
    hash
}

/// The graph hash after the last move of `hist`, from the one before it. Past a repetition
/// bound the history no longer matters and only the state is hashed. KataGo
/// `GraphHash::getGraphHash`.
#[must_use]
pub fn graph_hash(
    prev_graph_hash: Hash128,
    hist: &BoardHistory,
    next_player: Player,
    rep_bound: usize,
    draw_equivalent_wins_for_white: f64,
) -> Hash128 {
    let board = hist.recent_board(0);
    let prev_move_loc = hist.move_history.last().map(|m| m.loc);
    let state = state_hash(hist, next_player, draw_equivalent_wins_for_white);
    match prev_move_loc {
        Some(loc) if loc != Loc::NULL && !board.simple_repetition_bound_gt(loc, rep_bound) => {
            let hash0 = split_mix64(prev_graph_hash.hash0 ^ prev_graph_hash.hash1);
            let hash1 = nasam(prev_graph_hash.hash1).wrapping_add(hash0);
            Hash128::new(
                hash0.wrapping_add(state.hash0),
                hash1.wrapping_add(state.hash1),
            )
        }
        _ => state,
    }
}

/// The graph hash of the end of `hist`, replaying it from the start. KataGo
/// `GraphHash::getGraphHashFromScratch`.
#[must_use]
pub fn graph_hash_from_scratch(
    hist_orig: &BoardHistory,
    next_player: Player,
    rep_bound: usize,
    draw_equivalent_wins_for_white: f64,
) -> Hash128 {
    let mut hist = hist_orig.copy_to_initial();
    let mut board = hist.recent_board(0).clone();
    let mut hash = Hash128::ZERO;
    for (m, &prevent_encore) in hist_orig
        .move_history
        .iter()
        .zip(hist_orig.prevent_encore_history())
    {
        hash = graph_hash(
            hash,
            &hist,
            m.pla,
            rep_bound,
            draw_equivalent_wins_for_white,
        );
        let ok = hist.make_board_move_tolerant(&mut board, m.loc, m.pla, prevent_encore);
        assert!(ok, "replaying a history plays the same moves");
    }
    graph_hash(
        hash,
        &hist,
        next_player,
        rep_bound,
        draw_equivalent_wins_for_white,
    )
}
