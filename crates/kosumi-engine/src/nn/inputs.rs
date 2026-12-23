//! The neural net's input features and the cache hash of a position.
//!
//! KataGo 1.19.0 `cpp/neuralnet/nninputs.h` and `nninputs.cpp`: `NNPos`, `MiscNNInputParams`,
//! `NNInputs::getHash` and `NNInputs::fillRowV7`. Models of versions 8 to 17 all take inputs
//! version 7, the only one ported.

use crate::core::hash::{Hash128, basic_lcong, basic_lcong2, rrmxmx, split_mix64};
use crate::game::board::{Board, ColorMap, Loc, MAX_LEN, Player, zobrist};
use crate::game::history::{BoardHistory, BoardHistoryModes};
use crate::game::rules::{KoRule, ScoringRule, TaxRule};

/// Largest board length the net takes. KataGo `NNPos::MAX_BOARD_LEN`.
pub const MAX_BOARD_LEN: usize = MAX_LEN;
/// Largest board area. KataGo `NNPos::MAX_BOARD_AREA`.
pub const MAX_BOARD_AREA: usize = MAX_BOARD_LEN * MAX_BOARD_LEN;
/// Largest policy: every point and the pass. KataGo `NNPos::MAX_NN_POLICY_SIZE`.
pub const MAX_NN_POLICY_SIZE: usize = MAX_BOARD_AREA + 1;
/// Komi is clipped to the board area plus this. KataGo `NNPos::KOMI_CLIP_RADIUS`.
pub const KOMI_CLIP_RADIUS: f32 = 20.0;
/// Spatial input channels of inputs version 7. KataGo `NNInputs::NUM_FEATURES_SPATIAL_V7`.
pub const NUM_FEATURES_SPATIAL_V7: usize = 22;
/// Global inputs of inputs version 7. KataGo `NNInputs::NUM_FEATURES_GLOBAL_V7`.
pub const NUM_FEATURES_GLOBAL_V7: usize = 19;

/// Position index of a board point in a net of width `nn_x_len`. KataGo `NNPos::xyToPos`.
pub const fn xy_to_pos(x: usize, y: usize, nn_x_len: usize) -> usize {
    y * nn_x_len + x
}

/// Position index of a location, with pass after the board and null after that.
/// KataGo `NNPos::locToPos`.
pub fn loc_to_pos(loc: Loc, board_x_size: usize, nn_x_len: usize, nn_y_len: usize) -> usize {
    if loc == Loc::PASS {
        nn_x_len * nn_y_len
    } else if loc == Loc::NULL {
        nn_x_len * (nn_y_len + 1)
    } else {
        loc.y(board_x_size) as usize * nn_x_len + loc.x(board_x_size) as usize
    }
}

/// The location of a position index, `Loc::NULL` off the board. KataGo `NNPos::posToLoc`.
pub fn pos_to_loc(
    pos: usize,
    board_x_size: usize,
    board_y_size: usize,
    nn_x_len: usize,
    nn_y_len: usize,
) -> Loc {
    if pos == nn_x_len * nn_y_len {
        return Loc::PASS;
    }
    let (x, y) = (pos % nn_x_len, pos / nn_x_len);
    if x >= board_x_size || y >= board_y_size {
        return Loc::NULL;
    }
    Loc::new(x, y, board_x_size)
}

/// Settings of one evaluation besides the position. KataGo `MiscNNInputParams`, with the same
/// defaults.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MiscNNInputParams {
    /// How much a draw is worth to white, from 0 to 1.
    pub draw_equivalent_wins_for_white: f64,
    /// At the root, a pass that would end the game is treated as not ending it.
    pub conservative_pass_and_is_root: bool,
    /// Hide game-ending passes when the game would be lost.
    pub enable_passing_hacks: bool,
    /// Playout doubling advantage for asymmetric play.
    pub playout_doubling_advantage: f64,
    /// Temperature applied to the policy output.
    pub nn_policy_temperature: f32,
    /// KataGo's hack against the mi-yeon-tae dagger joseki.
    pub avoid_myt_dagger_hack: bool,
    /// Symmetry to evaluate with, or [`SYMMETRY_NOT_SPECIFIED`] or [`SYMMETRY_ALL`].
    pub symmetry: i32,
    /// Weight of the optimistic policy head.
    pub policy_optimism: f64,
    /// Most turns of history to show the net.
    pub max_history: i32,
    /// -1 for none, else 0 or 1 to override `always_compute_pass_alive_under_suicide_rules`.
    pub pass_alive_suicide_rules_override: i32,
    /// -1 for none, else 0 or 1 to override `exclude_territory_adjacent_to_atari`.
    pub exclude_territory_adj_atari_override: i32,
}

/// No symmetry given. KataGo `NNInputs::SYMMETRY_NOTSPECIFIED`.
pub const SYMMETRY_NOT_SPECIFIED: i32 = -1;
/// Average all symmetries. KataGo `NNInputs::SYMMETRY_ALL`.
pub const SYMMETRY_ALL: i32 = -2;

impl Default for MiscNNInputParams {
    fn default() -> Self {
        Self {
            draw_equivalent_wins_for_white: 0.5,
            conservative_pass_and_is_root: false,
            enable_passing_hacks: false,
            playout_doubling_advantage: 0.0,
            nn_policy_temperature: 1.0,
            avoid_myt_dagger_hack: false,
            symmetry: SYMMETRY_NOT_SPECIFIED,
            policy_optimism: 0.0,
            max_history: 1000,
            pass_alive_suicide_rules_override: -1,
            exclude_territory_adj_atari_override: -1,
        }
    }
}

// KataGo 1.19.0 `nninputs.cpp`, `MiscNNInputParams::ZOBRIST_*`.
const ZOBRIST_CONSERVATIVE_PASS: Hash128 =
    Hash128::new(0x0c2b_96f4_b8ae_2da9, 0x5a14_dee2_08fe_c0ed);
const ZOBRIST_FRIENDLY_PASS: Hash128 = Hash128::new(0xe750_505a_66f7_c5c2, 0x7a83_139b_f632_d6c4);
const ZOBRIST_PASSING_HACKS: Hash128 = Hash128::new(0x9c89_f4fd_3ce5_a92c, 0x268c_9aff_79c6_4d00);
const ZOBRIST_PLAYOUT_DOUBLINGS: Hash128 =
    Hash128::new(0xa5e6_114d_380b_fc1d, 0x4160_557f_1222_f4ad);
const ZOBRIST_NN_POLICY_TEMP: Hash128 = Hash128::new(0xebcb_dfee_c6f4_334b, 0xb85e_43ee_243b_5ad2);
const ZOBRIST_AVOID_MYTDAGGER_HACK: Hash128 =
    Hash128::new(0x612d_22ec_402c_e054, 0x0db9_15c4_9de5_27ae);
const ZOBRIST_POLICY_OPTIMISM: Hash128 = Hash128::new(0x8841_5c85_c280_1955, 0x39bd_f76b_2aaa_5eb1);
const ZOBRIST_ZERO_HISTORY: Hash128 = Hash128::new(0x78f0_2afd_d1aa_4910, 0xda78_d550_486f_e978);

impl MiscNNInputParams {
    /// KataGo `MiscNNInputParams::getAlwaysComputePassAliveUnderSuicideRules`.
    pub fn always_compute_pass_alive_under_suicide_rules(&self, hist: &BoardHistory) -> bool {
        if self.pass_alive_suicide_rules_override >= 0 {
            return self.pass_alive_suicide_rules_override != 0;
        }
        hist.modes.always_compute_pass_alive_under_suicide_rules
    }

    /// KataGo `MiscNNInputParams::getExcludeTerritoryAdjacentToAtari`.
    pub fn exclude_territory_adjacent_to_atari(&self, hist: &BoardHistory) -> bool {
        if self.exclude_territory_adj_atari_override >= 0 {
            return self.exclude_territory_adj_atari_override != 0;
        }
        hist.modes.exclude_territory_adjacent_to_atari
    }

    /// KataGo `MiscNNInputParams::getModes`.
    pub fn modes(&self, hist: &BoardHistory) -> BoardHistoryModes {
        BoardHistoryModes {
            always_compute_pass_alive_under_suicide_rules: self
                .always_compute_pass_alive_under_suicide_rules(hist),
            exclude_territory_adjacent_to_atari: self.exclude_territory_adjacent_to_atari(hist),
        }
    }

    /// KataGo `MiscNNInputParams::getSuicideLegalForPassAlive`.
    pub fn suicide_legal_for_pass_alive(&self, hist: &BoardHistory) -> bool {
        hist.rules.multi_stone_suicide_legal
            || self.always_compute_pass_alive_under_suicide_rules(hist)
    }
}

fn add_hash(a: Hash128, b: Hash128) -> Hash128 {
    Hash128::new(a.hash0.wrapping_add(b.hash0), a.hash1.wrapping_add(b.hash1))
}

/// The key of the net's cache for a position. Does not depend on history except for ko bans.
/// KataGo `NNInputs::getHash`.
pub fn nn_hash(
    board: &Board,
    hist: &BoardHistory,
    next_player: Player,
    params: &MiscNNInputParams,
) -> Hash128 {
    let mut hash = BoardHistory::situation_rules_and_ko_hash(
        board,
        hist,
        next_player,
        params.draw_equivalent_wins_for_white,
        params.modes(hist),
    );
    if hist.pass_would_end_phase(board, next_player) {
        hash ^= zobrist().pass_ends_phase;
        if params.conservative_pass_and_is_root {
            hash ^= ZOBRIST_CONSERVATIVE_PASS;
        }
        if hist.should_suppress_end_game_from_friendly_pass(board, next_player) {
            hash ^= ZOBRIST_FRIENDLY_PASS;
        }
    }
    // Passing hacks change the inputs at a game or phase end, and cap the pass policy in every
    // position.
    if params.enable_passing_hacks {
        hash ^= ZOBRIST_PASSING_HACKS;
    }
    if hist.is_game_finished || hist.is_past_normal_phase_end {
        hash ^= zobrist().game_is_over;
    }
    if params.max_history <= 0 {
        hash = add_hash(hash, ZOBRIST_ZERO_HISTORY);
    }
    if params.playout_doubling_advantage != 0.0 {
        let discretized = (params.playout_doubling_advantage * 256.0) as i64 as u64;
        hash = add_hash(
            hash,
            Hash128::new(split_mix64(discretized), basic_lcong(discretized)),
        );
        hash ^= ZOBRIST_PLAYOUT_DOUBLINGS;
    }
    if params.nn_policy_temperature != 1.0 {
        let discretized = (params.nn_policy_temperature * 2048.0) as i64 as u64;
        hash.hash0 ^= basic_lcong2(discretized);
        hash.hash1 = split_mix64(hash.hash1.wrapping_add(discretized));
        hash.hash0 = hash.hash0.wrapping_add(hash.hash1);
        hash ^= ZOBRIST_NN_POLICY_TEMP;
    }
    if params.avoid_myt_dagger_hack {
        hash ^= ZOBRIST_AVOID_MYTDAGGER_HACK;
    }
    if params.policy_optimism > 0.0 {
        hash ^= ZOBRIST_POLICY_OPTIMISM;
        let discretized = (params.policy_optimism * 1024.0) as i64 as u64;
        hash.hash0 = rrmxmx(split_mix64(hash.hash0).wrapping_add(discretized));
        hash.hash1 = rrmxmx(
            hash.hash1
                .wrapping_add(hash.hash0)
                .wrapping_add(discretized),
        );
    }
    hash
}

/// Calls `f(loc, pos, working_moves)` on each stone of a chain that is in an inescapable atari
/// or can be put into one. KataGo `iterLadders` in `nninputs.cpp`.
fn iter_ladders(board: &Board, nn_x_len: usize, mut f: impl FnMut(Loc, usize, &[Loc])) {
    let mut solved: Vec<(Loc, bool)> = Vec::new();
    let mut copy = board.clone();
    let mut buf = Vec::new();
    let mut working_moves = Vec::new();
    let x_size = board.x_size();
    for loc in board.locs() {
        if board.color(loc).player().is_none() {
            continue;
        }
        let libs = board.num_liberties(loc);
        if libs != 1 && libs != 2 {
            continue;
        }
        let pos = xy_to_pos(loc.x(x_size) as usize, loc.y(x_size) as usize, nn_x_len);
        let head = board.chain_head(loc);
        if let Some(&(_, value)) = solved.iter().find(|(h, _)| *h == head) {
            if value {
                working_moves.clear();
                f(loc, pos, &working_moves);
            }
            continue;
        }
        // Searched on a copy so as not to disturb the chain heads already solved.
        let laddered = if libs == 1 {
            copy.search_is_ladder_captured(loc, true, &mut buf)
        } else {
            working_moves.clear();
            copy.search_is_ladder_captured_attacker_first_2_libs(loc, &mut buf, &mut working_moves)
        };
        solved.push((head, laddered));
        if laddered {
            f(loc, pos, &working_moves);
        }
    }
}

/// Where the features of one position go: the spatial row (`NUM_FEATURES_SPATIAL_V7` channels
/// of `nn_x_len * nn_y_len`) and the global row (`NUM_FEATURES_GLOBAL_V7`).
struct Row<'a> {
    bin: &'a mut [f32],
    pos_stride: usize,
    feature_stride: usize,
}

impl Row<'_> {
    /// KataGo `setRowBin`.
    fn set(&mut self, pos: usize, feature: usize, value: f32) {
        self.bin[pos * self.pos_stride + feature * self.feature_stride] = value;
    }
}

/// Fills the net's inputs for `next_player` to move. `row_bin` holds
/// `NUM_FEATURES_SPATIAL_V7 * nn_x_len * nn_y_len` values in NHWC order if `use_nhwc`, else NCHW;
/// `row_global` holds `NUM_FEATURES_GLOBAL_V7`. KataGo `NNInputs::fillRowV7`.
///
/// # Panics
///
/// If the board is larger than the net or the rows are too short.
#[expect(clippy::too_many_arguments, reason = "the same arguments as KataGo")]
pub fn fill_row_v7(
    board: &Board,
    hist: &BoardHistory,
    next_player: Player,
    params: &MiscNNInputParams,
    nn_x_len: usize,
    nn_y_len: usize,
    use_nhwc: bool,
    row_bin: &mut [f32],
    row_global: &mut [f32],
) {
    assert!(
        nn_x_len <= MAX_BOARD_LEN && nn_y_len <= MAX_BOARD_LEN,
        "net larger than the largest board"
    );
    assert!(
        board.x_size() <= nn_x_len && board.y_size() <= nn_y_len,
        "board larger than the net"
    );
    let row_bin = &mut row_bin[..NUM_FEATURES_SPATIAL_V7 * nn_x_len * nn_y_len];
    let row_global = &mut row_global[..NUM_FEATURES_GLOBAL_V7];
    row_bin.fill(0.0);
    row_global.fill(0.0);
    let (pos_stride, feature_stride) = if use_nhwc {
        (NUM_FEATURES_SPATIAL_V7, 1)
    } else {
        (1, nn_x_len * nn_y_len)
    };
    let mut row = Row {
        bin: row_bin,
        pos_stride,
        feature_stride,
    };
    let pla = next_player;
    let opp = pla.opp();
    let x_size = board.x_size();
    let to_pos = |loc: Loc| loc_to_pos(loc, x_size, nn_x_len, nn_y_len);

    fill_stones_and_ko(&mut row, board, hist, pla, &to_pos);
    let final_phase_and_game_end_would_not_be_win =
        fill_area(&mut row, board, hist, pla, params, &to_pos);

    // Hide history if a pass would end things and we behave as if it does not, or if the game
    // is over.
    let mut max_turns_of_history = 5;
    let mut suppress_pass_would_end_phase = false;
    if hist.pass_would_end_game(board, next_player)
        && (params.conservative_pass_and_is_root
            || hist.should_suppress_end_game_from_friendly_pass(board, next_player)
            || (params.enable_passing_hacks && final_phase_and_game_end_would_not_be_win))
    {
        max_turns_of_history = 0;
        suppress_pass_would_end_phase = true;
    } else if hist.is_game_finished || hist.is_past_normal_phase_end {
        max_turns_of_history = 1;
    }
    let max_turns_of_history = max_turns_of_history.min(params.max_history);
    let num_turns_of_history = fill_history(
        &mut row,
        row_global,
        hist,
        pla,
        max_turns_of_history,
        &to_pos,
    );

    // Ladder features 14, 15, 16, 17.
    iter_ladders(board, nn_x_len, |loc, pos, working_moves| {
        row.set(pos, 14, 1.0);
        if board.color(loc) == opp && board.num_liberties(loc) > 1 {
            for &m in working_moves {
                row.set(to_pos(m), 17, 1.0);
            }
        }
    });
    let prev_board = if num_turns_of_history < 1 {
        board
    } else {
        hist.recent_board(1)
    };
    iter_ladders(prev_board, nn_x_len, |_, pos, _| row.set(pos, 15, 1.0));
    let prev_prev_board = if num_turns_of_history < 2 {
        prev_board
    } else {
        hist.recent_board(2)
    };
    iter_ladders(prev_prev_board, nn_x_len, |_, pos, _| row.set(pos, 16, 1.0));

    // Features 20, 21: stones when the second encore started.
    if hist.encore_phase >= 2 {
        for loc in board.locs() {
            let c = hist.scoring_state.second_encore_start_colors[loc.i()];
            if c == pla {
                row.set(to_pos(loc), 20, 1.0);
            } else if c == opp {
                row.set(to_pos(loc), 21, 1.0);
            }
        }
    }

    let pass_would_end_phase =
        !suppress_pass_would_end_phase && hist.pass_would_end_phase(board, next_player);
    fill_globals(
        row_global,
        board,
        hist,
        next_player,
        params,
        pass_would_end_phase,
    );
}

/// Features 0 to 8: board, stones, liberties, ko bans and encore ko marks.
fn fill_stones_and_ko(
    row: &mut Row<'_>,
    board: &Board,
    hist: &BoardHistory,
    pla: Player,
    to_pos: &impl Fn(Loc) -> usize,
) {
    let opp = pla.opp();
    for loc in board.locs() {
        let pos = to_pos(loc);
        row.set(pos, 0, 1.0);
        let stone = board.color(loc);
        if stone == pla {
            row.set(pos, 1, 1.0);
        } else if stone == opp {
            row.set(pos, 2, 1.0);
        }
        if stone == pla || stone == opp {
            match board.num_liberties(loc) {
                1 => row.set(pos, 3, 1.0),
                2 => row.set(pos, 4, 1.0),
                3 => row.set(pos, 5, 1.0),
                _ => {}
            }
        }
    }
    if hist.encore_phase == 0 {
        if board.ko_loc() != Loc::NULL {
            row.set(to_pos(board.ko_loc()), 6, 1.0);
        }
        for loc in board.locs() {
            if hist.super_ko_banned[loc.i()] && loc != board.ko_loc() {
                row.set(to_pos(loc), 6, 1.0);
            }
        }
    } else {
        for loc in board.locs() {
            if hist.super_ko_banned[loc.i()] {
                row.set(to_pos(loc), 6, 1.0);
            }
            if hist.ko_recap_blocked[loc.i()] {
                row.set(to_pos(loc), 7, 1.0);
            }
        }
    }
}

/// Features 18 and 19, the current area. Returns whether, in the final phase, ending the game
/// now would not be a win for `pla`.
fn fill_area(
    row: &mut Row<'_>,
    board: &Board,
    hist: &BoardHistory,
    pla: Player,
    params: &MiscNNInputParams,
    to_pos: &impl Fn(Loc) -> usize,
) -> bool {
    let Some((area, group_tax_adjustment)) = area_feature(board, hist, pla, params) else {
        return false;
    };
    let opp = pla.opp();
    let mut board_score_for_pla = group_tax_adjustment;
    for loc in board.locs() {
        let pos = to_pos(loc);
        let a = area[loc.i()];
        if a == pla {
            row.set(pos, 18, 1.0);
            board_score_for_pla += 1;
        } else if a == opp {
            row.set(pos, 19, 1.0);
            board_score_for_pla -= 1;
        } else if hist.rules.scoring_rule == ScoringRule::Territory {
            let start = hist.scoring_state.second_encore_start_colors[loc.i()];
            if board.color(loc) == pla && start == pla {
                row.set(pos, 18, 1.0);
                board_score_for_pla += 1;
            } else if board.color(loc) == opp && start == opp {
                row.set(pos, 19, 1.0);
                board_score_for_pla -= 1;
            }
        }
    }
    let self_komi = hist.current_self_komi(pla, params.draw_equivalent_wins_for_white);
    let final_score_pla = board_score_for_pla as f32 + self_komi;
    final_score_pla <= 0.0
}

/// The area the features show and the group tax adjustment for `pla`, or `None` when the rules
/// show no area yet.
fn area_feature(
    board: &Board,
    hist: &BoardHistory,
    pla: Player,
    params: &MiscNNInputParams,
) -> Option<(ColorMap, i32)> {
    let suicide_legal = params.suicide_legal_for_pass_alive(hist);
    let (keep_territories, keep_stones) = match (hist.rules.scoring_rule, hist.rules.tax_rule) {
        (ScoringRule::Area, TaxRule::None) => {
            return Some((board.calculate_area(true, true, true, suicide_legal), 0));
        }
        (ScoringRule::Area, _) => (false, true),
        (ScoringRule::Territory, _) if hist.encore_phase < 2 => return None,
        (ScoringRule::Territory, TaxRule::None) => (true, false),
        (ScoringRule::Territory, _) => (false, false),
    };
    let (area, white_minus_black_count) = board.calculate_independent_life_area(
        keep_territories,
        keep_stones,
        params.exclude_territory_adjacent_to_atari(hist),
        suicide_legal,
    );
    let adjustment = if hist.rules.tax_rule == TaxRule::All {
        if pla == Player::White {
            -2 * white_minus_black_count
        } else {
            2 * white_minus_black_count
        }
    } else {
        0
    };
    Some((area, adjustment))
}

/// Features 9 to 13 and globals 0 to 4: the last five moves, while they alternate. Returns the
/// number of turns shown.
fn fill_history(
    row: &mut Row<'_>,
    row_global: &mut [f32],
    hist: &BoardHistory,
    pla: Player,
    max_turns: i32,
    to_pos: &impl Fn(Loc) -> usize,
) -> usize {
    if max_turns <= 0 {
        return 0;
    }
    let moves = &hist.move_history;
    debug_assert!(moves.len() as i64 >= i64::from(hist.num_approx_valid_turns_this_phase()));
    debug_assert!(moves.len() as i64 >= i64::from(hist.num_consec_valid_turns_this_game()));
    // Changing phase wipes history by capping it, and so does a move that broke a rule.
    let amount = max_turns
        .min(hist.num_approx_valid_turns_this_phase())
        .min(hist.num_consec_valid_turns_this_game())
        .max(0) as usize;
    let mut included = 0;
    for i in 0..amount.min(5) {
        // Turn i back is by the opponent for even i, by pla for odd i.
        let expected = if i % 2 == 0 { pla.opp() } else { pla };
        let m = moves[moves.len() - 1 - i];
        if m.pla != expected {
            break;
        }
        included = i + 1;
        if m.loc == Loc::PASS {
            row_global[i] = 1.0;
        } else if m.loc != Loc::NULL {
            row.set(to_pos(m.loc), 9 + i, 1.0);
        }
    }
    included
}

/// Globals 5 to 18: komi, rules, encore, pass, playout doubling, button and komi parity.
fn fill_globals(
    row_global: &mut [f32],
    board: &Board,
    hist: &BoardHistory,
    next_player: Player,
    params: &MiscNNInputParams,
    pass_would_end_phase: bool,
) {
    let (x_size, y_size) = (board.x_size(), board.y_size());
    let mut self_komi = hist.current_self_komi(next_player, params.draw_equivalent_wins_for_white);
    let b_area = (x_size * y_size) as f32;
    self_komi = self_komi.clamp(-b_area - KOMI_CLIP_RADIUS, b_area + KOMI_CLIP_RADIUS);
    row_global[5] = self_komi / 20.0;

    match hist.rules.ko_rule {
        KoRule::Simple => {}
        KoRule::Positional | KoRule::Spight => {
            row_global[6] = 1.0;
            row_global[7] = 0.5;
        }
        KoRule::Situational => {
            row_global[6] = 1.0;
            row_global[7] = -0.5;
        }
    }
    if hist.rules.multi_stone_suicide_legal {
        row_global[8] = 1.0;
    }
    if hist.rules.scoring_rule == ScoringRule::Territory {
        row_global[9] = 1.0;
    }
    match hist.rules.tax_rule {
        TaxRule::None => {}
        TaxRule::Seki => row_global[10] = 1.0,
        TaxRule::All => {
            row_global[10] = 1.0;
            row_global[11] = 1.0;
        }
    }
    if hist.encore_phase > 0 {
        row_global[12] = 1.0;
    }
    if hist.encore_phase > 1 {
        row_global[13] = 1.0;
    }
    row_global[14] = if pass_would_end_phase { 1.0 } else { 0.0 };
    if params.playout_doubling_advantage != 0.0 {
        row_global[15] = 1.0;
        row_global[16] = (0.5 * params.playout_doubling_advantage) as f32;
    }
    if hist.scoring_state.has_button {
        row_global[17] = 1.0;
    }
    // Komi parity as a triangle wave, peaking half a point above the komis that allow a draw.
    if hist.rules.scoring_rule == ScoringRule::Area || hist.encore_phase >= 2 {
        let drawable_komis_are_even = (x_size * y_size) % 2 == 0;
        let komi_floor = if drawable_komis_are_even {
            (self_komi / 2.0).floor() * 2.0
        } else {
            ((self_komi - 1.0) / 2.0).floor() * 2.0 + 1.0
        };
        let delta = (self_komi - komi_floor).clamp(0.0, 2.0);
        row_global[18] = if delta < 0.5 {
            delta
        } else if delta < 1.5 {
            1.0 - delta
        } else {
            delta - 2.0
        };
    }
}
