//! Game history: superko, passes and game end, the territory-scoring encore, and scoring.
//!
//! KataGo 1.19.0 `cpp/game/boardhistory.h` and `boardhistory.cpp`. KataGo's `KoHashTable` is a
//! speed-up that gives the same answers as scanning the history, so it is not ported yet.

use super::board::{Board, Color, ColorMap, Loc, MAX_ARR_SIZE, Player, zobrist};
use super::rules::{self, KoRule, Rules, ScoringRule, TaxRule, WhiteHandicapBonusRule};
use super::scoring_state::ScoringState;
use crate::core::hash::{Hash128, basic_lcong, murmur_mix, rrmxmx, split_mix64};

/// How derived computations are done. KataGo `BoardHistoryModes`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BoardHistoryModes {
    /// Compute pass-alive area as if multi-stone suicide were legal.
    pub always_compute_pass_alive_under_suicide_rules: bool,
    /// Under territory scoring without tax, empty points next to an own chain in atari are not
    /// territory (rules version 3).
    pub exclude_territory_adjacent_to_atari: bool,
}

/// Number of recent boards kept. KataGo `BoardHistory::NUM_RECENT_BOARDS`.
pub const NUM_RECENT_BOARDS: usize = 6;

/// A ko capture in the encore. KataGo `BoardHistory::EncoreKoCapture`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct EncoreKoCapture {
    pos_hash_before_move: Hash128,
    move_loc: Loc,
    move_pla: Player,
}

/// A move: location and player. KataGo `Move`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Move {
    /// Where.
    pub loc: Loc,
    /// Who.
    pub pla: Player,
}

/// The history of a game. KataGo `BoardHistory`.
#[derive(Debug, Clone)]
pub struct BoardHistory {
    /// The rules.
    pub rules: Rules,
    /// Moves in order.
    pub move_history: Vec<Move>,
    prevent_encore_history: Vec<bool>,
    ko_hash_history: Vec<Hash128>,
    first_turn_idx_with_ko_history: usize,
    /// The board before the first move.
    pub initial_board: Board,
    /// The player to move on the initial board.
    pub initial_pla: Player,
    initial_encore_phase: i32,
    initial_turn_number: i64,
    /// The scoring state before the first move. KataGo `BoardHistory::initialScoringState`.
    initial_scoring_state: ScoringState,
    assume_multiple_starting_black_moves_are_handicap: bool,
    override_num_handicap_stones: i32,
    /// The modes.
    pub modes: BoardHistoryModes,
    recent_boards: Vec<Board>,
    current_recent_board_idx: usize,
    /// The player presumed to move next.
    pub presumed_next_move_pla: Player,
    was_ever_occupied_or_played: [bool; MAX_ARR_SIZE],
    /// Points where the next player may not play because of superko.
    pub super_ko_banned: [bool; MAX_ARR_SIZE],
    /// Consecutive passes that count toward ending the phase.
    pub consecutive_ending_passes: i32,
    hashes_before_black_pass: Vec<Hash128>,
    hashes_before_white_pass: Vec<Hash128>,
    /// Encore phase 0, 1 or 2.
    pub encore_phase: i32,
    num_turns_this_phase: i32,
    num_approx_valid_turns_this_phase: i32,
    num_consec_valid_turns_this_game: i32,
    /// Ko-recapture blocks in the encore.
    pub ko_recap_blocked: [bool; MAX_ARR_SIZE],
    ko_recap_block_hash: Hash128,
    ko_captures_in_encore: Vec<EncoreKoCapture>,
    /// The scoring state now. KataGo `BoardHistory::scoringState`.
    pub scoring_state: ScoringState,
    /// Points added to komi for white for handicap stones.
    pub white_handicap_bonus_score: f32,
    /// Whether the game continues past a phase end that was prevented.
    pub is_past_normal_phase_end: bool,
    /// Whether the game has ended.
    pub is_game_finished: bool,
    /// The winner, `None` for a draw or no result.
    pub winner: Option<Player>,
    /// White's score minus black's when the game ended.
    pub final_white_minus_black_score: f32,
    /// Whether the game ended with a score.
    pub is_scored: bool,
    /// Whether the game ended without a result.
    pub is_no_result: bool,
    /// Whether the game ended by resignation.
    pub is_resignation: bool,
}

/// KataGo `getKoHash` in `boardhistory.cpp`.
fn ko_hash(
    rules: &Rules,
    board: &Board,
    pla: Player,
    encore_phase: i32,
    ko_recap_block_hash: Hash128,
) -> Hash128 {
    if matches!(rules.ko_rule, KoRule::Situational | KoRule::Simple) || encore_phase > 0 {
        board.pos_hash() ^ zobrist().player[pla.color().index()] ^ ko_recap_block_hash
    } else {
        board.pos_hash() ^ ko_recap_block_hash
    }
}

/// KataGo `getKoHashAfterMoveNonEncore`.
fn ko_hash_after_move_non_encore(
    rules: &Rules,
    pos_hash_after_move: Hash128,
    pla: Player,
) -> Hash128 {
    if matches!(rules.ko_rule, KoRule::Situational | KoRule::Simple) {
        pos_hash_after_move ^ zobrist().player[pla.color().index()]
    } else {
        pos_hash_after_move
    }
}

impl BoardHistory {
    /// A history starting at `board`. KataGo `BoardHistory::BoardHistory(board, pla, rules,
    /// encorePhase, modes)`.
    pub fn new(
        board: &Board,
        pla: Player,
        rules: Rules,
        encore_phase: i32,
        modes: BoardHistoryModes,
    ) -> Self {
        let scoring_state = ScoringState::new_game(board, &rules, encore_phase);
        let mut hist = Self {
            rules,
            move_history: Vec::new(),
            prevent_encore_history: Vec::new(),
            ko_hash_history: Vec::new(),
            first_turn_idx_with_ko_history: 0,
            initial_board: board.clone(),
            initial_pla: pla,
            initial_encore_phase: 0,
            initial_turn_number: 0,
            initial_scoring_state: scoring_state.clone(),
            assume_multiple_starting_black_moves_are_handicap: false,
            override_num_handicap_stones: -1,
            modes,
            recent_boards: vec![board.clone(); NUM_RECENT_BOARDS],
            current_recent_board_idx: 0,
            presumed_next_move_pla: pla,
            was_ever_occupied_or_played: [false; MAX_ARR_SIZE],
            super_ko_banned: [false; MAX_ARR_SIZE],
            consecutive_ending_passes: 0,
            hashes_before_black_pass: Vec::new(),
            hashes_before_white_pass: Vec::new(),
            encore_phase: 0,
            num_turns_this_phase: 0,
            num_approx_valid_turns_this_phase: 0,
            num_consec_valid_turns_this_game: 0,
            ko_recap_blocked: [false; MAX_ARR_SIZE],
            ko_recap_block_hash: Hash128::ZERO,
            ko_captures_in_encore: Vec::new(),
            scoring_state,
            white_handicap_bonus_score: 0.0,
            is_past_normal_phase_end: false,
            is_game_finished: false,
            winner: None,
            final_white_minus_black_score: 0.0,
            is_scored: false,
            is_no_result: false,
            is_resignation: false,
        };
        hist.clear(board, pla, rules, encore_phase);
        hist
    }

    /// Clears history and status and starts again from `board`. Keeps the modes.
    /// KataGo `BoardHistory::clear`.
    pub fn clear(&mut self, board: &Board, pla: Player, rules: Rules, encore_phase: i32) {
        self.rules = rules;
        self.move_history.clear();
        self.prevent_encore_history.clear();
        self.ko_hash_history.clear();
        self.first_turn_idx_with_ko_history = 0;
        self.initial_board = board.clone();
        self.initial_pla = pla;
        self.initial_encore_phase = encore_phase;
        self.initial_turn_number = 0;
        self.assume_multiple_starting_black_moves_are_handicap = false;
        self.override_num_handicap_stones = -1;
        self.recent_boards = vec![board.clone(); NUM_RECENT_BOARDS];
        self.current_recent_board_idx = 0;
        self.presumed_next_move_pla = pla;
        for loc in board.locs() {
            self.was_ever_occupied_or_played[loc.i()] = board.color(loc) != Color::Empty;
        }
        self.super_ko_banned = [false; MAX_ARR_SIZE];
        self.consecutive_ending_passes = 0;
        self.hashes_before_black_pass.clear();
        self.hashes_before_white_pass.clear();
        self.num_turns_this_phase = 0;
        self.num_approx_valid_turns_this_phase = 0;
        self.num_consec_valid_turns_this_game = 0;
        self.ko_recap_blocked = [false; MAX_ARR_SIZE];
        self.ko_recap_block_hash = Hash128::ZERO;
        self.ko_captures_in_encore.clear();
        self.is_past_normal_phase_end = false;
        self.is_game_finished = false;
        self.winner = None;
        self.final_white_minus_black_score = 0.0;
        self.is_scored = false;
        self.is_no_result = false;
        self.is_resignation = false;

        assert!(
            (0..=2).contains(&encore_phase),
            "encore phase must be 0, 1 or 2"
        );
        self.encore_phase = encore_phase;
        if encore_phase > 0 {
            assert!(
                self.rules.scoring_rule == ScoringRule::Territory,
                "the encore exists only under territory scoring"
            );
        }
        self.ko_hash_history.push(ko_hash(
            &self.rules,
            board,
            pla,
            self.encore_phase,
            self.ko_recap_block_hash,
        ));

        self.scoring_state = ScoringState::new_game(board, &self.rules, encore_phase);
        self.initial_scoring_state = self.scoring_state.clone();
        self.white_handicap_bonus_score = self.compute_white_handicap_bonus() as f32;
    }

    /// Restarts the history at the current position with `pla` to move, for consecutive moves by
    /// one player. The moves, ko bans, superko history and consecutive passes go, as in
    /// [`Self::clear`], and so does the simple ko on `board`, which was for the other player. The
    /// game otherwise continues: the rules, encore phase, turn number, scoring state and
    /// handicap settings stay. KataGo `BoardHistory::restartWithPlayerToMove`.
    ///
    /// # Panics
    ///
    /// `pla` is already the player to move.
    pub fn restart_with_player_to_move(&mut self, board: &mut Board, pla: Player) {
        assert!(
            pla != self.presumed_next_move_pla,
            "a restart is for a move out of turn"
        );
        let turn_number = self.current_turn_number();
        let scoring_state = self.scoring_state.clone();
        let assume_handicap = self.assume_multiple_starting_black_moves_are_handicap;
        let override_num_handicap_stones = self.override_num_handicap_stones;

        board.clear_simple_ko_loc();
        self.clear(board, pla, self.rules, self.encore_phase);
        self.set_initial_turn_number(turn_number);
        self.initial_scoring_state = scoring_state.clone();
        self.scoring_state = scoring_state;
        self.assume_multiple_starting_black_moves_are_handicap = assume_handicap;
        self.override_num_handicap_stones = override_num_handicap_stones;
        self.white_handicap_bonus_score = self.compute_white_handicap_bonus() as f32;
    }

    /// Turns this phase that count as history for the net. KataGo
    /// `BoardHistory::numApproxValidTurnsThisPhase`.
    pub fn num_approx_valid_turns_this_phase(&self) -> i32 {
        self.num_approx_valid_turns_this_phase
    }

    /// The latest turns of the game that broke no rule. KataGo
    /// `BoardHistory::numConsecValidTurnsThisGame`.
    pub fn num_consec_valid_turns_this_game(&self) -> i32 {
        self.num_consec_valid_turns_this_game
    }

    /// KataGo `BoardHistory::setInitialTurnNumber`.
    pub fn set_initial_turn_number(&mut self, n: i64) {
        self.initial_turn_number = n;
    }

    /// KataGo `BoardHistory::setAssumeMultipleStartingBlackMovesAreHandicap`.
    pub fn set_assume_multiple_starting_black_moves_are_handicap(&mut self, b: bool) {
        self.assume_multiple_starting_black_moves_are_handicap = b;
        self.white_handicap_bonus_score = self.compute_white_handicap_bonus() as f32;
    }

    /// KataGo `BoardHistory::setOverrideNumHandicapStones`.
    pub fn set_override_num_handicap_stones(&mut self, n: i32) {
        self.override_num_handicap_stones = n;
        self.white_handicap_bonus_score = self.compute_white_handicap_bonus() as f32;
    }

    /// KataGo `BoardHistory::suicideLegalForPassAlive`.
    pub fn suicide_legal_for_pass_alive(&self) -> bool {
        self.rules.multi_stone_suicide_legal
            || self.modes.always_compute_pass_alive_under_suicide_rules
    }

    /// Black's handicap stones on a board alone. KataGo `BoardHistory::numHandicapStonesOnBoard`.
    pub fn num_handicap_stones_on_board(board: &Board) -> i32 {
        if board.num_pla_stones_on_board(Player::White) != 0 {
            return 0;
        }
        match board.num_pla_stones_on_board(Player::Black) as i32 {
            0 | 1 => 0,
            n => n,
        }
    }

    /// KataGo `BoardHistory::computeNumHandicapStones`.
    pub fn compute_num_handicap_stones(&self) -> i32 {
        if self.override_num_handicap_stones >= 0 {
            return self.override_num_handicap_stones;
        }
        self.scoring_state
            .num_handicap_stones(self.assume_multiple_starting_black_moves_are_handicap)
    }

    /// KataGo `BoardHistory::computeWhiteHandicapBonus`.
    pub fn compute_white_handicap_bonus(&self) -> i32 {
        match self.rules.white_handicap_bonus_rule {
            WhiteHandicapBonusRule::Zero => 0,
            WhiteHandicapBonusRule::N => self.compute_num_handicap_stones(),
            WhiteHandicapBonusRule::NMinusOne => {
                let n = self.compute_num_handicap_stones();
                if n > 1 { n - 1 } else { 0 }
            }
        }
    }

    /// The board `num_moves_ago` moves ago, at most [`NUM_RECENT_BOARDS`]` - 1`.
    /// KataGo `BoardHistory::getRecentBoard`.
    pub fn recent_board(&self, num_moves_ago: usize) -> &Board {
        assert!(
            num_moves_ago < NUM_RECENT_BOARDS,
            "only {NUM_RECENT_BOARDS} recent boards are kept"
        );
        &self.recent_boards[(self.current_recent_board_idx + NUM_RECENT_BOARDS - num_moves_ago)
            % NUM_RECENT_BOARDS]
    }

    /// Sets komi and rescores a scored game. KataGo `BoardHistory::setKomi`.
    pub fn set_komi(&mut self, new_komi: f32) {
        let old_komi = self.rules.komi;
        self.rules.komi = new_komi;
        if self.is_game_finished && self.is_scored {
            self.set_final_score_and_winner(
                self.final_white_minus_black_score - old_komi + new_komi,
            );
        }
    }

    /// KataGo `BoardHistory::koHashOccursInHistory` without a root table.
    fn ko_hash_occurs_in_history(&self, ko_hash: Hash128) -> bool {
        self.ko_hash_history.contains(&ko_hash)
    }

    /// KataGo `BoardHistory::numberOfKoHashOccurrencesInHistory` without a root table.
    pub fn number_of_ko_hash_occurrences_in_history(&self, ko_hash: Hash128) -> usize {
        self.ko_hash_history
            .iter()
            .filter(|&&h| h == ko_hash)
            .count()
    }

    /// KataGo `BoardHistory::whiteKomiAdjustmentForDraws`.
    pub fn white_komi_adjustment_for_draws(&self, draw_equivalent_wins_for_white: f64) -> f32 {
        if self.rules.game_result_will_be_integer() {
            (draw_equivalent_wins_for_white - 0.5) as f32
        } else {
            0.0
        }
    }

    /// Komi from `pla`'s point of view, with bonuses. KataGo `BoardHistory::currentSelfKomi`.
    pub fn current_self_komi(&self, pla: Player, draw_equivalent_wins_for_white: f64) -> f32 {
        let white_komi_adjusted = self.scoring_state.white_bonus_score
            + self.white_handicap_bonus_score
            + self.rules.komi
            + self.white_komi_adjustment_for_draws(draw_equivalent_wins_for_white);
        match pla {
            Player::White => white_komi_adjusted,
            Player::Black => -white_komi_adjusted,
        }
    }

    fn sum_area(board: &Board, area: &ColorMap) -> i32 {
        board
            .locs()
            .map(|loc| match area[loc.i()] {
                Color::White => 1,
                Color::Black => -1,
                _ => 0,
            })
            .sum()
    }

    /// KataGo `BoardHistory::countAreaScoreWhiteMinusBlack`.
    fn count_area_score_white_minus_black(&self, board: &Board) -> (i32, ColorMap) {
        let mut score = 0;
        let area = match self.rules.tax_rule {
            TaxRule::None => {
                board.calculate_area(true, true, true, self.suicide_legal_for_pass_alive())
            }
            TaxRule::Seki | TaxRule::All => {
                let (area, count) = board.calculate_independent_life_area(
                    false,
                    true,
                    self.modes.exclude_territory_adjacent_to_atari,
                    self.suicide_legal_for_pass_alive(),
                );
                if self.rules.tax_rule == TaxRule::All {
                    score -= 2 * count;
                }
                area
            }
        };
        (score + Self::sum_area(board, &area), area)
    }

    /// Also colors points that were scored for a side without being pass-alive.
    /// KataGo `BoardHistory::countTerritoryAreaScoreWhiteMinusBlack`.
    fn count_territory_area_score_white_minus_black(&self, board: &Board) -> (i32, ColorMap) {
        let keep_territories = self.rules.tax_rule == TaxRule::None;
        let (mut area, count) = board.calculate_independent_life_area(
            keep_territories,
            false,
            self.modes.exclude_territory_adjacent_to_atari,
            self.suicide_legal_for_pass_alive(),
        );
        let mut score = 0;
        for loc in board.locs() {
            let i = loc.i();
            match area[i] {
                Color::White => score += 1,
                Color::Black => score -= 1,
                _ => {
                    let c = board.color(loc);
                    if c == Color::White
                        && (self.encore_phase < 2
                            || self.scoring_state.second_encore_start_colors[i] == Color::White)
                    {
                        score += 1;
                        area[i] = Color::White;
                    }
                    if c == Color::Black
                        && (self.encore_phase < 2
                            || self.scoring_state.second_encore_start_colors[i] == Color::Black)
                    {
                        score -= 1;
                        area[i] = Color::Black;
                    }
                }
            }
        }
        if self.rules.tax_rule == TaxRule::All {
            score -= 2 * count;
        }
        (score, area)
    }

    /// KataGo `BoardHistory::setFinalScoreAndWinner`.
    fn set_final_score_and_winner(&mut self, score: f32) {
        self.final_white_minus_black_score = score;
        self.winner = if score > 0.0 {
            Some(Player::White)
        } else if score < 0.0 {
            Some(Player::Black)
        } else {
            None
        };
    }

    /// The area as it would be scored now. KataGo `BoardHistory::getAreaNow`.
    pub fn area_now(&self, board: &Board) -> ColorMap {
        match self.rules.scoring_rule {
            ScoringRule::Area => self.count_area_score_white_minus_black(board).1,
            ScoringRule::Territory => self.count_territory_area_score_white_minus_black(board).1,
        }
    }

    fn take_button_at_end(&mut self) {
        if self.scoring_state.has_button {
            self.scoring_state.has_button = false;
            self.scoring_state.white_bonus_score += if self.presumed_next_move_pla == Player::White
            {
                0.5
            } else {
                -0.5
            };
        }
    }

    fn finish_scored(&mut self, board_score: i32) {
        // Summed in f32 from left to right, as in KataGo.
        self.set_final_score_and_winner(
            board_score as f32
                + self.scoring_state.white_bonus_score
                + self.white_handicap_bonus_score
                + self.rules.komi,
        );
        self.is_scored = true;
        self.is_no_result = false;
        self.is_resignation = false;
        self.is_game_finished = true;
        self.is_past_normal_phase_end = false;
    }

    /// Scores the board as it is and ends the game. Returns the area.
    /// KataGo `BoardHistory::endAndScoreGameNow`.
    pub fn end_and_score_game_now(&mut self, board: &Board) -> ColorMap {
        let (board_score, area) = match self.rules.scoring_rule {
            ScoringRule::Area => self.count_area_score_white_minus_black(board),
            ScoringRule::Territory => self.count_territory_area_score_white_minus_black(board),
        };
        self.take_button_at_end();
        self.finish_scored(board_score);
        area
    }

    /// Ends the game if every point is pass-alive area. KataGo `BoardHistory::endGameIfAllPassAlive`.
    pub fn end_game_if_all_pass_alive(&mut self, board: &Board) {
        let area = board.calculate_area(false, false, false, self.suicide_legal_for_pass_alive());
        let mut board_score = 0;
        for loc in board.locs() {
            match area[loc.i()] {
                Color::White => board_score += 1,
                Color::Black => board_score -= 1,
                _ => return,
            }
        }
        if self.rules.tax_rule == TaxRule::All {
            self.end_and_score_game_now(board);
        } else {
            self.take_button_at_end();
            self.finish_scored(board_score);
        }
    }

    /// KataGo `BoardHistory::setWinnerByResignation`.
    pub fn set_winner_by_resignation(&mut self, pla: Player) {
        self.is_game_finished = true;
        self.is_past_normal_phase_end = false;
        self.is_scored = false;
        self.is_no_result = false;
        self.is_resignation = true;
        self.winner = Some(pla);
        self.final_white_minus_black_score = 0.0;
    }

    /// KataGo `BoardHistory::setKoRecapBlocked`.
    fn set_ko_recap_blocked(&mut self, loc: Loc, b: bool) {
        if self.ko_recap_blocked[loc.i()] != b {
            self.ko_recap_blocked[loc.i()] = b;
            let km = &zobrist().ko_mark[loc.i()];
            self.ko_recap_block_hash ^= km[Color::Black.index()] ^ km[Color::White.index()];
        }
    }

    /// Whether this move in the encore lifts a ko-recapture block instead of playing.
    fn is_encore_pass_for_ko(&self, board: &Board, move_loc: Loc, move_pla: Player) -> bool {
        if move_loc.i() >= MAX_ARR_SIZE || move_loc == Loc::PASS {
            return false;
        }
        let opp = move_pla.opp();
        if board.color(move_loc) == opp
            && self.ko_recap_blocked[move_loc.i()]
            && board.chain_size(move_loc) == 1
            && board.num_liberties(move_loc) == 1
        {
            return true;
        }
        let ko_capture_loc = board.ko_capture_loc(move_loc, move_pla);
        ko_capture_loc != Loc::NULL
            && self.ko_recap_blocked[ko_capture_loc.i()]
            && board.color(ko_capture_loc) == opp
    }

    /// Whether the move is legal with superko and the full game state.
    /// KataGo `BoardHistory::isLegal`.
    pub fn is_legal(&self, board: &Board, move_loc: Loc, move_pla: Player) -> bool {
        if move_pla != self.presumed_next_move_pla {
            return false;
        }
        if self.encore_phase > 0 {
            if self.is_encore_pass_for_ko(board, move_loc, move_pla) {
                return true;
            }
        } else if board.is_ko_banned(move_loc) {
            return false;
        }
        board.is_legal_ignoring_ko(move_loc, move_pla, self.rules.multi_stone_suicide_legal)
            && !self.super_ko_banned[move_loc.i()]
    }

    /// KataGo `BoardHistory::isPassForKo`.
    pub fn is_pass_for_ko(&self, board: &Board, move_loc: Loc, move_pla: Player) -> bool {
        self.encore_phase > 0 && self.is_encore_pass_for_ko(board, move_loc, move_pla)
    }

    /// KataGo `BoardHistory::getCurrentTurnNumber`.
    pub fn current_turn_number(&self) -> i64 {
        (self.initial_turn_number + self.move_history.len() as i64).max(0)
    }

    /// KataGo `BoardHistory::newConsecutiveEndingPassesAfterPass`.
    fn new_consecutive_ending_passes_after_pass(&self) -> i32 {
        if self.encore_phase > 0 {
            return self.consecutive_ending_passes + 1;
        }
        match self.rules.ko_rule {
            KoRule::Simple | KoRule::Positional | KoRule::Situational => {
                self.consecutive_ending_passes + 1
            }
            KoRule::Spight => 0,
        }
    }

    /// KataGo `BoardHistory::phaseHasSpightlikeEndingAndPassHistoryClearing`.
    fn phase_has_spightlike_ending_and_pass_history_clearing(&self) -> bool {
        self.encore_phase > 0 || matches!(self.rules.ko_rule, KoRule::Simple | KoRule::Spight)
    }

    /// KataGo `BoardHistory::wouldBeSpightlikeEndingPass`.
    fn would_be_spightlike_ending_pass(
        &self,
        move_pla: Player,
        ko_hash_before_move: Hash128,
    ) -> bool {
        self.phase_has_spightlike_ending_and_pass_history_clearing()
            && match move_pla {
                Player::Black => self.hashes_before_black_pass.contains(&ko_hash_before_move),
                Player::White => self.hashes_before_white_pass.contains(&ko_hash_before_move),
            }
    }

    fn current_ko_hash(&self, board: &Board, pla: Player) -> Hash128 {
        ko_hash(
            &self.rules,
            board,
            pla,
            self.encore_phase,
            self.ko_recap_block_hash,
        )
    }

    /// KataGo `BoardHistory::passWouldEndPhase`.
    pub fn pass_would_end_phase(&self, board: &Board, move_pla: Player) -> bool {
        self.new_consecutive_ending_passes_after_pass() >= 2
            || self.would_be_spightlike_ending_pass(move_pla, self.current_ko_hash(board, move_pla))
    }

    /// KataGo `BoardHistory::passWouldEndGame`.
    pub fn pass_would_end_game(&self, board: &Board, move_pla: Player) -> bool {
        self.pass_would_end_phase(board, move_pla) && self.is_final_phase()
    }

    /// KataGo `BoardHistory::shouldSuppressEndGameFromFriendlyPass`.
    pub fn should_suppress_end_game_from_friendly_pass(
        &self,
        board: &Board,
        move_pla: Player,
    ) -> bool {
        self.rules.friendly_pass_ok
            && self.rules.scoring_rule == ScoringRule::Area
            && self.new_consecutive_ending_passes_after_pass() == 2
            && !self
                .would_be_spightlike_ending_pass(move_pla, self.current_ko_hash(board, move_pla))
    }

    /// KataGo `BoardHistory::isFinalPhase`.
    pub fn is_final_phase(&self) -> bool {
        self.rules.scoring_rule == ScoringRule::Area
            || (self.rules.scoring_rule == ScoringRule::Territory && self.encore_phase >= 2)
    }

    /// Legality that tolerates moves out of turn, suicide and ko. KataGo
    /// `BoardHistory::isLegalTolerant`.
    pub fn is_legal_tolerant(&self, board: &Board, move_loc: Loc, move_pla: Player) -> bool {
        self.is_pass_for_ko(board, move_loc, move_pla)
            || board.is_legal_ignoring_ko(move_loc, move_pla, true)
    }

    /// A history at the start of this one, with the same settings and no moves. KataGo
    /// `BoardHistory::copyToInitial`.
    #[must_use]
    pub fn copy_to_initial(&self) -> Self {
        let mut hist = Self::new(
            &self.initial_board,
            self.initial_pla,
            self.rules,
            self.initial_encore_phase,
            self.modes,
        );
        hist.set_initial_turn_number(self.initial_turn_number);
        hist.initial_scoring_state = self.initial_scoring_state.clone();
        hist.scoring_state = self.initial_scoring_state.clone();
        hist.assume_multiple_starting_black_moves_are_handicap =
            self.assume_multiple_starting_black_moves_are_handicap;
        hist.override_num_handicap_stones = self.override_num_handicap_stones;
        hist.white_handicap_bonus_score = hist.compute_white_handicap_bonus() as f32;
        hist
    }

    /// Whether each move was played with `preventEncore`. KataGo
    /// `BoardHistory::preventEncoreHistory`.
    #[must_use]
    pub fn prevent_encore_history(&self) -> &[bool] {
        &self.prevent_encore_history
    }

    /// Plays the move if [`Self::is_legal_tolerant`]. KataGo `BoardHistory::makeBoardMoveTolerant`.
    pub fn make_board_move_tolerant(
        &mut self,
        board: &mut Board,
        move_loc: Loc,
        move_pla: Player,
        prevent_encore: bool,
    ) -> bool {
        if !self.is_legal_tolerant(board, move_loc, move_pla) {
            return false;
        }
        self.make_board_move_assume_legal(board, move_loc, move_pla, prevent_encore);
        true
    }

    /// Plays a pseudolegal move and updates the whole history. `prevent_encore` keeps territory
    /// scoring from entering or advancing the encore. KataGo `BoardHistory::makeBoardMoveAssumeLegal`.
    #[expect(
        clippy::too_many_lines,
        reason = "kept as one function to follow KataGo"
    )]
    pub fn make_board_move_assume_legal(
        &mut self,
        board: &mut Board,
        move_loc: Loc,
        move_pla: Player,
        prevent_encore: bool,
    ) {
        let pos_hash_before_move = board.pos_hash();
        if self.is_game_finished || self.is_past_normal_phase_end {
            self.num_approx_valid_turns_this_phase = self.num_approx_valid_turns_this_phase.min(1);
            self.num_consec_valid_turns_this_game = self.num_consec_valid_turns_this_game.min(1);
        }
        let move_is_illegal = !self.is_legal(board, move_loc, move_pla);

        self.is_game_finished = false;
        self.is_past_normal_phase_end = false;
        self.winner = None;
        self.final_white_minus_black_score = 0.0;
        self.is_scored = false;
        self.is_no_result = false;
        self.is_resignation = false;

        let mut is_spightlike_ending_pass = false;
        if move_loc != Loc::PASS {
            self.consecutive_ending_passes = 0;
        } else if self.scoring_state.has_button {
            self.scoring_state.has_button = false;
            self.scoring_state.white_bonus_score +=
                if move_pla == Player::White { 0.5 } else { -0.5 };
            self.consecutive_ending_passes = 0;
            self.hashes_before_black_pass.clear();
            self.hashes_before_white_pass.clear();
            self.ko_hash_history.clear();
            self.first_turn_idx_with_ko_history = self.move_history.len() + 1;
        } else {
            if self.phase_has_spightlike_ending_and_pass_history_clearing() {
                self.ko_hash_history.clear();
                self.first_turn_idx_with_ko_history = self.move_history.len() + 1;
            }
            let ko_hash_before_this_move = self.current_ko_hash(board, move_pla);
            self.consecutive_ending_passes = self.new_consecutive_ending_passes_after_pass();
            is_spightlike_ending_pass =
                self.would_be_spightlike_ending_pass(move_pla, ko_hash_before_this_move);
            match move_pla {
                Player::Black => self.hashes_before_black_pass.push(ko_hash_before_this_move),
                Player::White => self.hashes_before_white_pass.push(ko_hash_before_this_move),
            }
        }

        let mut was_pass_for_ko = false;
        if self.encore_phase > 0 && move_loc != Loc::PASS {
            if board.color(move_loc) == move_pla.opp() && self.ko_recap_blocked[move_loc.i()] {
                self.set_ko_recap_blocked(move_loc, false);
                was_pass_for_ko = true;
                board.clear_simple_ko_loc();
            } else {
                let ko_capture_loc = board.ko_capture_loc(move_loc, move_pla);
                if ko_capture_loc != Loc::NULL
                    && self.ko_recap_blocked[ko_capture_loc.i()]
                    && board.color(ko_capture_loc) == move_pla.opp()
                {
                    self.set_ko_recap_blocked(ko_capture_loc, false);
                    was_pass_for_ko = true;
                    board.clear_simple_ko_loc();
                }
            }
        }
        if !was_pass_for_ko {
            board.play_move_assume_legal(move_loc, move_pla);
            if self.encore_phase > 0 {
                if board.ko_loc() != Loc::NULL {
                    self.set_ko_recap_blocked(move_loc, true);
                    self.ko_captures_in_encore.push(EncoreKoCapture {
                        pos_hash_before_move,
                        move_loc,
                        move_pla,
                    });
                    board.clear_simple_ko_loc();
                }
                for loc in board.locs() {
                    if board.color(loc) == Color::Empty && self.ko_recap_blocked[loc.i()] {
                        self.set_ko_recap_blocked(loc, false);
                    }
                }
            }
        }

        self.current_recent_board_idx = (self.current_recent_board_idx + 1) % NUM_RECENT_BOARDS;
        self.recent_boards[self.current_recent_board_idx] = board.clone();

        let ko_hash_after_this_move = self.current_ko_hash(board, move_pla.opp());
        self.ko_hash_history.push(ko_hash_after_this_move);
        self.move_history.push(Move {
            loc: move_loc,
            pla: move_pla,
        });
        self.prevent_encore_history.push(prevent_encore);
        self.num_turns_this_phase += 1;
        self.num_approx_valid_turns_this_phase += 1;
        self.num_consec_valid_turns_this_game += 1;
        self.presumed_next_move_pla = move_pla.opp();
        if move_is_illegal {
            self.num_consec_valid_turns_this_game = 0;
        }
        if move_loc != Loc::PASS {
            self.was_ever_occupied_or_played[move_loc.i()] = true;
        }

        let next_pla = move_pla.opp();
        if self.encore_phase <= 0 && self.rules.ko_rule != KoRule::Simple {
            self.update_super_ko_bans(board, next_pla);
        } else if self.encore_phase > 0 {
            self.super_ko_banned = [false; MAX_ARR_SIZE];
            for ekc in &self.ko_captures_in_encore {
                if ekc.pos_hash_before_move == board.pos_hash() && ekc.move_pla == next_pla {
                    self.super_ko_banned[ekc.move_loc.i()] = true;
                }
            }
        }

        if self.rules.scoring_rule == ScoringRule::Territory
            && self.encore_phase <= 1
            && move_loc != Loc::PASS
            && !was_pass_for_ko
        {
            self.scoring_state.white_bonus_score +=
                if move_pla == Player::Black { 1.0 } else { -1.0 };
        }

        if !self.scoring_state.handicap_count_is_final() {
            self.scoring_state
                .update_handicap_count_after_move(move_loc, move_pla);
            self.white_handicap_bonus_score = self.compute_white_handicap_bonus() as f32;
        }

        if self.consecutive_ending_passes >= 2 || is_spightlike_ending_pass {
            self.end_phase(board, move_pla, prevent_encore);
        }

        if move_loc != Loc::PASS
            && (self.encore_phase > 0 || self.rules.ko_rule == KoRule::Simple)
            && self.number_of_ko_hash_occurrences_in_history(
                *self.ko_hash_history.last().expect("just pushed"),
            ) >= 3
        {
            self.is_no_result = true;
            self.is_game_finished = true;
        }
    }

    /// Marks the points that are superko-illegal for the next player.
    fn update_super_ko_bans(&mut self, board: &Board, next_pla: Player) {
        debug_assert_eq!(self.ko_recap_block_hash, Hash128::ZERO);
        for loc in board.locs() {
            let i = loc.i();
            self.super_ko_banned[i] = if board.color(loc) != Color::Empty
                || (!self.was_ever_occupied_or_played[i] && !board.is_suicide(loc, next_pla))
                || board.is_illegal_suicide(loc, next_pla, self.rules.multi_stone_suicide_legal)
                || loc == board.ko_loc()
            {
                false
            } else {
                let pos_hash_after_move = board.pos_hash_after_move(loc, next_pla);
                let ko_hash_after_move =
                    ko_hash_after_move_non_encore(&self.rules, pos_hash_after_move, next_pla.opp());
                self.ko_hash_occurs_in_history(ko_hash_after_move)
            };
        }
    }

    /// The phase-ending part of `makeBoardMoveAssumeLegal`.
    fn end_phase(&mut self, board: &Board, move_pla: Player, prevent_encore: bool) {
        if self.rules.scoring_rule == ScoringRule::Area || self.encore_phase >= 2 {
            self.end_and_score_game_now(board);
        } else if prevent_encore {
            self.is_past_normal_phase_end = true;
            self.num_approx_valid_turns_this_phase = self.num_approx_valid_turns_this_phase.min(1);
            self.num_consec_valid_turns_this_game = self.num_consec_valid_turns_this_game.min(1);
        } else {
            self.encore_phase += 1;
            self.num_turns_this_phase = 0;
            self.num_approx_valid_turns_this_phase = 0;
            if self.encore_phase == 2 {
                self.scoring_state.second_encore_start_colors = *board.colors();
            }
            self.super_ko_banned = [false; MAX_ARR_SIZE];
            self.consecutive_ending_passes = 0;
            self.hashes_before_black_pass.clear();
            self.hashes_before_white_pass.clear();
            self.ko_recap_blocked = [false; MAX_ARR_SIZE];
            self.ko_recap_block_hash = Hash128::ZERO;
            self.ko_captures_in_encore.clear();
            self.ko_hash_history.clear();
            self.ko_hash_history
                .push(self.current_ko_hash(board, move_pla.opp()));
            self.first_turn_idx_with_ko_history = self.move_history.len();
        }
    }

    /// Whether the game looks like black passed to become white, or white moved first.
    /// KataGo `BoardHistory::hasBlackPassOrWhiteFirst`.
    pub fn has_black_pass_or_white_first(&self) -> bool {
        let mh = &self.move_history;
        if self.initial_board.is_empty() && mh.first().is_some_and(|m| m.pla == Player::White) {
            return true;
        }
        let count = |f: &dyn Fn(usize) -> bool| (0..mh.len()).filter(|&i| f(i)).count();
        let black_passes = count(&|i| mh[i].loc == Loc::PASS && mh[i].pla == Player::Black);
        let white_passes = count(&|i| mh[i].loc == Loc::PASS && mh[i].pla == Player::White);
        let black_doubles =
            count(&|i| i > 0 && mh[i].pla == Player::Black && mh[i - 1].pla == Player::Black);
        let white_doubles =
            count(&|i| i > 0 && mh[i].pla == Player::White && mh[i - 1].pla == Player::White);
        (black_passes == 1 && white_passes == 0 && black_doubles == 0 && white_doubles == 0)
            || (black_passes == 0 && white_passes == 0 && black_doubles == 0 && white_doubles == 1)
    }

    /// KataGo `BoardHistory::getSituationAndSimpleKoHash`.
    pub fn situation_and_simple_ko_hash(board: &Board, next_player: Player) -> Hash128 {
        board.sit_hash_with_simple_ko(next_player)
    }

    /// KataGo `BoardHistory::getSituationAndSimpleKoAndPrevPosHash`.
    pub fn situation_and_simple_ko_and_prev_pos_hash(
        board: &Board,
        hist: &Self,
        next_player: Player,
    ) -> Hash128 {
        let hash = board.sit_hash_with_simple_ko(next_player);
        let mut mixed = Hash128::new(split_mix64(hash.hash1), rrmxmx(hash.hash0));
        if !hist.move_history.is_empty() {
            mixed ^= hist.recent_board(1).pos_hash();
        }
        mixed
    }

    /// The hash of the situation, rules, discretized komi and ko bans, as if `hist.modes` were
    /// `modes`. KataGo `BoardHistory::getSituationRulesAndKoHash`.
    pub fn situation_rules_and_ko_hash(
        board: &Board,
        hist: &Self,
        next_player: Player,
        draw_equivalent_wins_for_white: f64,
        modes: BoardHistoryModes,
    ) -> Hash128 {
        let z = zobrist();
        let mut hash = board.pos_hash() ^ z.player[next_player.color().index()];
        assert!(
            (0..=2).contains(&hist.encore_phase),
            "encore phase must be 0, 1 or 2"
        );
        hash ^= z.encore[hist.encore_phase as usize];
        if hist.encore_phase == 0 {
            if board.ko_loc() != Loc::NULL {
                hash ^= z.ko_loc[board.ko_loc().i()];
            }
            for loc in board.locs() {
                if hist.super_ko_banned[loc.i()] && loc != board.ko_loc() {
                    hash ^= z.ko_loc[loc.i()];
                }
            }
        } else {
            for loc in board.locs() {
                let i = loc.i();
                if hist.super_ko_banned[i] {
                    hash ^= z.ko_loc[i];
                }
                if hist.ko_recap_blocked[i] {
                    hash ^= z.ko_mark[i][Color::Black.index()] ^ z.ko_mark[i][Color::White.index()];
                }
            }
            if hist.encore_phase == 2 {
                for loc in board.locs() {
                    let c = hist.scoring_state.second_encore_start_colors[loc.i()];
                    if c != Color::Empty {
                        hash ^= z.second_encore_start[loc.i()][c.index()];
                    }
                }
            }
        }

        let self_komi = hist.current_self_komi(next_player, draw_equivalent_wins_for_white);
        let komi_discretized = (self_komi * 256.0) as i64;
        let komi_hash = murmur_mix(komi_discretized as u64);
        hash.hash0 ^= komi_hash;
        hash.hash1 ^= basic_lcong(komi_hash);

        let r = &hist.rules;
        hash ^= rules::ZOBRIST_KO_RULE_HASH[r.ko_rule.index()];
        hash ^= rules::ZOBRIST_SCORING_RULE_HASH[r.scoring_rule.index()];
        hash ^= rules::ZOBRIST_TAX_RULE_HASH[r.tax_rule.index()];
        if r.multi_stone_suicide_legal {
            hash ^= rules::ZOBRIST_MULTI_STONE_SUICIDE_HASH;
        }
        if hist.scoring_state.has_button {
            hash ^= rules::ZOBRIST_BUTTON_HASH;
        }
        if r.friendly_pass_ok {
            hash ^= rules::ZOBRIST_FRIENDLY_PASS_OK_HASH;
        }
        if modes.always_compute_pass_alive_under_suicide_rules && !r.multi_stone_suicide_legal {
            hash ^= rules::ZOBRIST_PASS_ALIVE_UNDER_SUICIDE_HASH;
        }
        if modes.exclude_territory_adjacent_to_atari
            && r.scoring_rule == ScoringRule::Territory
            && r.tax_rule == TaxRule::None
        {
            hash ^= rules::ZOBRIST_EXCLUDE_TERRITORY_ADJ_ATARI_HASH;
        }
        hash
    }
}

/// The restarts of KataGo 1.19.0 `cpp/tests/testrules.cpp`.
#[cfg(test)]
mod tests {
    use super::*;

    const B: Player = Player::Black;
    const W: Player = Player::White;

    fn new_game(size: usize, rules: &str, encore_phase: i32) -> (Board, BoardHistory) {
        let board = Board::new(size, size).unwrap();
        let rules = Rules::parse(rules).unwrap();
        let hist = BoardHistory::new(&board, B, rules, encore_phase, BoardHistoryModes::default());
        (board, hist)
    }

    /// Plays a move, restarting the history first if it is out of turn, as engines do.
    fn play(board: &mut Board, hist: &mut BoardHistory, x: usize, y: usize, pla: Player) {
        if pla != hist.presumed_next_move_pla {
            hist.restart_with_player_to_move(board, pla);
        }
        let loc = Loc::new(x, y, board.x_size());
        hist.make_board_move_assume_legal(board, loc, pla, false);
    }

    #[test]
    fn restarts_keep_the_handicap_count_and_the_turn_number() {
        let (mut board, mut hist) = new_game(19, "chinese", 0);
        hist.set_assume_multiple_starting_black_moves_are_handicap(true);
        for (x, y, pla) in [(3, 3, B), (15, 15, B), (3, 15, B), (15, 3, B), (16, 13, W)] {
            play(&mut board, &mut hist, x, y, pla);
        }
        assert_eq!(hist.compute_num_handicap_stones(), 4);
        assert_eq!(hist.white_handicap_bonus_score, 4.0);
        for (x, y, pla) in [(9, 9, B), (2, 16, W), (16, 16, W), (9, 10, W)] {
            play(&mut board, &mut hist, x, y, pla);
            assert_eq!(hist.compute_num_handicap_stones(), 4);
            assert_eq!(hist.white_handicap_bonus_score, 4.0);
        }
        assert_eq!(hist.current_turn_number(), 9);
    }

    #[test]
    fn two_first_moves_by_white_are_a_set_up_position() {
        let (mut board, mut hist) = new_game(19, "chinese", 0);
        hist.set_assume_multiple_starting_black_moves_are_handicap(true);
        for (x, y, pla) in [(3, 3, B), (15, 15, B), (3, 15, B), (16, 13, W), (16, 3, W)] {
            play(&mut board, &mut hist, x, y, pla);
        }
        assert_eq!(hist.compute_num_handicap_stones(), 0);
        assert_eq!(hist.white_handicap_bonus_score, 0.0);
    }

    #[test]
    fn a_restart_keeps_the_encore_phase() {
        let (mut board, mut hist) = new_game(9, "japanese", 1);
        play(&mut board, &mut hist, 4, 4, B);
        play(&mut board, &mut hist, 2, 2, B);
        assert_eq!(hist.encore_phase, 1);
        assert_eq!(hist.copy_to_initial().encore_phase, 1);
        assert_eq!(hist.current_turn_number(), 2);
        assert_eq!(hist.move_history.len(), 1);
    }

    #[test]
    fn a_restart_keeps_the_taken_button() {
        let (mut board, mut hist) = new_game(9, "aga-button", 0);
        assert!(hist.scoring_state.has_button);
        hist.make_board_move_assume_legal(&mut board, Loc::PASS, B, false);
        hist.restart_with_player_to_move(&mut board, B);
        assert!(!hist.scoring_state.has_button);
        assert_eq!(hist.scoring_state.white_bonus_score, -0.5);
        assert_eq!(hist.copy_to_initial().scoring_state, hist.scoring_state);
    }

    #[test]
    #[should_panic(expected = "a restart is for a move out of turn")]
    fn a_restart_needs_the_other_player() {
        let (mut board, mut hist) = new_game(9, "chinese", 0);
        hist.restart_with_player_to_move(&mut board, B);
    }
}
