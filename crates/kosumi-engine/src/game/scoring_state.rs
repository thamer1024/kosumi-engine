//! The part of a game's state that scoring depends on and that moves change, apart from the
//! board, the ko state and the encore phase. KataGo 1.19.0 `cpp/game/boardhistory.h`
//! `BoardHistory::ScoringState`.

use super::board::{Board, Color, ColorMap, Loc, MAX_ARR_SIZE, Player};
use super::rules::{Rules, ScoringRule};

/// How far the opening has been counted for handicap. KataGo `ScoringState::HandicapStage`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HandicapStage {
    /// Black's opening moves.
    Opening,
    /// White has just passed, which may be an answer to a handicap stone.
    AfterWhitePass,
    /// White has just made a first move.
    AfterWhiteMove,
    /// No further move changes the count.
    Final,
}

/// Points, button, encore start and handicap count. [`super::history::BoardHistory`] keeps one
/// as of the start of its history and one as of now.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoringState {
    /// Points added to komi for white from play (territory chilling, button).
    pub white_bonus_score: f32,
    /// Whether the button can still be taken.
    pub has_button: bool,
    /// Under territory scoring, the board when the second encore started, else empty.
    pub second_encore_start_colors: ColorMap,
    setup_black_stones: i32,
    opening_black_moves: i32,
    handicap_stage: HandicapStage,
}

impl ScoringState {
    /// The state of a new game that starts from `board`. KataGo computes it in
    /// `BoardHistory::clear`.
    pub(super) fn new_game(board: &Board, rules: &Rules, encore_phase: i32) -> Self {
        let black = board.num_pla_stones_on_board(Player::Black) as i32;
        let white = board.num_pla_stones_on_board(Player::White) as i32;
        let white_bonus_score = match rules.scoring_rule {
            ScoringRule::Area => 0.0,
            // One point per move played, also for captured moves that the board does not show.
            ScoringRule::Territory => {
                let net_white_captures = board.num_white_captures() - board.num_black_captures();
                (black - white) as f32 - net_white_captures as f32
            }
        };
        Self {
            white_bonus_score,
            has_button: rules.has_button && encore_phase == 0,
            second_encore_start_colors: if encore_phase == 2 {
                *board.colors()
            } else {
                [Color::Empty; MAX_ARR_SIZE]
            },
            // A board that has white stones is a set-up position, not a handicap game.
            setup_black_stones: if white > 0 { 0 } else { black },
            opening_black_moves: 0,
            handicap_stage: if white > 0 {
                HandicapStage::Final
            } else {
                HandicapStage::Opening
            },
        }
    }

    /// KataGo `ScoringState::handicapCountIsFinal`.
    pub(super) fn handicap_count_is_final(&self) -> bool {
        self.handicap_stage == HandicapStage::Final
    }

    /// KataGo `ScoringState::updateHandicapCountAfterMove`.
    pub(super) fn update_handicap_count_after_move(&mut self, move_loc: Loc, move_pla: Player) {
        self.handicap_stage = match (self.handicap_stage, move_pla) {
            (HandicapStage::Final, _) | (HandicapStage::AfterWhiteMove, Player::Black) => {
                HandicapStage::Final
            }
            (HandicapStage::Opening | HandicapStage::AfterWhitePass, Player::Black) => {
                if move_loc != Loc::PASS && move_loc != Loc::NULL {
                    self.opening_black_moves += 1;
                }
                HandicapStage::Opening
            }
            (HandicapStage::Opening, Player::White) if move_loc == Loc::PASS => {
                HandicapStage::AfterWhitePass
            }
            (HandicapStage::Opening, Player::White) => HandicapStage::AfterWhiteMove,
            // White moved twice in a row: someone is setting up a position.
            (HandicapStage::AfterWhitePass | HandicapStage::AfterWhiteMove, Player::White) => {
                self.opening_black_moves = 0;
                HandicapStage::Final
            }
        };
    }

    /// Black's handicap stones, with the opening moves if `count_opening_moves`. A single stone
    /// is a regular game. KataGo `BoardHistory::computeNumHandicapStones`.
    pub(super) fn num_handicap_stones(&self, count_opening_moves: bool) -> i32 {
        let opening = if count_opening_moves {
            self.opening_black_moves
        } else {
            0
        };
        match self.setup_black_stones + opening {
            0 | 1 => 0,
            n => n,
        }
    }
}
