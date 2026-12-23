//! The 8 symmetries of the board: bit 0 flips y, bit 1 flips x, bit 2 transposes.
//! KataGo 1.19.0 `cpp/neuralnet/nninputs.cpp` `SymmetryHelpers`.

use crate::game::board::{Board, Loc, MAX_ARR_SIZE, Player};
use crate::game::history::BoardHistory;

/// Number of symmetries. KataGo `SymmetryHelpers::NUM_SYMMETRIES`.
pub const NUM_SYMMETRIES: i32 = 8;
/// Number of symmetries that do not transpose. KataGo
/// `SymmetryHelpers::NUM_SYMMETRIES_WITHOUT_TRANSPOSE`.
pub const NUM_SYMMETRIES_WITHOUT_TRANSPOSE: i32 = 4;

/// The shape of the tensors being copied.
#[derive(Debug, Clone, Copy)]
pub struct TensorShape {
    /// Batch size.
    pub n: usize,
    /// Height.
    pub h: usize,
    /// Width.
    pub w: usize,
    /// Channels.
    pub c: usize,
}

/// KataGo `copyWithSymmetry`. A transpose only applies to a square tensor.
fn copy_with_symmetry(
    src: &[f32],
    dst: &mut [f32],
    s: TensorShape,
    use_nhwc: bool,
    symmetry: i32,
    reverse: bool,
) {
    let transpose = symmetry & 0x4 != 0 && s.h == s.w;
    let mut flip_x = symmetry & 0x2 != 0;
    let mut flip_y = symmetry & 0x1 != 0;
    if transpose && !reverse {
        std::mem::swap(&mut flip_x, &mut flip_y);
    }
    // In NCHW, each channel of each batch row is an image with one value per point.
    let (outer, outer_stride, point) = if use_nhwc {
        (s.n, s.h * s.w * s.c, s.c)
    } else {
        (s.n * s.c, s.h * s.w, 1)
    };
    let h_stride = (s.w * point) as isize;
    let w_stride = point as isize;
    let (mut h_base_new, mut h_stride_new) = (0isize, h_stride);
    let (mut w_base_new, mut w_stride_new) = (0isize, w_stride);
    if flip_y {
        h_base_new = (s.h as isize - 1) * h_stride_new;
        h_stride_new = -h_stride_new;
    }
    if flip_x {
        w_base_new = (s.w as isize - 1) * w_stride_new;
        w_stride_new = -w_stride_new;
    }
    if transpose {
        std::mem::swap(&mut h_stride_new, &mut w_stride_new);
    }
    for o in 0..outer {
        let base = (o * outer_stride) as isize;
        for h in 0..s.h as isize {
            for w in 0..s.w as isize {
                let old = (base + h * h_stride + w * w_stride) as usize;
                let new =
                    (base + h_base_new + h * h_stride_new + w_base_new + w * w_stride_new) as usize;
                dst[new..new + point].copy_from_slice(&src[old..old + point]);
            }
        }
    }
}

/// Copies net inputs, applying `symmetry`. KataGo `SymmetryHelpers::copyInputsWithSymmetry`.
pub fn copy_inputs_with_symmetry(
    src: &[f32],
    dst: &mut [f32],
    shape: TensorShape,
    use_nhwc: bool,
    symmetry: i32,
) {
    copy_with_symmetry(src, dst, shape, use_nhwc, symmetry, false);
}

/// Copies one-channel net outputs, undoing `symmetry`. KataGo
/// `SymmetryHelpers::copyOutputsWithSymmetry`.
pub fn copy_outputs_with_symmetry(
    src: &[f32],
    dst: &mut [f32],
    n: usize,
    h: usize,
    w: usize,
    symmetry: i32,
) {
    copy_with_symmetry(
        src,
        dst,
        TensorShape { n, h, w, c: 1 },
        false,
        symmetry,
        true,
    );
}

/// The symmetry that undoes `symmetry`. KataGo `SymmetryHelpers::invert`.
#[must_use]
pub const fn invert(symmetry: i32) -> i32 {
    match symmetry {
        5 => 6,
        6 => 5,
        s => s,
    }
}

/// Whether `symmetry` transposes. KataGo `SymmetryHelpers::isTranspose`.
#[must_use]
pub const fn is_transpose(symmetry: i32) -> bool {
    symmetry & 0x4 != 0
}

/// The symmetry that applies `first`, then `next`. KataGo `SymmetryHelpers::compose`.
#[must_use]
pub const fn compose(first: i32, next: i32) -> i32 {
    let next = if is_transpose(first) {
        (next & 0x4) | ((next & 0x2) >> 1) | ((next & 0x1) << 1)
    } else {
        next
    };
    first ^ next
}

/// Where the point `(x, y)` goes under `symmetry`. KataGo `SymmetryHelpers::getSymLoc`.
#[must_use]
pub fn sym_loc_xy(x: usize, y: usize, x_size: usize, y_size: usize, symmetry: i32) -> Loc {
    let mut x = if symmetry & 0x2 != 0 {
        x_size - x - 1
    } else {
        x
    };
    let mut y = if symmetry & 0x1 != 0 {
        y_size - y - 1
    } else {
        y
    };
    if is_transpose(symmetry) {
        std::mem::swap(&mut x, &mut y);
    }
    Loc::new(
        x,
        y,
        if is_transpose(symmetry) {
            y_size
        } else {
            x_size
        },
    )
}

/// Where `loc` goes under `symmetry`; pass and null stay. KataGo `SymmetryHelpers::getSymLoc`.
#[must_use]
pub fn sym_loc(loc: Loc, x_size: usize, y_size: usize, symmetry: i32) -> Loc {
    if loc == Loc::NULL || loc == Loc::PASS {
        return loc;
    }
    sym_loc_xy(
        loc.x(x_size) as usize,
        loc.y(x_size) as usize,
        x_size,
        y_size,
        symmetry,
    )
}

/// The board under `symmetry`, with its simple ko. KataGo `SymmetryHelpers::getSymBoard`.
#[must_use]
pub fn sym_board(board: &Board, symmetry: i32) -> Board {
    let (x_size, y_size) = (board.x_size(), board.y_size());
    let (sym_x_size, sym_y_size) = if is_transpose(symmetry) {
        (y_size, x_size)
    } else {
        (x_size, y_size)
    };
    let mut sym = Board::new(sym_x_size, sym_y_size).expect("the same sizes, swapped");
    let mut sym_ko_loc = Loc::NULL;
    for y in 0..y_size {
        for x in 0..x_size {
            let loc = Loc::new(x, y, x_size);
            let sym_loc = sym_loc_xy(x, y, x_size, y_size, symmetry);
            let ok = sym.set_stone_fail_if_no_libs(sym_loc, board.color(loc));
            assert!(ok, "a legal board stays legal under a symmetry");
            if loc == board.ko_loc() {
                sym_ko_loc = sym_loc;
            }
        }
    }
    // Set only at the end, since setting stones clears it.
    if sym_ko_loc != Loc::NULL {
        sym.set_simple_ko_loc(sym_ko_loc);
    }
    sym
}

/// The symmetries the position has (always including 0), and the points that are
/// duplicates under them of a point kept for the search. `avoid_moves` (empty or indexed by
/// location) marks points not to keep. KataGo `SymmetryHelpers::markDuplicateMoveLocs` with
/// no restriction on the symmetries.
#[must_use]
pub fn mark_duplicate_move_locs(
    board: &Board,
    hist: &BoardHistory,
    avoid_moves: &[i32],
) -> (Vec<bool>, Vec<i32>) {
    let mut is_dup = vec![false; MAX_ARR_SIZE];
    let mut valid = vec![0];
    if board.ko_loc() != Loc::NULL || board.locs().any(|loc| hist.super_ko_banned[loc.i()]) {
        return (is_dup, valid);
    }
    let (x_size, y_size) = (board.x_size(), board.y_size());
    let upper = if x_size == y_size {
        NUM_SYMMETRIES
    } else {
        NUM_SYMMETRIES_WITHOUT_TRANSPOSE
    };
    let second_colors = &hist.scoring_state.second_encore_start_colors;
    for symmetry in 1..upper {
        let is_board_sym = board.locs().all(|loc| {
            let (x, y) = (loc.x(x_size) as usize, loc.y(x_size) as usize);
            let sym = sym_loc_xy(x, y, x_size, y_size, symmetry);
            board.color(loc) == board.color(sym)
                && (hist.encore_phase <= 0
                    || hist.ko_recap_blocked[loc.i()] == hist.ko_recap_blocked[sym.i()])
                && (hist.encore_phase != 2 || second_colors[loc.i()] == second_colors[sym.i()])
        });
        if is_board_sym {
            valid.push(symmetry);
        }
    }
    // Black keeps points from the right, white from the left, so that natural openings put
    // white on the left and black on the right.
    let mut mark = |x: usize, y: usize| {
        let loc = Loc::new(x, y, x_size);
        if avoid_moves.get(loc.i()).is_some_and(|&a| a > 0) {
            return;
        }
        for &symmetry in &valid[1..] {
            let sym = sym_loc_xy(x, y, x_size, y_size, symmetry);
            if !is_dup[loc.i()] && loc != sym {
                is_dup[sym.i()] = true;
            }
        }
    };
    if hist.presumed_next_move_pla == Player::Black {
        for x in (0..x_size).rev() {
            for y in 0..y_size {
                mark(x, y);
            }
        }
    } else {
        for x in 0..x_size {
            for y in (0..y_size).rev() {
                mark(x, y);
            }
        }
    }
    (is_dup, valid)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::board::Color;
    use crate::game::history::BoardHistoryModes;
    use crate::game::rules::Rules;

    #[test]
    fn empty_board_keeps_one_eighth() {
        let board = Board::new(9, 9).unwrap();
        let hist = BoardHistory::new(
            &board,
            Player::Black,
            Rules::default(),
            0,
            BoardHistoryModes::default(),
        );
        let (dup, valid) = mark_duplicate_move_locs(&board, &hist, &[]);
        assert_eq!(valid, (0..8).collect::<Vec<_>>());
        assert_eq!(board.locs().filter(|l| !dup[l.i()]).count(), 15);
        // Black keeps the upper right: (8, 0) is kept, (0, 0) is not.
        assert!(!dup[Loc::new(8, 0, 9).i()]);
        assert!(dup[Loc::new(0, 0, 9).i()]);

        let mut board = board;
        board.set_stone(Loc::new(2, 3, 9), Color::Black);
        let hist = BoardHistory::new(
            &board,
            Player::White,
            Rules::default(),
            0,
            BoardHistoryModes::default(),
        );
        let (dup, valid) = mark_duplicate_move_locs(&board, &hist, &[]);
        assert_eq!(valid, vec![0]);
        assert!(board.locs().all(|l| !dup[l.i()]));
    }

    /// Copying an image of point indices shows where each point goes.
    fn image_after(symmetry: i32, size: usize, reverse: bool) -> Vec<f32> {
        let src: Vec<f32> = (0..size * size).map(|i| i as f32).collect();
        let mut dst = vec![0.0; src.len()];
        let shape = TensorShape {
            n: 1,
            h: size,
            w: size,
            c: 1,
        };
        copy_with_symmetry(&src, &mut dst, shape, true, symmetry, reverse);
        dst
    }

    #[test]
    fn input_copy_moves_points_as_sym_loc() {
        let size = 5;
        for symmetry in 0..NUM_SYMMETRIES {
            let img = image_after(symmetry, size, false);
            for y in 0..size {
                for x in 0..size {
                    let to = sym_loc_xy(x, y, size, size, symmetry);
                    let (tx, ty) = (to.x(size) as usize, to.y(size) as usize);
                    assert_eq!(
                        img[ty * size + tx],
                        (y * size + x) as f32,
                        "symmetry {symmetry} ({x},{y})"
                    );
                }
            }
        }
    }

    #[test]
    fn output_copy_undoes_input_copy() {
        let size = 4;
        for symmetry in 0..NUM_SYMMETRIES {
            let forward = image_after(symmetry, size, false);
            let mut back = vec![0.0; forward.len()];
            copy_outputs_with_symmetry(&forward, &mut back, 1, size, size, symmetry);
            let identity: Vec<f32> = (0..size * size).map(|i| i as f32).collect();
            assert_eq!(back, identity, "symmetry {symmetry}");
        }
    }

    #[test]
    fn invert_and_compose_agree() {
        for s in 0..NUM_SYMMETRIES {
            assert_eq!(compose(s, invert(s)), 0, "symmetry {s}");
        }
    }
}
