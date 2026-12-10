//! Replays the random games saved by `tools/capture-board.sh` (KataGo 1.18.1's Board through
//! `tools/cpp-probe/board_random`) and compares every position's board analysis.

use std::io::{BufRead, BufReader};
use std::path::Path;

use flate2::read::GzDecoder;
use kosumi_engine::game::board::{Board, Color, ColorMap, Loc, Player};
use kosumi_engine::game::location;
use serde_json::{Value, json};

fn color_map_string(board: &Board, area: &ColorMap) -> String {
    let mut s = String::new();
    for y in 0..board.y_size() {
        for x in 0..board.x_size() {
            s.push(area[Loc::new(x, y, board.x_size()).i()].to_char());
        }
        s.push('|');
    }
    s
}

/// The same fields as `describe` in `tools/cpp-probe/board_random.cpp`.
fn describe(board0: &Board, last_move: Loc, suicide: bool) -> Value {
    let (xs, ys) = (board0.x_size(), board0.y_size());
    let loc_str = |l: Loc| location::to_string(l, xs, ys);
    let bits = |f: &dyn Fn(Loc) -> bool| -> String {
        board0
            .locs()
            .map(|l| if f(l) { '1' } else { '0' })
            .collect()
    };
    let libs_after: String = board0
        .locs()
        .map(|l| {
            if board0.color(l) == Color::Empty {
                char::from_digit(
                    board0.num_liberties_after_play(l, Player::Black, 9) as u32,
                    10,
                )
                .unwrap()
            } else {
                '-'
            }
        })
        .collect();

    let mut board = board0.clone();
    let mut ladders = serde_json::Map::new();
    let mut buf = Vec::new();
    let mut working = Vec::new();
    for l in board0.locs() {
        if board.color(l).player().is_none() {
            continue;
        }
        match board.num_liberties(l) {
            1 => {
                let v = board.search_is_ladder_captured(l, true, &mut buf);
                ladders.insert(loc_str(l), json!(v));
            }
            2 => {
                let mut moves = Vec::new();
                if board.search_is_ladder_captured_attacker_first_2_libs(l, &mut buf, &mut working)
                {
                    moves = working.iter().map(|&m| loc_str(m)).collect();
                }
                ladders.insert(loc_str(l), json!(moves));
            }
            _ => {}
        }
    }

    let areas: Vec<String> = [
        (false, false, false),
        (true, true, true),
        (false, true, false),
        (false, false, true),
    ]
    .into_iter()
    .map(|(a, b, c)| color_map_string(board0, &board0.calculate_area(a, b, c, suicide)))
    .collect();
    let indep: Vec<String> = [
        (true, true, false),
        (true, true, true),
        (false, true, false),
        (true, false, true),
    ]
    .into_iter()
    .map(|(a, b, c)| {
        let (area, count) = board0.calculate_independent_life_area(a, b, c, suicide);
        format!("{}{count}", color_map_string(board0, &area))
    })
    .collect();

    json!({
        "board": board0.to_string_simple('|'),
        "hash": board0.pos_hash().to_string(),
        "sitHashW": board0.sit_hash_with_simple_ko(Player::White).to_string(),
        "ko": loc_str(board0.ko_loc()),
        "capB": board0.num_black_captures(),
        "capW": board0.num_white_captures(),
        "legalB": bits(&|l| board0.is_legal(l, Player::Black, suicide)),
        "legalW": bits(&|l| board0.is_legal(l, Player::White, suicide)),
        "eyeB": bits(&|l| board0.is_simple_eye(l, Player::Black)),
        "eyeW": bits(&|l| board0.is_simple_eye(l, Player::White)),
        "libsAfterB": libs_after,
        "ladders": ladders,
        "areas": areas,
        "indep": indep,
        "repGt10": board0.simple_repetition_bound_gt(last_move, 10),
    })
}

fn replay(seed: &str, x_size: usize, y_size: usize, suicide: bool) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("../../tests/data/board/random_{seed}.jsonl.gz"));
    let reader = BufReader::new(GzDecoder::new(std::fs::File::open(path).unwrap()));
    let mut board = Board::new(x_size, y_size).unwrap();
    let mut pla = Player::Black;
    for (n, line) in reader.lines().enumerate() {
        let mut expected: Value = serde_json::from_str(&line.unwrap()).unwrap();
        let obj = expected.as_object_mut().unwrap();
        let mv = obj.remove("move").unwrap();
        obj.remove("pla");
        let last = match mv.as_str() {
            None => Loc::NULL,
            Some(text) => {
                let loc = location::parse(text, x_size, y_size).unwrap();
                assert!(board.is_legal(loc, pla, suicide), "{seed} move {n} {text}");
                board.play_move_assume_legal(loc, pla);
                pla = pla.opp();
                loc
            }
        };
        board.check_consistency().unwrap();
        let actual = describe(&board, last, suicide);
        for (key, value) in expected.as_object().unwrap() {
            assert_eq!(
                &actual[key], value,
                "{seed} position {n} field {key}\n{board:?}"
            );
        }
    }
}

#[test]
fn random_game_9x9() {
    replay("g1", 9, 9, false);
}

#[test]
fn random_game_9x9_suicide() {
    replay("g2", 9, 9, true);
}

#[test]
fn random_game_13x13() {
    replay("g3", 13, 13, false);
}

#[test]
fn random_game_19x19_suicide() {
    replay("g4", 19, 19, true);
}

#[test]
fn random_game_19x19() {
    replay("g5", 19, 19, false);
}
