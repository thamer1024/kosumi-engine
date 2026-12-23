//! Replays the random games saved by `tools/capture-history.sh` (KataGo 1.19.0's BoardHistory
//! through `tools/cpp-probe/history_random`) and compares the history state after every move.

use std::io::{BufRead, BufReader};
use std::path::Path;

use flate2::read::GzDecoder;
use kosumi_engine::game::board::{Board, ColorMap, Loc, Player};
use kosumi_engine::game::graphhash;
use kosumi_engine::game::history::{BoardHistory, BoardHistoryModes};
use kosumi_engine::game::location;
use kosumi_engine::game::rules::Rules;
use serde_json::{Value, json};

fn bits(board: &Board, f: impl Fn(Loc) -> bool) -> String {
    board.locs().map(|l| if f(l) { '1' } else { '0' }).collect()
}

fn area_string(board: &Board, area: &ColorMap) -> String {
    board.locs().map(|l| area[l.i()].to_char()).collect()
}

fn player_short(p: Option<Player>) -> &'static str {
    p.map_or("E", Player::short_name)
}

/// The same fields as `describe` in `tools/cpp-probe/history_random.cpp`.
fn describe(board: &Board, hist: &BoardHistory) -> Value {
    let pla = hist.presumed_next_move_pla;
    let mut copy = hist.clone();
    let end_area = copy.end_and_score_game_now(board);
    let mut copy2 = hist.clone();
    copy2.end_game_if_all_pass_alive(board);
    let all_pass_alive = if copy2.is_game_finished {
        copy2.final_white_minus_black_score
    } else {
        -1000.0
    };
    let start = hist.copy_to_initial();
    json!({
        "board": board.to_string_simple('|'),
        "next": pla.short_name(),
        "legal": bits(board, |l| hist.is_legal(board, l, pla)),
        "passLegal": hist.is_legal(board, Loc::PASS, pla),
        "superKo": bits(board, |l| hist.super_ko_banned[l.i()]),
        "koRecap": bits(board, |l| hist.ko_recap_blocked[l.i()]),
        "encore": hist.encore_phase,
        "passes": hist.consecutive_ending_passes,
        "finished": hist.is_game_finished,
        "winner": player_short(hist.winner),
        "score": hist.final_white_minus_black_score,
        "scored": hist.is_scored,
        "noResult": hist.is_no_result,
        "pastEnd": hist.is_past_normal_phase_end,
        "bonus": hist.scoring_state.white_bonus_score,
        "hcBonus": hist.white_handicap_bonus_score,
        "button": hist.scoring_state.has_button,
        "selfKomi": hist.current_self_komi(pla, 0.5),
        "passEndsPhase": hist.pass_would_end_phase(board, pla),
        "passEndsGame": hist.pass_would_end_game(board, pla),
        "suppress": hist.should_suppress_end_game_from_friendly_pass(board, pla),
        "turn": hist.current_turn_number(),
        "numHandicap": hist.compute_num_handicap_stones(),
        "blackPassOrWhiteFirst": hist.has_black_pass_or_white_first(),
        "sitHash": BoardHistory::situation_rules_and_ko_hash(board, hist, pla, 0.5, hist.modes).to_string(),
        "sitHashDraw1": BoardHistory::situation_rules_and_ko_hash(
            board,
            hist,
            pla,
            1.0,
            BoardHistoryModes {
                always_compute_pass_alive_under_suicide_rules: true,
                exclude_territory_adjacent_to_atari: true,
            },
        )
        .to_string(),
        "graphHash": graphhash::graph_hash_from_scratch(hist, pla, 11, 0.5).to_string(),
        "graphHash3": graphhash::graph_hash_from_scratch(hist, pla, 3, 1.0).to_string(),
        "prevPosHash": BoardHistory::situation_and_simple_ko_and_prev_pos_hash(board, hist, pla).to_string(),
        "areaNow": area_string(board, &hist.area_now(board)),
        "endScore": copy.final_white_minus_black_score,
        "endArea": area_string(board, &end_area),
        "allPassAlive": all_pass_alive,
        "startBonus": start.scoring_state.white_bonus_score,
        "startHcBonus": start.white_handicap_bonus_score,
        "startButton": start.scoring_state.has_button,
        "startTurn": start.current_turn_number(),
    })
}

#[test]
fn random_histories_match_katago() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let games = std::fs::read_to_string(root.join("tests/data/history_games.txt")).unwrap();
    for line in games
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
    {
        let f: Vec<&str> = line.split_whitespace().collect();
        let (seed, size) = (f[0], f[1].parse::<usize>().unwrap());
        let rules = Rules::parse(f[2]).unwrap();
        let handicap: usize = f[5].parse().unwrap();
        let prevent_encore = f[6] == "1";
        let modes_bits: u32 = f[7].parse().unwrap();
        let modes = BoardHistoryModes {
            always_compute_pass_alive_under_suicide_rules: modes_bits & 1 != 0,
            exclude_territory_adjacent_to_atari: modes_bits & 2 != 0,
        };
        let mut board = Board::new(size, size).unwrap();
        let mut hist = BoardHistory::new(&board, Player::Black, rules, 0, modes);
        if handicap > 0 {
            hist.set_assume_multiple_starting_black_moves_are_handicap(true);
        }
        let path = root.join(format!(
            "tests/data/history/{seed}-{size}-{}.jsonl.gz",
            f[2]
        ));
        let reader = BufReader::new(GzDecoder::new(std::fs::File::open(path).unwrap()));
        for (n, line) in reader.lines().enumerate() {
            let mut expected: Value = serde_json::from_str(&line.unwrap()).unwrap();
            let obj = expected.as_object_mut().unwrap();
            if let Some(mv) = obj.remove("move") {
                let pla = Player::parse(obj.remove("pla").unwrap().as_str().unwrap()).unwrap();
                if obj.remove("restart").is_some() {
                    hist.restart_with_player_to_move(&mut board, pla);
                }
                let loc = location::parse(mv.as_str().unwrap(), size, size).unwrap();
                if n <= handicap {
                    assert!(hist.make_board_move_tolerant(&mut board, loc, pla, prevent_encore));
                } else {
                    hist.make_board_move_assume_legal(&mut board, loc, pla, prevent_encore);
                }
            }
            let actual = describe(&board, &hist);
            for (key, value) in expected.as_object().unwrap() {
                assert_eq!(
                    &actual[key], value,
                    "{seed} position {n} field {key}\n{board:?}"
                );
            }
        }
    }
}
