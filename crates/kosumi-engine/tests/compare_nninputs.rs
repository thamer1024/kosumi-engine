//! Replays the random games saved by `tools/capture-nninputs.sh` (KataGo 1.18.1's
//! `NNInputs::fillRowV7` and `NNInputs::getHash` through `tools/cpp-probe/nninputs_random`)
//! and compares the net inputs and the cache hash of every position.

use std::io::{BufRead, BufReader};
use std::path::Path;

use flate2::read::GzDecoder;
use kosumi_engine::game::board::{Board, Loc, Player};
use kosumi_engine::game::history::{BoardHistory, BoardHistoryModes};
use kosumi_engine::game::location;
use kosumi_engine::game::rules::Rules;
use kosumi_engine::nn::inputs::{
    MiscNNInputParams, NUM_FEATURES_GLOBAL_V7, NUM_FEATURES_SPATIAL_V7, fill_row_v7, nn_hash,
};
use serde_json::Value;

/// The same variants as `variant` in `tools/cpp-probe/nninputs_random.cpp`.
fn variant(v: u64) -> MiscNNInputParams {
    let mut p = MiscNNInputParams::default();
    match v {
        1 => p.conservative_pass_and_is_root = true,
        2 => {
            p.enable_passing_hacks = true;
            p.draw_equivalent_wins_for_white = 0.3;
        }
        3 => {
            p.playout_doubling_advantage = -1.5;
            p.nn_policy_temperature = 1.2;
        }
        4 => {
            p.max_history = 0;
            p.policy_optimism = 0.5;
            p.avoid_myt_dagger_hack = true;
        }
        5 => {
            p.max_history = 2;
            p.pass_alive_suicide_rules_override = 1;
            p.exclude_territory_adj_atari_override = 1;
            p.conservative_pass_and_is_root = true;
            p.draw_equivalent_wins_for_white = 1.0;
        }
        _ => {}
    }
    p
}

fn check(board: &Board, hist: &BoardHistory, nn_len: usize, expected: &Value, what: &str) {
    let params = variant(expected["variant"].as_u64().unwrap());
    let pla = hist.presumed_next_move_pla;
    let area = nn_len * nn_len;
    let mut nchw = vec![0.0f32; NUM_FEATURES_SPATIAL_V7 * area];
    let mut global = vec![0.0f32; NUM_FEATURES_GLOBAL_V7];
    fill_row_v7(
        board,
        hist,
        pla,
        &params,
        nn_len,
        nn_len,
        false,
        &mut nchw,
        &mut global,
    );

    let ones: Vec<usize> = (0..nchw.len()).filter(|&i| nchw[i] == 1.0).collect();
    let expected_ones: Vec<usize> = expected["spatialOnes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    assert_eq!(ones, expected_ones, "{what} spatial\n{board:?}");
    assert!(
        nchw.iter().all(|&x| x == 0.0 || x == 1.0),
        "{what} spatial values"
    );
    assert!(expected["spatialOther"].as_array().unwrap().is_empty());
    let expected_global: Vec<f32> = expected["global"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    assert_eq!(global, expected_global, "{what} global");
    assert_eq!(
        nn_hash(board, hist, pla, &params).to_string(),
        expected["hash"].as_str().unwrap(),
        "{what} hash"
    );

    // NHWC holds the same values with the channel innermost.
    let mut nhwc = vec![0.0f32; NUM_FEATURES_SPATIAL_V7 * area];
    let mut global2 = vec![0.0f32; NUM_FEATURES_GLOBAL_V7];
    fill_row_v7(
        board,
        hist,
        pla,
        &params,
        nn_len,
        nn_len,
        true,
        &mut nhwc,
        &mut global2,
    );
    for f in 0..NUM_FEATURES_SPATIAL_V7 {
        for pos in 0..area {
            assert_eq!(
                nhwc[pos * NUM_FEATURES_SPATIAL_V7 + f],
                nchw[f * area + pos],
                "{what} nhwc"
            );
        }
    }
    assert_eq!(global, global2);
}

#[test]
fn random_positions_match_katago() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let games = std::fs::read_to_string(root.join("tests/data/nninputs_games.txt")).unwrap();
    for line in games
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
    {
        let f: Vec<&str> = line.split_whitespace().collect();
        let (seed, size, nn_len) = (
            f[0],
            f[1].parse::<usize>().unwrap(),
            f[6].parse::<usize>().unwrap(),
        );
        let rules = Rules::parse(f[2]).unwrap();
        let prevent_encore = f[5] == "1";
        let mut board = Board::new(size, size).unwrap();
        let mut hist = BoardHistory::new(
            &board,
            Player::Black,
            rules,
            0,
            BoardHistoryModes::default(),
        );
        let path = root.join(format!(
            "tests/data/nninputs/{seed}-{size}-{}-{nn_len}.jsonl.gz",
            f[2]
        ));
        let reader = BufReader::new(GzDecoder::new(std::fs::File::open(path).unwrap()));
        for (n, line) in reader.lines().enumerate() {
            let expected: Value = serde_json::from_str(&line.unwrap()).unwrap();
            if let Some(mv) = expected.get("move") {
                let pla = Player::parse(expected["pla"].as_str().unwrap()).unwrap();
                let loc: Loc = location::parse(mv.as_str().unwrap(), size, size).unwrap();
                hist.make_board_move_assume_legal(&mut board, loc, pla, prevent_encore);
            }
            check(
                &board,
                &hist,
                nn_len,
                &expected,
                &format!("{seed} position {n}"),
            );
        }
    }
}
