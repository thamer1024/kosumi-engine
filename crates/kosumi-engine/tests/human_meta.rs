//! A human model asked to evaluate without usable metadata gives KataGo's error (where KataGo
//! stops with a fatal error), with or without the NN cache, and does not panic.

use std::path::{Path, PathBuf};

use kosumi_engine::game::board::{Board, Player};
use kosumi_engine::game::history::{BoardHistory, BoardHistoryModes};
use kosumi_engine::game::rules::Rules;
use kosumi_engine::nn::eval::NNEvaluator;
use kosumi_engine::nn::inputs::MiscNNInputParams;
use kosumi_engine::nn::sgfmetadata::SgfMetadata;

fn human_model() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../reference/model/b18c384nbt-humanv0.bin.gz")
}

/// The error of evaluating the empty 9x9 board with `meta`, on an evaluator with or without
/// the cache.
fn error_of(eval: &NNEvaluator, meta: Option<&SgfMetadata>) -> String {
    let board = Board::new(9, 9).unwrap();
    let rules = Rules::parse("japanese").unwrap();
    let hist = BoardHistory::new(
        &board,
        Player::Black,
        rules,
        0,
        BoardHistoryModes::default(),
    );
    let params = MiscNNInputParams::default();
    eval.evaluate(&board, &hist, Player::Black, meta, &params, true)
        .expect_err("evaluating without usable metadata should fail")
        .to_string()
}

#[test]
fn missing_or_uninitialized_metadata_is_an_error_with_and_without_the_cache() {
    let mut eval = NNEvaluator::load(&human_model(), 9, 9).unwrap();
    let uninitialized = SgfMetadata::default();
    for cached in [false, true] {
        if cached {
            eval.set_cache_size_power_of_two(10);
        }
        let none = error_of(&eval, None);
        assert!(
            none.contains("but was not provided"),
            "cached {cached}: {none}"
        );
        let uninit = error_of(&eval, Some(&uninitialized));
        assert!(
            uninit.contains("but was not initialized"),
            "cached {cached}: {uninit}"
        );
    }
}
