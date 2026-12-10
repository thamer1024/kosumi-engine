//! Prints the raw net outputs of one position of `tests/data/rawnn/positions.txt`, as KataGo's
//! GTP `kata-raw-nn` does, on one backend and at one net size, to compare with KataGo by hand.
//!
//! Usage: `cargo run --release --example rawnn -- BACKEND FP16 MODEL ID [NN_LEN]`, where
//! BACKEND is a backend's label (`cpu`, `opencl`, ...), FP16 is `true` or `false`, and NN_LEN
//! is the net's size (by default 19). ID `all` prints every position, each after `= ID`. For OpenCL, `KOSUMI_OPENCL_TUNER_FILE` names the tune
//! file and `KOSUMI_OPENCL_USE_FP16` may set `useFP16` to `auto`.

use std::path::PathBuf;

use kosumi_engine::BackendKind;
use kosumi_engine::nn::eval::{NNEvaluator, WeightPrecision};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        eprintln!("usage: rawnn BACKEND FP16 MODEL ID [NN_LEN]");
        std::process::exit(2);
    }
    let Some(backend) = BackendKind::from_label(&args[1]) else {
        eprintln!("{}: not a backend built in", args[1]);
        std::process::exit(2);
    };
    let precision = if args[2] == "true" {
        WeightPrecision::F16
    } else {
        WeightPrecision::F32
    };
    let nn_len: usize = args.get(5).map_or(19, |s| s.parse().unwrap_or(19));
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let positions = std::fs::read_to_string(root.join("tests/data/rawnn/positions.txt"))
        .unwrap_or_else(|e| {
            eprintln!("positions.txt: {e}");
            std::process::exit(1);
        });
    // Off Windows, KataGo's default directory is ~/.katago, outside this folder (selfcheck.rs).
    let model = PathBuf::from(&args[3]);
    let eval = if cfg!(windows) {
        NNEvaluator::load_on(&model, nn_len, nn_len, backend, precision)
    } else {
        let home = root.join("build/trt-home");
        NNEvaluator::load_on_in(&model, nn_len, nn_len, backend, precision, &home)
    }
    .unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1);
    });
    eprintln!("device {}, net {nn_len}x{nn_len}", eval.device());
    // ID `all`: every position, each after a line `= ID`.
    let ids: Vec<&str> = if args[4] == "all" {
        positions
            .lines()
            .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
            .filter_map(|l| l.split_whitespace().next())
            .collect()
    } else {
        vec![args[4].as_str()]
    };
    for id in ids {
        match kosumi_engine::selfcheck::raw_nn(&eval, &positions, id) {
            Ok(s) => print!("= {id}\n{s}"),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
    }
}
