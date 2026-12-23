//! A check that this device computes the nets as KataGo 1.19.0 does, and how fast, callable
//! without `cargo test`: for a test app on an iPad or an Android device, where tests cannot
//! run. It is the comparison of `tests/compare_rawnn.rs`: the positions of
//! `tests/data/rawnn/positions.txt`, evaluated once each, against KataGo's GTP `kata-raw-nn`
//! and `kata-raw-human-nn` (Eigen backend, net size 19), saved by `tools/capture-rawnn.py`.
//!
//! KataGo prints probabilities with 6 decimals, scores with 3 and ownership with 7. The
//! tolerances are those of `DIFFERENCES.md`: 1e-4 for the policy and 1e-3 for the values,
//! relative to the size of values larger than 1, each times a slack for nets computed in fp16.

use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

use serde_json::Value;

use crate::game::board::{Board, Player};
use crate::game::history::{BoardHistory, BoardHistoryModes};
use crate::game::location;
use crate::game::rules::Rules;
use crate::nn::backend::BackendKind;
use crate::nn::eval::{NNEvaluator, NNOutput, WeightPrecision};
use crate::nn::inputs::{MiscNNInputParams, xy_to_pos};
use crate::nn::sgfmetadata::SgfMetadata;

/// The net's size: KataGo's GTP ran with 19.
pub const NN_LEN: usize = 19;

/// A model and KataGo's evaluations of it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Case {
    /// The model's file name.
    pub model_file: &'static str,
    /// KataGo's evaluations, in `tests/data/rawnn`.
    pub expected_file: &'static str,
    /// The `humanSLProfile` of a human model.
    pub profile: Option<&'static str>,
    /// The tolerances' multiplier when the net computes in fp16: about twice the largest
    /// difference of TensorRT's fp16 on an RTX 4070 Ti.
    pub fp16_slack: f32,
}

/// The three models compared.
pub const CASES: [Case; 3] = [
    Case {
        model_file: "kata1-b10c128-s1141046784-d204142634.txt.gz",
        expected_file: "b10c128.katago.jsonl",
        profile: None,
        fp16_slack: 150.0,
    },
    Case {
        model_file: "b18c384nbt-humanv0.bin.gz",
        expected_file: "humanv0-rank_5k.katago.jsonl",
        profile: Some("rank_5k"),
        fp16_slack: 200.0,
    },
    Case {
        model_file: "kata1-tf3-b11c768-s11003M-d5973M-7gres.bin.gz",
        expected_file: "tf3-b11c768.katago.jsonl",
        profile: None,
        fp16_slack: 100.0,
    },
];

/// The largest differences found, each relative to the size of values larger than 1.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Differences {
    /// Of the policy, pass included.
    pub policy: f32,
    /// Of the values and scores.
    pub values: f32,
    /// Of the ownership.
    pub ownership: f32,
    /// The positions compared.
    pub positions: usize,
}

/// Replays a line of `positions.txt` as GTP `boardsize`, `kata-set-rules`, `komi` and `play`:
/// the board, the history and the symmetry.
fn replay(fields: &[&str]) -> Result<(Board, BoardHistory, i32), String> {
    let bad = |what: &str| format!("{}: bad {what}", fields.first().unwrap_or(&""));
    if fields.len() < 5 {
        return Err(bad("line"));
    }
    let size: usize = fields[1].parse().map_err(|_| bad("size"))?;
    let rules = Rules::parse(fields[2]).map_err(|_| bad("rules"))?;
    let mut board = Board::new(size, size).map_err(|_| bad("size"))?;
    let mut hist = BoardHistory::new(
        &board,
        Player::Black,
        rules,
        0,
        BoardHistoryModes::default(),
    );
    hist.set_komi(fields[3].parse().map_err(|_| bad("komi"))?);
    for mv in &fields[5..] {
        let (color, loc) = mv.split_once(':').ok_or_else(|| bad("move"))?;
        let pla = Player::parse(color).ok_or_else(|| bad("move"))?;
        let loc = location::parse(loc, size, size).ok_or_else(|| bad("move"))?;
        if !hist.make_board_move_tolerant(&mut board, loc, pla, true) {
            return Err(format!("{}: illegal move {mv}", fields[0]));
        }
    }
    let symmetry = fields[4].parse().map_err(|_| bad("symmetry"))?;
    Ok((board, hist, symmetry))
}

/// The difference of `actual` from `expected`, relative to the size for large values such as
/// the mean square of the score, or an error if it is above `tolerance`.
fn close(what: &str, actual: f32, expected: &Value, tolerance: f32) -> Result<f32, String> {
    #[expect(clippy::cast_possible_truncation, reason = "printed with 7 decimals")]
    let e = expected
        .as_f64()
        .ok_or_else(|| format!("{what}: no number"))? as f32;
    let diff = (actual - e).abs() / e.abs().max(1.0);
    if diff <= tolerance {
        Ok(diff)
    } else {
        Err(format!("{what}: {actual} != {e}"))
    }
}

/// Compares one evaluation of a `size`×`size` board with KataGo's, within the tolerances
/// times `slack`, raising `d`'s largest differences.
fn compare_one(
    id: &str,
    size: usize,
    out: &NNOutput,
    expected: &Value,
    d: &mut Differences,
    slack: f32,
) -> Result<(), String> {
    let mut values = vec![
        ("whiteWin", out.white_win_prob),
        ("whiteLoss", out.white_loss_prob),
        ("noResult", out.white_no_result_prob),
        ("shorttermWinlossError", out.shortterm_winloss_error),
        ("shorttermScoreError", out.shortterm_score_error),
    ];
    if expected.get("whiteLead").is_some() {
        values.extend([
            ("whiteLead", out.white_lead),
            ("whiteScoreSelfplay", out.white_score_mean),
            ("whiteScoreSelfplaySq", out.white_score_mean_sq),
            ("varTimeLeft", out.var_time_left),
        ]);
    } else {
        // kata-raw-human-nn names the score differently and leaves out the lead.
        values.extend([
            ("whiteScore", out.white_score_mean),
            ("whiteScoreSq", out.white_score_mean_sq),
        ]);
    }
    for (key, actual) in values {
        // Scores are printed with 3 decimals, so allow the rounding as well.
        let tolerance = if key.starts_with("whiteScore") || key == "whiteLead" {
            1.5e-3
        } else {
            1e-3
        };
        let what = format!("{id} {key}");
        d.values = d
            .values
            .max(close(&what, actual, &expected[key], tolerance * slack)?);
    }
    let policy = expected["policy"].as_array().ok_or("no policy")?;
    let owner = expected["whiteOwnership"]
        .as_array()
        .ok_or("no ownership")?;
    let owner_map = out.white_owner_map.as_ref().ok_or("no ownership")?;
    for y in 0..size {
        for x in 0..size {
            let pos = xy_to_pos(x, y, NN_LEN);
            let e = &policy[y * size + x];
            if e.is_null() {
                if out.policy_probs[pos] >= 0.0 {
                    return Err(format!("{id} policy ({x},{y}) should be illegal"));
                }
            } else {
                let what = format!("{id} policy ({x},{y})");
                d.policy = d
                    .policy
                    .max(close(&what, out.policy_probs[pos], e, 1e-4 * slack)?);
            }
            let what = format!("{id} ownership ({x},{y})");
            d.ownership = d.ownership.max(close(
                &what,
                owner_map[pos],
                &owner[y * size + x],
                1e-3 * slack,
            )?);
        }
    }
    let what = format!("{id} policyPass");
    let pass = out.policy_probs[NN_LEN * NN_LEN];
    d.policy = d
        .policy
        .max(close(&what, pass, &expected["policyPass"], 1e-4 * slack)?);
    Ok(())
}

/// Evaluates every `every`-th position of `positions` (the text of `positions.txt`) on `eval`
/// and compares it with `expected` (the text of a `*.katago.jsonl`), within the tolerances
/// times `slack`.
///
/// # Errors
///
/// The first difference beyond the tolerance, or an evaluation or a line that failed.
pub fn compare_positions(
    eval: &NNEvaluator,
    positions: &str,
    expected: &str,
    meta: Option<&SgfMetadata>,
    every: usize,
    slack: f32,
) -> Result<Differences, String> {
    let (d, failures) =
        compare_positions_listing(eval, positions, expected, meta, every, slack, false)?;
    match failures.into_iter().next() {
        Some(first) => Err(first),
        None => Ok(d),
    }
}

/// As [`compare_positions`], but when `keep_going`, a position beyond the tolerance is listed
/// and the comparison goes on to the next, to see which positions differ.
///
/// # Errors
///
/// An evaluation or a line that failed, or the positions compared were not all of them.
fn compare_positions_listing(
    eval: &NNEvaluator,
    positions: &str,
    expected: &str,
    meta: Option<&SgfMetadata>,
    every: usize,
    slack: f32,
    keep_going: bool,
) -> Result<(Differences, Vec<String>), String> {
    let mut failures = Vec::new();
    let expected: Vec<Value> = expected
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()
        .map_err(|e| format!("bad expected line: {e}"))?;
    let mut d = Differences::default();
    for line in positions
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .step_by(every.max(1))
    {
        let fields: Vec<&str> = line.split_whitespace().collect();
        let e = expected
            .iter()
            .find(|e| e["id"] == fields[0])
            .ok_or_else(|| format!("{}: no expected evaluation", fields[0]))?;
        let (board, hist, symmetry) = replay(&fields)?;
        if e["symmetry"] != symmetry {
            return Err(format!("{}: another symmetry", fields[0]));
        }
        let params = MiscNNInputParams {
            symmetry,
            ..MiscNNInputParams::default()
        };
        let out = eval
            .evaluate(
                &board,
                &hist,
                hist.presumed_next_move_pla,
                meta,
                &params,
                true,
            )
            .map_err(|e| format!("{}: {e}", fields[0]))?;
        if let Err(why) = compare_one(fields[0], board.x_size(), &out, e, &mut d, slack) {
            failures.push(why);
            if !keep_going {
                return Ok((d, failures));
            }
        }
        d.positions += 1;
    }
    if d.positions != expected.len().div_ceil(every.max(1)) {
        return Err(format!(
            "compared {} positions of {}",
            d.positions,
            expected.len()
        ));
    }
    Ok((d, failures))
}

/// One position of `positions` (the text of `positions.txt`), the line whose id is `id`,
/// evaluated on `eval` and printed as KataGo's GTP `kata-raw-nn` prints it, to compare a
/// backend with KataGo by hand.
///
/// # Errors
///
/// No such line, or the line or the evaluation failed.
pub fn raw_nn(eval: &NNEvaluator, positions: &str, id: &str) -> Result<String, String> {
    use std::fmt::Write as _;
    let line = positions
        .lines()
        .find(|l| l.split_whitespace().next() == Some(id))
        .ok_or_else(|| format!("{id}: no such position"))?;
    let fields: Vec<&str> = line.split_whitespace().collect();
    let (board, hist, symmetry) = replay(&fields)?;
    let params = MiscNNInputParams {
        symmetry,
        ..MiscNNInputParams::default()
    };
    let out = eval
        .evaluate(
            &board,
            &hist,
            hist.presumed_next_move_pla,
            None,
            &params,
            true,
        )
        .map_err(|e| format!("{id}: {e}"))?;
    let size = board.x_size();
    let mut s = format!(
        "symmetry {symmetry}\nwhiteWin {:.6}\nwhiteLoss {:.6}\nnoResult {:.6}\nwhiteLead {:.3}\nwhiteScoreSelfplay {:.3}\nwhiteScoreSelfplaySq {:.3}\n",
        out.white_win_prob,
        out.white_loss_prob,
        out.white_no_result_prob,
        out.white_lead,
        out.white_score_mean,
        out.white_score_mean_sq,
    );
    s.push_str("policy\n");
    for y in 0..size {
        let row: Vec<String> = (0..size)
            .map(|x| format!("{:.6}", out.policy_probs[y * out.nn_x_len + x]))
            .collect();
        let _ = writeln!(s, "{}", row.join(" "));
    }
    let _ = writeln!(
        s,
        "policyPass {:.6}",
        out.policy_probs[out.nn_x_len * out.nn_y_len]
    );
    if let Some(owner) = &out.white_owner_map {
        s.push_str("whiteOwnership\n");
        for y in 0..size {
            let row: Vec<String> = (0..size)
                .map(|x| format!("{:.7}", owner[y * out.nn_x_len + x]))
                .collect();
            let _ = writeln!(s, "{}", row.join(" "));
        }
    }
    Ok(s)
}

/// How much more a backend's fp16 may differ than the CPU's. KataGo's OpenCL with tensor
/// cores (`hgemmWmma`) differs from KataGo Eigen as much as this backend does: over the 82
/// positions, the lead by up to 0.87 (this backend 1.49, on s6-46, whose lead of 3 points
/// with a 3% win probability is the most sensitive), and on average 0.088 (0.102); see
/// DIFFERENCES.md.
fn fp16_backend_factor(backend: BackendKind) -> f32 {
    #[cfg(feature = "opencl")]
    if backend == BackendKind::OpenCl {
        return 4.0;
    }
    let _ = backend;
    1.0
}

/// `model` on `backend`, with TensorRT's and OpenCL's files under the first of `dirs` and, on
/// Metal, the models compiled for Core ML in the second.
fn load(
    model: &Path,
    backend: BackendKind,
    precision: WeightPrecision,
    (home_data_dir, coreml_dir): (Option<&Path>, Option<&Path>),
) -> Result<NNEvaluator, crate::nn::desc::ModelError> {
    #[cfg(feature = "metal")]
    if backend == BackendKind::Metal
        && let Some(dir) = coreml_dir
    {
        let desc = crate::nn::desc::ModelDesc::load(model)?;
        // Without a config there is no `nnMaxBatchSize`, so KataGo 1.19.0 pads.
        return NNEvaluator::new_metal(
            &desc,
            NN_LEN,
            NN_LEN,
            precision == WeightPrecision::F16,
            crate::nn::metal::PadBatch::Fixed,
            None,
            crate::nn::metal::NeuralEngineUse {
                coreml_dir: Some(dir.to_path_buf()),
                devices: None,
                mix_by_default: false,
                use_fused: None,
                exact_board: false,
            },
        );
    }
    let _ = coreml_dir;
    match home_data_dir {
        Some(home) => NNEvaluator::load_on_in(model, NN_LEN, NN_LEN, backend, precision, home),
        None => NNEvaluator::load_on(model, NN_LEN, NN_LEN, backend, precision),
    }
}

/// Milliseconds per evaluation of an empty 19×19 board, over `n` evaluations after one.
///
/// # Errors
///
/// An evaluation failed.
pub fn time_evaluations(
    eval: &NNEvaluator,
    meta: Option<&SgfMetadata>,
    n: u32,
) -> Result<f64, String> {
    let board = Board::new(NN_LEN, NN_LEN).map_err(|e| e.to_string())?;
    let rules = Rules::parse("japanese").map_err(|e| e.to_string())?;
    let hist = BoardHistory::new(
        &board,
        Player::Black,
        rules,
        0,
        BoardHistoryModes::default(),
    );
    let params = MiscNNInputParams::default();
    let run = || {
        eval.evaluate_skip_cache(&board, &hist, Player::Black, meta, &params, true)
            .map(drop)
            .map_err(|e| e.to_string())
    };
    // The first evaluation may compile a GPU's kernels.
    run()?;
    let start = Instant::now();
    for _ in 0..n {
        run()?;
    }
    Ok(start.elapsed().as_secs_f64() * 1000.0 / f64::from(n.max(1)))
}

/// The OpenCL platforms and devices on this machine, as KataGo logs them, and each device's
/// version and whether it computes in fp16, one a line. Nothing is tuned or run on them, so a
/// device can be looked at before the OpenCL backend, whose first start tunes, is tried.
///
/// # Errors
///
/// The OpenCL library could not be loaded, with the reason for each name tried, or a call to
/// it failed.
///
/// # Examples
///
/// ```no_run
/// match kosumi_engine::selfcheck::opencl_devices() {
///     Ok(lines) => lines.iter().for_each(|line| println!("{line}")),
///     Err(why) => println!("{why}"),
/// }
/// ```
#[cfg(feature = "opencl")]
pub fn opencl_devices() -> Result<Vec<String>, String> {
    use crate::nn::opencl::{ffi, helpers::DeviceInfo};

    ffi::api()?;
    let mut lines = Vec::new();
    let devices = DeviceInfo::get_all_device_infos_on_system(&mut |line| lines.push(line))
        .map_err(|e| e.to_string())?;
    lines.extend(devices.iter().map(|d| {
        format!(
            "Device {}: {}, cl_khr_fp16: {}",
            d.gpu_idx, d.open_cl_version, d.supports_fp16_compute
        )
    }));
    Ok(lines)
}

/// Checks [`CASES`] on `backend` with the weights in `precision`, and reports each model's
/// device, loading time, largest differences from KataGo, and time per evaluation, as text to
/// send back. The models are in `model_dir`, KataGo's evaluations in `data_dir`
/// (`tests/data/rawnn`). A model whose file is missing is reported and skipped. `fp16` says
/// whether the backend computes in fp16, which takes each case's slack. TensorRT's engines
/// and OpenCL's tune files go under `home_data_dir`, or KataGo's default directory with `None`.
/// On Metal, a model compiled for Core ML in `coreml_dir` runs on the Neural Engine, as the
/// config's `coremlModelDir` has it.
#[must_use]
pub fn run(
    model_dir: &Path,
    data_dir: &Path,
    backend: BackendKind,
    precision: WeightPrecision,
    fp16: bool,
    (home_data_dir, coreml_dir): (Option<&Path>, Option<&Path>),
) -> String {
    let mut report = format!(
        "kosumi-engine {} self-check: backend {backend:?}, weights {precision:?}, fp16 {fp16}\n",
        env!("CARGO_PKG_VERSION")
    );
    let positions = match std::fs::read_to_string(data_dir.join("positions.txt")) {
        Ok(p) => p,
        Err(e) => {
            let _ = writeln!(
                report,
                "FAIL no positions.txt in {}: {e}",
                data_dir.display()
            );
            return report;
        }
    };
    let mut failed = 0;
    for case in CASES {
        let line = check_case(
            &case,
            model_dir,
            data_dir,
            &positions,
            (backend, precision, fp16),
            (home_data_dir, coreml_dir),
        );
        if line.starts_with("FAIL") {
            failed += 1;
        }
        report.push_str(&line);
        report.push('\n');
    }
    let _ = writeln!(
        report,
        "{}",
        if failed == 0 {
            "all passed".to_owned()
        } else {
            format!("{failed} failed")
        }
    );
    report
}

/// One case's line of [`run`]'s report.
fn check_case(
    case: &Case,
    model_dir: &Path,
    data_dir: &Path,
    positions: &str,
    (backend, precision, fp16): (BackendKind, WeightPrecision, bool),
    dirs: (Option<&Path>, Option<&Path>),
) -> String {
    let name = case.model_file;
    let model = model_dir.join(name);
    if !model.exists() {
        return format!("SKIP {name}: not in {}", model_dir.display());
    }
    let result = (|| {
        let expected = std::fs::read_to_string(data_dir.join(case.expected_file))
            .map_err(|e| format!("{}: {e}", case.expected_file))?;
        let meta = case
            .profile
            .map(SgfMetadata::profile)
            .transpose()
            .map_err(|_| "unknown profile".to_owned())?;
        let start = Instant::now();
        let eval = load(&model, backend, precision, dirs).map_err(|e| e.to_string())?;
        let load = start.elapsed().as_secs_f64();
        let slack = if fp16 {
            case.fp16_slack * fp16_backend_factor(backend)
        } else {
            1.0
        };
        // KOSUMI_SELFCHECK_ALL lists every position beyond the tolerance, not the first.
        let keep_going = std::env::var_os("KOSUMI_SELFCHECK_ALL").is_some();
        let (d, failures) = compare_positions_listing(
            &eval,
            positions,
            &expected,
            meta.as_ref(),
            1,
            slack,
            keep_going,
        )
        .map_err(|e| format!("{e} (device {})", eval.device()))?;
        if !failures.is_empty() {
            return Err(format!(
                "{} of {} positions differ (device {}):\n  {}",
                failures.len(),
                d.positions,
                eval.device(),
                failures.join("\n  ")
            ));
        }
        let ms = time_evaluations(&eval, meta.as_ref(), 20)?;
        Ok::<_, String>(format!(
            "PASS {name}: device {}, loaded in {load:.1}s, {} positions, largest differences policy {:.1e} values {:.1e} ownership {:.1e} (slack {slack}), {ms:.1} ms per evaluation",
            eval.device(),
            d.positions,
            d.policy,
            d.values,
            d.ownership,
        ))
    })();
    result.unwrap_or_else(|e| format!("FAIL {name}: {e}"))
}
