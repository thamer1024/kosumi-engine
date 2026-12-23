//! Compares this engine's responses with responses saved from the C++ KataGo 1.19.0
//! analysis engine by `tools/capture-analysis.sh`.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use kosumi_engine::{BackendKind, ENGINE_VERSION, Engine, EngineArgs};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn engine_args() -> EngineArgs {
    let root = repo_root();
    EngineArgs {
        model: root.join("reference/model/kata1-b10c128-s1141046784-d204142634.txt.gz"),
        human_model: None,
        configs: vec![root.join("tests/data/config/analysis_threads4.cfg")],
        // The answers were saved from KataGo's Eigen backend, in f32; a GPU compares in f32
        // too, whatever its `useFP16 = auto` would pick.
        override_configs: vec![match test_backend() {
            BackendKind::Cpu => "logDir=build/katago-logs".to_owned(),
            _ => "logDir=build/katago-logs, useFP16=false".to_owned(),
        }],
        backend: test_backend(),
        nvidia_runtime_dir: None,
        retry_stopped_backends: false,
        // TensorRT keeps its timing caches and plans here, OpenCL its tuning.
        home_data_dir: Some(root.join("build/trt-home")),
    }
}

/// The backend to compare: the CPU, or with `KOSUMI_TEST_BACKEND=wgpu` (or `cuda`,
/// `tensorrt` or `metal`) and
/// that feature, a GPU.
fn test_backend() -> BackendKind {
    match std::env::var("KOSUMI_TEST_BACKEND").as_deref() {
        #[cfg(feature = "wgpu")]
        Ok("wgpu") => BackendKind::Wgpu,
        #[cfg(feature = "cuda")]
        Ok("cuda") => BackendKind::Cuda,
        #[cfg(feature = "tensorrt")]
        Ok("tensorrt") => BackendKind::TensorRt,
        #[cfg(feature = "metal")]
        Ok("metal") => BackendKind::Metal,
        Ok(other) if !other.is_empty() && other != "cpu" => {
            panic!("KOSUMI_TEST_BACKEND={other}: not a backend built in")
        }
        _ => BackendKind::Cpu,
    }
}

/// Runs the requests through the engine and returns the response lines.
fn run_engine(requests: &str) -> Vec<String> {
    let lines = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&lines);
    let (engine, _info) =
        Engine::start(&engine_args(), move |line| sink.lock().unwrap().push(line)).unwrap();
    for line in requests.split('\n') {
        engine.send(line);
    }
    engine.finish();
    Arc::try_unwrap(lines).unwrap().into_inner().unwrap()
}

/// The part of KataGo's message for a line that is not JSON that this engine reproduces.
const PARSE_ERROR_PREFIX: &str =
    r#"{"error":"[json.exception.parse_error.101] parse error at line 1, column "#;
const PARSE_ERROR_MARK: &str = " - could not parse input line as json request: ";

fn assert_same_line(expected: &str, actual: &str, n: usize) {
    if expected.starts_with(PARSE_ERROR_PREFIX) && expected.contains(PARSE_ERROR_MARK) {
        // nlohmann::json's own wording is not reproduced (DIFFERENCES.md).
        let tail = |s: &str| s.split_once(PARSE_ERROR_MARK).map(|(_, t)| t.to_owned());
        assert!(actual.starts_with(PARSE_ERROR_PREFIX), "line {n}: {actual}");
        assert_eq!(tail(expected), tail(actual), "line {n}");
    } else {
        assert_eq!(expected, actual, "line {n}");
    }
}

fn compare(name: &str) {
    let dir = repo_root().join("tests/data/analysis");
    let requests = std::fs::read_to_string(dir.join(format!("{name}.jsonl"))).unwrap();
    let expected = std::fs::read_to_string(dir.join(format!("{name}.katago.jsonl"))).unwrap();
    let expected: Vec<&str> = expected.lines().collect();
    let actual = run_engine(&requests);
    for (n, (e, a)) in expected.iter().zip(&actual).enumerate() {
        assert_same_line(e, a, n + 1);
    }
    assert_eq!(expected.len(), actual.len(), "number of response lines");
}

#[test]
fn actions_and_errors() {
    compare("actions_and_errors");
}

/// The id of a search result.
fn analysis_id(line: &str) -> Option<String> {
    let v: serde_json::Value = serde_json::from_str(line).ok()?;
    let is_analysis = v.get("rootInfo").is_some();
    is_analysis.then(|| v["id"].as_str().unwrap().to_owned())
}

/// Query reading: errors and warnings must match KataGo line for line. KataGo writes search
/// results from other threads, so those are compared only as a count per id.
#[test]
fn queries() {
    let dir = repo_root().join("tests/data/analysis");
    let requests = std::fs::read_to_string(dir.join("queries.jsonl")).unwrap();
    let expected = std::fs::read_to_string(dir.join("queries.katago.jsonl")).unwrap();
    let actual = run_engine(&requests);
    let split = |lines: Vec<&str>| {
        let mut ids: Vec<String> = Vec::new();
        let mut rest = Vec::new();
        for line in lines {
            match analysis_id(line) {
                Some(id) => ids.push(id),
                None => rest.push(line.to_owned()),
            }
        }
        ids.sort();
        (ids, rest)
    };
    let (expected_ids, expected_rest) = split(expected.lines().collect());
    let (actual_ids, actual_rest) = split(actual.iter().map(String::as_str).collect());
    for (n, (e, a)) in expected_rest.iter().zip(&actual_rest).enumerate() {
        assert_same_line(e, a, n + 1);
    }
    assert_eq!(
        expected_rest.len(),
        actual_rest.len(),
        "number of error and warning lines"
    );
    assert_eq!(expected_ids, actual_ids, "ids of analyzed turns");
}

#[test]
fn start_reports_this_engine() {
    let (engine, info) = Engine::start(&engine_args(), |_| {}).unwrap();
    engine.finish();
    assert_eq!(info.engine_name, "kosumi-engine");
    // The version a caller reads before starting is the one the started engine reports.
    assert_eq!(info.engine_version, ENGINE_VERSION);
    assert_eq!(info.katago_version, "1.19.0");
}

/// `Auto` starts on a backend built in; built for the CPU alone, on the CPU, with nothing
/// skipped. A model that cannot be read fails on every backend, with the last one's error.
#[test]
fn auto_starts_on_a_backend_built_in() {
    let mut args = engine_args();
    args.backend = BackendKind::Auto;
    // The record of backend tries goes to the home data directory, here in the build folder.
    args.home_data_dir = Some(repo_root().join("build/tmp/auto-home"));
    let (engine, info) = Engine::start(&args, |_| {}).unwrap();
    engine.finish();
    if BackendKind::auto_order() == [BackendKind::Cpu] {
        assert_eq!(info.backend, "CPU");
        assert!(info.skipped_backends.is_empty());
    }

    args.model = repo_root().join("tests/data/no-such-model.bin.gz");
    assert!(matches!(
        Engine::start(&args, |_| {}),
        Err(kosumi_engine::StartError::Model { .. })
    ));
}

/// `StartInfo` gives the git revision and the settings in effect, where
/// `EngineArgs::home_data_dir` replaces the config's `homeDataDir`.
#[test]
fn start_reports_the_git_rev_and_the_config_in_effect() {
    let mut args = engine_args();
    let home = repo_root().join("build/tmp/config-home");
    args.home_data_dir = Some(home.clone());
    args.override_configs =
        vec!["logDir=build/katago-logs, maxVisits=7, homeDataDir=elsewhere".to_owned()];
    let (engine, info) = Engine::start(&args, |_| {}).unwrap();
    engine.finish();
    assert!(!info.git_rev.is_empty());
    let value = |key: &str| {
        info.config
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    };
    assert_eq!(value("maxVisits"), Some("7"));
    assert_eq!(value("homeDataDir"), Some(home.to_string_lossy().as_ref()));
    // The alias is applied, as KataGo's analysis does.
    assert!(value("numSearchThreads").is_some());
    assert!(value("numSearchThreadsPerAnalysisThread").is_none());
    assert!(
        info.config.windows(2).all(|w| w[0].0 < w[1].0),
        "sorted by key"
    );
}

#[test]
fn start_fails_cleanly_without_a_model_or_config() {
    let mut args = engine_args();
    args.model = repo_root().join("tests/data/no-such-model.bin.gz");
    assert!(matches!(
        Engine::start(&args, |_| {}),
        Err(kosumi_engine::StartError::Model { .. })
    ));

    let mut args = engine_args();
    args.configs.clear();
    assert!(matches!(
        Engine::start(&args, |_| {}),
        Err(kosumi_engine::StartError::MissingConfig)
    ));
}

/// `query_models` describes the loaded model as KataGo does. The model path is compared by file
/// name, since KataGo prints the path it was given.
#[test]
fn query_models() {
    let dir = repo_root().join("tests/data/analysis");
    let requests = std::fs::read_to_string(dir.join("query_models.jsonl")).unwrap();
    let expected = std::fs::read_to_string(dir.join("query_models.katago.jsonl")).unwrap();
    let actual = run_engine(&requests);
    let normalize = |line: &str| {
        let mut v: serde_json::Value = serde_json::from_str(line).unwrap();
        for m in v["models"].as_array_mut().unwrap() {
            let name = m["name"]
                .as_str()
                .unwrap()
                .rsplit('/')
                .next()
                .unwrap()
                .to_owned();
            m["name"] = name.into();
            // A GPU backend reports its own batch size (`nnMaxBatchSize`); the CPU reports 1
            // where KataGo's reports 2 (`engine::CPU_MAX_BATCH_SIZE`, DIFFERENCES.md).
            if test_backend() == BackendKind::Cpu {
                if m.get("maxBatchSize") == Some(&serde_json::json!(2)) {
                    m["maxBatchSize"] = 1.into();
                }
            } else {
                m.as_object_mut().unwrap().remove("maxBatchSize");
                m.as_object_mut().unwrap().remove("usingFP16");
            }
        }
        v
    };
    let expected: Vec<_> = expected.lines().map(normalize).collect();
    let actual: Vec<_> = actual.iter().map(|l| normalize(l)).collect();
    assert_eq!(expected, actual);
}

/// Largest difference allowed in a value of one evaluation: the net's floats are summed in
/// another order than KataGo's Eigen backend (DIFFERENCES.md).
const VALUE_TOLERANCE: f64 = 1e-4;

/// The allowed difference of a score, a lead or a standard deviation (in points), as for
/// scores in DIFFERENCES.md. Two things make them differ more than the net's outputs: the
/// search's weighted mean of children whose scores are far apart, with weights from the
/// net's uncertainty outputs, and `sqrt(meanSq - mean^2)` in 32-bit floats when the mean is
/// large and the spread small (3x3 boards).
const SCORE_TOLERANCE: f64 = 1e-3;

/// Responses keyed by id, turn and whether they are errors, since KataGo writes search
/// results from another thread than errors.
fn keyed(lines: &[&str]) -> std::collections::BTreeMap<(String, i64, bool), serde_json::Value> {
    lines
        .iter()
        .map(|l| {
            let v: serde_json::Value = serde_json::from_str(l).unwrap();
            let key = (
                v["id"].as_str().unwrap().to_owned(),
                v["turnNumber"].as_i64().unwrap_or(-1),
                v.get("error").is_some(),
            );
            (key, v)
        })
        .collect()
}

/// Compares numbers within [`VALUE_TOLERANCE`] ([`SCORE_TOLERANCE`] for scores, leads and
/// standard deviations), relative above 1, and the rest exactly.
fn assert_close(expected: &serde_json::Value, actual: &serde_json::Value, path: &str) {
    use serde_json::Value;
    match (expected, actual) {
        (Value::Number(e), Value::Number(a)) if e.is_f64() || a.is_f64() => {
            let (e, a) = (e.as_f64().unwrap(), a.as_f64().unwrap());
            let field = path.rsplit('.').next().unwrap_or(path);
            let field = field.split('[').next().unwrap_or(field);
            let is_score = ["score", "Score", "Lead", "lead", "Stdev"]
                .iter()
                .any(|k| field.contains(k));
            let tolerance = if is_score {
                SCORE_TOLERANCE
            } else {
                VALUE_TOLERANCE
            };
            assert!(
                (e - a).abs() <= tolerance * e.abs().max(1.0),
                "{path}: {e} {a}"
            );
        }
        (Value::Array(e), Value::Array(a)) => {
            assert_eq!(e.len(), a.len(), "{path}: length");
            for (i, (e, a)) in e.iter().zip(a).enumerate() {
                assert_close(e, a, &format!("{path}[{i}]"));
            }
        }
        (Value::Object(e), Value::Object(a)) => {
            let keys = |m: &serde_json::Map<String, Value>| m.keys().cloned().collect::<Vec<_>>();
            assert_eq!(keys(e), keys(a), "{path}: keys");
            for (k, e) in e {
                assert_close(e, &a[k], &format!("{path}.{k}"));
            }
        }
        (Value::String(e), Value::String(a)) if e.contains(" in config file ") => {
            // KataGo was given the config by its absolute path.
            let tail = |s: &str| {
                s.split_once(" in config file ")
                    .map(|(h, t)| (h.to_owned(), t.rsplit('/').next().unwrap().to_owned()))
            };
            assert_eq!(tail(e), tail(a), "{path}");
        }
        (Value::String(e), Value::String(a)) => {
            // KataGo was given the model by its absolute path.
            assert_eq!(without_dirs(e), without_dirs(a), "{path}");
        }
        _ => assert_eq!(expected, actual, "{path}"),
    }
}

/// Runs the engine on `tests/data/analysis/NAME.jsonl` with `overrides` and compares its
/// answers with KataGo's in `NAME.katago.jsonl`, by id and turn: KataGo writes search
/// results from another thread, so their order differs.
fn compare_search_answers(name: &str, overrides: &str) {
    compare_search_answers_with(name, overrides, false);
}

/// The lines in order, as id, turn and kind (`noResults`, a result or another line).
fn line_order(lines: &[&str]) -> Vec<(String, i64, &'static str)> {
    lines
        .iter()
        .map(|l| {
            let v: serde_json::Value = serde_json::from_str(l).unwrap();
            let kind = if v.get("noResults").is_some() {
                "noResults"
            } else if v.get("rootInfo").is_some() {
                "result"
            } else {
                "other"
            };
            (
                v["id"].as_str().unwrap_or_default().to_owned(),
                v["turnNumber"].as_i64().unwrap_or(-1),
                kind,
            )
        })
        .collect()
}

/// [`compare_search_answers`], with the human model as `-human-model` if `human`, as
/// `HUMAN=1 tools/capture-analysis.sh` gives KataGo.
fn compare_search_answers_with(name: &str, overrides: &str, human: bool) {
    compare_search_answers_on(name, overrides, None, human);
}

/// [`compare_search_answers_with`], with `reference/model/MODEL` as the model if given, as
/// `MODEL=... tools/capture-analysis.sh` gives KataGo.
fn compare_search_answers_on(name: &str, overrides: &str, model: Option<&str>, human: bool) {
    let dir = repo_root().join("tests/data/analysis");
    let requests = std::fs::read_to_string(dir.join(format!("{name}.jsonl"))).unwrap();
    let expected = std::fs::read_to_string(dir.join(format!("{name}.katago.jsonl"))).unwrap();
    let lines = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&lines);
    let mut args = engine_args();
    // One argument, as tools/capture-analysis.sh gives KataGo.
    args.override_configs[0] = format!("{}, {overrides}", args.override_configs[0]);
    if let Some(model) = model {
        args.model = repo_root().join("reference/model").join(model);
    }
    if human {
        args.human_model = Some(repo_root().join("reference/model/b18c384nbt-humanv0.bin.gz"));
    }
    let (engine, _info) =
        Engine::start(&args, move |line| sink.lock().unwrap().push(line)).unwrap();
    for line in requests.lines() {
        engine.send(line);
    }
    engine.finish();
    let actual = Arc::try_unwrap(lines).unwrap().into_inner().unwrap();
    // Errors and warnings come from the thread that reads the requests, in their order.
    let messages = |lines: &[&str]| -> Vec<String> {
        lines
            .iter()
            .filter(|l| !l.contains("\"isDuringSearch\""))
            .map(|l| (*l).to_owned())
            .collect()
    };
    let expected_lines: Vec<&str> = expected.lines().collect();
    let actual_lines: Vec<&str> = actual.iter().map(String::as_str).collect();
    let expected_messages: Vec<String> = messages(&expected_lines)
        .iter()
        .map(|l| without_dirs(l))
        .collect();
    let actual_messages: Vec<String> = messages(&actual_lines)
        .iter()
        .map(|l| without_dirs(l))
        .collect();
    assert_eq!(expected_messages, actual_messages);
    if name == "queue_order" {
        assert_eq!(line_order(&expected_lines), line_order(&actual_lines));
    }
    let expected = keyed(&expected_lines);
    let actual = keyed(&actual_lines);
    assert_eq!(
        expected.keys().collect::<Vec<_>>(),
        actual.keys().collect::<Vec<_>>()
    );
    for (key, e) in &expected {
        assert_close(e, &actual[key], &format!("{key:?}"));
    }
}

/// Searches of one visit: `rootInfo`, `policy` and `ownership` from the root's evaluation,
/// and the errors of `overrideSettings`. KataGo was run with one search thread and
/// `nnRandomize=false`.
#[test]
fn one_visit_answers() {
    compare_search_answers(
        "visits1",
        "numSearchThreadsPerAnalysisThread=1, nnRandomize=false",
    );
}

/// `overrideSettings` with keys no parameter reads, which KataGo warns about, and a human
/// SL profile without a human model, which it refuses.
#[test]
fn override_settings_answers() {
    compare_search_answers(
        "overrides",
        "numSearchThreadsPerAnalysisThread=1, nnRandomize=false",
    );
}

/// The settings KataGo was run with for the searches of many visits: one search thread, no
/// random symmetries and no wide root noise, so that the search is deterministic.
const DETERMINISTIC_SEARCH: &str =
    "numSearchThreadsPerAnalysisThread=1, nnRandomize=false, wideRootNoise=0";

/// The transformer model: the 18 queries of one visit and 2 of the queries of 10 visits (9×9
/// and 19×19; 2 more were compared once and match too).
#[test]
fn transformer_model_answers() {
    compare_search_answers_on(
        "tf3",
        DETERMINISTIC_SEARCH,
        Some("kata1-tf3-b11c768-s11003M-d5973M-7gres.bin.gz"),
        false,
    );
}

/// Searches of 10 visits on the same 18 queries: `moveInfos` with their order, visits,
/// values, principal variations and ownership, and the tree's ownership. Later queries reuse
/// the net cache of earlier ones, as in KataGo.
#[test]
fn ten_visit_answers() {
    compare_search_answers("visits10", DETERMINISTIC_SEARCH);
}

/// Searches of 10 visits on the same 18 queries with the default wide root noise, whose
/// random draws match KataGo's under `forDeterministicTesting`: the same seeds for each
/// search, and the same draws for new nodes.
#[test]
fn wide_root_noise_answers() {
    compare_search_answers(
        "wide_root_noise",
        "numSearchThreadsPerAnalysisThread=1, nnRandomize=false, forDeterministicTesting=true",
    );
}

/// Searches of 30 visits that average the root's evaluation over 2 to 8 symmetries
/// (`rootNumSymmetriesToSample`), drawn from the search's random generator.
#[test]
fn root_symmetry_answers() {
    compare_search_answers(
        "root_symmetries",
        "numSearchThreadsPerAnalysisThread=1, nnRandomize=false, forDeterministicTesting=true",
    );
}

/// Searches of 30 visits with Dirichlet noise on the root's policy (`rootNoiseEnabled`),
/// with other weights and concentrations and with root temperatures.
#[test]
fn root_noise_answers() {
    compare_search_answers(
        "root_noise",
        "numSearchThreadsPerAnalysisThread=1, nnRandomize=false, forDeterministicTesting=true",
    );
}

/// A triple ko repeated under four rules: the history and the search reach no result by the
/// position's third repetition (`isNoResult`), seen in `noResultValue`.
#[test]
fn no_result_answers() {
    compare_search_answers(
        "no_result",
        "numSearchThreadsPerAnalysisThread=1, nnRandomize=false, forDeterministicTesting=true",
    );
}

/// Searches of 3 visits with the human model at the root: `humanPrior`, the `human*` fields
/// of `rootInfo` and `humanPolicy`, for the profiles `rank_5k` and `preaz_9d`, none without
/// a profile, and averaged over two symmetries.
#[test]
fn human_root_answers() {
    compare_search_answers_with(
        "human_root",
        "numSearchThreadsPerAnalysisThread=1, nnRandomize=false, forDeterministicTesting=true",
        true,
    );
}

/// Searches with one player modeled as searching with few visits (`visitCapContempt` and
/// `visitCapContemptPla`), past the cap, and the errors of these settings.
#[test]
fn visit_cap_answers() {
    compare_search_answers("visit_cap", DETERMINISTIC_SEARCH);
}

/// Searches of 8 visits that follow the human model's policy at the root and in the tree,
/// with weightful and weightless visits and the human cpuct (`humanSL*ExploreProb*`,
/// `humanSLCpuct*`).
#[test]
fn human_explore_answers() {
    compare_search_answers_with(
        "human_explore",
        "numSearchThreadsPerAnalysisThread=1, nnRandomize=false, forDeterministicTesting=true",
        true,
    );
}

/// Searches that mix the human model's policy into the chosen-move values
/// (`humanSLChosenMoveProp`, `humanSLChosenMovePiklLambda`, `humanSLChosenMoveIgnorePass`).
#[test]
fn human_chosen_move_answers() {
    compare_search_answers_with(
        "human_chosen",
        "numSearchThreadsPerAnalysisThread=1, nnRandomize=false, forDeterministicTesting=true",
        true,
    );
}

/// The answers to one request with settings added to the config.
fn answers_with(overrides: &str, request: &str) -> Vec<serde_json::Value> {
    let lines = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&lines);
    let mut args = engine_args();
    args.override_configs[0] = format!("{}, {overrides}", args.override_configs[0]);
    let (engine, _info) =
        Engine::start(&args, move |line| sink.lock().unwrap().push(line)).unwrap();
    engine.send(request);
    engine.finish();
    let lines = lines.lock().unwrap();
    lines
        .iter()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

/// A human SL profile in the config that no model takes is warned about at startup only, and
/// does not make other `overrideSettings` fail.
#[test]
fn overrides_do_not_fail_for_the_configs_human_sl_profile() {
    let answers = answers_with(
        "humanSLProfile=rank_5k",
        r#"{"id":"q","moves":[],"rules":"japanese","boardXSize":9,"boardYSize":9,"maxVisits":1,"overrideSettings":{"cpuctExploration":1.0}}"#,
    );
    assert_eq!(answers.len(), 1);
    assert!(answers[0].get("rootInfo").is_some(), "{answers:?}");
}

/// `warnUnusedFields=false` also turns off the check for typos in the actions' fields.
#[test]
fn the_typo_check_can_be_turned_off() {
    let request = r#"{"id":"t","action":"terminate","terminateId":"x","turnNumber":[1]}"#;
    let answers = answers_with("warnUnusedFields=false", request);
    assert_eq!(
        answers,
        [serde_json::from_str::<serde_json::Value>(request).unwrap()]
    );
}

/// The startup warning of KataGo `Setup::maybeWarnHumanSLParams` when the config sets
/// `humanSLProfile` and no model uses it, and none without the profile.
#[test]
fn startup_warns_of_an_unused_human_sl_profile() {
    let (engine, info) = Engine::start(&engine_args(), |_| {}).unwrap();
    engine.finish();
    assert!(info.warnings.is_empty());
    let mut args = engine_args();
    args.override_configs[0].push_str(", humanSLProfile=rank_5k");
    let (engine, info) = Engine::start(&args, |_| {}).unwrap();
    engine.finish();
    let model = args.model.display();
    assert_eq!(
        info.warnings,
        [format!(
            "WARNING: humanSLProfile is specified as config param but model(s) don't use it: \
             {model}"
        )]
    );
}

/// Searches of 30 visits with `allowMoves` and `avoidMoves` for either player and depths
/// up to 3, on symmetric boards, the 19x19 board, a ko and the end of the game.
#[test]
fn avoid_moves_answers() {
    compare_search_answers(
        "avoid_moves",
        "numSearchThreadsPerAnalysisThread=1, nnRandomize=false, forDeterministicTesting=true",
    );
}

/// Searches of 40 visits on 52 positions from random games: boards 3x3 to 19x19, rule sets
/// by name and by `ko..score..tax..sui..`, superko, suicide, button and taxes, and an
/// unparsable rule set.
#[test]
fn rules_and_boards_answers() {
    compare_search_answers(
        "rules_boards",
        "numSearchThreadsPerAnalysisThread=1, nnRandomize=false, forDeterministicTesting=true",
    );
}

/// Searches of 30 visits after two passes in a row: the encore of territory rules, the
/// end of area-scored games, and an illegal move after the game.
#[test]
fn game_end_answers() {
    compare_search_answers(
        "game_end",
        "numSearchThreadsPerAnalysisThread=1, nnRandomize=false, forDeterministicTesting=true",
    );
}

/// The order of answers from one analysis thread: by `priority` and `priorities`, earlier
/// first on ties, with `terminate` and `terminate_all` answering queued requests at once with
/// `noResults`. The first query has the highest priority, so that it is searched first
/// whenever the analysis thread takes it, and the rest wait in the queue.
#[test]
fn queue_order_answers() {
    compare_search_answers(
        "queue_order",
        "numAnalysisThreads=1, numSearchThreadsPerAnalysisThread=1, nnRandomize=false, \
         forDeterministicTesting=true",
    );
}

/// `focusMoves`, `focusWeights` and `focusProb` in queries, and `set_focus` on queries that
/// wait in the queue: for some of the turns, to cancel a focus, and with a move off the board,
/// which changes nothing. The first query keeps the one analysis thread busy meanwhile.
#[test]
fn focus_answers() {
    compare_search_answers(
        "focus",
        "numAnalysisThreads=1, numSearchThreadsPerAnalysisThread=1, nnRandomize=false, \
         wideRootNoise=0, forDeterministicTesting=true",
    );
}

/// The visits of the four corners in an answer: under the empty board's symmetries, a focus on
/// A1 may be reported as another corner.
fn corner_visits(answer: &serde_json::Value) -> i64 {
    answer["moveInfos"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|m| ["A1", "A9", "J1", "J9"].contains(&m["move"].as_str().unwrap()))
        .map(|m| m["visits"].as_i64().unwrap())
        .sum()
}

/// A `set_focus` reaches a search that has begun: the move it names, which the search avoids
/// by itself, then gets more visits than the whole search had before.
#[test]
fn set_focus_reaches_a_running_search() {
    /// Long enough for the slowest machine; the test ends as soon as the reports show it.
    const LIMIT: std::time::Duration = std::time::Duration::from_secs(60);
    let (tx, rx) = std::sync::mpsc::channel();
    let (engine, _info) = Engine::start(&engine_args(), move |line| {
        // The test has ended if nothing receives.
        let _ = tx.send(line);
    })
    .unwrap();
    let next_report = || loop {
        let answer: serde_json::Value =
            serde_json::from_str(&rx.recv_timeout(LIMIT).unwrap()).unwrap();
        if answer["isDuringSearch"] == true {
            break answer;
        }
    };
    engine.send(
        r#"{"id":"long","moves":[],"rules":"japanese","komi":6.5,"boardXSize":9,"boardYSize":9,"maxVisits":1000000,"reportDuringSearchEvery":0.1}"#,
    );
    let before = next_report();
    let visits_before = before["rootInfo"]["visits"].as_i64().unwrap();
    assert!(corner_visits(&before) <= visits_before / 2, "{before}");
    engine.send(
        r#"{"id":"focus","action":"set_focus","targetId":"long","focusMoves":["A1"],"focusProb":0.99}"#,
    );
    let start = std::time::Instant::now();
    while corner_visits(&next_report()) <= visits_before {
        assert!(
            start.elapsed() < LIMIT,
            "the focus did not reach the search"
        );
    }
    engine.send(r#"{"id":"stop","action":"terminate","terminateId":"long"}"#);
    engine.finish();
}

/// A `terminate` stops a search that has begun, which then answers with what it has.
#[test]
fn terminate_stops_a_running_search() {
    let lines = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&lines);
    let (engine, _info) =
        Engine::start(&engine_args(), move |line| sink.lock().unwrap().push(line)).unwrap();
    engine.send(
        r#"{"id":"long","moves":[],"rules":"japanese","komi":6.5,"boardXSize":9,"boardYSize":9,"maxVisits":1000000}"#,
    );
    // Long enough for the analysis thread to begin the search.
    std::thread::sleep(std::time::Duration::from_millis(500));
    engine.send(r#"{"id":"stop","action":"terminate","terminateId":"long"}"#);
    engine.finish();
    let lines = lines.lock().unwrap();
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert_eq!(
        lines[0],
        r#"{"action":"terminate","id":"stop","terminateId":"long"}"#
    );
    let answer: serde_json::Value = serde_json::from_str(&lines[1]).unwrap();
    assert_eq!(answer["isDuringSearch"], false);
    let visits = answer["rootInfo"]["visits"].as_i64().unwrap();
    assert!((1..1_000_000).contains(&visits), "{visits}");
}

/// Four analysis threads answer every query. Which thread takes which query, and so what the
/// shared net cache holds, depends on timing, so only the answered keys are compared.
#[test]
fn four_analysis_threads_answer_everything() {
    let dir = repo_root().join("tests/data/analysis");
    let requests = std::fs::read_to_string(dir.join("visits10.jsonl")).unwrap();
    let expected = std::fs::read_to_string(dir.join("visits10.katago.jsonl")).unwrap();
    let lines = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&lines);
    let mut args = engine_args();
    args.override_configs[0].push_str(", numAnalysisThreads=4");
    let (engine, _info) =
        Engine::start(&args, move |line| sink.lock().unwrap().push(line)).unwrap();
    for line in requests.lines() {
        engine.send(line);
    }
    engine.finish();
    let actual = lines.lock().unwrap();
    let actual: Vec<&str> = actual.iter().map(String::as_str).collect();
    let expected: Vec<&str> = expected.lines().collect();
    assert_eq!(
        keyed(&expected).keys().collect::<Vec<_>>(),
        keyed(&actual).keys().collect::<Vec<_>>()
    );
}

/// `searchFactorAfterOnePass` and `searchFactorAfterTwoPass` scale `maxVisits` and
/// `maxPlayouts` after passes.
#[test]
fn search_factor_answers() {
    compare_search_answers(
        "search_factor",
        "numSearchThreadsPerAnalysisThread=1, nnRandomize=false, forDeterministicTesting=true",
    );
}

/// Answers during the search come at `firstReportDuringSearchAfter` and every
/// `reportDuringSearchEvery` seconds, before the last answer, which `maxTime` brings. The times
/// make the counts vary, so only the form is checked.
#[test]
fn reports_during_search_and_max_time() {
    let lines = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&lines);
    let (engine, _info) =
        Engine::start(&engine_args(), move |line| sink.lock().unwrap().push(line)).unwrap();
    engine.send(
        r#"{"id":"r","moves":[],"rules":"japanese","komi":6.5,"boardXSize":9,"boardYSize":9,"maxVisits":1000000,"firstReportDuringSearchAfter":0.2,"reportDuringSearchEvery":0.3,"overrideSettings":{"maxTime":1.5}}"#,
    );
    let start = std::time::Instant::now();
    engine.finish();
    let elapsed = start.elapsed().as_secs_f64();
    let lines = lines.lock().unwrap();
    let answers: Vec<serde_json::Value> = lines
        .iter()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let (last, during) = answers.split_last().unwrap();
    assert_eq!(last["isDuringSearch"], false);
    assert!(
        (2..=5).contains(&during.len()),
        "{} answers during the search",
        during.len()
    );
    let mut visits = 0;
    for answer in during {
        assert_eq!(answer["isDuringSearch"], true);
        let v = answer["rootInfo"]["visits"].as_i64().unwrap();
        assert!(v >= visits);
        visits = v;
    }
    assert!(last["rootInfo"]["visits"].as_i64().unwrap() < 1_000_000);
    assert!((1.4..5.0).contains(&elapsed), "{elapsed} seconds");
}

/// Searches of 40 visits with 4 search threads. KataGo's threads race, so its answers vary
/// between runs (two runs: the best move differs in 3 of 18, the winrate by 0.004 on average
/// and 0.015 at most). This engine searches in batches (DIFFERENCES.md), and its answers
/// are compared by the same measures, with the visit counts that the threads' overrun gives.
#[test]
fn four_search_threads_answers() {
    let dir = repo_root().join("tests/data/analysis");
    let requests = std::fs::read_to_string(dir.join("threads4.jsonl")).unwrap();
    let expected = std::fs::read_to_string(dir.join("threads4.katago.jsonl")).unwrap();
    let lines = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&lines);
    let mut args = engine_args();
    args.override_configs[0].push_str(
        ", numAnalysisThreads=1, numSearchThreadsPerAnalysisThread=4, nnRandomize=false, \
         wideRootNoise=0",
    );
    let (engine, _info) =
        Engine::start(&args, move |line| sink.lock().unwrap().push(line)).unwrap();
    for line in requests.lines() {
        engine.send(line);
    }
    engine.finish();
    let actual = lines.lock().unwrap();
    let actual: Vec<&str> = actual.iter().map(String::as_str).collect();
    let expected: Vec<&str> = expected.lines().collect();
    let (expected, actual) = (keyed(&expected), keyed(&actual));
    assert_eq!(
        expected.keys().collect::<Vec<_>>(),
        actual.keys().collect::<Vec<_>>()
    );
    let (mut searched, mut same_best, mut winrate_diffs) = (0, 0, Vec::new());
    for (key, e) in &expected {
        let a = &actual[key];
        if e.get("rootInfo").is_none() {
            // Errors are compared by `ten_visit_answers`.
            continue;
        }
        searched += 1;
        let visits = |v: &serde_json::Value| v["rootInfo"]["visits"].as_i64().unwrap();
        assert!((visits(e) - visits(a)).abs() <= 3, "{key:?}: visits");
        same_best += i32::from(e["moveInfos"][0]["move"] == a["moveInfos"][0]["move"]);
        let winrate = |v: &serde_json::Value| v["rootInfo"]["winrate"].as_f64().unwrap();
        winrate_diffs.push((winrate(e) - winrate(a)).abs());
    }
    let mean = winrate_diffs.iter().sum::<f64>() / f64::from(searched);
    let max = winrate_diffs.iter().copied().fold(0.0, f64::max);
    assert!(
        same_best * 10 >= searched * 7,
        "best move the same in {same_best} of {searched}"
    );
    assert!(
        mean < 0.015 && max < 0.06,
        "winrate differences: mean {mean}, max {max}"
    );
}

/// Whether two answers have the same fields, recursively, and arrays of the same length,
/// except for principal variations and the moves listed, which depend on the search.
fn assert_same_shape(expected: &serde_json::Value, actual: &serde_json::Value, path: &str) {
    use serde_json::Value;
    match (expected, actual) {
        (Value::Object(e), Value::Object(a)) => {
            let keys = |m: &serde_json::Map<String, Value>| m.keys().cloned().collect::<Vec<_>>();
            assert_eq!(keys(e), keys(a), "{path}: fields");
            for (k, v) in e {
                if k == "moveInfos" {
                    if let (Some(e0), Some(a0)) = (v.get(0), a[k].get(0)) {
                        assert_same_shape(e0, a0, &format!("{path}.moveInfos[0]"));
                    }
                } else if !k.starts_with("pv") {
                    assert_same_shape(v, &a[k], &format!("{path}.{k}"));
                }
            }
        }
        (Value::Array(e), Value::Array(a)) => assert_eq!(e.len(), a.len(), "{path}: length"),
        (Value::Number(_), Value::Number(_))
        | (Value::String(_), Value::String(_))
        | (Value::Bool(_), Value::Bool(_)) => {}
        _ => panic!("{path}: {expected} {actual}"),
    }
}

/// Requests as an app sends them, with the config it gives (4 search threads, random
/// symmetries) and the human model: human policies, ownership, initial stones, turns,
/// `allowMoves`, the `overrideSettings` that the app uses, `maxTime`, priorities,
/// `terminate` and `query_version`. The numbers vary between runs, so
/// the answers, their fields, array lengths and visit counts are compared.
#[test]
fn app_requests_have_katagos_answers() {
    let dir = repo_root().join("tests/data/analysis");
    let requests = std::fs::read_to_string(dir.join("app_like.jsonl")).unwrap();
    let expected = std::fs::read_to_string(dir.join("app_like.katago.jsonl")).unwrap();
    let lines = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&lines);
    let mut args = engine_args();
    args.human_model = Some(repo_root().join("reference/model/b18c384nbt-humanv0.bin.gz"));
    let (engine, _info) =
        Engine::start(&args, move |line| sink.lock().unwrap().push(line)).unwrap();
    for line in requests.lines() {
        engine.send(line);
    }
    engine.finish();
    let actual = lines.lock().unwrap();
    let actual: Vec<&str> = actual.iter().map(String::as_str).collect();
    let expected: Vec<&str> = expected.lines().collect();
    // Whether the analysis thread takes the first query before the next ones arrive depends
    // on timing, so the order of the results is not compared (`queue_order_answers` does).
    let (expected, actual) = (keyed(&expected), keyed(&actual));
    assert_eq!(
        expected.keys().collect::<Vec<_>>(),
        actual.keys().collect::<Vec<_>>()
    );
    for (key, e) in &expected {
        let a = &actual[key];
        assert_same_shape(e, a, &format!("{key:?}"));
        // With 4 search threads, a search goes past its visit limit by as many as were still
        // descending when it was reached, up to 3, which depends on timing: three KataGo runs
        // gave 53, 53, 52 for ("allow", 2) and 43, 43, 42 for ("ov_misc", 3) (2026-12-10).
        let visits = |v: &serde_json::Value| v["rootInfo"]["visits"].as_i64();
        if key.0 != "ov_time" {
            match (visits(e), visits(a)) {
                (Some(ve), Some(va)) => {
                    assert!((ve - va).abs() <= 3, "{key:?}: visits {ve} and {va}");
                }
                (ve, va) => assert_eq!(ve, va, "{key:?}: visits"),
            }
        }
    }
}

/// Searches of 100 visits on the same 18 queries.
#[test]
fn hundred_visit_answers() {
    compare_search_answers("visits100", DETERMINISTIC_SEARCH);
}

/// The root policy of one 1-visit query on the empty 9x9 board, with `overrides`.
fn empty_board_policy(overrides: &str) -> Vec<f64> {
    let lines = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&lines);
    let mut args = engine_args();
    args.override_configs[0] = format!("{}, {overrides}", args.override_configs[0]);
    let (engine, _info) =
        Engine::start(&args, move |line| sink.lock().unwrap().push(line)).unwrap();
    engine.send(r#"{"id":"e","maxVisits":1,"includePolicy":true,"moves":[],"rules":"tromp-taylor","komi":7,"boardXSize":9,"boardYSize":9}"#);
    engine.finish();
    let line = lines.lock().unwrap()[0].clone();
    let v: serde_json::Value = serde_json::from_str(&line).unwrap();
    v["policy"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

/// With `nnRandomize`, the symmetry comes from KataGo's generator seeded by `nnRandSeed`:
/// the seed `katago-rs-test` draws symmetry 2 first (`tools/cpp-probe/rand_probe`), so the
/// root's policy is that of symmetry 2, unlike symmetry 0's. One server thread, since each
/// has its own generator and which takes an evaluation is a race, in KataGo too. KataGo itself
/// does not give the same draws to the same evaluations from run to run, so this is not
/// compared with it.
#[test]
fn random_symmetry_follows_the_seed() {
    let seeded =
        "numSearchThreadsPerAnalysisThread=1, numEigenThreadsPerModel=1, nnRandSeed=katago-rs-test";
    let a = empty_board_policy(seeded);
    let b = empty_board_policy(seeded);
    let fixed = empty_board_policy("numSearchThreadsPerAnalysisThread=1, nnRandomize=false");
    assert_eq!(a, b);
    assert_ne!(a, fixed);
}

/// `s` with the directories before the repository's `reference/model/` and `tests/data/`
/// taken out: the answers were captured with the repository at another place (and on Linux),
/// so only the paths within it are compared.
fn without_dirs(s: &str) -> String {
    let mut out = s.to_owned();
    for marker in ["reference/model/", "tests/data/"] {
        let mut from = 0;
        while let Some(i) = out[from..].find(marker).map(|i| i + from) {
            let start = out[..i].rfind([' ', '"']).map_or(0, |j| j + 1);
            out.replace_range(start..i, "");
            from = start + marker.len();
        }
    }
    out
}
