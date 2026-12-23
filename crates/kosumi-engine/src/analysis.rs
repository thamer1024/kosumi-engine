//! Reading request lines and producing the response lines that do not need a search.
//!
//! KataGo 1.19.0 `cpp/command/analysis.cpp` `requestLoop`.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use serde_json::{Map, Value};

use crate::action_fields::{FieldError, check_typos, target_id, turn_numbers};
use crate::benchmark::BenchmarkRunner;
use crate::config::Config;
use crate::dispatch::{Dispatch, Job, turn_matches};
use crate::focus_request::SetFocus;
use crate::game::board::{Board, MAX_LEN, Player};
use crate::game::history::{BoardHistory, BoardHistoryModes};
use crate::game::rules::Rules;
use crate::nn::eval::NNEvaluator;
use crate::query::{AnalyzeRequest, OverrideCheck, OverrideParams, QuerySettings, parse_query};
use crate::search::params::SearchParams;
use crate::search::searcher::{AnalysisOptions, DuringSearchReports, Search};

/// The KataGo version reported by `query_version`, the same as KataGo 1.19.0
/// (`cpp/main.cpp` `Version::getKataGoVersion`).
pub const KATAGO_VERSION: &str = "1.19.0";
/// The git hash reported by `query_version`, the commit of KataGo 1.19.0 that this engine
/// follows (the value the KataGo 1.19.0 executable reports).
pub const KATAGO_GIT_HASH: &str = "c246917335c8537714dcbf5b07a833d1a4552c4f";

/// Error text for a request whose `action` is unknown. KataGo 1.19.0 `analysis.cpp`.
const UNKNOWN_ACTION: &str = "'action' field must be 'query_version' or 'query_models' or 'clear_cache' or 'terminate' or 'terminate_all' or 'set_focus'";
/// Error text for an analysis query, until this engine can search.
const QUERIES_NOT_SUPPORTED: &str = "Analysis queries are not supported yet by this engine";

/// What the engine needs to search: the model, the config for `overrideSettings`, and the
/// search parameters and perspective read from it at startup.
#[derive(Debug)]
pub(crate) struct Analyzer {
    pub(crate) evaluator: NNEvaluator,
    /// The evaluator of `-human-model`.
    pub(crate) human_evaluator: Option<NNEvaluator>,
    pub(crate) config: Config,
    pub(crate) default_params: SearchParams,
    pub(crate) default_perspective: Option<Player>,
    pub(crate) has_human_model: bool,
    /// The main model, then the human model if given, for the human SL check.
    pub(crate) models: Vec<ModelInfo>,
    /// `preventCleanupPhase`.
    pub(crate) prevent_encore: bool,
}

impl Analyzer {
    /// The parameters and perspective after a non-empty `overrideSettings`. Override keys
    /// that no parameter reads are given to `warn`, before a later error as in KataGo.
    /// KataGo `analysis.cpp`, the `overrideSettings` part of the request loop.
    fn apply_overrides(
        &self,
        overrides: &BTreeMap<String, String>,
        warn: &mut dyn FnMut(String),
    ) -> Result<OverrideParams, String> {
        let mut local = self.config.clone();
        // Ignore unused keys of the original config, but not the overridden ones, so that
        // overrides of keys only read at startup are reported wherever else they are set.
        local.mark_all_keys_used();
        local.apply_overrides(overrides);
        for key in overrides.keys() {
            local.unset_used_key(key);
        }
        let fail = |e: String| format!("Could not set settings: {e}");
        local
            .apply_alias("numSearchThreadsPerAnalysisThread", "numSearchThreads")
            .map_err(|e| fail(e.to_string()))?;
        let params =
            SearchParams::load_for_analysis(&local, self.has_human_model).map_err(|e| fail(e.0))?;
        let perspective =
            parse_report_analysis_winrates(&local, self.default_perspective).map_err(fail)?;
        params
            .check_unchangeable(&self.default_params)
            .map_err(|e| fail(e.0))?;
        let unused = local.unused_keys();
        if !unused.is_empty() {
            warn(format!(
                "Unknown config params, or params that cannot be changed per query: {}",
                unused.join(",")
            ));
        }
        // A profile from the config was already checked at startup.
        let sets_profile = overrides
            .get("humanSLProfile")
            .is_some_and(|v| !v.is_empty());
        if sets_profile && let Some(warning) = self.human_sl_params_warning(&params) {
            return Err(fail(warning));
        }
        Ok((params, perspective))
    }

    /// The warning when a human SL profile is set but no model takes one. KataGo
    /// `Setup::maybeWarnHumanSLParams`.
    pub(crate) fn human_sl_params_warning(&self, params: &SearchParams) -> Option<String> {
        if !params.human_sl_profile.initialized
            || self.models.iter().any(|m| m.uses_human_sl_profile)
        {
            return None;
        }
        let names: Vec<&str> = self.models.iter().map(|m| m.name.as_str()).collect();
        Some(format!(
            "WARNING: humanSLProfile is specified as config param but model(s) don't use it: {}\n",
            names.join(" and ")
        ))
    }

    /// The search of one analysis thread, kept between its jobs. KataGo `analysis.cpp`'s
    /// `new AsyncBot(defaultParams, nnEval, humanEval, ...)`, whose `Search` starts on an
    /// empty board.
    pub(crate) fn new_search(&self) -> Search<'_> {
        // KataGo `Board::Board()`: the default size, 19.
        let board = Board::new(MAX_LEN, MAX_LEN).expect("the default board size");
        let hist = BoardHistory::new(
            &board,
            Player::Black,
            Rules::default(),
            0,
            BoardHistoryModes::default(),
        );
        let mut search = Search::new(
            self.default_params.clone(),
            &self.evaluator,
            Player::Black,
            &board,
            &hist,
            false,
        );
        search.set_human_evaluator(self.human_evaluator.as_ref());
        search
    }

    /// Searches one job on `search` and gives its answer, or `None` if the search was stopped
    /// before it had results. `bot_seed` and `num_searches_begun` are the analysis thread's
    /// (KataGo `searchRandSeed` and `Search::numSearchesBegun`, counting this search), and
    /// `stop` stops the search. Answers during the search go to `respond`. KataGo
    /// `analysis.cpp` `analysisLoop` and `reportAnalysis`.
    pub(crate) fn analyze(
        &self,
        search: &mut Search<'_>,
        job: &Job,
        bot_seed: &str,
        num_searches_begun: u64,
        stop: &Arc<AtomicBool>,
        respond: &mut (dyn FnMut(Value) + Send),
    ) -> Option<Value> {
        let request = &job.request;
        let perspective = job.perspective;
        let mut params = job.params.clone();
        if let Some(v) = request.max_visits {
            params.max_visits = v;
        }
        if let Some(v) = request.root_fpu_reduction_max {
            params.root_fpu_reduction_max = v;
        }
        if let Some(v) = request.root_policy_temperature {
            params.root_policy_temperature = v;
            params.root_policy_temperature_early = v;
        }
        let always_include_owner_map = request.include_ownership
            || request.include_ownership_stdev
            || request.include_moves_ownership
            || request.include_moves_ownership_stdev;
        // The order of KataGo's `analysisLoop`.
        search.set_position(request.next_pla, &request.board, &request.hist);
        search.set_always_include_owner_map(always_include_owner_map);
        search.set_params(params);
        search.set_avoid_move_until_by_loc(
            request.avoid_move_until_by_loc_black.clone(),
            request.avoid_move_until_by_loc_white.clone(),
        );
        search.set_root_focus(Arc::clone(&request.focus));
        search.set_rand_seed(bot_seed, num_searches_begun);
        search.set_stop(Arc::clone(stop));
        let options = AnalysisOptions {
            perspective,
            analysis_pv_len: usize::try_from(request.analysis_pv_len).unwrap_or(0),
            prevent_encore: self.prevent_encore,
            include_policy: request.include_policy,
            include_ownership: request.include_ownership,
            include_ownership_stdev: request.include_ownership_stdev,
            include_moves_ownership: request.include_moves_ownership,
            include_moves_ownership_stdev: request.include_moves_ownership_stdev,
            include_pv_visits: request.include_pv_visits,
            include_no_result_value: request.include_no_result_value,
        };
        let mut report = |search: &Search<'_>| {
            if let Some(answer) = answer_json(request, search, options, true) {
                respond(answer);
            }
        };
        let reports = request.report_during_search.then_some(DuringSearchReports {
            first_after: request.first_report_during_search_after,
            period: request.report_during_search_every,
            report: &mut report,
        });
        if let Err(e) = search.run_with_reports(reports) {
            return Some(error_for_id(&request.id, "", &e.to_string()));
        }
        answer_json(request, search, options, false)
    }
}

/// The answer for a request from its search, or `None` if the search has no results yet.
/// KataGo `reportAnalysis`.
fn answer_json(
    request: &AnalyzeRequest,
    search: &Search<'_>,
    options: AnalysisOptions,
    is_during_search: bool,
) -> Option<Value> {
    let fields = search.analysis_json(options)?;
    let mut ret = Map::new();
    ret.insert("id".to_owned(), request.id.clone().into());
    ret.insert("turnNumber".to_owned(), request.turn_number.into());
    ret.insert("isDuringSearch".to_owned(), is_during_search.into());
    ret.extend(fields);
    Some(Value::Object(ret))
}

/// The side the values are reported for; `None` for the side to move. KataGo
/// `Setup::parseReportAnalysisWinrates`.
pub(crate) fn parse_report_analysis_winrates(
    config: &Config,
    default: Option<Player>,
) -> Result<Option<Player>, String> {
    let Some(value) = config.get("reportAnalysisWinratesAs") else {
        return Ok(default);
    };
    match value.to_ascii_lowercase().as_str() {
        "b" | "black" => Ok(Some(Player::Black)),
        "w" | "white" => Ok(Some(Player::White)),
        "sidetomove" => Ok(None),
        _ => Err(format!(
            "Could not parse config value for reportAnalysisWinratesAs: {value}"
        )),
    }
}

/// What a model reports in the `query_models` response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    /// The model file path as given at startup.
    pub name: String,
    /// The model's internal name, stored in the file.
    pub internal_name: String,
    /// The largest batch the evaluator takes.
    pub max_batch_size: u32,
    /// Whether the model takes a human SL profile (a human model).
    pub uses_human_sl_profile: bool,
    /// The model format version.
    pub version: i32,
    /// KataGo's `useFP16` setting as text (`"auto"`, `"true"`, `"false"`).
    pub using_fp16: String,
}

impl ModelInfo {
    fn to_json(&self) -> Value {
        serde_json::json!({
            "name": self.name,
            "internalName": self.internal_name,
            "maxBatchSize": self.max_batch_size,
            "usesHumanSLProfile": self.uses_human_sl_profile,
            "version": self.version,
            "usingFP16": self.using_fp16,
        })
    }
}

/// Turns request lines into response values, in the order KataGo writes them.
#[derive(Debug)]
pub(crate) struct RequestHandler {
    models: Vec<ModelInfo>,
    settings: QuerySettings,
    analyzer: Option<Arc<Analyzer>>,
    dispatch: Option<Arc<Dispatch>>,
    benchmark: Option<Arc<BenchmarkRunner>>,
}

impl RequestHandler {
    pub(crate) fn new(
        models: Vec<ModelInfo>,
        settings: QuerySettings,
        analyzer: Option<(Arc<Analyzer>, Arc<Dispatch>)>,
        benchmark: Option<Arc<BenchmarkRunner>>,
    ) -> Self {
        let (analyzer, dispatch) = analyzer.unzip();
        Self {
            models,
            settings,
            analyzer,
            dispatch,
            benchmark,
        }
    }

    /// Handles one request line and passes each response to `respond`.
    pub(crate) fn handle_line(&mut self, line: &str, respond: &mut impl FnMut(Value)) {
        let line = crate::config::trim(line);
        if line.is_empty() {
            return;
        }
        let input: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(e) => {
                respond(error(&format!(
                    "{} - could not parse input line as json request: {line}",
                    parse_error_text(&e)
                )));
                return;
            }
        };
        let Value::Object(mut input) = input else {
            respond(error(&format!(
                "Request line was valid json but was not an object, ignoring: {}",
                crate::json_format::to_katago_json(&input)
            )));
            return;
        };
        let Some(id) = input.get("id").and_then(Value::as_str).map(str::to_owned) else {
            respond(error("Request must have a string \"id\" field"));
            return;
        };
        if let Some(action) = input.get("action").and_then(Value::as_str) {
            let action = action.to_owned();
            self.handle_action(&action, &id, &mut input, respond);
            return;
        }
        let check = self.analyzer.as_ref().map(|a| {
            move |o: &BTreeMap<String, String>, warn: &mut dyn FnMut(String)| {
                a.apply_overrides(o, warn)
            }
        });
        let check = check.as_ref().map(|c| c as OverrideCheck<'_>);
        let Some(requests) = parse_query(&id, &input, &self.settings, check, respond) else {
            return;
        };
        let (Some(analyzer), Some(dispatch)) = (&self.analyzer, &self.dispatch) else {
            for _ in &requests {
                respond(error_for_id(&id, "", QUERIES_NOT_SUPPORTED));
            }
            return;
        };
        let jobs = requests
            .into_iter()
            .map(|mut request| {
                let (params, perspective) = request.override_params.take().unwrap_or_else(|| {
                    (
                        analyzer.default_params.clone(),
                        analyzer.default_perspective,
                    )
                });
                (request, params, perspective)
            })
            .collect();
        dispatch.push(jobs);
    }

    /// The special actions. Each echoes the request, with fields added for the queries.
    fn handle_action(
        &mut self,
        action: &str,
        id: &str,
        input: &mut Map<String, Value>,
        respond: &mut impl FnMut(Value),
    ) {
        if self.settings.warn_unused_fields
            && let Err(e) = check_typos(action, input)
        {
            respond(field_error(id, &e));
            return;
        }
        match action {
            "query_version" => {
                input.insert("version".to_owned(), KATAGO_VERSION.into());
                input.insert("git_hash".to_owned(), KATAGO_GIT_HASH.into());
            }
            "query_models" => {
                let models = self.models.iter().map(ModelInfo::to_json).collect();
                input.insert("models".to_owned(), Value::Array(models));
            }
            "clear_cache" => {
                if let Some(analyzer) = &self.analyzer {
                    analyzer.evaluator.clear_cache();
                    if let Some(human) = &analyzer.human_evaluator {
                        human.clear_cache();
                    }
                }
            }
            "terminate" | "terminate_all" | "set_focus" => {
                if let Err(e) = self.change_open_requests(action, input, respond) {
                    respond(field_error(id, &e));
                    return;
                }
            }
            // This engine's own action (DIFFERENCES.md): answered from its own thread.
            "benchmark" => {
                match &self.benchmark {
                    Some(b) => b.start(id, input, respond),
                    None => respond(error_for_id(id, "", QUERIES_NOT_SUPPORTED)),
                }
                return;
            }
            _ => {
                respond(error_for_id(id, "action", UNKNOWN_ACTION));
                return;
            }
        }
        respond(Value::Object(std::mem::take(input)));
    }
}

impl RequestHandler {
    /// The actions on the open requests: `terminate`, `terminate_all` and `set_focus`.
    fn change_open_requests(
        &self,
        action: &str,
        input: &Map<String, Value>,
        respond: &mut impl FnMut(Value),
    ) -> Result<(), FieldError> {
        if action == "set_focus" {
            let focus = SetFocus::parse(input)?;
            return match &self.dispatch {
                Some(dispatch) => dispatch
                    .set_focus(&focus)
                    .map_err(|e| ("focusMoves".to_owned(), e)),
                None => Ok(()),
            };
        }
        let id = match action {
            "terminate" => Some(target_id(input, action, "terminateId")?),
            _ => None,
        };
        let turns = turn_numbers(input, "terminate")?;
        self.terminate(id.as_deref(), turns.as_deref(), respond);
        if let Some(b) = &self.benchmark {
            b.terminate(id.as_deref());
        }
        Ok(())
    }

    /// Terminates the open requests with the id, or all if `None`, and with one of the turn
    /// numbers if given. KataGo's `terminate` and `terminate_all` actions.
    fn terminate(&self, id: Option<&str>, turns: Option<&[i32]>, respond: &mut impl FnMut(Value)) {
        let Some(dispatch) = &self.dispatch else {
            return;
        };
        dispatch.terminate(
            |r| id.is_none_or(|id| r.id == id) && turn_matches(turns, r.turn_number),
            respond,
        );
    }
}

/// The start of KataGo's message for a line that is not JSON.
///
/// KataGo prints nlohmann::json's exception text, which names the token it stopped at. This
/// engine uses serde_json, whose wording differs, so only the prefix and the position follow
/// KataGo (`DIFFERENCES.md`).
fn parse_error_text(e: &serde_json::Error) -> String {
    let position = format!(" at line {} column {}", e.line(), e.column());
    let message = e.to_string();
    let message = message.strip_suffix(&position).unwrap_or(&message);
    format!(
        "[json.exception.parse_error.101] parse error at line {}, column {}: syntax error while parsing value - {message}",
        e.line(),
        e.column()
    )
}

/// An error line without an id. KataGo 1.19.0 `analysis.cpp` `reportError`.
fn error(message: &str) -> Value {
    serde_json::json!({ "error": message })
}

/// An error line for a request. KataGo 1.19.0 `analysis.cpp` `reportErrorForId`.
pub(crate) fn error_for_id(id: &str, field: &str, message: &str) -> Value {
    serde_json::json!({ "id": id, "field": field, "error": message })
}

/// An error line for a bad field of a request.
fn field_error(id: &str, (field, message): &FieldError) -> Value {
    error_for_id(id, field, message)
}

/// A warning line for a request. KataGo 1.19.0 `analysis.cpp` `reportWarningForId`.
pub(crate) fn warning_for_id(id: &str, field: &str, message: &str) -> Value {
    serde_json::json!({ "id": id, "field": field, "warning": message })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json_format::to_katago_json;

    fn run(line: &str) -> Vec<String> {
        let config = crate::config::Config::parse_str("").unwrap();
        let settings = QuerySettings::from_config(&config, 8).unwrap();
        let mut handler = RequestHandler::new(Vec::new(), settings, None, None);
        let mut out = Vec::new();
        handler.handle_line(line, &mut |v| out.push(to_katago_json(&v)));
        out
    }

    #[test]
    fn blank_lines_are_ignored() {
        assert!(run("  \t\r").is_empty());
    }

    #[test]
    fn query_version_echoes_the_request() {
        assert_eq!(
            run(r#" {"id":"v","action":"query_version","extra":[1.0]} "#),
            [
                r#"{"action":"query_version","extra":[1.0],"git_hash":"c246917335c8537714dcbf5b07a833d1a4552c4f","id":"v","version":"1.19.0"}"#
            ]
        );
    }

    #[test]
    fn parse_errors_keep_katagos_suffix() {
        let out = run("garbage");
        assert_eq!(out.len(), 1);
        assert!(out[0].starts_with(
            r#"{"error":"[json.exception.parse_error.101] parse error at line 1, column "#
        ));
        assert!(out[0].ends_with(r#" - could not parse input line as json request: garbage"}"#));
    }
}
