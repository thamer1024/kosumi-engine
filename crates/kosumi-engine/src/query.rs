//! Reading an analysis query into requests, one per turn to analyze.
//!
//! KataGo 1.19.0 `cpp/command/analysis.cpp` `requestLoop`, from "Defaults" to "Build and enqueue
//! requests". Field checks run in KataGo's order, so the first bad field gives the same error.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde_json::{Map, Value};

use crate::action_fields::FieldError;
use crate::analysis::{error_for_id, warning_for_id};
use crate::config::{Config, ConfigError};
use crate::focus_request;
use crate::game::board::{Board, Loc, MAX_ARR_SIZE, MAX_LEN, Player};
use crate::game::history::{BoardHistory, BoardHistoryModes, Move};
use crate::game::location;
use crate::game::rules::{MAX_USER_KOMI, MIN_USER_KOMI, Rules, WhiteHandicapBonusRule};
use crate::json_fields::{int_array, integer_array};
use crate::json_format::to_katago_json;
use crate::search::focus::RootFocus;
use crate::search::params::SearchParams;

/// Query fields KataGo knows. Others get a warning when `warnUnusedFields` is on.
/// KataGo 1.19.0 `analysis.cpp` `expectedKeys`.
const EXPECTED_KEYS: &[&str] = &[
    "id",
    "action",
    "terminateId",
    "turnNumbers",
    "boardXSize",
    "boardYSize",
    "initialStones",
    "moves",
    "initialPlayer",
    "analyzeTurns",
    "priorities",
    "rules",
    "komi",
    "whiteHandicapBonus",
    "overrideSettings",
    "maxVisits",
    "analysisPVLen",
    "rootFpuReductionMax",
    "rootPolicyTemperature",
    "includeMovesOwnership",
    "includeMovesOwnershipStdev",
    "includeOwnership",
    "includeOwnershipStdev",
    "includePolicy",
    "includePVVisits",
    "includeNoResultValue",
    "reportDuringSearchEvery",
    "firstReportDuringSearchAfter",
    "priority",
    "allowMoves",
    "avoidMoves",
    "focusMoves",
    "focusWeights",
    "focusProb",
    "targetId",
];

const MOVES_FORMAT: &str =
    "Must be an array of pairs of the form: [\"b\" or \"w\", GTP board vertex]";
pub(crate) const LOCS_FORMAT: &str = "Must be an array of GTP board vertices";
const RULES_FORMAT: &str = "Must specify rules string, such as \"chinese\" or \"tromp-taylor\", or a JSON object with detailed rules parameters.";
const AVOID_FORMAT: &str = "Must be a list of dicts with subfields 'player', 'moves', 'untilDepth'";
const UNUSED_FIELD: &str = "Unexpected or unused field, do you have a typo? (set warnUnusedFields=false in the config to disable this warning)";
/// Largest priority magnitude, KataGo's `0x3FFFffffFFFFffffLL`.
const MAX_PRIORITY: i64 = 0x3FFF_FFFF_FFFF_FFFF;

/// Config settings that shape how queries are read. KataGo 1.19.0 `analysis.cpp`, near the start
/// of `runAnalysis`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct QuerySettings {
    /// `analysisPVLen`, default 15.
    pub(crate) analysis_pv_len: i32,
    /// `assumeMultipleStartingBlackMovesAreHandicap`, default true.
    pub(crate) assume_multiple_starting_black_moves_are_handicap: bool,
    /// `preventCleanupPhase`, default true.
    pub(crate) prevent_encore: bool,
    /// `warnUnusedFields`, default true.
    pub(crate) warn_unused_fields: bool,
    /// The model format version, for the rules the model supports.
    pub(crate) model_version: i32,
}

impl QuerySettings {
    /// Reads the settings with KataGo's defaults.
    pub(crate) fn from_config(config: &Config, model_version: i32) -> Result<Self, ConfigError> {
        let get_bool = |key: &str, default: bool| {
            if config.contains(key) {
                config.get_bool(key)
            } else {
                Ok(default)
            }
        };
        Ok(Self {
            analysis_pv_len: if config.contains("analysisPVLen") {
                config.get_int("analysisPVLen", 1, 1000)?
            } else {
                15
            },
            assume_multiple_starting_black_moves_are_handicap: get_bool(
                "assumeMultipleStartingBlackMovesAreHandicap",
                true,
            )?,
            prevent_encore: get_bool("preventCleanupPhase", true)?,
            warn_unused_fields: get_bool("warnUnusedFields", true)?,
            model_version,
        })
    }
}

/// One position to analyze. KataGo 1.19.0 `analysis.cpp` `AnalyzeRequest`.
///
/// Search settings given in the query are kept as given and applied to the search parameters
/// when the request is searched.
#[derive(Debug, Clone)]
#[expect(
    dead_code,
    reason = "some fields are read by parts of the search not ported yet"
)]
pub(crate) struct AnalyzeRequest {
    pub(crate) id: String,
    pub(crate) turn_number: usize,
    pub(crate) board: Board,
    pub(crate) hist: BoardHistory,
    pub(crate) next_pla: Player,
    pub(crate) override_settings: BTreeMap<String, String>,
    /// The search parameters and perspective after a non-empty `overrideSettings`.
    pub(crate) override_params: Option<OverrideParams>,
    pub(crate) max_visits: Option<i64>,
    pub(crate) root_fpu_reduction_max: Option<f64>,
    pub(crate) root_policy_temperature: Option<f64>,
    pub(crate) analysis_pv_len: i32,
    pub(crate) include_ownership: bool,
    pub(crate) include_ownership_stdev: bool,
    pub(crate) include_moves_ownership: bool,
    pub(crate) include_moves_ownership_stdev: bool,
    pub(crate) include_policy: bool,
    pub(crate) include_pv_visits: bool,
    pub(crate) include_no_result_value: bool,
    pub(crate) report_during_search: bool,
    pub(crate) report_during_search_every: f64,
    pub(crate) first_report_during_search_after: f64,
    pub(crate) priority: i64,
    /// For each location, the search depth until which black may not play there. Empty for none.
    pub(crate) avoid_move_until_by_loc_black: Vec<i32>,
    /// The same for white.
    pub(crate) avoid_move_until_by_loc_white: Vec<i32>,
    /// The moves to focus on, which `set_focus` may change while the request is open.
    pub(crate) focus: Arc<RootFocus>,
}

/// The query fields that are the same for every turn.
struct Base {
    override_settings: BTreeMap<String, String>,
    override_params: Option<OverrideParams>,
    max_visits: Option<i64>,
    root_fpu_reduction_max: Option<f64>,
    root_policy_temperature: Option<f64>,
    analysis_pv_len: i32,
    include: [bool; 7],
    report_during_search: bool,
    report_during_search_every: f64,
    first_report_during_search_after: f64,
    priority: i64,
    avoid_black: Vec<i32>,
    avoid_white: Vec<i32>,
    focus_moves: Vec<(Loc, f64)>,
    focus_prob: f64,
}

/// Reads fields of one JSON object and reports the first bad one, as KataGo's `parseInteger`,
/// `parseDouble`, `parseBoolean`, `parsePlayer` and friends do.
struct Reader<'a, F: FnMut(Value)> {
    id: &'a str,
    respond: &'a mut F,
    check_overrides: Option<OverrideCheck<'a>>,
    x_size: usize,
    y_size: usize,
}

/// A field was bad and its error has been sent.
struct Reported;

type Read<T> = Result<T, Reported>;

impl<F: FnMut(Value)> Reader<'_, F> {
    fn fail<T>(&mut self, field: &str, message: &str) -> Read<T> {
        (self.respond)(error_for_id(self.id, field, message));
        Err(Reported)
    }

    fn fail_at<T>(&mut self, (field, message): FieldError) -> Read<T> {
        self.fail(&field, &message)
    }

    /// KataGo `parseInteger`: a JSON integer from `min` to `max`.
    fn integer(
        &mut self,
        dict: &Map<String, Value>,
        field: &str,
        min: i64,
        max: i64,
        msg: &str,
    ) -> Read<i64> {
        match dict.get(field).and_then(json_integer) {
            Some(x) if (min..=max).contains(&x) => Ok(x),
            _ => self.fail(field, msg),
        }
    }

    /// KataGo `parseDouble`: a finite JSON number from `min` to `max`.
    fn double(
        &mut self,
        dict: &Map<String, Value>,
        field: &str,
        min: f64,
        max: f64,
        msg: &str,
    ) -> Read<f64> {
        match dict.get(field).and_then(Value::as_f64) {
            Some(x) if x.is_finite() && x >= min && x <= max => Ok(x),
            _ => self.fail(field, msg),
        }
    }

    /// KataGo `parseBoolean`.
    fn boolean(&mut self, dict: &Map<String, Value>, field: &str) -> Read<bool> {
        match dict.get(field) {
            Some(Value::Bool(b)) => Ok(*b),
            _ => self.fail(field, "Must be a boolean"),
        }
    }

    /// KataGo `parsePlayer`.
    fn player(&mut self, dict: &Map<String, Value>, field: &str) -> Read<Player> {
        match dict
            .get(field)
            .and_then(Value::as_str)
            .and_then(Player::parse)
        {
            Some(p) => Ok(p),
            None => self.fail(field, "Must be \"b\" or \"w\""),
        }
    }

    /// KataGo `Location::tryOfString` with the checks of `parseBoardLocs`.
    fn location(&mut self, field: &str, s: &str, allow_pass: bool) -> Read<Loc> {
        let loc = location::parse(s, self.x_size, self.y_size);
        match loc.filter(|&loc| allow_pass || loc != Loc::PASS) {
            Some(loc) => Ok(loc),
            None => self.fail(field, &bad_location(s)),
        }
    }

    /// KataGo `parseBoardLocs`.
    fn board_locs(
        &mut self,
        dict: &Map<String, Value>,
        field: &str,
        allow_pass: bool,
    ) -> Read<Vec<Loc>> {
        let Some(Value::Array(items)) = dict.get(field) else {
            return self.fail(field, LOCS_FORMAT);
        };
        let mut locs = Vec::with_capacity(items.len());
        for item in items {
            let Some(s) = item.as_str() else {
                return self.fail(field, LOCS_FORMAT);
            };
            locs.push(self.location(field, s, allow_pass)?);
        }
        Ok(locs)
    }

    /// KataGo `parseBoardMoves`.
    fn board_moves(
        &mut self,
        dict: &Map<String, Value>,
        field: &str,
        allow_pass: bool,
    ) -> Read<Vec<Move>> {
        let Some(Value::Array(items)) = dict.get(field) else {
            return self.fail(field, MOVES_FORMAT);
        };
        let mut moves = Vec::with_capacity(items.len());
        for item in items {
            let pair = match item {
                Value::Array(pair) if pair.len() == 2 => pair,
                _ => return self.fail(field, MOVES_FORMAT),
            };
            let (Some(s0), Some(s1)) = (pair[0].as_str(), pair[1].as_str()) else {
                return self.fail(field, MOVES_FORMAT);
            };
            let Some(pla) = Player::parse(s0) else {
                return self.fail(field, &format!("Could not parse player: {s0}"));
            };
            let loc = self.location(field, s1, allow_pass)?;
            moves.push(Move { loc, pla });
        }
        Ok(moves)
    }
}

/// KataGo's error text for a location it cannot read.
pub(crate) fn bad_location(s: &str) -> String {
    format!("Could not parse board location: {s}")
}

/// A JSON integer as nlohmann::json `is_number_integer` and `get<int64_t>` see it. An unsigned
/// value above `i64::MAX` wraps, as the C++ conversion does.
fn json_integer(v: &Value) -> Option<i64> {
    let n = v.as_number()?;
    n.as_i64().or_else(|| n.as_u64().map(|u| u as i64))
}

/// The search parameters and perspective of a query after its `overrideSettings`.
pub(crate) type OverrideParams = (SearchParams, Option<Player>);

/// Applies a non-empty `overrideSettings` to the engine's config: gives a warning to its
/// second argument, and returns the parameters or the error text.
pub(crate) type OverrideCheck<'a> =
    &'a dyn Fn(&BTreeMap<String, String>, &mut dyn FnMut(String)) -> Result<OverrideParams, String>;

/// Reads an analysis query. Sends errors and warnings to `respond` and returns the requests,
/// or `None` after an error. `check_overrides` applies `overrideSettings` at its place among
/// the fields, so that its errors come in KataGo's order. KataGo 1.19.0 `analysis.cpp`
/// `requestLoop`.
pub(crate) fn parse_query(
    id: &str,
    input: &Map<String, Value>,
    settings: &QuerySettings,
    check_overrides: Option<OverrideCheck<'_>>,
    respond: &mut impl FnMut(Value),
) -> Option<Vec<AnalyzeRequest>> {
    let mut r = Reader {
        id,
        respond,
        check_overrides,
        x_size: 0,
        y_size: 0,
    };
    parse_query_inner(&mut r, input, settings).ok()
}

fn parse_query_inner<F: FnMut(Value)>(
    r: &mut Reader<'_, F>,
    input: &Map<String, Value>,
    settings: &QuerySettings,
) -> Read<Vec<AnalyzeRequest>> {
    let size_error = format!("Must provide an integer from 2 to {MAX_LEN}");
    for field in ["boardXSize", "boardYSize"] {
        if !input.contains_key(field) {
            return r.fail(field, &size_error);
        }
    }
    let max_len = MAX_LEN as i64;
    r.x_size = r.integer(input, "boardXSize", 2, max_len, &size_error)? as usize;
    r.y_size = r.integer(input, "boardYSize", 2, max_len, &size_error)? as usize;

    let placements = if input.contains_key("initialStones") {
        r.board_moves(input, "initialStones", false)?
    } else {
        Vec::new()
    };
    if !input.contains_key("moves") {
        return r.fail("moves", "Must specify an array of [player,location] pairs");
    }
    let move_history = r.board_moves(input, "moves", true)?;
    let initial_player = if input.contains_key("initialPlayer") {
        Some(r.player(input, "initialPlayer")?)
    } else {
        None
    };

    let (should_analyze, priorities) = parse_turns(r, input, move_history.len())?;
    let rules = parse_rules(r, input)?;
    let base = parse_base(r, input, settings)?;

    let mut board = Board::new(r.x_size, r.y_size).expect("size checked");
    for m in &placements {
        board.set_stone(m.loc, m.pla.color());
    }
    let initial_player = initial_player.unwrap_or_else(|| match move_history.first() {
        Some(m) => m.pla,
        None if BoardHistory::num_handicap_stones_on_board(&board) > 0 => Player::White,
        None => Player::Black,
    });

    let (supported_rules, rules_were_supported) =
        rules.supported_by_model_version(settings.model_version);
    if !rules_were_supported {
        let message =
            format!("Rules {rules} not supported by neural net, using {supported_rules} instead");
        (r.respond)(warning_for_id(r.id, "rules", &message));
    }
    let rules = supported_rules;

    if settings.warn_unused_fields {
        for key in input
            .keys()
            .filter(|k| !EXPECTED_KEYS.contains(&k.as_str()))
        {
            (r.respond)(warning_for_id(r.id, key, UNUSED_FIELD));
        }
    }

    build_requests(
        r,
        &base,
        board,
        initial_player,
        rules,
        &move_history,
        &should_analyze,
        &priorities,
        settings,
    )
}

/// `analyzeTurns` and `priorities`.
fn parse_turns<F: FnMut(Value)>(
    r: &mut Reader<'_, F>,
    input: &Map<String, Value>,
    num_moves: usize,
) -> Read<(Vec<bool>, BTreeMap<usize, i64>)> {
    let mut should_analyze = vec![false; num_moves + 1];
    let analyze_turns = match input.get("analyzeTurns") {
        Some(v) => {
            let Some(turns) = int_array(v) else {
                return r.fail(
                    "analyzeTurns",
                    "Must specify an array of integers indicating turns to analyze",
                );
            };
            for &turn in &turns {
                match usize::try_from(turn)
                    .ok()
                    .filter(|&t| t < should_analyze.len())
                {
                    Some(t) => should_analyze[t] = true,
                    None => return r.fail("analyzeTurns", &format!("Invalid turn number: {turn}")),
                }
            }
            Some(turns)
        }
        None => {
            should_analyze[num_moves] = true;
            None
        }
    };

    let mut priorities = BTreeMap::new();
    if let Some(v) = input.get("priorities") {
        let Some(values) = integer_array(v) else {
            return r.fail(
                "priorities",
                "Must specify an array of integers indicating priorities",
            );
        };
        let Some(turns) = analyze_turns else {
            return r.fail(
                "priorities",
                "Can only specify when also specifying analyzeTurns",
            );
        };
        if values.len() != turns.len() {
            return r.fail("priorities", "Must be of matching length to analyzeTurns");
        }
        for (&priority, &turn) in values.iter().zip(&turns) {
            if !(-MAX_PRIORITY..=MAX_PRIORITY).contains(&priority) {
                return r.fail("priorities", &format!("Invalid priority: {priority}"));
            }
            priorities.insert(usize::try_from(turn).expect("checked above"), priority);
        }
    }
    Ok((should_analyze, priorities))
}

/// `rules`, `komi` and `whiteHandicapBonus`.
fn parse_rules<F: FnMut(Value)>(r: &mut Reader<'_, F>, input: &Map<String, Value>) -> Read<Rules> {
    let text = match input.get("rules") {
        Some(Value::String(s)) => s.clone(),
        Some(v @ Value::Object(_)) => to_katago_json(v),
        _ => return r.fail("rules", RULES_FORMAT),
    };
    let Ok(mut rules) = Rules::parse(&text) else {
        return r.fail("rules", &format!("Could not parse rules: {text}"));
    };

    if input.contains_key("komi") {
        let msg = "Must be a integer or half-integer from -400.0 to 400.0";
        let komi = r.double(
            input,
            "komi",
            f64::from(MIN_USER_KOMI),
            f64::from(MAX_USER_KOMI),
            msg,
        )?;
        rules.komi = komi as f32;
        if !Rules::komi_is_int_or_half_int(rules.komi) {
            return r.fail("komi", msg);
        }
    }

    if let Some(v) = input.get("whiteHandicapBonus") {
        let Some(s) = v.as_str() else {
            return r.fail("whiteHandicapBonus", "Must be a string");
        };
        match WhiteHandicapBonusRule::parse(s) {
            Ok(rule) => rules.white_handicap_bonus_rule = rule,
            Err(e) => return r.fail("whiteHandicapBonus", &e.0),
        }
    }
    Ok(rules)
}

/// The fields from `overrideSettings` to `focusProb`.
fn parse_base<F: FnMut(Value)>(
    r: &mut Reader<'_, F>,
    input: &Map<String, Value>,
    settings: &QuerySettings,
) -> Read<Base> {
    let mut base = Base {
        override_settings: BTreeMap::new(),
        override_params: None,
        max_visits: None,
        root_fpu_reduction_max: None,
        root_policy_temperature: None,
        analysis_pv_len: settings.analysis_pv_len,
        include: [false; 7],
        report_during_search: false,
        report_during_search_every: 1e30,
        first_report_during_search_after: 1e30,
        priority: 0,
        avoid_black: Vec::new(),
        avoid_white: Vec::new(),
        focus_moves: Vec::new(),
        focus_prob: focus_request::DEFAULT_FOCUS_PROB,
    };

    if let Some(v) = input.get("overrideSettings") {
        let Some(map) = v.as_object() else {
            return r.fail("overrideSettings", "Must be an object");
        };
        for (key, value) in map {
            let text = value
                .as_str()
                .map_or_else(|| to_katago_json(value), str::to_owned);
            base.override_settings.insert(key.clone(), text);
        }
        if !base.override_settings.is_empty()
            && let Some(check) = r.check_overrides
        {
            let (id, respond) = (r.id, &mut *r.respond);
            let mut warn = |w: String| respond(warning_for_id(id, "overrideSettings", &w));
            match check(&base.override_settings, &mut warn) {
                Ok(params) => base.override_params = Some(params),
                Err(e) => return r.fail("overrideSettings", &e),
            }
        }
    }

    if input.contains_key("maxVisits") {
        base.max_visits = Some(r.integer(
            input,
            "maxVisits",
            1,
            1 << 50,
            "Must be an integer from 1 to 2^50",
        )?);
    }
    if input.contains_key("analysisPVLen") {
        base.analysis_pv_len = r.integer(
            input,
            "analysisPVLen",
            1,
            1000,
            "Must be an integer from 1 to 1000",
        )? as i32;
    }
    if input.contains_key("rootFpuReductionMax") {
        let msg = "Must be a number from 0.0 to 2.0";
        base.root_fpu_reduction_max =
            Some(r.double(input, "rootFpuReductionMax", 0.0, 2.0, msg)?);
    }
    if input.contains_key("rootPolicyTemperature") {
        let msg = "Must be a number from 0.01 to 100.0";
        base.root_policy_temperature =
            Some(r.double(input, "rootPolicyTemperature", 0.01, 100.0, msg)?);
    }
    let include_fields = [
        "includeMovesOwnership",
        "includeMovesOwnershipStdev",
        "includeOwnership",
        "includeOwnershipStdev",
        "includePolicy",
        "includePVVisits",
        "includeNoResultValue",
    ];
    for (slot, field) in base.include.iter_mut().zip(include_fields) {
        if input.contains_key(field) {
            *slot = r.boolean(input, field)?;
        }
    }
    let seconds_msg = "Must be number of seconds from 0.001 to 1000000.0";
    if input.contains_key("reportDuringSearchEvery") {
        base.report_during_search_every =
            r.double(input, "reportDuringSearchEvery", 0.001, 1e6, seconds_msg)?;
        base.report_during_search = true;
        base.first_report_during_search_after = base.report_during_search_every;
    }
    if input.contains_key("firstReportDuringSearchAfter") {
        base.first_report_during_search_after = r.double(
            input,
            "firstReportDuringSearchAfter",
            0.001,
            1e6,
            seconds_msg,
        )?;
        base.report_during_search = true;
    }
    if input.contains_key("priority") {
        if input.contains_key("priorities") {
            return r.fail("priority", "Cannot specify both priority and priorities");
        }
        let msg = "Must be a number between -2^62 and 2^62";
        base.priority = r.integer(input, "priority", -MAX_PRIORITY, MAX_PRIORITY, msg)?;
    }
    parse_avoid_moves(r, input, &mut base)?;
    parse_focus(r, input, &mut base)?;
    Ok(base)
}

/// `focusMoves`, `focusWeights` and `focusProb`.
fn parse_focus<F: FnMut(Value)>(
    r: &mut Reader<'_, F>,
    input: &Map<String, Value>,
    base: &mut Base,
) -> Read<()> {
    let locs = if input.contains_key("focusMoves") {
        r.board_locs(input, "focusMoves", true)?
    } else {
        Vec::new()
    };
    let weights = focus_request::weights(input, locs.len()).or_else(|e| r.fail_at(e))?;
    base.focus_moves = locs.into_iter().zip(weights).collect();
    base.focus_prob = focus_request::prob(input).or_else(|e| r.fail_at(e))?;
    Ok(())
}

/// `allowMoves` and `avoidMoves`.
fn parse_avoid_moves<F: FnMut(Value)>(
    r: &mut Reader<'_, F>,
    input: &Map<String, Value>,
    base: &mut Base,
) -> Read<()> {
    let has_allow = input.contains_key("allowMoves");
    let has_avoid = input.contains_key("avoidMoves");
    if !has_allow && !has_avoid {
        return Ok(());
    }
    if has_allow && has_avoid {
        return r.fail(
            "allowMoves",
            "Cannot specify both allowMoves and avoidMoves",
        );
    }
    let field = if has_allow {
        "allowMoves"
    } else {
        "avoidMoves"
    };
    let Some(Value::Array(list)) = input.get(field) else {
        return r.fail(field, AVOID_FORMAT);
    };
    if has_allow && list.len() > 2 {
        return r.fail(
            field,
            "Currently allowMoves only allows at most one entry per player",
        );
    }
    let mut got_allow = [false; 2];
    for params in list {
        let Some(params) = params.as_object().filter(|p| {
            p.contains_key("moves") && p.contains_key("untilDepth") && p.contains_key("player")
        }) else {
            return r.fail(field, AVOID_FORMAT);
        };
        let pla = r.player(params, "player")?;
        let locs = r.board_locs(params, "moves", true)?;
        let until_depth = r.integer(
            params,
            "untilDepth",
            1,
            1_000_000_000,
            "Must be a positive integer",
        )? as i32;
        let side = usize::from(pla == Player::White);
        if has_allow {
            if got_allow[side] {
                return r.fail(
                    field,
                    "Cannot specify allowMoves more than once for the same player",
                );
            }
            got_allow[side] = true;
        }
        let until_by_loc = if pla == Player::Black {
            &mut base.avoid_black
        } else {
            &mut base.avoid_white
        };
        until_by_loc.resize(MAX_ARR_SIZE, 0);
        if has_allow {
            until_by_loc.fill(until_depth);
            for loc in locs {
                until_by_loc[loc.i()] = 0;
            }
        } else {
            for loc in locs {
                until_by_loc[loc.i()] = until_depth;
            }
        }
    }
    Ok(())
}

/// Replays the moves and makes a request for each turn to analyze. KataGo 1.19.0
/// `analysis.cpp`, "Build and enqueue requests".
#[expect(
    clippy::too_many_arguments,
    reason = "the parts of one query, as in KataGo"
)]
fn build_requests<F: FnMut(Value)>(
    r: &mut Reader<'_, F>,
    base: &Base,
    mut board: Board,
    initial_player: Player,
    rules: Rules,
    move_history: &[Move],
    should_analyze: &[bool],
    priorities: &BTreeMap<usize, i64>,
    settings: &QuerySettings,
) -> Read<Vec<AnalyzeRequest>> {
    let assume_handicap = settings.assume_multiple_starting_black_moves_are_handicap;
    let mut next_pla = initial_player;
    // The modes the search resolves to; until search parameters are ported, KataGo's defaults
    // with a model that does not prefer either mode.
    let mut hist = BoardHistory::new(&board, next_pla, rules, 0, BoardHistoryModes::default());
    hist.set_assume_multiple_starting_black_moves_are_handicap(assume_handicap);

    let mut requests = Vec::new();
    for (turn_number, &analyze) in should_analyze.iter().enumerate() {
        if analyze {
            let priority = priorities
                .get(&turn_number)
                .copied()
                .unwrap_or(base.priority);
            requests.push(make_request(
                r.id,
                base,
                turn_number,
                &board,
                &hist,
                next_pla,
                priority,
            ));
        }
        let Some(&Move { loc, pla }) = move_history.get(turn_number) else {
            break;
        };
        if pla != next_pla {
            hist.restart_with_player_to_move(&mut board, pla);
        }
        if !hist.make_board_move_tolerant(&mut board, loc, pla, settings.prevent_encore) {
            let loc_text = location::to_string(loc, board.x_size(), board.y_size());
            return r.fail("moves", &format!("Illegal move {turn_number}: {loc_text}"));
        }
        next_pla = pla.opp();
    }
    Ok(requests)
}

fn make_request(
    id: &str,
    base: &Base,
    turn_number: usize,
    board: &Board,
    hist: &BoardHistory,
    next_pla: Player,
    priority: i64,
) -> AnalyzeRequest {
    let [
        moves_ownership,
        moves_ownership_stdev,
        ownership,
        ownership_stdev,
        policy,
        pv_visits,
        no_result,
    ] = base.include;
    // Each turn has a focus of its own, since `set_focus` can choose turns.
    let focus = Arc::new(RootFocus::default());
    focus.set(&base.focus_moves, base.focus_prob);
    AnalyzeRequest {
        id: id.to_owned(),
        turn_number,
        board: board.clone(),
        hist: hist.clone(),
        next_pla,
        override_settings: base.override_settings.clone(),
        override_params: base.override_params.clone(),
        max_visits: base.max_visits,
        root_fpu_reduction_max: base.root_fpu_reduction_max,
        root_policy_temperature: base.root_policy_temperature,
        analysis_pv_len: base.analysis_pv_len,
        include_ownership: ownership,
        include_ownership_stdev: ownership_stdev,
        include_moves_ownership: moves_ownership,
        include_moves_ownership_stdev: moves_ownership_stdev,
        include_policy: policy,
        include_pv_visits: pv_visits,
        include_no_result_value: no_result,
        report_during_search: base.report_during_search,
        report_during_search_every: base.report_during_search_every,
        first_report_during_search_after: base.first_report_during_search_after,
        priority,
        avoid_move_until_by_loc_black: base.avoid_black.clone(),
        avoid_move_until_by_loc_white: base.avoid_white.clone(),
        focus,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pv_length_setting_goes_as_far_as_the_querys() {
        let read = |n: i32| {
            let config = Config::parse_str(&format!("analysisPVLen = {n}")).unwrap();
            QuerySettings::from_config(&config, 8).map(|s| s.analysis_pv_len)
        };
        assert_eq!(read(1000).unwrap(), 1000);
        assert!(read(1001).is_err());
        assert!(read(0).is_err());
    }
}
