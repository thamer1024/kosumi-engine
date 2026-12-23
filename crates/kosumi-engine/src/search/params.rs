//! The search parameters and how the analysis engine reads them from the config.
//! KataGo 1.18.1 `cpp/search/searchparams.cpp` and `cpp/program/setup.cpp`
//! `Setup::loadSingleParams` with `SETUP_FOR_ANALYSIS`.

use std::fmt;

use crate::config::{Config, ConfigError};
use crate::game::board::Player;
use crate::nn::sgfmetadata::SgfMetadata;
use crate::nn::symmetry::NUM_SYMMETRIES;

/// The analysis engine's default `wideRootNoise`. KataGo `Setup::DEFAULT_ANALYSIS_WIDE_ROOT_NOISE`.
const DEFAULT_ANALYSIS_WIDE_ROOT_NOISE: f64 = 0.04;
/// The analysis engine's default `ignorePreRootHistory`. KataGo
/// `Setup::DEFAULT_ANALYSIS_IGNORE_PRE_ROOT_HISTORY`.
const DEFAULT_ANALYSIS_IGNORE_PRE_ROOT_HISTORY: bool = true;
/// The largest `visitCapContempt`. KataGo 1.19.0 `Setup::loadParams`.
const MAX_VISIT_CAP_CONTEMPT: i64 = 1 << 50;
/// KataGo's message for a `visitCapContempt` it does not take.
pub(super) const INVALID_VISIT_CAP: &str = "visitCapContempt must be 0 or at least 2";

/// A config value that could not be used, with KataGo's message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamsError(pub String);

impl fmt::Display for ParamsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ParamsError {}

impl From<ConfigError> for ParamsError {
    fn from(e: ConfigError) -> Self {
        Self(e.to_string())
    }
}

/// The parameters of a search. Each field is the KataGo `SearchParams` field of the same name
/// in camel case; see KataGo's `cpp/search/searchparams.h` and `docs/` for their meaning.
/// `None` for an `enabled_t` is `auto`, and for a player is `C_EMPTY`.
#[derive(Debug, Clone, PartialEq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "KataGo's parameters, one per switch"
)]
pub struct SearchParams {
    /// `maxPlayouts`.
    pub max_playouts: i64,
    /// `maxVisits`.
    pub max_visits: i64,
    /// `maxTime`.
    pub max_time: f64,
    /// `maxPlayoutsPondering`.
    pub max_playouts_pondering: i64,
    /// `maxVisitsPondering`.
    pub max_visits_pondering: i64,
    /// `maxTimePondering`.
    pub max_time_pondering: f64,
    /// `lagBuffer`.
    pub lag_buffer: f64,
    /// `searchFactorAfterOnePass`.
    pub search_factor_after_one_pass: f64,
    /// `searchFactorAfterTwoPass`.
    pub search_factor_after_two_pass: f64,
    /// `numThreads`, from the `numSearchThreads` key.
    pub num_threads: i32,
    /// `minPlayoutsPerThread`.
    pub min_playouts_per_thread: f64,
    /// `winLossUtilityFactor`.
    pub win_loss_utility_factor: f64,
    /// `staticScoreUtilityFactor`.
    pub static_score_utility_factor: f64,
    /// `dynamicScoreUtilityFactor`.
    pub dynamic_score_utility_factor: f64,
    /// `noResultUtilityForWhite`.
    pub no_result_utility_for_white: f64,
    /// `drawEquivalentWinsForWhite`.
    pub draw_equivalent_wins_for_white: f64,
    /// `dynamicScoreCenterZeroWeight`.
    pub dynamic_score_center_zero_weight: f64,
    /// `dynamicScoreCenterScale`.
    pub dynamic_score_center_scale: f64,
    /// `cpuctExploration`.
    pub cpuct_exploration: f64,
    /// `cpuctExplorationLog`.
    pub cpuct_exploration_log: f64,
    /// `cpuctExplorationBase`.
    pub cpuct_exploration_base: f64,
    /// `cpuctUtilityStdevPrior`.
    pub cpuct_utility_stdev_prior: f64,
    /// `cpuctUtilityStdevPriorWeight`.
    pub cpuct_utility_stdev_prior_weight: f64,
    /// `cpuctUtilityStdevScale`.
    pub cpuct_utility_stdev_scale: f64,
    /// `fpuReductionMax`.
    pub fpu_reduction_max: f64,
    /// `fpuLossProp`.
    pub fpu_loss_prop: f64,
    /// `fpuParentWeightByVisitedPolicy`.
    pub fpu_parent_weight_by_visited_policy: bool,
    /// `fpuParentWeightByVisitedPolicyPow`.
    pub fpu_parent_weight_by_visited_policy_pow: f64,
    /// `fpuParentWeight`.
    pub fpu_parent_weight: f64,
    /// `policyOptimism`.
    pub policy_optimism: f64,
    /// `valueWeightExponent`.
    pub value_weight_exponent: f64,
    /// `useNoisePruning`.
    pub use_noise_pruning: bool,
    /// `noisePruneUtilityScale`.
    pub noise_prune_utility_scale: f64,
    /// `noisePruningCap`.
    pub noise_pruning_cap: f64,
    /// `useUncertainty`.
    pub use_uncertainty: bool,
    /// `uncertaintyCoeff`.
    pub uncertainty_coeff: f64,
    /// `uncertaintyExponent`.
    pub uncertainty_exponent: f64,
    /// `uncertaintyMaxWeight`.
    pub uncertainty_max_weight: f64,
    /// `useGraphSearch`.
    pub use_graph_search: bool,
    /// `graphSearchRepBound`.
    pub graph_search_rep_bound: i32,
    /// `graphSearchCatchUpLeakProb`.
    pub graph_search_catch_up_leak_prob: f64,
    /// `rootNoiseEnabled`.
    pub root_noise_enabled: bool,
    /// `rootDirichletNoiseTotalConcentration`.
    pub root_dirichlet_noise_total_concentration: f64,
    /// `rootDirichletNoiseWeight`.
    pub root_dirichlet_noise_weight: f64,
    /// `rootPolicyTemperature`.
    pub root_policy_temperature: f64,
    /// `rootPolicyTemperatureEarly`.
    pub root_policy_temperature_early: f64,
    /// `rootFpuReductionMax`.
    pub root_fpu_reduction_max: f64,
    /// `rootFpuLossProp`.
    pub root_fpu_loss_prop: f64,
    /// `rootNumSymmetriesToSample`.
    pub root_num_symmetries_to_sample: i32,
    /// `rootSymmetryPruning`.
    pub root_symmetry_pruning: bool,
    /// `rootDesiredPerChildVisitsCoeff`.
    pub root_desired_per_child_visits_coeff: f64,
    /// `rootPolicyOptimism`.
    pub root_policy_optimism: f64,
    /// `chosenMoveTemperature`.
    pub chosen_move_temperature: f64,
    /// `chosenMoveTemperatureEarly`.
    pub chosen_move_temperature_early: f64,
    /// `chosenMoveTemperatureHalflife`.
    pub chosen_move_temperature_halflife: f64,
    /// `chosenMoveTemperatureOnlyBelowProb`.
    pub chosen_move_temperature_only_below_prob: f64,
    /// `chosenMoveSubtract`.
    pub chosen_move_subtract: f64,
    /// `chosenMovePrune`.
    pub chosen_move_prune: f64,
    /// `useLcbForSelection`.
    pub use_lcb_for_selection: bool,
    /// `lcbStdevs`.
    pub lcb_stdevs: f64,
    /// `minVisitPropForLCB`.
    pub min_visit_prop_for_lcb: f64,
    /// `useNonBuggyLcb`.
    pub use_non_buggy_lcb: bool,
    /// `rootEndingBonusPoints`.
    pub root_ending_bonus_points: f64,
    /// `rootPruneUselessMoves`.
    pub root_prune_useless_moves: bool,
    /// `conservativePass`.
    pub conservative_pass: bool,
    /// `fillDameBeforePass`.
    pub fill_dame_before_pass: bool,
    /// `alwaysComputePassAliveUnderSuicideRules`.
    pub always_compute_pass_alive_under_suicide_rules: Option<bool>,
    /// `excludeTerritoryAdjacentToAtari`.
    pub exclude_territory_adjacent_to_atari: Option<bool>,
    /// `wideRootNoise`.
    pub wide_root_noise: f64,
    /// `enablePassingHacks`.
    pub enable_passing_hacks: bool,
    /// `enableMorePassingHacks`.
    pub enable_more_passing_hacks: bool,
    /// `avoidMYTDaggerHackPla`, set by GTP only.
    pub avoid_myt_dagger_hack_pla: Option<Player>,
    /// `playoutDoublingAdvantage`.
    pub playout_doubling_advantage: f64,
    /// `playoutDoublingAdvantagePla`.
    pub playout_doubling_advantage_pla: Option<Player>,
    /// `visitCapContempt`: one player is modeled as searching with only this many visits per
    /// node. 0 for no cap.
    pub visit_cap_contempt: i64,
    /// `visitCapContemptPla`: the player capped; `None` for the opponent of the player
    /// searched for.
    pub visit_cap_contempt_pla: Option<Player>,
    /// `avoidRepeatedPatternUtility`.
    pub avoid_repeated_pattern_utility: f64,
    /// `nnPolicyTemperature`.
    pub nn_policy_temperature: f32,
    /// `antiMirror`.
    pub anti_mirror: bool,
    /// `ignorePreRootHistory`.
    pub ignore_pre_root_history: bool,
    /// `ignoreAllHistory`.
    pub ignore_all_history: bool,
    /// `subtreeValueBiasFactor`.
    pub subtree_value_bias_factor: f64,
    /// `subtreeValueBiasFreeProp`.
    pub subtree_value_bias_free_prop: f64,
    /// `subtreeValueBiasWeightExponent`.
    pub subtree_value_bias_weight_exponent: f64,
    /// `useEvalCache`.
    pub use_eval_cache: bool,
    /// `evalCacheMinVisits`.
    pub eval_cache_min_visits: i64,
    /// `nodeTableShardsPowerOfTwo`.
    pub node_table_shards_power_of_two: i32,
    /// `subtreeValueBiasTableNumShards`, not read from the config.
    pub subtree_value_bias_table_num_shards: i32,
    /// `numVirtualLossesPerThread`.
    pub num_virtual_losses_per_thread: f64,
    /// `treeReuseCarryOverTimeFactor`.
    pub tree_reuse_carry_over_time_factor: f64,
    /// `overallocateTimeFactor`.
    pub overallocate_time_factor: f64,
    /// `midgameTimeFactor`.
    pub midgame_time_factor: f64,
    /// `midgameTurnPeakTime`.
    pub midgame_turn_peak_time: f64,
    /// `endgameTurnTimeDecay`.
    pub endgame_turn_time_decay: f64,
    /// `obviousMovesTimeFactor`.
    pub obvious_moves_time_factor: f64,
    /// `obviousMovesPolicyEntropyTolerance`.
    pub obvious_moves_policy_entropy_tolerance: f64,
    /// `obviousMovesPolicySurpriseTolerance`.
    pub obvious_moves_policy_surprise_tolerance: f64,
    /// `futileVisitsThreshold`.
    pub futile_visits_threshold: f64,
    /// `humanSLProfile`.
    pub human_sl_profile: SgfMetadata,
    /// `humanSLCpuctExploration`.
    pub human_sl_cpuct_exploration: f64,
    /// `humanSLCpuctPermanent`.
    pub human_sl_cpuct_permanent: f64,
    /// `humanSLRootExploreProbWeightless`.
    pub human_sl_root_explore_prob_weightless: f64,
    /// `humanSLRootExploreProbWeightful`.
    pub human_sl_root_explore_prob_weightful: f64,
    /// `humanSLPlaExploreProbWeightless`.
    pub human_sl_pla_explore_prob_weightless: f64,
    /// `humanSLPlaExploreProbWeightful`.
    pub human_sl_pla_explore_prob_weightful: f64,
    /// `humanSLOppExploreProbWeightless`.
    pub human_sl_opp_explore_prob_weightless: f64,
    /// `humanSLOppExploreProbWeightful`.
    pub human_sl_opp_explore_prob_weightful: f64,
    /// `humanSLChosenMoveProp`.
    pub human_sl_chosen_move_prop: f64,
    /// `humanSLChosenMoveIgnorePass`.
    pub human_sl_chosen_move_ignore_pass: bool,
    /// `humanSLChosenMovePiklLambda`.
    pub human_sl_chosen_move_pikl_lambda: f64,
}

impl Default for SearchParams {
    /// Deterministic search with no noise and no bounds. KataGo `SearchParams::SearchParams`.
    fn default() -> Self {
        Self {
            max_playouts: 1 << 50,
            max_visits: 1 << 50,
            max_time: 1.0e20,
            max_playouts_pondering: 1 << 50,
            max_visits_pondering: 1 << 50,
            max_time_pondering: 1.0e20,
            lag_buffer: 0.0,
            search_factor_after_one_pass: 1.0,
            search_factor_after_two_pass: 1.0,
            num_threads: 1,
            min_playouts_per_thread: 0.0,
            win_loss_utility_factor: 1.0,
            static_score_utility_factor: 0.3,
            dynamic_score_utility_factor: 0.0,
            no_result_utility_for_white: 0.0,
            draw_equivalent_wins_for_white: 0.5,
            dynamic_score_center_zero_weight: 0.0,
            dynamic_score_center_scale: 1.0,
            cpuct_exploration: 1.0,
            cpuct_exploration_log: 0.0,
            cpuct_exploration_base: 500.0,
            cpuct_utility_stdev_prior: 0.25,
            cpuct_utility_stdev_prior_weight: 1.0,
            cpuct_utility_stdev_scale: 0.0,
            fpu_reduction_max: 0.2,
            fpu_loss_prop: 0.0,
            fpu_parent_weight_by_visited_policy: false,
            fpu_parent_weight_by_visited_policy_pow: 1.0,
            fpu_parent_weight: 0.0,
            policy_optimism: 0.0,
            value_weight_exponent: 0.5,
            use_noise_pruning: false,
            noise_prune_utility_scale: 0.15,
            noise_pruning_cap: 1e50,
            use_uncertainty: false,
            uncertainty_coeff: 0.2,
            uncertainty_exponent: 1.0,
            uncertainty_max_weight: 8.0,
            use_graph_search: false,
            graph_search_rep_bound: 11,
            graph_search_catch_up_leak_prob: 0.0,
            root_noise_enabled: false,
            root_dirichlet_noise_total_concentration: 10.83,
            root_dirichlet_noise_weight: 0.25,
            root_policy_temperature: 1.0,
            root_policy_temperature_early: 1.0,
            root_fpu_reduction_max: 0.2,
            root_fpu_loss_prop: 0.0,
            root_num_symmetries_to_sample: 1,
            root_symmetry_pruning: false,
            root_desired_per_child_visits_coeff: 0.0,
            root_policy_optimism: 0.0,
            chosen_move_temperature: 0.0,
            chosen_move_temperature_early: 0.0,
            chosen_move_temperature_halflife: 19.0,
            chosen_move_temperature_only_below_prob: 1.0,
            chosen_move_subtract: 0.0,
            chosen_move_prune: 1.0,
            use_lcb_for_selection: false,
            lcb_stdevs: 4.0,
            min_visit_prop_for_lcb: 0.05,
            use_non_buggy_lcb: false,
            root_ending_bonus_points: 0.0,
            root_prune_useless_moves: false,
            conservative_pass: false,
            fill_dame_before_pass: false,
            always_compute_pass_alive_under_suicide_rules: None,
            exclude_territory_adjacent_to_atari: None,
            wide_root_noise: 0.0,
            enable_passing_hacks: false,
            enable_more_passing_hacks: false,
            avoid_myt_dagger_hack_pla: None,
            playout_doubling_advantage: 0.0,
            playout_doubling_advantage_pla: None,
            visit_cap_contempt: 0,
            visit_cap_contempt_pla: None,
            avoid_repeated_pattern_utility: 0.0,
            nn_policy_temperature: 1.0,
            anti_mirror: false,
            ignore_pre_root_history: false,
            ignore_all_history: false,
            subtree_value_bias_factor: 0.0,
            subtree_value_bias_free_prop: 0.8,
            subtree_value_bias_weight_exponent: 0.5,
            use_eval_cache: false,
            eval_cache_min_visits: 100,
            node_table_shards_power_of_two: 16,
            subtree_value_bias_table_num_shards: 65536,
            num_virtual_losses_per_thread: 3.0,
            tree_reuse_carry_over_time_factor: 0.0,
            overallocate_time_factor: 1.0,
            midgame_time_factor: 1.0,
            midgame_turn_peak_time: 130.0,
            endgame_turn_time_decay: 100.0,
            obvious_moves_time_factor: 1.0,
            obvious_moves_policy_entropy_tolerance: 0.30,
            obvious_moves_policy_surprise_tolerance: 0.15,
            futile_visits_threshold: 0.0,
            human_sl_profile: SgfMetadata::default(),
            human_sl_cpuct_exploration: 1.0,
            human_sl_cpuct_permanent: 0.0,
            human_sl_root_explore_prob_weightless: 0.0,
            human_sl_root_explore_prob_weightful: 0.0,
            human_sl_pla_explore_prob_weightless: 0.0,
            human_sl_pla_explore_prob_weightful: 0.0,
            human_sl_opp_explore_prob_weightless: 0.0,
            human_sl_opp_explore_prob_weightful: 0.0,
            human_sl_chosen_move_prop: 0.0,
            human_sl_chosen_move_ignore_pass: false,
            human_sl_chosen_move_pikl_lambda: 1000000000.0,
        }
    }
}

impl SearchParams {
    /// Reads the parameters of the analysis engine from the config, with the analysis
    /// engine's defaults. KataGo `Setup::loadSingleParams(cfg, SETUP_FOR_ANALYSIS, ...)`
    /// followed by the analysis engine's own default `conservativePass = true`
    /// (`cpp/command/analysis.cpp` `loadParams`).
    ///
    /// # Errors
    ///
    /// A key is out of range or cannot be parsed, `numSearchThreads` is missing, or a human
    /// model parameter is given without a human model, with KataGo's message.
    pub fn load_for_analysis(cfg: &Config, has_human_model: bool) -> Result<Self, ParamsError> {
        if cfg.contains("numBots") && cfg.get_int("numBots", 1, 4096)? != 1 {
            return Err(ParamsError(
                "The config for this command cannot have numBots > 1".to_owned(),
            ));
        }
        let r = Reader {
            cfg,
            has_human_model,
        };
        let mut p = Self::default();
        r.load_limits(&mut p)?;
        r.load_exploration(&mut p)?;
        r.load_root(&mut p)?;
        r.load_misc(&mut p)?;
        r.load_human(&mut p)?;
        if !cfg.contains("conservativePass") {
            p.conservative_pass = true;
        }
        Ok(p)
    }

    /// Whether `visitCapContempt` is 0 or at least 2: a node with 1 visit has no child visits
    /// to take a distribution from.
    pub(super) fn visit_cap_is_valid(&self) -> bool {
        self.visit_cap_contempt == 0 || self.visit_cap_contempt >= 2
    }

    /// Fails if an override changes a parameter that is fixed once the engine starts. KataGo
    /// `SearchParams::failIfParamsDifferOnUnchangeableParameter`.
    ///
    /// # Errors
    ///
    /// One of the fixed parameters differs, with KataGo's message.
    pub fn check_unchangeable(&self, initial: &Self) -> Result<(), ParamsError> {
        let fail = |name: &str| {
            Err(ParamsError(format!(
                "Cannot change {name} after initialization"
            )))
        };
        if self.node_table_shards_power_of_two != initial.node_table_shards_power_of_two {
            return fail("nodeTableShardsPowerOfTwo");
        }
        if self.use_eval_cache != initial.use_eval_cache {
            return fail("useEvalCache");
        }
        if self.eval_cache_min_visits != initial.eval_cache_min_visits {
            return fail("evalCacheMinVisits");
        }
        Ok(())
    }
}

/// Reads each key if present, else gives the default, as each `cfg.contains(...)` line of
/// `Setup::loadSingleParams`.
struct Reader<'a> {
    cfg: &'a Config,
    has_human_model: bool,
}

impl Reader<'_> {
    fn f64(&self, key: &str, min: f64, max: f64, default: f64) -> Result<f64, ParamsError> {
        Ok(if self.cfg.contains(key) {
            self.cfg.get_double(key, min, max)?
        } else {
            default
        })
    }

    fn f32(&self, key: &str, min: f32, max: f32, default: f32) -> Result<f32, ParamsError> {
        Ok(if self.cfg.contains(key) {
            self.cfg.get_float(key, min, max)?
        } else {
            default
        })
    }

    fn int(&self, key: &str, min: i32, max: i32, default: i32) -> Result<i32, ParamsError> {
        Ok(if self.cfg.contains(key) {
            self.cfg.get_int(key, min, max)?
        } else {
            default
        })
    }

    fn int64(&self, key: &str, min: i64, max: i64, default: i64) -> Result<i64, ParamsError> {
        Ok(if self.cfg.contains(key) {
            self.cfg.get_int64(key, min, max)?
        } else {
            default
        })
    }

    fn bool(&self, key: &str, default: bool) -> Result<bool, ParamsError> {
        Ok(if self.cfg.contains(key) {
            self.cfg.get_bool(key)?
        } else {
            default
        })
    }

    fn enabled(&self, key: &str, default: Option<bool>) -> Result<Option<bool>, ParamsError> {
        Ok(if self.cfg.contains(key) {
            self.cfg.get_enabled(key)?
        } else {
            default
        })
    }

    /// KataGo `parsePlayer` in `setup.cpp`.
    fn player(&self, key: &str) -> Result<Option<Player>, ParamsError> {
        if !self.cfg.contains(key) {
            return Ok(None);
        }
        Player::parse(self.cfg.get_str(key)?)
            .map(Some)
            .ok_or_else(|| {
                ParamsError(format!(
                    "Could not parse player in field {key}, should be BLACK or WHITE"
                ))
            })
    }

    fn human_sl_profile(&self) -> Result<SgfMetadata, ParamsError> {
        let name = if self.cfg.contains("humanSLProfile") {
            self.cfg.get_str("humanSLProfile")?
        } else {
            ""
        };
        SgfMetadata::profile(name).map_err(|e| ParamsError(e.to_string()))
    }

    /// KataGo `throwHumanParsingError` in `Setup::loadParams`.
    fn no_human_key(&self, key: &str) -> Result<(), ParamsError> {
        if !self.has_human_model && self.cfg.contains(key) {
            return Err(ParamsError(format!(
                "Provided parameter {key} but no human model was specified (e.g -human-model b18c384nbt-humanv0.bin.gz)"
            )));
        }
        Ok(())
    }

    fn load_limits(&self, p: &mut SearchParams) -> Result<(), ParamsError> {
        let r = self;
        p.max_playouts = r.int64("maxPlayouts", 1, 1 << 50, p.max_playouts)?;
        p.max_visits = r.int64("maxVisits", 1, 1 << 50, p.max_visits)?;
        p.max_time = r.f64("maxTime", 0.0, 1.0e20, p.max_time)?;
        p.max_playouts_pondering = r.int64("maxPlayoutsPondering", 1, 1 << 50, 1 << 50)?;
        p.max_visits_pondering = r.int64("maxVisitsPondering", 1, 1 << 50, 1 << 50)?;
        p.max_time_pondering = r.f64("maxTimePondering", 0.0, 1.0e20, 1.0e20)?;
        p.lag_buffer = r.f64("lagBuffer", 0.0, 3600.0, 0.0)?;
        p.search_factor_after_one_pass = r.f64(
            "searchFactorAfterOnePass",
            0.0,
            1.0,
            p.search_factor_after_one_pass,
        )?;
        p.search_factor_after_two_pass = r.f64(
            "searchFactorAfterTwoPass",
            0.0,
            1.0,
            p.search_factor_after_two_pass,
        )?;
        p.num_threads = r.cfg.get_int("numSearchThreads", 1, 4096)?;
        p.min_playouts_per_thread = r.f64("minPlayoutsPerThread", 0.0, 1.0e20, 8.0)?;
        p.win_loss_utility_factor = r.f64("winLossUtilityFactor", 0.0, 1.0, 1.0)?;
        p.static_score_utility_factor = r.f64("staticScoreUtilityFactor", 0.0, 1.0, 0.1)?;
        p.dynamic_score_utility_factor = r.f64("dynamicScoreUtilityFactor", 0.0, 1.0, 0.3)?;
        p.no_result_utility_for_white = r.f64("noResultUtilityForWhite", -1.0, 1.0, 0.0)?;
        p.draw_equivalent_wins_for_white = r.f64("drawEquivalentWinsForWhite", 0.0, 1.0, 0.5)?;
        p.dynamic_score_center_zero_weight =
            r.f64("dynamicScoreCenterZeroWeight", 0.0, 1.0, 0.20)?;
        p.dynamic_score_center_scale = r.f64("dynamicScoreCenterScale", 0.2, 5.0, 0.75)?;
        Ok(())
    }

    fn load_exploration(&self, p: &mut SearchParams) -> Result<(), ParamsError> {
        let r = self;
        p.cpuct_exploration = r.f64("cpuctExploration", 0.0, 10.0, 1.0)?;
        p.cpuct_exploration_log = r.f64("cpuctExplorationLog", 0.0, 10.0, 0.45)?;
        p.cpuct_exploration_base = r.f64("cpuctExplorationBase", 10.0, 100000.0, 500.0)?;
        p.cpuct_utility_stdev_prior = r.f64("cpuctUtilityStdevPrior", 1e-8, 10.0, 0.40)?;
        p.cpuct_utility_stdev_prior_weight =
            r.f64("cpuctUtilityStdevPriorWeight", 0.0, 100.0, 2.0)?;
        p.cpuct_utility_stdev_scale = r.f64("cpuctUtilityStdevScale", 0.0, 1.0, 0.85)?;
        p.fpu_reduction_max = r.f64("fpuReductionMax", 0.0, 2.0, 0.2)?;
        p.fpu_loss_prop = r.f64("fpuLossProp", 0.0, 1.0, 0.0)?;
        p.fpu_parent_weight_by_visited_policy = r.bool("fpuParentWeightByVisitedPolicy", true)?;
        // The search uses one of these, but both are read, as either may be set (KataGo 1.19.0).
        p.fpu_parent_weight_by_visited_policy_pow =
            r.f64("fpuParentWeightByVisitedPolicyPow", 0.0, 5.0, 2.0)?;
        p.fpu_parent_weight = r.f64("fpuParentWeight", 0.0, 1.0, 0.0)?;
        p.policy_optimism = r.f64("policyOptimism", 0.0, 1.0, 1.0)?;
        p.value_weight_exponent = r.f64("valueWeightExponent", 0.0, 1.0, 0.25)?;
        p.use_noise_pruning = r.bool("useNoisePruning", true)?;
        p.noise_prune_utility_scale = r.f64("noisePruneUtilityScale", 0.001, 10.0, 0.15)?;
        p.noise_pruning_cap = r.f64("noisePruningCap", 0.0, 1e50, 1e50)?;
        p.use_uncertainty = r.bool("useUncertainty", true)?;
        p.uncertainty_coeff = r.f64("uncertaintyCoeff", 0.0001, 1.0, 0.25)?;
        p.uncertainty_exponent = r.f64("uncertaintyExponent", 0.0, 2.0, 1.0)?;
        p.uncertainty_max_weight = r.f64("uncertaintyMaxWeight", 1.0, 100.0, 8.0)?;
        p.use_graph_search = r.bool("useGraphSearch", true)?;
        p.graph_search_rep_bound = r.int("graphSearchRepBound", 3, 50, 11)?;
        p.graph_search_catch_up_leak_prob = r.f64("graphSearchCatchUpLeakProb", 0.0, 1.0, 0.0)?;
        Ok(())
    }

    fn load_root(&self, p: &mut SearchParams) -> Result<(), ParamsError> {
        let r = self;
        p.root_noise_enabled = r.bool("rootNoiseEnabled", false)?;
        p.root_dirichlet_noise_total_concentration = r.f64(
            "rootDirichletNoiseTotalConcentration",
            0.001,
            10000.0,
            10.83,
        )?;
        p.root_dirichlet_noise_weight = r.f64("rootDirichletNoiseWeight", 0.0, 1.0, 0.25)?;
        p.root_policy_temperature = r.f64("rootPolicyTemperature", 0.01, 100.0, 1.0)?;
        p.root_policy_temperature_early = r.f64(
            "rootPolicyTemperatureEarly",
            0.01,
            100.0,
            p.root_policy_temperature,
        )?;
        p.root_fpu_reduction_max = r.f64(
            "rootFpuReductionMax",
            0.0,
            2.0,
            if p.root_noise_enabled { 0.0 } else { 0.1 },
        )?;
        p.root_fpu_loss_prop = r.f64("rootFpuLossProp", 0.0, 1.0, p.fpu_loss_prop)?;
        p.root_num_symmetries_to_sample =
            r.int("rootNumSymmetriesToSample", 1, NUM_SYMMETRIES, 1)?;
        p.root_symmetry_pruning = r.bool("rootSymmetryPruning", true)?;
        p.root_desired_per_child_visits_coeff =
            r.f64("rootDesiredPerChildVisitsCoeff", 0.0, 100.0, 0.0)?;
        p.root_policy_optimism =
            r.f64("rootPolicyOptimism", 0.0, 1.0, p.policy_optimism.min(0.2))?;
        p.chosen_move_temperature = r.f64("chosenMoveTemperature", 0.0, 5.0, 0.1)?;
        p.chosen_move_temperature_early = r.f64("chosenMoveTemperatureEarly", 0.0, 5.0, 0.5)?;
        p.chosen_move_temperature_halflife =
            r.f64("chosenMoveTemperatureHalflife", 0.1, 100000.0, 19.0)?;
        p.chosen_move_temperature_only_below_prob =
            r.f64("chosenMoveTemperatureOnlyBelowProb", 0.0, 1.0, 1.0)?;
        p.chosen_move_subtract = r.f64("chosenMoveSubtract", 0.0, 1.0e10, 0.0)?;
        p.chosen_move_prune = r.f64("chosenMovePrune", 0.0, 1.0e10, 1.0)?;
        p.use_lcb_for_selection = r.bool("useLcbForSelection", true)?;
        p.lcb_stdevs = r.f64("lcbStdevs", 1.0, 12.0, 5.0)?;
        p.min_visit_prop_for_lcb = r.f64("minVisitPropForLCB", 0.0, 1.0, 0.15)?;
        p.use_non_buggy_lcb = r.bool("useNonBuggyLcb", true)?;
        p.root_ending_bonus_points = r.f64("rootEndingBonusPoints", -1.0, 1.0, 0.5)?;
        p.root_prune_useless_moves = r.bool("rootPruneUselessMoves", true)?;
        Ok(())
    }

    fn load_misc(&self, p: &mut SearchParams) -> Result<(), ParamsError> {
        let r = self;
        p.conservative_pass = r.bool("conservativePass", false)?;
        p.fill_dame_before_pass = r.bool("fillDameBeforePass", false)?;
        p.always_compute_pass_alive_under_suicide_rules =
            r.enabled("alwaysComputePassAliveUnderSuicideRules", None)?;
        p.exclude_territory_adjacent_to_atari =
            r.enabled("excludeTerritoryAdjacentToAtari", None)?;
        p.wide_root_noise = r.f64("wideRootNoise", 0.0, 5.0, DEFAULT_ANALYSIS_WIDE_ROOT_NOISE)?;
        p.enable_passing_hacks = r.bool("enablePassingHacks", true)?;
        p.enable_more_passing_hacks = r.bool("enableMorePassingHacks", true)?;
        p.playout_doubling_advantage = r.f64("playoutDoublingAdvantage", -3.0, 3.0, 0.0)?;
        p.playout_doubling_advantage_pla = r.player("playoutDoublingAdvantagePla")?;
        p.visit_cap_contempt = r.int64("visitCapContempt", 0, MAX_VISIT_CAP_CONTEMPT, 0)?;
        if !p.visit_cap_is_valid() {
            return Err(ParamsError(INVALID_VISIT_CAP.to_owned()));
        }
        p.visit_cap_contempt_pla = r.player("visitCapContemptPla")?;
        p.avoid_repeated_pattern_utility = r.f64("avoidRepeatedPatternUtility", -3.0, 3.0, 0.0)?;
        p.nn_policy_temperature = r.f32("nnPolicyTemperature", 0.01, 5.0, 1.0)?;
        p.anti_mirror = r.bool("antiMirror", false)?;
        p.ignore_pre_root_history = r.bool(
            "ignorePreRootHistory",
            DEFAULT_ANALYSIS_IGNORE_PRE_ROOT_HISTORY,
        )?;
        p.ignore_all_history = r.bool("ignoreAllHistory", false)?;
        p.subtree_value_bias_factor = r.f64("subtreeValueBiasFactor", 0.0, 1.0, 0.45)?;
        p.subtree_value_bias_free_prop = r.f64("subtreeValueBiasFreeProp", 0.0, 1.0, 0.8)?;
        p.subtree_value_bias_weight_exponent =
            r.f64("subtreeValueBiasWeightExponent", 0.0, 1.0, 0.85)?;
        p.use_eval_cache = r.bool("useEvalCache", false)?;
        p.eval_cache_min_visits = r.int64("evalCacheMinVisits", 1, 1 << 50, 100)?;
        p.node_table_shards_power_of_two = r.int("nodeTableShardsPowerOfTwo", 8, 24, 16)?;
        p.num_virtual_losses_per_thread = r.f64("numVirtualLossesPerThread", 0.01, 1000.0, 1.0)?;
        p.tree_reuse_carry_over_time_factor =
            r.f64("treeReuseCarryOverTimeFactor", 0.0, 1.0, 0.0)?;
        p.overallocate_time_factor = r.f64("overallocateTimeFactor", 0.01, 100.0, 1.0)?;
        p.midgame_time_factor = r.f64("midgameTimeFactor", 0.01, 100.0, 1.0)?;
        p.midgame_turn_peak_time = r.f64("midgameTurnPeakTime", 0.0, 1000.0, 130.0)?;
        p.endgame_turn_time_decay = r.f64("endgameTurnTimeDecay", 0.0, 1000.0, 100.0)?;
        p.obvious_moves_time_factor = r.f64("obviousMovesTimeFactor", 0.01, 1.0, 1.0)?;
        p.obvious_moves_policy_entropy_tolerance =
            r.f64("obviousMovesPolicyEntropyTolerance", 0.001, 2.0, 0.30)?;
        p.obvious_moves_policy_surprise_tolerance =
            r.f64("obviousMovesPolicySurpriseTolerance", 0.001, 2.0, 0.15)?;
        p.futile_visits_threshold = r.f64("futileVisitsThreshold", 0.01, 1.0, 0.0)?;
        Ok(())
    }

    fn load_human(&self, p: &mut SearchParams) -> Result<(), ParamsError> {
        let r = self;
        p.human_sl_profile = r.human_sl_profile()?;
        r.no_human_key("humanSLCpuctExploration")?;
        p.human_sl_cpuct_exploration = r.f64("humanSLCpuctExploration", 0.0, 1000.0, 1.0)?;
        r.no_human_key("humanSLCpuctPermanent")?;
        p.human_sl_cpuct_permanent = r.f64("humanSLCpuctPermanent", 0.0, 1000.0, 0.0)?;
        r.no_human_key("humanSLRootExploreProbWeightless")?;
        p.human_sl_root_explore_prob_weightless =
            r.f64("humanSLRootExploreProbWeightless", 0.0, 1.0, 0.0)?;
        r.no_human_key("humanSLRootExploreProbWeightful")?;
        p.human_sl_root_explore_prob_weightful =
            r.f64("humanSLRootExploreProbWeightful", 0.0, 1.0, 0.0)?;
        r.no_human_key("humanSLPlaExploreProbWeightless")?;
        p.human_sl_pla_explore_prob_weightless =
            r.f64("humanSLPlaExploreProbWeightless", 0.0, 1.0, 0.0)?;
        r.no_human_key("humanSLPlaExploreProbWeightful")?;
        p.human_sl_pla_explore_prob_weightful =
            r.f64("humanSLPlaExploreProbWeightful", 0.0, 1.0, 0.0)?;
        r.no_human_key("humanSLOppExploreProbWeightless")?;
        p.human_sl_opp_explore_prob_weightless =
            r.f64("humanSLOppExploreProbWeightless", 0.0, 1.0, 0.0)?;
        r.no_human_key("humanSLOppExploreProbWeightful")?;
        p.human_sl_opp_explore_prob_weightful =
            r.f64("humanSLOppExploreProbWeightful", 0.0, 1.0, 0.0)?;
        r.no_human_key("humanSLChosenMoveProp")?;
        p.human_sl_chosen_move_prop = r.f64("humanSLChosenMoveProp", 0.0, 1.0, 0.0)?;
        r.no_human_key("humanSLChosenMoveIgnorePass")?;
        p.human_sl_chosen_move_ignore_pass = r.bool("humanSLChosenMoveIgnorePass", false)?;
        r.no_human_key("humanSLChosenMovePiklLambda")?;
        p.human_sl_chosen_move_pikl_lambda = r.f64(
            "humanSLChosenMovePiklLambda",
            0.0,
            1000000000.0,
            1000000000.0,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load(text: &str, human: bool) -> Result<SearchParams, ParamsError> {
        SearchParams::load_for_analysis(&Config::parse_str(text).unwrap(), human)
    }

    #[test]
    fn analysis_defaults_follow_setup_cpp() {
        let p = load("numSearchThreads = 2\n", false).unwrap();
        assert_eq!(p.num_threads, 2);
        assert_eq!(p.max_visits, 1 << 50);
        assert!((p.static_score_utility_factor - 0.1).abs() < 1e-15);
        assert!((p.dynamic_score_utility_factor - 0.3).abs() < 1e-15);
        assert!((p.dynamic_score_center_scale - 0.75).abs() < 1e-15);
        assert!((p.root_policy_optimism - 0.2).abs() < 1e-15);
        assert!((p.root_fpu_reduction_max - 0.1).abs() < 1e-15);
        assert!((p.wide_root_noise - 0.04).abs() < 1e-15);
        assert!(p.use_uncertainty && p.use_graph_search && p.enable_passing_hacks);
        assert!(p.conservative_pass && p.ignore_pre_root_history);
        assert!(!p.human_sl_profile.initialized);
    }

    #[test]
    fn dependent_defaults_follow_other_keys() {
        let p = load(
            "numSearchThreads = 1\nrootPolicyTemperature = 1.5\npolicyOptimism = 0.1\nrootNoiseEnabled = true\nconservativePass = false\n",
            false,
        )
        .unwrap();
        assert!((p.root_policy_temperature_early - 1.5).abs() < 1e-15);
        assert!((p.root_policy_optimism - 0.1).abs() < 1e-15);
        assert!(p.root_fpu_reduction_max.abs() < 1e-15);
        assert!(!p.conservative_pass);
    }

    #[test]
    fn both_weights_of_the_parent_are_read() {
        for by_visited in ["true", "false"] {
            let p = load(
                &format!(
                    "numSearchThreads = 1\nfpuParentWeightByVisitedPolicy = {by_visited}\nfpuParentWeightByVisitedPolicyPow = 3\nfpuParentWeight = 0.5\n"
                ),
                false,
            )
            .unwrap();
            assert!((p.fpu_parent_weight_by_visited_policy_pow - 3.0).abs() < 1e-15);
            assert!((p.fpu_parent_weight - 0.5).abs() < 1e-15);
        }
    }

    #[test]
    fn errors_use_katago_messages() {
        let e = load("", false).unwrap_err();
        assert!(
            e.0.starts_with("Could not find key 'numSearchThreads'"),
            "{e}"
        );
        let e = load("numSearchThreads = 1\ncpuctExploration = 11\n", false).unwrap_err();
        assert!(
            e.0.starts_with("Key 'cpuctExploration' must be in the range 0 to 10"),
            "{e}"
        );
        let e = load("numSearchThreads = 1\nhumanSLChosenMoveProp = 0.5\n", false).unwrap_err();
        assert!(
            e.0.starts_with("Provided parameter humanSLChosenMoveProp but no human model"),
            "{e}"
        );
        assert!(load("numSearchThreads = 1\nhumanSLChosenMoveProp = 0.5\n", true).is_ok());
        let e = load(
            "numSearchThreads = 1\nplayoutDoublingAdvantagePla = x\n",
            false,
        )
        .unwrap_err();
        assert_eq!(
            e.0,
            "Could not parse player in field playoutDoublingAdvantagePla, should be BLACK or WHITE"
        );
        let e = load("numSearchThreads = 1\nvisitCapContempt = 1\n", false).unwrap_err();
        assert_eq!(e.0, "visitCapContempt must be 0 or at least 2");
        let e = load("numSearchThreads = 1\nvisitCapContempt = -1\n", false).unwrap_err();
        assert!(
            e.0.starts_with("Key 'visitCapContempt' must be in the range 0 to 1125899906842624"),
            "{e}"
        );
        let e = load("numSearchThreads = 1\nhumanSLProfile = rank_99k\n", false).unwrap_err();
        assert!(e.0.contains("rank_99k"), "{e}");
    }

    #[test]
    fn visit_cap_is_read() {
        let p = load("numSearchThreads = 1\n", false).unwrap();
        assert_eq!((p.visit_cap_contempt, p.visit_cap_contempt_pla), (0, None));
        let p = load(
            "numSearchThreads = 1\nvisitCapContempt = 2\nvisitCapContemptPla = W\n",
            false,
        )
        .unwrap();
        assert_eq!(
            (p.visit_cap_contempt, p.visit_cap_contempt_pla),
            (2, Some(Player::White))
        );
    }

    #[test]
    fn fixed_parameters_cannot_change() {
        let a = load("numSearchThreads = 1\n", false).unwrap();
        let b = load("numSearchThreads = 1\nuseEvalCache = true\n", false).unwrap();
        assert!(a.check_unchangeable(&a).is_ok());
        assert_eq!(
            b.check_unchangeable(&a).unwrap_err().0,
            "Cannot change useEvalCache after initialization"
        );
    }
}
