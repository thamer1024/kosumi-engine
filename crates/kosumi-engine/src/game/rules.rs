//! Rule sets. KataGo 1.19.0 `cpp/game/rules.h` and `rules.cpp`.

use std::fmt;

use serde_json::{Map, Value, json};

use crate::core::hash::Hash128;

/// The ko rule. KataGo `Rules::KO_*`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KoRule {
    /// Only simple ko is forbidden.
    Simple,
    /// Positional superko.
    Positional,
    /// Situational superko.
    Situational,
    /// Spight's ko rule.
    Spight,
}

/// The scoring rule. KataGo `Rules::SCORING_*`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScoringRule {
    /// Area scoring.
    Area,
    /// Territory scoring.
    Territory,
}

/// Which groups pay a tax. KataGo `Rules::TAX_*`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TaxRule {
    /// No tax.
    None,
    /// Points in seki do not count.
    Seki,
    /// Two points per independently alive group.
    All,
}

/// White's compensation for handicap stones. KataGo `Rules::WHB_*`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WhiteHandicapBonusRule {
    /// None.
    Zero,
    /// One point per handicap stone.
    N,
    /// One point per handicap stone after the first.
    NMinusOne,
}

impl KoRule {
    /// The index used by KataGo's constants and hash tables.
    pub const fn index(self) -> usize {
        self as usize
    }

    /// KataGo `Rules::writeKoRule`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Simple => "SIMPLE",
            Self::Positional => "POSITIONAL",
            Self::Situational => "SITUATIONAL",
            Self::Spight => "SPIGHT",
        }
    }

    /// KataGo `Rules::parseKoRule`.
    pub fn parse(s: &str) -> Result<Self, RulesError> {
        match s {
            "SIMPLE" => Ok(Self::Simple),
            "POSITIONAL" => Ok(Self::Positional),
            "SITUATIONAL" => Ok(Self::Situational),
            "SPIGHT" => Ok(Self::Spight),
            _ => Err(RulesError(format!(
                "Rules::parseKoRule: Invalid ko rule: {s}"
            ))),
        }
    }
}

impl ScoringRule {
    /// The index used by KataGo's constants and hash tables.
    pub const fn index(self) -> usize {
        self as usize
    }

    /// KataGo `Rules::writeScoringRule`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Area => "AREA",
            Self::Territory => "TERRITORY",
        }
    }

    /// KataGo `Rules::parseScoringRule`.
    pub fn parse(s: &str) -> Result<Self, RulesError> {
        match s {
            "AREA" => Ok(Self::Area),
            "TERRITORY" => Ok(Self::Territory),
            _ => Err(RulesError(format!(
                "Rules::parseScoringRule: Invalid scoring rule: {s}"
            ))),
        }
    }
}

impl TaxRule {
    /// The index used by KataGo's constants and hash tables.
    pub const fn index(self) -> usize {
        self as usize
    }

    /// KataGo `Rules::writeTaxRule`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "NONE",
            Self::Seki => "SEKI",
            Self::All => "ALL",
        }
    }

    /// KataGo `Rules::parseTaxRule`.
    pub fn parse(s: &str) -> Result<Self, RulesError> {
        match s {
            "NONE" => Ok(Self::None),
            "SEKI" => Ok(Self::Seki),
            "ALL" => Ok(Self::All),
            _ => Err(RulesError(format!(
                "Rules::parseTaxRule: Invalid tax rule: {s}"
            ))),
        }
    }
}

impl WhiteHandicapBonusRule {
    /// KataGo `Rules::writeWhiteHandicapBonusRule`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Zero => "0",
            Self::N => "N",
            Self::NMinusOne => "N-1",
        }
    }

    /// KataGo `Rules::parseWhiteHandicapBonusRule`.
    pub fn parse(s: &str) -> Result<Self, RulesError> {
        match s {
            "0" => Ok(Self::Zero),
            "N" => Ok(Self::N),
            "N-1" => Ok(Self::NMinusOne),
            _ => Err(RulesError(format!(
                "Rules::parseWhiteHandicapBonusRule: Invalid whiteHandicapBonus rule: {s}"
            ))),
        }
    }
}

/// A rules text that could not be parsed. The message is KataGo's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RulesError(pub String);

impl fmt::Display for RulesError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for RulesError {}

/// A full rule set with komi. KataGo `Rules`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rules {
    /// The ko rule.
    pub ko_rule: KoRule,
    /// The scoring rule.
    pub scoring_rule: ScoringRule,
    /// The tax rule.
    pub tax_rule: TaxRule,
    /// Whether suicide of more than one stone is legal.
    pub multi_stone_suicide_legal: bool,
    /// Whether the first pass takes a half-point button.
    pub has_button: bool,
    /// White's compensation for handicap stones.
    pub white_handicap_bonus_rule: WhiteHandicapBonusRule,
    /// Whether passing without capturing dead stones is fine (informational).
    pub friendly_pass_ok: bool,
    /// Komi, as a 32-bit float as in KataGo.
    pub komi: f32,
}

/// Smallest komi users may give. KataGo `Rules::MIN_USER_KOMI`.
pub const MIN_USER_KOMI: f32 = -400.0;
/// Largest komi users may give. KataGo `Rules::MAX_USER_KOMI`.
pub const MAX_USER_KOMI: f32 = 400.0;

/// KataGo `Rules::ZOBRIST_KO_RULE_HASH`.
pub const ZOBRIST_KO_RULE_HASH: [Hash128; 4] = [
    Hash128::new(0x3cc7_e0bf_8468_20f6, 0x1fb7_fbde_5fc6_ba4e),
    Hash128::new(0xcc18_f5d4_7188_554a, 0x3a63_152c_23e4_128d),
    Hash128::new(0x3bc5_5e42_b23b_35bf, 0xc75f_a1e6_1562_1dcd),
    Hash128::new(0x5b20_96e4_8241_d21b, 0x23cc_18d4_e85c_d67f),
];
/// KataGo `Rules::ZOBRIST_SCORING_RULE_HASH`, mixed with the tax hashes as KataGo does.
pub const ZOBRIST_SCORING_RULE_HASH: [Hash128; 2] = [
    Hash128::new(
        0x8b3e_d759_8f90_1494 ^ 0x72ee_ccc7_2c82_a5e7,
        0x1dfd_47ac_77bc_e5f8 ^ 0x0d12_65e4_1362_3e2b,
    ),
    Hash128::new(
        0x3813_45dc_357e_c982 ^ 0x125b_fe48_a410_42d5,
        0x03ba_55c0_2602_6b56 ^ 0x0618_66b5_f2b9_8a79,
    ),
];
/// KataGo `Rules::ZOBRIST_TAX_RULE_HASH`.
pub const ZOBRIST_TAX_RULE_HASH: [Hash128; 3] = [
    Hash128::new(0x72ee_ccc7_2c82_a5e7, 0x0d12_65e4_1362_3e2b),
    Hash128::new(0x125b_fe48_a410_42d5, 0x0618_66b5_f2b9_8a79),
    Hash128::new(0xa384_ece9_d8ee_713c, 0xfdc9_f3b5_d1f3_732b),
];
/// KataGo `Rules::ZOBRIST_MULTI_STONE_SUICIDE_HASH`.
pub const ZOBRIST_MULTI_STONE_SUICIDE_HASH: Hash128 =
    Hash128::new(0xf9b4_75b3_bbf3_5e37, 0xefa1_9d8b_1e5b_3e5a);
/// KataGo `Rules::ZOBRIST_BUTTON_HASH`.
pub const ZOBRIST_BUTTON_HASH: Hash128 = Hash128::new(0xb8b9_14c9_234e_ce84, 0x3d75_9cdd_ebe2_9c14);
/// KataGo `Rules::ZOBRIST_FRIENDLY_PASS_OK_HASH`.
pub const ZOBRIST_FRIENDLY_PASS_OK_HASH: Hash128 =
    Hash128::new(0x0113_6559_98ef_0a25, 0x99c9_d04e_cd96_4874);
/// KataGo `Rules::ZOBRIST_PASS_ALIVE_UNDER_SUICIDE_HASH`.
pub const ZOBRIST_PASS_ALIVE_UNDER_SUICIDE_HASH: Hash128 =
    Hash128::new(0x3094_0188_6113_4017, 0x7063_30a2_93e2_66aa);
/// KataGo `Rules::ZOBRIST_EXCLUDE_TERRITORY_ADJ_ATARI_HASH`.
pub const ZOBRIST_EXCLUDE_TERRITORY_ADJ_ATARI_HASH: Hash128 =
    Hash128::new(0x0275_5c10_1299_03ce, 0x786b_b096_ee2f_483d);

impl Default for Rules {
    /// KataGo `Rules::Rules()`: the Tromp-Taylor-like defaults.
    fn default() -> Self {
        Self::tromp_taylorish()
    }
}

/// KataGo `operator<<(ostream&, const Rules&)`, such as `koPOSITIONALscoreAREAtaxNONEsui1komi7.5`.
/// Komi is printed as C++ prints a float, which for the half-integers that rules hold is the
/// same as Rust's `Display`.
impl fmt::Display for Rules {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ko{}score{}tax{}sui{}",
            self.ko_rule.name(),
            self.scoring_rule.name(),
            self.tax_rule.name(),
            u8::from(self.multi_stone_suicide_legal)
        )?;
        if self.has_button {
            f.write_str("button1")?;
        }
        if self.white_handicap_bonus_rule != WhiteHandicapBonusRule::Zero {
            write!(f, "whb{}", self.white_handicap_bonus_rule.name())?;
        }
        if self.friendly_pass_ok {
            f.write_str("fpok1")?;
        }
        write!(f, "komi{}", self.komi)
    }
}

impl Rules {
    /// The nearest rules a model of `model_version` was trained for, and whether they are
    /// these rules. KataGo 1.18.1 `cpp/neuralnet/desc.cpp` `ModelDesc::getSupportedRules`.
    #[must_use]
    pub fn supported_by_model_version(&self, model_version: i32) -> (Self, bool) {
        let mut rules = *self;
        let mut supported = true;
        if model_version <= 6 {
            if matches!(rules.ko_rule, KoRule::Simple | KoRule::Spight) {
                rules.ko_rule = KoRule::Situational;
                supported = false;
            }
            if rules.scoring_rule == ScoringRule::Territory {
                rules.scoring_rule = ScoringRule::Area;
                supported = false;
            }
            if rules.tax_rule != TaxRule::None {
                rules.tax_rule = TaxRule::None;
                supported = false;
            }
            if rules.has_button {
                rules.has_button = false;
                supported = false;
            }
        } else {
            if rules.ko_rule == KoRule::Spight {
                rules.ko_rule = KoRule::Situational;
                supported = false;
            }
            if rules.has_button && rules.scoring_rule != ScoringRule::Area {
                rules.has_button = false;
                supported = false;
            }
        }
        (rules, supported)
    }

    /// KataGo `Rules::getTrompTaylorish`.
    pub const fn tromp_taylorish() -> Self {
        Self {
            ko_rule: KoRule::Positional,
            scoring_rule: ScoringRule::Area,
            tax_rule: TaxRule::None,
            multi_stone_suicide_legal: true,
            has_button: false,
            white_handicap_bonus_rule: WhiteHandicapBonusRule::Zero,
            friendly_pass_ok: false,
            komi: 7.5,
        }
    }

    /// KataGo `Rules::getSimpleTerritory`.
    pub const fn simple_territory() -> Self {
        Self {
            ko_rule: KoRule::Simple,
            scoring_rule: ScoringRule::Territory,
            tax_rule: TaxRule::Seki,
            multi_stone_suicide_legal: false,
            has_button: false,
            white_handicap_bonus_rule: WhiteHandicapBonusRule::Zero,
            friendly_pass_ok: false,
            komi: 7.5,
        }
    }

    /// KataGo `Rules::equalsIgnoringKomi`.
    pub fn equals_ignoring_komi(&self, other: &Self) -> bool {
        Self { komi: 0.0, ..*self }
            == Self {
                komi: 0.0,
                ..*other
            }
    }

    /// Whether the score is always an integer. KataGo `Rules::gameResultWillBeInteger`.
    pub fn game_result_will_be_integer(&self) -> bool {
        let komi_is_integer = (self.komi as i32) as f32 == self.komi;
        komi_is_integer != self.has_button
    }

    /// KataGo `Rules::komiIsIntOrHalfInt`.
    pub fn komi_is_int_or_half_int(komi: f32) -> bool {
        komi.is_finite() && komi * 2.0 == ((komi * 2.0) as i32) as f32
    }

    /// Parses a rules name, a JSON object, or KataGo's short internal form.
    /// KataGo `Rules::parseRules`.
    pub fn parse(s: &str) -> Result<Self, RulesError> {
        parse_rules_helper(s, true)
    }

    /// Parses rules that must not contain komi, then sets the komi.
    /// KataGo `Rules::parseRulesWithoutKomi`.
    pub fn parse_without_komi(s: &str, komi: f32) -> Result<Self, RulesError> {
        Ok(Self {
            komi,
            ..parse_rules_helper(s, false)?
        })
    }

    /// The rules as JSON. KataGo `Rules::toJsonHelper`.
    pub fn to_json(&self, omit_komi: bool, omit_defaults: bool) -> Value {
        let mut m = Map::new();
        m.insert("ko".into(), json!(self.ko_rule.name()));
        m.insert("scoring".into(), json!(self.scoring_rule.name()));
        m.insert("tax".into(), json!(self.tax_rule.name()));
        m.insert("suicide".into(), json!(self.multi_stone_suicide_legal));
        if !omit_defaults || self.has_button {
            m.insert("hasButton".into(), json!(self.has_button));
        }
        if !omit_defaults || self.white_handicap_bonus_rule != WhiteHandicapBonusRule::Zero {
            m.insert(
                "whiteHandicapBonus".into(),
                json!(self.white_handicap_bonus_rule.name()),
            );
        }
        if !omit_defaults || self.friendly_pass_ok {
            m.insert("friendlyPassOk".into(), json!(self.friendly_pass_ok));
        }
        if !omit_komi {
            m.insert("komi".into(), json!(self.komi));
        }
        Value::Object(m)
    }
}

/// A named rule set: KataGo's list in `parseRulesHelper`.
fn named_rules(lowercased: &str) -> Option<Rules> {
    use KoRule as K;
    use ScoringRule as S;
    use TaxRule as T;
    use WhiteHandicapBonusRule as W;
    let make = |scoring, ko, tax, suicide, button, whb, fpok, komi| Rules {
        ko_rule: ko,
        scoring_rule: scoring,
        tax_rule: tax,
        multi_stone_suicide_legal: suicide,
        has_button: button,
        white_handicap_bonus_rule: whb,
        friendly_pass_ok: fpok,
        komi,
    };
    let rules = match lowercased {
        "japanese" | "korean" => make(
            S::Territory,
            K::Simple,
            T::Seki,
            false,
            false,
            W::Zero,
            false,
            6.5,
        ),
        "chinese" => make(S::Area, K::Simple, T::None, false, false, W::N, true, 7.5),
        "chineseogs" | "chinese_ogs" | "chinese-ogs" | "chinesekgs" | "chinese_kgs"
        | "chinese-kgs" => make(
            S::Area,
            K::Positional,
            T::None,
            false,
            false,
            W::N,
            true,
            7.5,
        ),
        "ancientarea" | "ancient-area" | "ancient_area" | "ancient area" | "stonescoring"
        | "stone-scoring" | "stone_scoring" | "stone scoring" => {
            make(S::Area, K::Simple, T::All, false, false, W::Zero, true, 7.5)
        }
        "ancientterritory" | "ancient-territory" | "ancient_territory" | "ancient territory" => {
            make(
                S::Territory,
                K::Simple,
                T::All,
                false,
                false,
                W::Zero,
                false,
                6.5,
            )
        }
        "agabutton" | "aga-button" | "aga_button" | "aga button" => make(
            S::Area,
            K::Situational,
            T::None,
            false,
            true,
            W::NMinusOne,
            true,
            7.0,
        ),
        "aga" | "bga" | "french" => make(
            S::Area,
            K::Situational,
            T::None,
            false,
            false,
            W::NMinusOne,
            true,
            7.5,
        ),
        "nz" | "newzealand" | "new zealand" | "new-zealand" | "new_zealand" => make(
            S::Area,
            K::Situational,
            T::None,
            true,
            false,
            W::Zero,
            true,
            7.0,
        ),
        "tromp-taylor" | "tromp_taylor" | "tromp taylor" | "tromptaylor" => make(
            S::Area,
            K::Positional,
            T::None,
            true,
            false,
            W::Zero,
            false,
            7.5,
        ),
        "goe" | "ing" => make(
            S::Area,
            K::Positional,
            T::None,
            true,
            false,
            W::Zero,
            true,
            7.5,
        ),
        _ => return None,
    };
    Some(rules)
}

/// The defaults KataGo applies when tax or komi were not given.
fn apply_unspecified_defaults(rules: &mut Rules, tax_specified: bool, komi_specified: bool) {
    if !tax_specified {
        rules.tax_rule = if rules.scoring_rule == ScoringRule::Territory {
            TaxRule::Seki
        } else {
            TaxRule::None
        };
    }
    if !komi_specified {
        if rules.scoring_rule == ScoringRule::Territory {
            rules.komi = 6.5;
        } else if rules.has_button {
            rules.komi = 7.0;
        }
    }
}

/// KataGo 1.19.0 `cpp/game/rules.cpp` `parseRulesHelper`.
fn parse_rules_helper(s_orig: &str, allow_komi: bool) -> Result<Rules, RulesError> {
    let lowercased = crate::config::trim(s_orig).to_ascii_lowercase();
    if let Some(rules) = named_rules(&lowercased) {
        return Ok(rules);
    }
    if s_orig.starts_with('{') {
        return parse_json_rules(s_orig, allow_komi);
    }
    parse_short_rules(s_orig, allow_komi)
}

/// The JSON form. KataGo reads the keys in sorted order (nlohmann::json objects are sorted).
fn parse_json_rules(s_orig: &str, allow_komi: bool) -> Result<Rules, RulesError> {
    let could_not = || RulesError(format!("Could not parse rules: {s_orig}"));
    let input: Value = serde_json::from_str(s_orig).map_err(|_| could_not())?;
    let Value::Object(input) = input else {
        // KataGo iterates over a non-object without keys, keeping the defaults.
        let mut rules = Rules::tromp_taylorish();
        apply_unspecified_defaults(&mut rules, false, false);
        return Ok(rules);
    };
    let mut rules = Rules::tromp_taylorish();
    let mut komi_specified = false;
    let mut tax_specified = false;
    let as_str = |v: &Value| v.as_str().map(str::to_owned).ok_or_else(could_not);
    let as_bool = |v: &Value| v.as_bool().ok_or_else(could_not);
    for (key, value) in &input {
        match key.as_str() {
            "ko" => rules.ko_rule = KoRule::parse(&as_str(value)?)?,
            "score" | "scoring" => rules.scoring_rule = ScoringRule::parse(&as_str(value)?)?,
            "tax" => {
                rules.tax_rule = TaxRule::parse(&as_str(value)?)?;
                tax_specified = true;
            }
            "suicide" => rules.multi_stone_suicide_legal = as_bool(value)?,
            "hasButton" => rules.has_button = as_bool(value)?,
            "whiteHandicapBonus" => {
                rules.white_handicap_bonus_rule = WhiteHandicapBonusRule::parse(&as_str(value)?)?;
            }
            "friendlyPassOk" => rules.friendly_pass_ok = as_bool(value)?,
            "komi" if allow_komi => {
                // nlohmann::json `get<float>` also converts booleans.
                let komi = match value {
                    Value::Number(n) => n.as_f64().ok_or_else(could_not)? as f32,
                    Value::Bool(b) => f32::from(u8::from(*b)),
                    _ => return Err(could_not()),
                };
                rules.komi = komi;
                komi_specified = true;
                if !(MIN_USER_KOMI..=MAX_USER_KOMI).contains(&komi)
                    || !Rules::komi_is_int_or_half_int(komi)
                {
                    return Err(RulesError(
                        "Komi value is not a half-integer or is too extreme".into(),
                    ));
                }
            }
            _ => return Err(RulesError(format!("Unknown rules option: {key}"))),
        }
    }
    apply_unspecified_defaults(&mut rules, tax_specified, komi_specified);
    Ok(rules)
}

/// KataGo's legacy short form such as `koSIMPLEscoreAREAtaxNONEsui1komi7.5`.
fn parse_short_rules(s_orig: &str, allow_komi: bool) -> Result<Rules, RulesError> {
    let could_not = || RulesError(format!("Could not parse rules: {s_orig}"));
    let mut s = crate::config::trim(s_orig);
    if s.is_empty() {
        return Err(could_not());
    }
    let mut rules = Rules::tromp_taylorish();
    let mut komi_specified = false;
    let mut tax_specified = false;
    // KataGo `startsWithAndStrip`: strips the prefix if present, and trims either way.
    let strip = |s: &mut &str, prefix: &str| {
        let matched = s.starts_with(prefix);
        if matched {
            *s = &s[prefix.len()..];
        }
        *s = crate::config::trim(s);
        matched
    };
    while !s.is_empty() {
        if strip(&mut s, "komi") {
            if !allow_komi {
                return Err(could_not());
            }
            let end = s
                .find(|c: char| c.is_ascii_alphabetic() || " \t\r\n\u{b}\u{c}".contains(c))
                .unwrap_or(s.len());
            let komi: f32 = parse_float(&s[..end]).ok_or_else(could_not)?;
            if !(MIN_USER_KOMI..=MAX_USER_KOMI).contains(&komi)
                || !Rules::komi_is_int_or_half_int(komi)
            {
                return Err(RulesError(format!(
                    "Komi value is not a half-integer or is too extreme in rules: {s_orig}"
                )));
            }
            rules.komi = komi;
            komi_specified = true;
            s = crate::config::trim(&s[end..]);
        } else if strip(&mut s, "ko") {
            rules.ko_rule = if strip(&mut s, "SIMPLE") {
                KoRule::Simple
            } else if strip(&mut s, "POSITIONAL") {
                KoRule::Positional
            } else if strip(&mut s, "SITUATIONAL") {
                KoRule::Situational
            } else if strip(&mut s, "SPIGHT") {
                KoRule::Spight
            } else {
                return Err(could_not());
            };
        } else if strip(&mut s, "scoring") || strip(&mut s, "score") {
            rules.scoring_rule = if strip(&mut s, "AREA") {
                ScoringRule::Area
            } else if strip(&mut s, "TERRITORY") {
                ScoringRule::Territory
            } else {
                return Err(could_not());
            };
        } else if strip(&mut s, "tax") {
            rules.tax_rule = if strip(&mut s, "NONE") {
                TaxRule::None
            } else if strip(&mut s, "SEKI") {
                TaxRule::Seki
            } else if strip(&mut s, "ALL") {
                TaxRule::All
            } else {
                return Err(could_not());
            };
            tax_specified = true;
        } else if strip(&mut s, "sui") {
            rules.multi_stone_suicide_legal = parse_01(&mut s, &strip).ok_or_else(could_not)?;
        } else if strip(&mut s, "button") {
            rules.has_button = parse_01(&mut s, &strip).ok_or_else(could_not)?;
        } else if strip(&mut s, "whb") {
            rules.white_handicap_bonus_rule = if strip(&mut s, "0") {
                WhiteHandicapBonusRule::Zero
            } else if strip(&mut s, "N-1") {
                WhiteHandicapBonusRule::NMinusOne
            } else if strip(&mut s, "N") {
                WhiteHandicapBonusRule::N
            } else {
                return Err(could_not());
            };
        } else if strip(&mut s, "fpok") {
            rules.friendly_pass_ok = parse_01(&mut s, &strip).ok_or_else(could_not)?;
        } else {
            return Err(could_not());
        }
    }
    apply_unspecified_defaults(&mut rules, tax_specified, komi_specified);
    Ok(rules)
}

fn parse_01(s: &mut &str, strip: &impl Fn(&mut &str, &str) -> bool) -> Option<bool> {
    if strip(s, "1") {
        Some(true)
    } else if strip(s, "0") {
        Some(false)
    } else {
        None
    }
}

/// KataGo `Global::tryStringToFloat` (`istringstream >> float` that must use the whole text).
fn parse_float(s: &str) -> Option<f32> {
    let s = crate::config::trim(s);
    if s.is_empty() || s.contains(|c: char| c.is_ascii_alphabetic() && c != 'e' && c != 'E') {
        return None;
    }
    s.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn named_rules_match_katago() {
        let j = Rules::parse("Japanese").unwrap();
        assert_eq!(j.scoring_rule, ScoringRule::Territory);
        assert_eq!(j.tax_rule, TaxRule::Seki);
        assert!((j.komi - 6.5).abs() < f32::EPSILON);
        let c = Rules::parse(" chinese ").unwrap();
        assert_eq!(c.white_handicap_bonus_rule, WhiteHandicapBonusRule::N);
        assert!(Rules::parse("bogus").is_err());
        assert!(Rules::parse("").is_err());
    }

    #[test]
    fn short_form_and_json() {
        let r = Rules::parse("koSIMPLEscoreTERRITORYsui0komi5.5").unwrap();
        assert_eq!(r.ko_rule, KoRule::Simple);
        assert_eq!(r.tax_rule, TaxRule::Seki);
        assert!((r.komi - 5.5).abs() < f32::EPSILON);
        let r = Rules::parse(r#"{"scoring":"TERRITORY","hasButton":true}"#).unwrap();
        assert_eq!(r.tax_rule, TaxRule::Seki);
        assert!((r.komi - 6.5).abs() < f32::EPSILON);
        assert_eq!(
            Rules::parse(r#"{"foo":1}"#).unwrap_err().0,
            "Unknown rules option: foo"
        );
        assert!(Rules::parse_without_komi("komi7.5", 6.0).is_err());
    }
}
