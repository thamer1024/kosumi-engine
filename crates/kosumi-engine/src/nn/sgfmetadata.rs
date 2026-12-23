//! The SGF metadata inputs of human models: the players' ranks, the time control, the date and
//! the source of the game. KataGo 1.18.1 `cpp/neuralnet/sgfmetadata.cpp`.

use std::fmt;

use crate::core::hash::{Hash128, combine, nasam};
use crate::game::board::Player;

/// Number of metadata inputs. KataGo `SGFMetadata::METADATA_INPUT_NUM_CHANNELS`.
pub const METADATA_INPUT_NUM_CHANNELS: usize = 192;

/// The source of a game. KataGo `SGFMetadata::SOURCE_*`.
const SOURCE_KGS: i32 = 2;
const SOURCE_GOGOD: i32 = 5;
const SOURCE_GO4GO: i32 = 6;

/// A date in the Gregorian calendar. KataGo `SimpleDate`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SimpleDate {
    /// Year.
    pub year: i32,
    /// Month, 1 to 12.
    pub month: i32,
    /// Day of the month, from 1.
    pub day: i32,
}

impl Default for SimpleDate {
    fn default() -> Self {
        Self {
            year: 1970,
            month: 1,
            day: 1,
        }
    }
}

fn is_leap_year(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

impl SimpleDate {
    /// Days into the year, from 0. KataGo `SimpleDate::numDaysIntoYear`.
    fn num_days_into_year(self) -> i32 {
        const CUMULATIVE: [i32; 13] = [0, 0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
        let leap_day = i32::from(is_leap_year(self.year) && self.month > 2);
        CUMULATIVE[self.month as usize] + leap_day + (self.day - 1)
    }

    /// Days since 1970-01-01, negative before. KataGo `SimpleDate::numDaysAfter`.
    #[must_use]
    pub fn days_since_epoch(self) -> i32 {
        let leap_years_through = |y: i32| y.div_euclid(4) - y.div_euclid(100) + y.div_euclid(400);
        365 * (self.year - 1970) + leap_years_through(self.year - 1) - leap_years_through(1969)
            + self.num_days_into_year()
    }
}

/// An unknown `humanSLProfile`, with KataGo's message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnknownProfile(pub String);

impl fmt::Display for UnknownProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Unknown human SL network profile: {}", self.0)
    }
}

impl std::error::Error for UnknownProfile {}

/// What is known about a game, for a human model. KataGo `SGFMetadata`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[expect(clippy::struct_excessive_bools, reason = "the same flags as KataGo")]
pub struct SgfMetadata {
    /// Whether the metadata was set.
    pub initialized: bool,
    /// Black's rank: 9d is 1, 1d is 9, 1k is 10 and so on.
    pub inverse_b_rank: i32,
    /// White's rank, as `inverse_b_rank`.
    pub inverse_w_rank: i32,
    /// Black is unranked.
    pub b_is_unranked: bool,
    /// White is unranked.
    pub w_is_unranked: bool,
    /// Black's rank is not known.
    pub b_rank_is_unknown: bool,
    /// White's rank is not known.
    pub w_rank_is_unknown: bool,
    /// Black is human.
    pub b_is_human: bool,
    /// White is human.
    pub w_is_human: bool,
    /// The game is unrated.
    pub game_is_unrated: bool,
    /// Whether the game is rated is not known.
    pub game_ratedness_is_unknown: bool,
    /// The time control is not known.
    pub tc_is_unknown: bool,
    /// No time control.
    pub tc_is_none: bool,
    /// Absolute time.
    pub tc_is_absolute: bool,
    /// Simple time.
    pub tc_is_simple: bool,
    /// Byo-yomi.
    pub tc_is_byo_yomi: bool,
    /// Canadian time.
    pub tc_is_canadian: bool,
    /// Fischer time.
    pub tc_is_fischer: bool,
    /// Main time in seconds.
    pub main_time_seconds: f64,
    /// Period time in seconds.
    pub period_time_seconds: f64,
    /// Number of byo-yomi periods.
    pub byo_yomi_periods: i32,
    /// Moves per Canadian period.
    pub canadian_moves: i32,
    /// The date of the game.
    pub game_date: SimpleDate,
    /// The server or collection the game comes from.
    pub source: i32,
}

impl SgfMetadata {
    /// KGS players of the given ranks. KataGo `makeBasicRankProfile`.
    fn basic_rank(inverse_b_rank: i32, inverse_w_rank: i32, pre_az: bool) -> Self {
        Self {
            initialized: true,
            inverse_b_rank,
            inverse_w_rank,
            b_is_human: true,
            w_is_human: true,
            game_ratedness_is_unknown: true,
            tc_is_byo_yomi: true,
            main_time_seconds: 1200.0,
            period_time_seconds: 30.0,
            byo_yomi_periods: 5,
            game_date: if pre_az {
                SimpleDate {
                    year: 2016,
                    month: 9,
                    day: 1,
                }
            } else {
                SimpleDate {
                    year: 2020,
                    month: 3,
                    day: 1,
                }
            },
            source: SOURCE_KGS,
            ..Self::default()
        }
    }

    /// Professionals in a year. KataGo `makeHistoricalProProfile` and `makeModernProProfile`.
    fn pro(year: i32, source: i32) -> Self {
        Self {
            initialized: true,
            inverse_b_rank: 1,
            inverse_w_rank: 1,
            b_is_human: true,
            w_is_human: true,
            tc_is_unknown: true,
            game_date: SimpleDate {
                year,
                month: 6,
                day: 1,
            },
            source,
            ..Self::default()
        }
    }

    /// Any valid metadata, for the warmup runs of a human model. KataGo 1.19.0
    /// `SGFMetadata::makeDummyWarmupProfile`.
    pub(crate) fn dummy_warmup_profile() -> Self {
        Self::pro(2020, SOURCE_GO4GO)
    }

    /// The metadata for a `humanSLProfile` such as `rank_5k`, `preaz_2d`, `rank_3k_1d` or
    /// `proyear_1990`; uninitialized for an empty name. KataGo `SGFMetadata::getProfile`.
    ///
    /// # Errors
    ///
    /// The name is not a known profile.
    pub fn profile(name: &str) -> Result<Self, UnknownProfile> {
        if name.is_empty() || name == "_" || name == "\"\"" {
            return Ok(Self::default());
        }
        if let Some(year) = name
            .strip_prefix("proyear_")
            .and_then(|y| y.parse::<i32>().ok())
        {
            match year {
                1800..=2020 => return Ok(Self::pro(year, SOURCE_GOGOD)),
                2021..=2023 => return Ok(Self::pro(year, SOURCE_GO4GO)),
                _ => {}
            }
        }
        let ranks = name
            .strip_prefix("rank_")
            .map(|r| (r, false))
            .or_else(|| name.strip_prefix("preaz_").map(|r| (r, true)));
        if let Some((ranks, pre_az)) = ranks {
            if let Some(r) = inverse_rank(ranks) {
                return Ok(Self::basic_rank(r, r, pre_az));
            }
            let pieces: Vec<&str> = ranks.split('_').collect();
            if let [b, w] = pieces[..]
                && let (Some(b), Some(w)) = (inverse_rank(b), inverse_rank(w))
            {
                return Ok(Self::basic_rank(b, w, pre_az));
            }
        }
        Err(UnknownProfile(name.to_owned()))
    }

    /// The part of the NN cache hash for this metadata. KataGo `SGFMetadata::getHash`.
    ///
    /// # Panics
    ///
    /// If the metadata is uninitialized or out of range, where KataGo stops with a fatal error.
    #[must_use]
    pub fn hash(&self, next_player: Player) -> Hash128 {
        assert!(
            self.initialized
                && (0..128).contains(&self.inverse_b_rank)
                && (0..128).contains(&self.inverse_w_rank)
                && (0..128).contains(&self.source)
                && self.main_time_seconds >= 0.0
                && self.period_time_seconds >= 0.0
                && self.byo_yomi_periods >= 0
                && self.canadian_moves >= 0,
            "Invalid or uninitialized SGFMetadata for hash"
        );
        let player_bits = |rank: i32, unranked: bool, unknown: bool, human: bool| {
            rank as u32
                + u32::from(unranked) * 128
                + u32::from(unknown) * 256
                + u32::from(human) * 512
        };
        let b = player_bits(
            self.inverse_b_rank,
            self.b_is_unranked,
            self.b_rank_is_unknown,
            self.b_is_human,
        );
        let w = player_bits(
            self.inverse_w_rank,
            self.w_is_unranked,
            self.w_rank_is_unknown,
            self.w_is_human,
        );
        let mut x0 = if next_player == Player::Black {
            b + (w << 10)
        } else {
            w + (b << 10)
        };
        x0 += u32::from(self.game_is_unrated) << 20;
        x0 += u32::from(self.game_ratedness_is_unknown) << 21;
        x0 += (self.time_control_index().map_or(0, |i| i + 1) as u32) << 22;
        x0 += (self.source as u32) << 25;

        let main = self.main_time_seconds.clamp(0.0, 3.0 * 86400.0);
        let period = self.period_time_seconds.clamp(0.0, 86400.0);
        let x1 = (main * 4.0) as u32 + ((self.byo_yomi_periods.clamp(0, 50) as u32) << 24);
        let x2 = (period * 32.0) as u32 + ((self.canadian_moves.clamp(0, 50) as u32) << 24);
        let x3 = self.game_date.days_since_epoch() as u32;

        let mut h0 = combine(x0, x1);
        let mut h1 = combine(x2, x3);
        h0 = nasam(h0);
        h1 = nasam(h1.wrapping_add(h0));
        h0 = h0.wrapping_add(h1);
        Hash128::new(h0, h1)
    }

    /// The first time control flag that is set, from unknown (0) to Fischer (6).
    fn time_control_index(&self) -> Option<usize> {
        self.time_control_flags().iter().position(|&f| f)
    }

    fn time_control_flags(&self) -> [bool; 7] {
        [
            self.tc_is_unknown,
            self.tc_is_none,
            self.tc_is_absolute,
            self.tc_is_simple,
            self.tc_is_byo_yomi,
            self.tc_is_canadian,
            self.tc_is_fischer,
        ]
    }

    /// The net inputs for this metadata. KataGo `SGFMetadata::fillMetadataRow`.
    ///
    /// # Panics
    ///
    /// If the metadata is uninitialized, does not set exactly one time control or has a source
    /// out of range, where KataGo stops with a fatal error.
    pub fn fill_row(&self, row: &mut [f32], next_player: Player, board_area: usize) {
        assert!(self.initialized, "Invalid or uninitialized SGFMetadata");
        row[..METADATA_INPUT_NUM_CHANNELS].fill(0.0);
        let white = next_player == Player::White;
        let (pla_human, opp_human) = if white {
            (self.w_is_human, self.b_is_human)
        } else {
            (self.b_is_human, self.w_is_human)
        };
        let (pla_unranked, opp_unranked) = if white {
            (self.w_is_unranked, self.b_is_unranked)
        } else {
            (self.b_is_unranked, self.w_is_unranked)
        };
        let (pla_unknown, opp_unknown) = if white {
            (self.w_rank_is_unknown, self.b_rank_is_unknown)
        } else {
            (self.b_rank_is_unknown, self.w_rank_is_unknown)
        };
        let flag = |b: bool| if b { 1.0 } else { 0.0 };
        row[0] = flag(pla_human);
        row[1] = flag(opp_human);
        row[2] = flag(pla_unranked);
        row[3] = flag(opp_unranked);
        row[4] = flag(pla_unknown);
        row[5] = flag(opp_unknown);

        const RANK_START: usize = 6;
        const RANK_LEN: usize = 34;
        let (inv_pla, inv_opp) = if white {
            (self.inverse_w_rank, self.inverse_b_rank)
        } else {
            (self.inverse_b_rank, self.inverse_w_rank)
        };
        let ones = |inv: i32| (inv.max(0) as usize).min(RANK_LEN);
        if !pla_unranked {
            row[RANK_START..RANK_START + ones(inv_pla)].fill(1.0);
        }
        if !opp_unranked {
            row[RANK_START + RANK_LEN..RANK_START + RANK_LEN + ones(inv_opp)].fill(1.0);
        }
        row[74] = if self.game_ratedness_is_unknown {
            0.5
        } else {
            flag(self.game_is_unrated)
        };
        let tc = self.time_control_flags();
        for (i, &f) in tc.iter().enumerate() {
            row[75 + i] = flag(f);
        }
        assert!(
            tc.iter().filter(|&&f| f).count() == 1,
            "SGFMetadata has invalid time control flags - exactly one must be set"
        );

        let main = self.main_time_seconds.clamp(0.0, 3.0 * 86400.0);
        let period = self.period_time_seconds.clamp(0.0, 86400.0);
        row[82] = (0.4 * ((main + 60.0).ln() - 6.5)) as f32;
        row[83] = (0.3 * ((period + 1.0).ln() - 3.0)) as f32;
        row[84] = (0.5 * ((f64::from(self.byo_yomi_periods.clamp(0, 50)) + 2.0).ln() - 1.5)) as f32;
        row[85] = (0.25 * ((f64::from(self.canadian_moves.clamp(0, 50)) + 2.0).ln() - 1.5)) as f32;
        row[86] = (0.5 * (board_area as f64 / 361.0).ln()) as f32;

        const DATE_START: usize = 87;
        const DATE_LEN: usize = 32;
        let days = f64::from(self.game_date.days_since_epoch());
        // A period of 7 days first, for a day-of-the-week effect.
        let mut period_days = 7.0;
        let factor = 80000f64.powf(1.0 / (DATE_LEN - 1) as f64);
        for i in 0..DATE_LEN {
            let revolutions = days / period_days;
            row[DATE_START + i * 2] = (revolutions * std::f64::consts::TAU).cos() as f32;
            row[DATE_START + i * 2 + 1] = (revolutions * std::f64::consts::TAU).sin() as f32;
            period_days *= factor;
        }
        assert!(
            (0..16).contains(&self.source),
            "SGFMetadata has invalid source: {}",
            self.source
        );
        row[151 + self.source as usize] = 1.0;
    }
}

/// `9d` is 1, `1d` is 9, `1k` is 10, ..., `20k` is 29. KataGo `getInverseRank` in
/// `SGFMetadata::getProfile`.
fn inverse_rank(rank: &str) -> Option<i32> {
    let (n, kind) = rank.split_at(rank.len().checked_sub(1)?);
    if n.starts_with('0') || n.starts_with('+') {
        return None;
    }
    let n: i32 = n.parse().ok()?;
    match kind {
        "d" if (1..=9).contains(&n) => Some(10 - n),
        "k" if (1..=20).contains(&n) => Some(9 + n),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn days_match_katago_calendar() {
        assert_eq!(SimpleDate::default().days_since_epoch(), 0);
        assert_eq!(
            SimpleDate {
                year: 1970,
                month: 3,
                day: 1
            }
            .days_since_epoch(),
            59
        );
        assert_eq!(
            SimpleDate {
                year: 2000,
                month: 3,
                day: 1
            }
            .days_since_epoch(),
            11017
        );
        assert_eq!(
            SimpleDate {
                year: 2020,
                month: 3,
                day: 1
            }
            .days_since_epoch(),
            18322
        );
        assert_eq!(
            SimpleDate {
                year: 1969,
                month: 12,
                day: 31
            }
            .days_since_epoch(),
            -1
        );
        assert_eq!(
            SimpleDate {
                year: 1800,
                month: 6,
                day: 1
            }
            .days_since_epoch(),
            -61940
        );
    }

    #[test]
    fn profiles() {
        let p = SgfMetadata::profile("rank_5k").unwrap();
        assert_eq!(
            (p.inverse_b_rank, p.inverse_w_rank, p.source),
            (14, 14, SOURCE_KGS)
        );
        assert_eq!(
            p.game_date,
            SimpleDate {
                year: 2020,
                month: 3,
                day: 1
            }
        );
        let p = SgfMetadata::profile("preaz_9d_20k").unwrap();
        assert_eq!(
            (p.inverse_b_rank, p.inverse_w_rank, p.game_date.year),
            (1, 29, 2016)
        );
        assert_eq!(
            SgfMetadata::profile("proyear_2022").unwrap().source,
            SOURCE_GO4GO
        );
        assert_eq!(
            SgfMetadata::profile("proyear_1950").unwrap().source,
            SOURCE_GOGOD
        );
        assert!(!SgfMetadata::profile("").unwrap().initialized);
        for bad in [
            "rank_21k",
            "rank_0d",
            "rank_05k",
            "proyear_2024",
            "rank_5k_",
            "abc",
        ] {
            assert_eq!(
                SgfMetadata::profile(bad).unwrap_err().to_string(),
                format!("Unknown human SL network profile: {bad}")
            );
        }
    }
}
