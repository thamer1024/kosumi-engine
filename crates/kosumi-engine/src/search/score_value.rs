//! The unscaled utility of a score, before the score utility factors of the search.
//! KataGo 1.18.1 `cpp/neuralnet/nninputs.cpp` `ScoreValue`.

use std::f64::consts::FRAC_PI_2;
use std::sync::OnceLock;

use crate::nn::inputs::MAX_BOARD_LEN;

/// KataGo `twoOverPi` in `nninputs.cpp`, the same double.
const TWO_OVER_PI: f64 = std::f64::consts::FRAC_2_PI;

/// Extra room in the score distribution beyond the board area. KataGo
/// `NNPos::EXTRA_SCORE_DISTR_RADIUS`.
const EXTRA_SCORE_DISTR_RADIUS: usize = 60;

/// KataGo `svTableAssumedBSize`, `svTableMeanRadius`, `svTableMeanLen` and `svTableStdevLen`.
const TABLE_BOARD_LEN: usize = MAX_BOARD_LEN;
const TABLE_MEAN_RADIUS: usize = TABLE_BOARD_LEN * TABLE_BOARD_LEN + EXTRA_SCORE_DISTR_RADIUS;
const TABLE_MEAN_LEN: usize = TABLE_MEAN_RADIUS * 2;
const TABLE_STDEV_LEN: usize = TABLE_BOARD_LEN * TABLE_BOARD_LEN + EXTRA_SCORE_DISTR_RADIUS;

/// The utility of a final score, smooth and from -1 to 1. KataGo
/// `ScoreValue::whiteScoreValueOfScoreSmoothNoDrawAdjust`.
#[must_use]
pub fn white_score_value_of_score_smooth_no_draw_adjust(
    score: f64,
    center: f64,
    scale: f64,
    sqrt_board_area: f64,
) -> f64 {
    ((score - center) / (scale * sqrt_board_area)).atan() * TWO_OVER_PI
}

/// The derivative of [`white_score_value_of_score_smooth_no_draw_adjust`] by the score.
/// KataGo `ScoreValue::whiteDScoreValueDScoreSmoothNoDrawAdjust`.
#[must_use]
pub fn white_d_score_value_d_score_smooth_no_draw_adjust(
    score: f64,
    center: f64,
    scale: f64,
    sqrt_board_area: f64,
) -> f64 {
    let adjusted = score - center;
    let scale_factor = scale * sqrt_board_area;
    scale_factor / (scale_factor * scale_factor + adjusted * adjusted) * TWO_OVER_PI
}

/// Approximately inverts [`white_score_value_of_score_smooth_no_draw_adjust`]. KataGo
/// `ScoreValue::approxWhiteScoreOfScoreValueSmooth`.
#[must_use]
pub fn approx_white_score_of_score_value_smooth(
    score_value: f64,
    center: f64,
    scale: f64,
    sqrt_board_area: f64,
) -> f64 {
    let x = score_value * FRAC_PI_2;
    let unscaled = if x >= FRAC_PI_2 - 1e-6 {
        1e6
    } else if x <= -FRAC_PI_2 + 1e-6 {
        -1e6
    } else {
        x.tan()
    };
    unscaled * (scale * sqrt_board_area) + center
}

/// The standard deviation of the score from its mean and mean square. KataGo
/// `ScoreValue::getScoreStdev`.
#[must_use]
pub fn score_stdev(score_mean: f64, score_mean_sq: f64) -> f64 {
    let variance = score_mean_sq - score_mean * score_mean;
    if variance <= 0.0 {
        0.0
    } else {
        variance.sqrt()
    }
}

/// The expected score value of a normal distribution of the score, by numeric integration at
/// tenths of a point. KataGo `ScoreValue::initTables`.
fn expected_score_value_table() -> &'static [f64] {
    static TABLE: OnceLock<Vec<f64>> = OnceLock::new();
    TABLE.get_or_init(|| {
        const STEPS_PER_UNIT: i64 = 10;
        const BOUND_STDEVS: i64 = 5;
        let (min_stdev_steps, max_stdev_steps) = (
            -BOUND_STDEVS * STEPS_PER_UNIT,
            BOUND_STDEVS * STEPS_PER_UNIT,
        );
        let normal_pdf: Vec<f64> = (min_stdev_steps..=max_stdev_steps)
            .map(|i| {
                let x = i as f64 / STEPS_PER_UNIT as f64;
                (-0.5 * x * x).exp()
            })
            .collect();
        let min_sv_steps = -(TABLE_MEAN_RADIUS as i64 * STEPS_PER_UNIT
            + STEPS_PER_UNIT / 2
            + BOUND_STDEVS * TABLE_STDEV_LEN as i64 * STEPS_PER_UNIT);
        let sv_precomp: Vec<f64> = (min_sv_steps..=-min_sv_steps)
            .map(|i| {
                white_score_value_of_score_smooth_no_draw_adjust(
                    i as f64 / STEPS_PER_UNIT as f64,
                    0.0,
                    1.0,
                    TABLE_BOARD_LEN as f64,
                )
            })
            .collect();
        let mut table = vec![0.0; TABLE_MEAN_LEN * TABLE_STDEV_LEN];
        for mean_idx in 0..TABLE_MEAN_LEN {
            let mean_steps =
                (mean_idx as i64 - TABLE_MEAN_RADIUS as i64) * STEPS_PER_UNIT - STEPS_PER_UNIT / 2;
            for stdev_idx in 0..TABLE_STDEV_LEN {
                let (mut w_sum, mut wsv_sum) = (0.0, 0.0);
                for (i, &w) in (min_stdev_steps..=max_stdev_steps).zip(&normal_pdf) {
                    let x_steps = mean_steps + stdev_idx as i64 * i;
                    let sv = sv_precomp[(x_steps - min_sv_steps) as usize];
                    w_sum += w;
                    wsv_sum += w * sv;
                }
                table[mean_idx * TABLE_STDEV_LEN + stdev_idx] = wsv_sum / w_sum;
            }
        }
        table
    })
}

/// The expected score value of a final score with this mean and standard deviation, roughly
/// normal. KataGo `ScoreValue::expectedWhiteScoreValue`.
#[must_use]
pub fn expected_white_score_value(
    mean: f64,
    stdev: f64,
    center: f64,
    scale: f64,
    sqrt_board_area: f64,
) -> f64 {
    let table = expected_score_value_table();
    let scale_factor = TABLE_BOARD_LEN as f64 / (scale * sqrt_board_area);
    let mean_scaled = (mean - center) * scale_factor;
    let stdev_scaled = stdev * scale_factor;
    let mean_rounded = mean_scaled.round();
    let stdev_floored = stdev_scaled.floor();
    let mut mean_idx0 = mean_rounded as i64 + TABLE_MEAN_RADIUS as i64;
    let mut stdev_idx0 = stdev_floored as i64;
    let mut mean_idx1 = mean_idx0 + 1;
    let mut stdev_idx1 = stdev_idx0 + 1;
    if mean_idx0 < 0 {
        (mean_idx0, mean_idx1) = (0, 0);
    }
    if mean_idx1 >= TABLE_MEAN_LEN as i64 {
        (mean_idx0, mean_idx1) = (TABLE_MEAN_LEN as i64 - 1, TABLE_MEAN_LEN as i64 - 1);
    }
    assert!(stdev_idx0 >= 0, "negative score stdev");
    if stdev_idx1 >= TABLE_STDEV_LEN as i64 {
        (stdev_idx0, stdev_idx1) = (TABLE_STDEV_LEN as i64 - 1, TABLE_STDEV_LEN as i64 - 1);
    }
    let lambda_mean = mean_scaled - mean_rounded + 0.5;
    let lambda_stdev = stdev_scaled - stdev_floored;
    let at = |m: i64, s: i64| table[m as usize * TABLE_STDEV_LEN + s as usize];
    let (a00, a01) = (at(mean_idx0, stdev_idx0), at(mean_idx0, stdev_idx1));
    let (a10, a11) = (at(mean_idx1, stdev_idx0), at(mean_idx1, stdev_idx1));
    let b0 = a00 + lambda_stdev * (a01 - a00);
    let b1 = a10 + lambda_stdev * (a11 - a10);
    b0 + lambda_mean * (b1 - b0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expected_value_without_spread_is_the_smooth_value() {
        let area = 19.0;
        for score in [-30.0, -7.5, 0.0, 0.3, 12.25, 100.0] {
            let expected = white_score_value_of_score_smooth_no_draw_adjust(score, 0.0, 2.0, area);
            let actual = expected_white_score_value(score, 0.0, 0.0, 2.0, area);
            assert!(
                (actual - expected).abs() < 1e-3,
                "{score}: {actual} {expected}"
            );
        }
        // A spread pulls the value towards 0.
        assert!(
            expected_white_score_value(10.0, 20.0, 0.0, 2.0, area)
                < expected_white_score_value(10.0, 0.0, 0.0, 2.0, area)
        );
    }
}
