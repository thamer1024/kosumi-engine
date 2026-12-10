//! Special functions the search needs. KataGo 1.18.1 `cpp/core/fancymath.cpp`.

use std::f64::consts::PI;

/// `lgamma(x)` for `x` a positive multiple of 1/2, the only arguments KataGo's search passes
/// (`(v+1)/2`, `v/2` and `1/2` for the integer degrees of freedom `v` of the t distribution).
/// Rust has no stable `lgamma`; for these arguments gamma has a closed form.
fn ln_gamma_half_integer(x: f64) -> f64 {
    let twice = (2.0 * x).round();
    assert!(
        twice >= 1.0 && (2.0 * x - twice).abs() < 1e-12,
        "ln_gamma_half_integer takes positive multiples of 1/2, got {x}"
    );
    if twice % 2.0 == 0.0 {
        // Gamma(n) = (n-1)!
        let n = (twice / 2.0) as u32;
        (1..n).map(f64::from).map(f64::ln).sum()
    } else {
        // Gamma(k + 1/2) = sqrt(pi) * (1/2)(3/2)...(k - 1/2)
        let k = ((twice - 1.0) / 2.0) as u32;
        0.5 * PI.ln() + (0..k).map(|i| (f64::from(i) + 0.5).ln()).sum::<f64>()
    }
}

/// KataGo `FancyMath::logbeta`.
fn ln_beta(a: f64, b: f64) -> f64 {
    ln_gamma_half_integer(a) + ln_gamma_half_integer(b) - ln_gamma_half_integer(a + b)
}

/// A continued fraction `denom(0) + numer(1)/(denom(1) + numer(2)/(denom(2) + ...))` by the
/// modified Lentz algorithm. KataGo `FancyMath::evaluateContinuedFraction`.
pub fn evaluate_continued_fraction(
    numer: impl Fn(i32) -> f64,
    denom: impl Fn(i32) -> f64,
    tolerance: f64,
    max_terms: i32,
) -> f64 {
    let tiny = 1e-300;
    let mut ret = denom(0);
    if ret == 0.0 {
        ret = tiny;
    }
    let mut c = ret;
    let mut d = 0.0;
    for n in 1..max_terms {
        let next_numer = numer(n);
        let next_denom = denom(n);
        d = next_denom + next_numer * d;
        if d == 0.0 {
            d = tiny;
        }
        c = next_denom + next_numer / c;
        if c == 0.0 {
            c = tiny;
        }
        d = 1.0 / d;
        let mult = c * d;
        ret *= mult;
        if (mult - 1.0).abs() <= tolerance {
            break;
        }
    }
    ret
}

/// KataGo `incompleteBetaContinuedFraction` in `fancymath.cpp`.
fn incomplete_beta_continued_fraction(x: f64, a: f64, b: f64) -> f64 {
    let numer = |n: i32| {
        if n % 2 == 0 {
            let m = f64::from(n / 2);
            m * (b - m) * x / (a + 2.0 * m - 1.0) / (a + 2.0 * m)
        } else {
            let m = f64::from((n - 1) / 2);
            -(a + m) * (a + b + m) * x / (a + 2.0 * m) / (a + 2.0 * m + 1.0)
        }
    };
    evaluate_continued_fraction(numer, |_| 1.0, 1e-15, 100_000)
}

/// The regularized incomplete beta function. KataGo `FancyMath::regularizedIncompleteBeta`.
fn regularized_incomplete_beta(x: f64, a: f64, b: f64) -> f64 {
    if !(0.0..=1.0).contains(&x) || a <= 0.0 || b <= 0.0 {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let (log_x, log_y) = (x.ln(), (1.0 - x).ln());
    if x <= (a + 1.0) / (a + b + 2.0) {
        (log_x * a + log_y * b - ln_beta(a, b)).exp()
            / a
            / incomplete_beta_continued_fraction(x, a, b)
    } else {
        1.0 - (log_y * b + log_x * a - ln_beta(a, b)).exp()
            / b
            / incomplete_beta_continued_fraction(1.0 - x, b, a)
    }
}

/// Density of Student's t distribution with integer degrees of freedom. KataGo
/// `FancyMath::tdistpdf`.
#[must_use]
pub fn tdist_pdf(x: f64, degrees_of_freedom: f64) -> f64 {
    let v = degrees_of_freedom;
    if v <= 0.0 || v.is_nan() {
        return f64::NAN;
    }
    1.0 / (v * PI).sqrt()
        / (ln_gamma_half_integer(v / 2.0) - ln_gamma_half_integer((v + 1.0) / 2.0)).exp()
        / (1.0 + x * x / v).powf((v + 1.0) / 2.0)
}

/// Distribution function of Student's t distribution with integer degrees of freedom. KataGo
/// `FancyMath::tdistcdf`.
#[must_use]
pub fn tdist_cdf(x: f64, degrees_of_freedom: f64) -> f64 {
    let v = degrees_of_freedom;
    if v <= 0.0 || v.is_nan() {
        return f64::NAN;
    }
    let tail = regularized_incomplete_beta(v / (x * x + v), v / 2.0, 0.5) / 2.0;
    if x >= 0.0 { 1.0 - tail } else { tail }
}

/// The value of a t distribution matching a normal z-score. KataGo `FancyMath::normToTApprox`.
#[must_use]
pub fn norm_to_t_approx(z: f64, degrees_of_freedom: f64) -> f64 {
    let n = degrees_of_freedom;
    (n * (z * z * (n - 1.5) / ((n - 1.0) * (n - 1.0))).exp_m1()).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(x: f64, y: f64, tolerance: f64) {
        assert!((x - y).abs() <= tolerance, "{x} {y}");
    }

    /// KataGo `FancyMath::runTests`, continued fractions and `normToTApprox`.
    #[test]
    fn katago_fancymath_tests() {
        let one = |_| 1.0;
        approx(
            f64::midpoint(1.0, 5f64.sqrt()),
            evaluate_continued_fraction(one, one, 1e-15, 1000),
            1e-14,
        );
        let y = evaluate_continued_fraction(one, |n| if n == 0 { 1.0 } else { 2.0 }, 1e-15, 1000);
        approx(2f64.sqrt(), y, 1e-14);
        let y = evaluate_continued_fraction(
            |n| f64::from((n * 2 - 1) * (n * 2 - 1)),
            |n| if n == 0 { 3.0 } else { 6.0 },
            1e-15,
            10000,
        );
        approx(PI, y, 1e-10);
        for (z, n, expected) in [
            (2.0, 2.0, 3.574_648_541_865_521_6),
            (2.0, 16.0, 2.169_059_592_476_963),
            (4.0, 4.0, 18.346_940_640_613_87),
            (8.0, 8.0, 197.258_675_665_925_47),
        ] {
            approx(norm_to_t_approx(z, n), expected, 1e-11);
        }
    }

    #[test]
    fn t_distribution_with_three_degrees_matches_closed_form() {
        let s3 = 3f64.sqrt();
        for x in [-30.0, -2.5, -0.3, 0.0, 0.7, 4.0, 49.9] {
            let cdf = 0.5 + (x / (s3 * (1.0 + x * x / 3.0)) + (x / s3).atan()) / PI;
            let pdf = 6.0 * s3 / (PI * (3.0 + x * x).powi(2));
            approx(tdist_cdf(x, 3.0), cdf, 1e-13);
            approx(tdist_pdf(x, 3.0), pdf, 1e-13);
        }
    }

    #[test]
    fn ln_gamma_of_half_integers() {
        approx(ln_gamma_half_integer(0.5), PI.sqrt().ln(), 1e-15);
        approx(ln_gamma_half_integer(1.5), (PI.sqrt() / 2.0).ln(), 1e-15);
        approx(ln_gamma_half_integer(2.0), 0.0, 0.0);
        approx(ln_gamma_half_integer(5.0), 24f64.ln(), 1e-14);
    }
}
