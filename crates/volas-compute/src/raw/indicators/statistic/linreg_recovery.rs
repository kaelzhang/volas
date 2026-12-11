use super::LinregLine;
use volas_numeric::exact::Csum;
use volas_numeric::ieee::shift;
use volas_numeric::wide::{Wide, WideExpansion};
use volas_numeric::window::SlidingLinearState;
use volas_numeric::{SpillBudget, SpillExhausted};

pub(super) fn read_sliding(
    sums: &SlidingLinearState<'_>,
    period: usize,
    line: LinregLine,
    k: f64,
    (sum_x, divisor): (f64, f64),
    budget: &SpillBudget,
    project: impl FnOnce(f64, f64) -> f64,
) -> Result<f64, SpillExhausted> {
    try_linreg_recover_read(
        sums.scale_exponent(),
        k,
        line == LinregLine::Angle,
        |s| sums.try_scaled_sums_at(s),
        |ks, sy, sxy| super::linreg_fit_of::<false>(period as f64, sum_x, divisor, ks, sy, sxy),
        project,
        || sums.with_sums(|sy, sxy| try_linreg_exact_with_unit(sy, sxy, period, line, 1.0, budget)),
    )
}

/// Single recovery rule shared by batch and resume linear regression: reuse ordinary
/// scaled fit rounding when dividing every window row by `2^s` loses no input bits and
/// the projection resolves above `EPSILON`; otherwise read the exact linear projection.
pub(super) fn try_linreg_recover_read<E>(
    scale_exp: Option<i32>,
    k: f64,
    is_angle: bool,
    scaled_sums: impl FnOnce(i32) -> Result<(Csum, Csum), E>,
    fit: impl FnOnce(f64, &Csum, &Csum) -> (f64, f64),
    project: impl FnOnce(f64, f64) -> f64,
    exact: impl FnOnce() -> Result<f64, E>,
) -> Result<f64, E> {
    if let Some(s) = scale_exp {
        let (sy, sxy) = scaled_sums(s)?;
        let (m, b) = fit(shift(k, -s), &sy, &sxy);
        if is_angle {
            if m.abs() > f64::EPSILON && shift(m, s).abs() > f64::MIN_POSITIVE {
                return Ok(project(shift(m, s), shift(b, s)));
            }
        } else {
            let value = project(m, b);
            if value.abs() > f64::EPSILON {
                return Ok(shift(value, s));
            }
        }
    }
    exact()
}

/// Exact O(1) linear-regression projection from exact `(Σy, Σ age·y)` sums.
/// Uses `u128`/`i128` split into `(hi, lo)` `f64`s for exact integer weights at any period.
pub(crate) fn try_linreg_exact_with_unit(
    sum_y: &WideExpansion<'_>,
    sum_xy: &WideExpansion<'_>,
    period: usize,
    line: LinregLine,
    unit_divisor: f64,
    budget: &SpillBudget,
) -> Result<f64, SpillExhausted> {
    let n = period as f64;
    let span = n - 1.0;
    let square = span * (n + 1.0);
    let denom = n * square * unit_divisor;
    let add_i128_scaled = |acc: &mut WideExpansion<'_>,
                           src: &WideExpansion<'_>,
                           coeff: i128|
     -> Result<(), SpillExhausted> {
        let hi = coeff as f64;
        let lo = (coeff - hi as i128) as f64;
        if hi != 0.0 {
            acc.try_add_scaled(src, hi)?;
            if acc.word_count() > 96 {
                acc.compress();
            }
        }
        if lo != 0.0 {
            acc.try_add_scaled(src, lo)?;
            if acc.word_count() > 96 {
                acc.compress();
            }
        }
        Ok(())
    };
    let q = period as i128;
    let sp = q - 1;
    let sq = sp * (q + 1);
    match line {
        LinregLine::Slope | LinregLine::Angle => {
            // Σ 6·(2j - span)·y_j = 6·span·Σy - 12·Σ(age·y)
            let mut num = WideExpansion::with_budget(Some(budget));
            add_i128_scaled(&mut num, sum_y, 6 * sp)?;
            add_i128_scaled(&mut num, sum_xy, -12)?;
            let slope = num.try_divided_by_wide(Wide::of(denom))?;
            if line == LinregLine::Slope {
                return Ok(slope);
            }
            let degrees = 180.0 / std::f64::consts::PI;
            if slope.abs() <= f64::MIN_POSITIVE {
                let mut scaled = WideExpansion::with_budget(Some(budget));
                scaled.try_add_scaled(&num, degrees)?;
                scaled.try_divided_by_wide(Wide::of(denom))
            } else {
                Ok(slope.atan() * degrees)
            }
        }
        LinregLine::Value | LinregLine::Intercept | LinregLine::Forecast => {
            let two_pos_minus_span: i128 = if line == LinregLine::Value {
                sp
            } else if line == LinregLine::Intercept {
                -sp
            } else {
                q + 1
            };
            // weight(age) = square + 3·(2·pos - span)·(span - 2·age)
            //             = (square + 3·(2·pos - span)·span) - 6·(2·pos - span)·age
            let a = sq + 3 * two_pos_minus_span * sp;
            let b = -6 * two_pos_minus_span;
            let mut num = WideExpansion::with_budget(Some(budget));
            add_i128_scaled(&mut num, sum_y, a)?;
            add_i128_scaled(&mut num, sum_xy, b)?;
            num.try_divided_by_wide(Wide::of(denom))
        }
    }
}
