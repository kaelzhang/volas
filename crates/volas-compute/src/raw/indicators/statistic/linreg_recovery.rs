#[cfg(test)]
use volas_numeric::window::window_lsb_exp_bounds;
use super::LinregLine;
use volas_numeric::exact::Csum;
use volas_numeric::ieee::shift;
use volas_numeric::window::{lossless_scale_exp, SlidingLinearState};
use volas_numeric::wide::{Wide, WideExpansion, WideSum};

/// Reuse ordinary rounding when power-of-two scaling retains every input bit and
/// the projection resolves at the window's scale. Otherwise read the exact linear form.
#[cold]
#[inline(never)]
#[cfg(test)]
pub(super) fn read(rows: &[f64], line: LinregLine, k: f64, sum_x: f64, divisor: f64, project: impl FnOnce(f64, f64) -> f64) -> f64 {
    let p = rows.len() as f64;
    let scale_exp = lossless_scale_exp(window_lsb_exp_bounds(rows));
    linreg_recover_read(
        scale_exp,
        k,
        line == LinregLine::Angle,
        |s| super::linreg_sums_shifted(rows, s),
        |ks, sy, sxy| super::linreg_fit_of::<false>(p, sum_x, divisor, ks, sy, sxy),
        project,
        || exact_projection(rows, line),
    )
}

pub(super) fn read_sliding(
    sums: &SlidingLinearState<'_>, period: usize, line: LinregLine, k: f64,
    (sum_x, divisor): (f64, f64), budget: Option<&volas_numeric::SpillBudget>,
    project: impl FnOnce(f64, f64) -> f64,
) -> Result<f64, volas_numeric::SpillExhausted> {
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

#[cold]
#[inline(never)]
pub(super) fn read_borrowed(
    rows: impl Iterator<Item = f64> + Clone, period: usize, line: LinregLine, k: f64,
    sum_x: f64, divisor: f64, project: impl FnOnce(f64, f64) -> f64,
) -> f64 {
    let (low, high) = rows.clone().filter_map(volas_numeric::ieee::lsb_msb_exponent)
        .fold((i32::MAX, i32::MIN), |(low, high), (lsb, msb)| (low.min(lsb), high.max(msb)));
    linreg_recover_read(
        lossless_scale_exp((low <= high).then_some((low, high))),
        k,
        line == LinregLine::Angle,
        |s| super::linreg_scaled_sums(rows.clone(), period, s),
        |ks, sy, sxy| super::linreg_fit_of::<false>(period as f64, sum_x, divisor, ks, sy, sxy),
        project,
        || exact_projection_rows(rows.clone(), period, line),
    )
}

#[cfg(test)]
pub(super) fn exact_projection(rows: &[f64], line: LinregLine) -> f64 {
    exact_projection_rows(rows.iter().copied(), rows.len(), line)
}

fn exact_projection_rows(rows: impl Iterator<Item = f64>, period: usize, line: LinregLine) -> f64 {
    let (mut sum_y, mut sum_xy) = (WideSum::default(), WideSum::default());
    for (j, value) in rows.enumerate() {
        let w = Wide::of(value);
        sum_y.add_bounded(w);
        sum_xy.add_float_product_bounded(Wide::of((period - 1 - j) as f64), w);
    }
    sum_y.compress();
    sum_xy.compress();
    linreg_exact_from_wide(&sum_y, &sum_xy, period, line)
}

/// Single recovery rule shared by batch [`SlidingLinearState::read`] and single-window
/// `linreg_recovery::read`: reuse ordinary scaled fit rounding when dividing every
/// window row by `2^s` loses no input bits and the projection resolves above `EPSILON`;
/// otherwise read the exact linear projection.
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

pub(super) fn linreg_recover_read(
    scale_exp: Option<i32>,
    k: f64,
    is_angle: bool,
    scaled_sums: impl FnOnce(i32) -> (Csum, Csum),
    fit: impl FnOnce(f64, &Csum, &Csum) -> (f64, f64),
    project: impl FnOnce(f64, f64) -> f64,
    exact: impl FnOnce() -> f64,
) -> f64 {
    match try_linreg_recover_read::<std::convert::Infallible>(
        scale_exp,
        k,
        is_angle,
        |s| Ok(scaled_sums(s)),
        fit,
        project,
        || Ok(exact()),
    ) {
        Ok(value) => value,
    }
}

/// Exact O(1) linear-regression projection from exact `(Σy, Σ age·y)` sums.
/// Uses `u128`/`i128` split into `(hi, lo)` `f64`s for exact integer weights at any period.
pub(crate) fn linreg_exact_from_wide(
    sum_y: &WideExpansion<'_>,
    sum_xy: &WideExpansion<'_>,
    period: usize,
    line: LinregLine,
) -> f64 {
    linreg_exact_with_unit(sum_y, sum_xy, period, line, 1.0)
}

pub(crate) fn linreg_exact_with_unit(
    sum_y: &WideExpansion<'_>,
    sum_xy: &WideExpansion<'_>,
    period: usize,
    line: LinregLine,
    unit_divisor: f64,
) -> f64 {
    try_linreg_exact_with_unit(sum_y, sum_xy, period, line, unit_divisor, None)
        .expect("unbudgeted linear regression exact projection")
}

pub(crate) fn try_linreg_exact_with_unit(
    sum_y: &WideExpansion<'_>,
    sum_xy: &WideExpansion<'_>,
    period: usize,
    line: LinregLine,
    unit_divisor: f64,
    budget: Option<&volas_numeric::SpillBudget>,
) -> Result<f64, volas_numeric::SpillExhausted> {
    let n = period as f64;
    let span = n - 1.0;
    let square = span * (n + 1.0);
    let denom = n * square * unit_divisor;
    let add_i128_scaled = |acc: &mut WideExpansion<'_>,
                           src: &WideExpansion<'_>,
                           coeff: i128|
     -> Result<(), volas_numeric::SpillExhausted> {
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
            let mut num = WideExpansion::with_budget(budget);
            add_i128_scaled(&mut num, sum_y, 6 * sp)?;
            add_i128_scaled(&mut num, sum_xy, -12)?;
            let slope = num.try_divided_by_wide(Wide::of(denom))?;
            if line == LinregLine::Slope {
                return Ok(slope);
            }
            let degrees = 180.0 / std::f64::consts::PI;
            if slope.abs() <= f64::MIN_POSITIVE {
                let mut scaled = WideExpansion::with_budget(budget);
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
            let mut num = WideExpansion::with_budget(budget);
            add_i128_scaled(&mut num, sum_y, a)?;
            add_i128_scaled(&mut num, sum_xy, b)?;
            num.try_divided_by_wide(Wide::of(denom))
        }
    }
}
