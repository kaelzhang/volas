use super::LinregLine;
use crate::range::amortized::LinregExactLine;
use volas_core::float::{Wide, WideSum};

/// Reuse ordinary rounding when scaling retains the inputs and the projection
/// resolves at the window's scale. Otherwise read a single exact linear form.
#[cold]
#[inline(never)]
pub(super) fn read(rows: &[f64], line: LinregLine, k: f64, sum_x: f64, divisor: f64, project: impl FnOnce(f64, f64) -> f64) -> f64 {
    let (fitted, scale) = crate::range::scaled(rows.iter().copied());
    if crate::range::scaling_preserves_rows(rows, &fitted, scale) {
        let (sum_y, sum_xy) = super::linreg_sums(&fitted, |_| true);
        let (m, b) = super::linreg_fit_of::<false>(rows.len() as f64, sum_x, divisor, k / scale, &sum_y, &sum_xy);
        // A projection below the input scale's precision can lose its small
        // terms when the slope and intercept round separately.
        if line == LinregLine::Angle {
            if m.abs() > f64::EPSILON { return project(m * scale, b * scale); }
        } else {
            let value = project(m, b);
            if value.abs() > f64::EPSILON { return value * scale; }
        }
    }
    exact_projection(rows, line)
}

pub(super) fn exact_line(line: LinregLine) -> LinregExactLine {
    match line {
        LinregLine::Value => LinregExactLine::Value,
        LinregLine::Slope => LinregExactLine::Slope,
        LinregLine::Intercept => LinregExactLine::Intercept,
        LinregLine::Angle => LinregExactLine::Angle,
        LinregLine::Forecast => LinregExactLine::Forecast,
    }
}

fn exact_projection(rows: &[f64], line: LinregLine) -> f64 {
    let period = rows.len();
    let (mut sum_y, mut sum_xy) = (WideSum::default(), WideSum::default());
    for (j, &value) in rows.iter().enumerate() {
        let w = Wide::of(value);
        sum_y.add_bounded(w);
        sum_xy.add_float_product_bounded(Wide::of((period - 1 - j) as f64), w);
    }
    sum_y.compress();
    sum_xy.compress();
    crate::range::amortized::linreg_exact_from_wide(&sum_y, &sum_xy, period, exact_line(line))
}
