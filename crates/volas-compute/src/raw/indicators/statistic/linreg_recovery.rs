use super::LinregLine;
use crate::range::amortized::{
    LinregExactLine, linreg_recover_read, lossless_scale_exp, window_lsb_exp_bounds,
};
use volas_numeric::wide::{Wide, WideSum};

/// Reuse ordinary rounding when power-of-two scaling retains every input bit and
/// the projection resolves at the window's scale. Otherwise read the exact linear form.
#[cold]
#[inline(never)]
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
