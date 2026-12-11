//! Test-only state/step helpers for `var` and `correl`.

use volas_numeric::exact::{shift_row, shifted_terms};
use volas_numeric::window::FlatRun;

use crate::guard::{state_after, Order, Slide, Window};

use super::{correl_row, var_doubted, var_of_sums, var_of_window, var_read};

/// [`rolling_var`]'s state after the rows of `data`: the [`Slide`] of `[Σx, Σ(x − K)²]`
/// (see [`rolling_var_with`]).
pub fn var_state(data: &[f64], period: usize, origin: usize) -> Option<Vec<f64>> {
    if period == 0 { return None; }
    state_after(Slide::<2>::initial(origin), data.len(), |row, prev, next| {
        var_step(data, period, None, row, prev, next)
    })
}

volas_numeric::fma_dispatch! {
/// One row of [`var`] (or, with `Some(nbdev)`, [`stddev`]) at `row`, from `state` into
/// `next` — the careful [`var_nonfinite`] loop's row.
pub fn var_step(
    data: &[f64],
    period: usize,
    stddev_nbdev: Option<f64>,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if period == 0 || row >= data.len() || next.len() != Slide::<2>::STATE {
        return None;
    }
    let p = period as f64;
    let mut slide = Slide::<2>::from_state(state)?.counting(Order::AddReadDrop, period, row, |j| data[j].is_finite())?;
    let k = data[shift_row(row, slide.pos(), period)];
    let value = match slide.row_shifted(Order::AddReadDrop, period, row, |j| {
        let x = data[j];
        (shifted_terms(x, k), x.is_finite())
    }) {
        Window::Partial => f64::NAN,
        Window::Sums(sums) => var_of_sums(&sums, k, p, stddev_nbdev, |c| var_doubted(data, row, period, k, c, stddev_nbdev, &mut FlatRun::default())),
        Window::Bad => var_read(var_of_window(&data[row + 1 - period..=row], k, p), stddev_nbdev),
    };
    slide.write_state(next);
    Some(value)
}
}

/// [`correl`]'s state after the rows of `x` / `y`: the [`Slide`] of its exact shifted
/// sums ([`correl_terms`]).
pub fn correl_state(x: &[f64], y: &[f64], period: usize, origin: usize) -> Option<Vec<f64>> {
    if x.len() != y.len() || period == 0 { return None; }
    state_after(Slide::<5>::initial(origin), x.len(), |row, prev, next| {
        correl_step(x, y, period, row, prev, next)
    })
}

/// One row of [`correl`] at `row`, from `state` into `next` (drop the trailing row, then
/// add the new one — TA-Lib's order, on every path).
pub fn correl_step(
    x: &[f64],
    y: &[f64],
    period: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if x.len() != y.len() || period == 0 || row >= x.len() || next.len() != Slide::<5>::STATE {
        return None;
    }
    let finite = |j: usize| x[j].is_finite() && y[j].is_finite();
    let mut slide = Slide::<5>::from_state(state)?.counting(Order::DropAdd, period, row, finite)?;
    let out = correl_row(&mut slide, x, y, period, row);
    slide.write_state(next);
    Some(out)
}
