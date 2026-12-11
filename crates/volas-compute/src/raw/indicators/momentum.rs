use crate::guard::{all_finite, Order, Slide, Window};
use crate::missing;
use crate::raw::kernels;
use volas_numeric::algebra::relative_change;
use volas_numeric::exact::Csum;
use volas_numeric::window::SlidingWideSums;
// ---------------------------------------------------------------------------
// Momentum — change relative to the price `period` bars earlier
// ---------------------------------------------------------------------------

/// The momentum / rate-of-change family: each row against the row `period` bars back.
/// The one owner of the family's per-row rule — the batch kernels, TRIX's 1-period ROC
/// and the live resumes all evaluate [`Momentum::value`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Momentum {
    /// `current − prior` (TA-Lib MOM).
    Mom,
    /// `100·(current / prior − 1)` (TA-Lib ROC).
    Roc,
    /// `(current − prior) / prior` (TA-Lib ROCP).
    Rocp,
    /// `current / prior` (TA-Lib ROCR).
    Rocr,
    /// `100·current / prior` (TA-Lib ROCR100).
    Rocr100,
    /// Fractional change with an undefined result at a zero denominator.
    Change,
}

impl Momentum {
    /// The family member named `name` (`mom`, `roc`, `rocp`, `rocr`, `rocr100`).
    pub fn of(name: &str) -> Option<Momentum> {
        Some(match name {
            "mom" => Momentum::Mom,
            "roc" => Momentum::Roc,
            "rocp" => Momentum::Rocp,
            "rocr" => Momentum::Rocr,
            "rocr100" => Momentum::Rocr100,
            _ => return None,
        })
    }

    /// The value of `current` against `prior`. A ratio over a prior of exactly zero is
    /// `0.0` (TA-Lib's divide-by-zero guard) — for present values only: a missing input
    /// is missing (the per-row term rule, [`missing::term`]), so the zero-base branch
    /// never turns a missing value into `0`.
    #[inline(always)]
    pub fn value(self, current: f64, prior: f64) -> f64 {
        missing::term(&[current, prior], self.ieee_value(current, prior))
    }

    /// Arithmetic for admitted inputs, shared with the unchanged clean batch loop.
    #[inline(always)]
    pub(crate) fn ieee_value(self, current: f64, prior: f64) -> f64 {
        let value = match self {
            Momentum::Mom => return current - prior,
            Momentum::Change => {
                return if prior == 0.0 {
                    f64::NAN
                } else {
                    relative_change(current, prior) + 0.0
                }
            }
            Momentum::Roc => (current / prior - 1.0) * 100.0,
            Momentum::Rocp => relative_change(current, prior) + 0.0,
            Momentum::Rocr => current / prior,
            Momentum::Rocr100 => volas_numeric::algebra::ratio_product(current, prior, 100.0),
        };
        std::hint::select_unpredictable(prior == 0.0, 0.0, value)
    }

    /// The value at row `i` of `data` (NaN while `i < period`).
    #[inline]
    pub fn at(self, data: &[f64], period: usize, i: usize) -> f64 {
        if i < period || i >= data.len() {
            f64::NAN
        } else {
            self.value(data[i], data[i - period])
        }
    }

}

// One call per column keeps dispatch temporaries outside the numerical frame.
/// ROC of an internal cascade term: warm-up NaN is unpublished; infinity
/// produced by the cascade retains the indicator's IEEE arithmetic.
#[inline(always)]
pub(crate) fn roc_internal_value(current: f64, prior: f64) -> f64 {
    // A select keeps the batch loop vectorisable even when period is the known
    // constant 1 in TRIX. Canonical NaN and the internal infinity/zero rules are
    // identical to the scalar branch, including a NaN over a zero prior.
    std::hint::select_unpredictable(
        current.is_nan() | prior.is_nan(),
        f64::NAN,
        Momentum::Roc.ieee_value(current, prior),
    )
}

/// Internal ROC keeps IEEE zero-base division and can reuse batch input admission.
#[inline]
pub(super) fn unguarded_roc<const COMPLETE: bool>(close: &[f64], p: usize, i: usize) -> f64 {
    if i < p {
        return f64::NAN;
    }
    let value = unguarded_roc_value(close[i], close[i - p]);
    if COMPLETE {
        value
    } else {
        missing::term(&[close[i], close[i - p]], value)
    }
}
#[inline(always)]
pub(crate) fn unguarded_roc_value(current: f64, prior: f64) -> f64 {
    (current / prior - 1.0) * 100.0
}

/// Williams %R from a window's extremes and the close: `(HH − close) · (−100 / (HH − LL))`,
/// `0` for a flat range — TA-Lib's formula with one range reciprocal instead of its
/// `(range / −100)` and second division. The extremes' zeros are made `+0` first
/// ([`kernels::canonical_zero`]): which signed zero the tracker kept depends on where it
/// last rebuilt, and a recomputed window (the live refresh) rebuilds elsewhere.
#[inline(always)]
pub(crate) fn willr_value<const BANDED: bool>(highest: f64, lowest: f64, close: f64) -> f64 {
    let (highest, lowest) = (
        kernels::canonical_zero(highest),
        kernels::canonical_zero(lowest),
    );
    let range = highest - lowest;
    if range == 0.0 {
        0.0
    } else if BANDED {
        // The smallest nonzero difference of two prices in the band is 2^-452.
        // The quotient and its product with the close difference both fit.
        (-100.0 / range) * (highest - close)
    } else {
        let distance = highest - close;
        if range.abs().max(distance.abs()) == f64::INFINITY {
            volas_numeric::scale::widened([highest, lowest, close], 0, |[h, l, c]| {
                volas_numeric::algebra::ratio_product(-100.0, h - l, h - c)
            })
        } else {
            volas_numeric::algebra::ratio_product(-100.0, range, distance)
        }
    }
}

/// Batch computation with terminal-state publication.
pub fn imi_pass<S: crate::pass::StateSink>(
    open: &[f64],
    close: &[f64],
    period: usize,
    origin: usize,
    states: &mut S,
) -> Vec<f64> {
    imi_pass_with(open, close, period, origin, false, states)
}

/// The IMI batch pass, using an available input magnitude bound.
pub fn imi_pass_with<S: crate::pass::StateSink>(
    open: &[f64],
    close: &[f64],
    period: usize,
    origin: usize,
    bounded: bool,
    states: &mut S,
) -> Vec<f64> {
    if open.len() != close.len() {
        return Vec::new();
    }
    if bounded {
        imi_slide::<true, S>(open, close, period, origin, states)
    } else {
        imi_slide::<false, S>(open, close, period, origin, states)
    }
}

fn imi_slide<const BOUNDED: bool, S: crate::pass::StateSink>(
    open: &[f64],
    close: &[f64],
    period: usize,
    origin: usize,
    states: &mut S,
) -> Vec<f64> {
    let n = close.len();
    if period == 0 || period > n || origin.checked_add(n).is_none() {
        return states.output(n, f64::NAN).unwrap_or_default();
    }
    let lookback = period - 1;
    // Each bar's up / down move; the window sums slide (add the entering bar, drop the leaving
    // one) -> O(n) instead of re-scanning the window each bar, exact ([`Csum`], re-anchored
    // at absolute positions) so a window's sums are its own however long the slide.
    let updown = |i: usize| -> (f64, f64) {
        let [u, d] = imi_updown(open[i], close[i]);
        (u, d)
    };
    let Some(values) = states.output(n, f64::NAN) else {
        return Vec::new();
    };
    let live = crate::pass::output_resident(states, &values);
    let spill = match crate::admission::require_workspace(states.workspace(), "intraday momentum recovery")
        .and_then(|ws| crate::admission::admit_wide_spill(period, &ws, live, "intraday momentum recovery"))
    {
        Ok(budget) => budget,
        Err(error) => {
            states.allocation_failed(error);
            return Vec::new();
        }
    };
    let budget = Some(&spill);
    let (mut up_sum, mut down_sum) = (Csum::default(), Csum::default());
    for i in 0..lookback {
        let (u, d) = updown(i);
        up_sum.add(u);
        down_sum.add(d);
        states.record(i, n, |out| {
            Slide::append_components(out, [up_sum, down_sum], 0, origin + i + 1)
        });
    }
    let mut out = crate::buf::OutBuf::from_initialized(values, lookback);
    let mut wide = None;
    for today in lookback..n {
        let (u, d) = updown(today);
        up_sum.add(u);
        down_sum.add(d);
        if !(up_sum.is_exact() && down_sum.is_exact()) {
            drop(wide);
            drop(out);
            return imi_nonfinite(open, close, period, origin, states);
        }
        let (up, down) = (up_sum.value(), down_sum.value());
        let value = if BOUNDED {
            imi_value(up, down)
        } else {
            match imi_read(open, close, period, today, [up, down], &mut wide, budget) {
                Ok(v) => v,
                Err(_) => {
                    states.allocation_failed(volas_core::VolasError::Memory(
                        "cannot reserve intraday momentum recovery".into(),
                    ));
                    return Vec::new();
                }
            }
        };
        // SAFETY: `today < n`, the buffer's length.
        unsafe { out.set(today, value) };
        let (lu, ld) = updown(today - lookback);
        up_sum.sub(lu);
        down_sum.sub(ld);
        states.record(today, n, |out| {
            Slide::append_components(out, [up_sum, down_sum], 0, origin + today + 1)
        });
    }
    if up_sum.value().is_finite() && down_sum.value().is_finite() {
        return out.finish();
    }
    drop(wide);
    drop(out);
    imi_nonfinite(open, close, period, origin, states)
}

#[cold]
#[inline(never)]
fn imi_nonfinite(
    open: &[f64],
    close: &[f64],
    period: usize,
    origin: usize,
    states: &mut impl crate::pass::StateSink,
) -> Vec<f64> {
    let n = close.len();
    states.restart();
    // A non-finite bar entered: window-local careful path (see `crate::guard`).
    let Some(mut values) = states.output(n, f64::NAN) else {
        return Vec::new();
    };
    let live = crate::pass::output_resident(states, &values);
    let spill = match crate::admission::require_workspace(states.workspace(), "intraday momentum recovery")
        .and_then(|ws| crate::admission::admit_wide_spill(period, &ws, live, "intraday momentum recovery"))
    {
        Ok(budget) => budget,
        Err(error) => {
            states.allocation_failed(error);
            return Vec::new();
        }
    };
    let budget = Some(&spill);
    let memory =
        || volas_core::VolasError::Memory("cannot reserve intraday momentum recovery".into());
    let mut slide = Slide::at(origin);
    let mut wide = None;
    let term = |i| all_finite(imi_term(open[i], close[i]));
    let mut slide_recovery = None;
    let failure = std::cell::Cell::new(false);
    for (i, slot) in values.iter_mut().enumerate().take(n) {
        let value = match slide.row_with_recovery(Order::AddReadDrop, period, i, term, |_| {
            crate::guard::try_recover_slide_sums(&mut slide_recovery, period, i, budget, term)
                .unwrap_or_else(|_| {
                    failure.set(true);
                    [Csum::default(); 2]
                })
        }) {
            Window::Partial => {
                if failure.get() {
                    states.allocation_failed(memory());
                    return Vec::new();
                }
                states.record(i, n, |out| slide.append_state(out));
                continue;
            }
            Window::Sums(sums) => {
                if failure.get() {
                    states.allocation_failed(memory());
                    return Vec::new();
                }
                match imi_read(
                    open,
                    close,
                    period,
                    i,
                    sums.map(|s| s.value()),
                    &mut wide,
                    budget,
                ) {
                    Ok(v) => v,
                    Err(_) => {
                        states.allocation_failed(memory());
                        return Vec::new();
                    }
                }
            }
            Window::Bad => {
                if failure.get() {
                    states.allocation_failed(memory());
                    return Vec::new();
                }
                match imi_wide(open, close, period, i, &mut wide, budget) {
                    Ok(v) => v,
                    Err(_) => {
                        states.allocation_failed(memory());
                        return Vec::new();
                    }
                }
            }
        };
        *slot = value;
        states.record(i, n, |out| slide.append_state(out));
    }
    values
}

mod cci;
use cci::typical_checked;
pub use cci::*;

mod trix;

mod ultosc;
pub use ultosc::*;

pub(crate) fn imi_step_at(
    period: usize,
    row: usize,
    get: impl Fn(usize) -> [f64; 2],
    state: &[f64],
    next: &mut [f64],
    workspace: Option<&volas_core::materialization::AdmittedWorkspace>,
    resident: u128,
) -> volas_core::Result<Option<f64>> {
    let term = |j| {
        let [open, close] = get(j);
        all_finite(imi_updown(open, close))
    };
    let Some(mut slide) = Slide::<2>::from_state(state)
        .and_then(|slide| slide.counting(Order::AddReadDrop, period, row, |j| term(j).1))
    else {
        return Ok(None);
    };
    let ws = workspace.ok_or_else(|| volas_core::VolasError::Memory("cannot reserve intraday momentum recovery".into()))?;
    let spill = crate::admission::admit_wide_spill(
        period,
        ws,
        resident,
        "intraday momentum recovery",
    )?;
    let failure = std::cell::Cell::new(false);
    let mut slide_recovery = None;
    let sums = match slide.row_with_recovery(Order::AddReadDrop, period, row, term, |_| {
        crate::guard::try_recover_slide_sums(&mut slide_recovery, period, row, Some(&spill), term)
            .unwrap_or_else(|_| {
                failure.set(true);
                [Csum::default(); 2]
            })
    }) {
        Window::Partial => [f64::NAN; 2],
        Window::Sums(sums) => sums.map(|s| s.value()),
        Window::Bad => [f64::INFINITY; 2],
    };
    if failure.get() {
        return Err(volas_core::VolasError::Memory(
            "cannot reserve intraday momentum recovery".into(),
        ));
    }
    let [up, down] = sums;
    let value = if (up + down).is_infinite() {
        imi_wide_at(get, period, row, &mut None, Some(&spill)).map_err(|_| {
            volas_core::VolasError::Memory("cannot reserve intraday momentum recovery".into())
        })?
    } else {
        imi_value(up, down)
    };
    slide.write_state(next);
    Ok(Some(value))
}

/// IMI's `[up, down]` move of a bar: `close − open` on an up bar, `open − close` else.
#[inline]
fn imi_updown(o: f64, c: f64) -> [f64; 2] {
    if c > o {
        [c - o, 0.0]
    } else {
        [0.0, o - c]
    }
}

/// Admit the original prices; a generated up/down infinity remains IEEE.
#[inline]
fn imi_term(o: f64, c: f64) -> [f64; 2] {
    missing::terms(&[o, c], imi_updown(o, c))
}

/// IMI from a window's up / down sums: `100·up/(up+down)`.
#[inline]
fn imi_value(up: f64, down: f64) -> f64 {
    volas_numeric::algebra::ratio_product(up, up + down, 100.0)
}

#[inline(always)]
fn imi_read<'a>(
    open: &[f64],
    close: &[f64],
    period: usize,
    row: usize,
    [up, down]: [f64; 2],
    wide: &mut Option<SlidingWideSums<'a, 2>>,
    budget: Option<&'a volas_numeric::SpillBudget>,
) -> Result<f64, volas_numeric::SpillExhausted> {
    if (up + down).is_infinite() {
        imi_wide(open, close, period, row, wide, budget)
    } else {
        Ok(imi_value(up, down))
    }
}

#[cold]
#[inline(never)]
fn imi_wide<'a>(
    open: &[f64],
    close: &[f64],
    period: usize,
    row: usize,
    wide: &mut Option<SlidingWideSums<'a, 2>>,
    budget: Option<&'a volas_numeric::SpillBudget>,
) -> Result<f64, volas_numeric::SpillExhausted> {
    imi_wide_at(|i| [open[i], close[i]], period, row, wide, budget)
}

fn imi_wide_at<'a>(
    get: impl Fn(usize) -> [f64; 2],
    period: usize,
    row: usize,
    wide: &mut Option<SlidingWideSums<'a, 2>>,
    budget: Option<&'a volas_numeric::SpillBudget>,
) -> Result<f64, volas_numeric::SpillExhausted> {
    let scale = volas_numeric::algebra::fit(period.saturating_mul(2));
    let [up, down] = try_difference_window(wide, period, row, budget, |i| {
        let [open, close] = get(i);
        imi_term(open * scale, close * scale)
    })?;
    Ok(imi_value(up, down))
}

pub(super) fn try_difference_window<'a>(
    wide: &mut Option<SlidingWideSums<'a, 2>>,
    period: usize,
    row: usize,
    budget: Option<&'a volas_numeric::SpillBudget>,
    term: impl Fn(usize) -> [f64; 2],
) -> Result<[f64; 2], volas_numeric::SpillExhausted> {
    let wide = wide.get_or_insert_with(|| SlidingWideSums::with_budget(period, budget));
    wide.try_step_values(row, term)?;
    wide.try_values()
}

mod mfi;
pub use mfi::*;
mod bop;
pub use bop::bop_value;
mod aroon;
pub(crate) use aroon::*;

pub fn imi_state_admits(period: usize, state: &[f64]) -> bool {
    Slide::<2>::from_state_for(Order::AddReadDrop, period, state).is_some()
}

#[cfg(test)]
mod imi_tests {
    use crate::raw::indicators::test_support::{budget, col, prop_options, values};

    #[test]
    fn imi_reads_an_all_up_window_with_an_overflowing_rounded_sum() {
        // The two small gains sum to half an ulp of MAX; the leading flat
        // bar leaves after reading and does not reduce the accumulated sum.
        let half_of_half_ulp = f64::from_bits(1992u64 << 52);
        let close = [0.0, f64::MAX, half_of_half_ulp, half_of_half_ulp];
        let out = values(crate::indicators::imi(&col(&[0.0; 4]), &col(&close), 4, 0, prop_options(), &mut budget()).unwrap());
        assert!(out[..3].iter().all(|value| value.is_nan()));
        assert_eq!(out[3], 100.0);
    }
}
