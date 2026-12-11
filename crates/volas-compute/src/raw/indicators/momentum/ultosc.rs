#[cfg(test)]
use crate::guard::state_after;
use volas_numeric::exact::Csum;
use volas_numeric::window::SlidingWideSums;

use crate::guard::{all_finite, Order, Slide, Window};
use crate::missing;

use super::try_difference_window;

/// Ultimate Oscillator (TA-Lib ULTOSC): a weighted blend of buying-pressure / true-
/// range ratios over three periods. Per bar, BP = `close − min(low, prevClose)` and
/// TR = the true range; with sliding sums `aₖ/bₖ` over `pₖ` bars, the value is
/// `100·(4·a₁/b₁ + 2·a₂/b₂ + a₃/b₃)/7` (a term is dropped if its TR-sum is ~0). The
/// 4/2/1 weights follow argument position, not magnitude. Row 0 is at absolute position
/// `origin` (term `j`, of bar `j + 1`, at `origin + j`). Default 7/14/28; lookback
/// = max period. Each period's sums slide window-locally ([`Slide`], see
/// `crate::guard`), one row at a time exactly as [`ultosc_step`] resumes them.
#[cfg(test)]
pub fn ultosc(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    p1: usize,
    p2: usize,
    p3: usize,
    origin: usize,
) -> Vec<f64> {
    ultosc_pass(high, low, close, p1, p2, p3, origin, &mut ())
}

/// Batch computation with terminal-state publication.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub fn ultosc_pass<S: crate::pass::StateSink>(high: &[f64],
    low: &[f64],
    close: &[f64],
    p1: usize,
    p2: usize,
    p3: usize,
    origin: usize, states: &mut S) -> Vec<f64> {
    ultosc_pass_with([high, low, close], [p1, p2, p3], origin, false, states)
}

/// ULTOSC batch computation with a remembered magnitude bound.
pub fn ultosc_pass_with<S: crate::pass::StateSink>(
    bars @ [high, low, close]: [&[f64]; 3], periods: [usize; 3], origin: usize, bounded: bool, states: &mut S,
) -> Vec<f64> {
    if !crate::missing::same_len(&bars) { return Vec::new(); }
    let n = close.len();
    let [p1, p2, p3] = periods;
    let lookback = p1.max(p2).max(p3);
    if periods.contains(&0) || lookback >= n || origin.checked_add(n - 1).is_none() {
        return states.output(n, f64::NAN).unwrap_or_default();
    }
    let live = states.resident_bytes();
    let Some(mut terms) = crate::pass::scratch::<[f64; 2]>(states, n - 1, live) else { return Vec::new(); };
    ultosc_terms(high, low, close, &mut terms);
    states.with_resident(terms.capacity() as u128 * size_of::<[f64; 2]>() as u128, |states| {
        if bounded || volas_core::missing::input_fact(terms.as_flattened()).is_bounded() {
            ultosc_slide::<true, S>(&terms, bars, periods, lookback, origin, states)
        } else {
            ultosc_slide::<false, S>(&terms, bars, periods, lookback, origin, states)
        }
    })
}

/// The output and the buying-pressure/true-range pair per bar after the first.
pub fn ultosc_workset(rows: usize, periods: [usize; 3]) -> crate::raw::KernelWorkset {
    let realizable = !periods.contains(&0) && periods.into_iter().all(|period| period < rows);
    let terms = if realizable { rows - 1 } else { 0 };
    crate::raw::KernelWorkset::with_scratch::<[f64; 2]>(rows, terms)
}

#[cfg(test)]
#[allow(dead_code)]
pub const ULTOSC_STATE_WORDS: usize = 3 * Slide::<2>::STATE;

fn ultosc_slide<const BOUNDED: bool, S: crate::pass::StateSink>(
    terms: &[[f64; 2]], bars: [&[f64]; 3], periods: [usize; 3], lookback: usize, origin: usize, states: &mut S,
) -> Vec<f64> {
    let n = terms.len() + 1;
    let Some(mut values) = states.output(n, f64::NAN) else { return Vec::new(); };
    let live = crate::pass::output_resident(states, &values);
    let workspace = states.workspace();
    let spill = match crate::admission::admit_wide_spill(
        lookback, workspace.as_ref(), live, "ultimate oscillator recovery",
    ) {
        Ok(budget) => budget,
        Err(error) => {
            states.allocation_failed(error);
            return Vec::new();
        }
    };
    let mut slides = [Slide::<2>::at(origin); 3];
    let mut wide = [None, None, None];
    let mut slide_recovery = [None, None, None];
    for (row, value) in values.iter_mut().enumerate() {
        match ultosc_row::<BOUNDED>(
            |j| terms[j], |i| [bars[0][i], bars[1][i], bars[2][i], bars[2][i - 1]], periods, lookback, row,
            &mut slides, &mut wide, &mut slide_recovery, Some(&spill),
        ) {
            Ok(computed) => *value = computed,
            Err(_) => {
                states.allocation_failed(volas_core::VolasError::Memory(
                    "cannot reserve ultimate oscillator recovery".into(),
                ));
                return Vec::new();
            }
        }
        states.record(row, n, |out| {
            for slide in &slides { slide.append_state(out); }
        });
    }
    values
}

// The numerical recurrence needs only the prepared terms. Keep their input
// witness and cold repair outside its register frame, once per column.
#[inline(never)]
fn ultosc_terms(high: &[f64], low: &[f64], close: &[f64], terms: &mut Vec<[f64; 2]>) {
    let n = close.len();
    let mut witness = missing::Finiteness::default();
    terms.extend((1..n).map(|i| {
        let inputs = [high[i], low[i], close[i], close[i - 1]];
        witness.record(ultosc_witness(inputs));
        ultosc_values(inputs)
    }));
    if !witness.all_finite() {
        ultosc_repair_terms(terms, high, low, close);
    }
}

/// ULTOSC's `[buying pressure, true range]` of bar `i >= 1`: `close − min(low, prev
/// close)` and [`super::tr_at`]. Both are missing when an input the bar reads is (the
/// per-row term rule, [`missing::term`]): `f64::min` would step over a missing prior
/// close.
#[inline]
fn ultosc_term_at([h, l, c, prev]: [f64; 4]) -> [f64; 2] {
    let values = ultosc_values([h, l, c, prev]);
    // Any missing input makes this witness non-finite. Finite-input overflow
    // can do so too: only the cold path checks admission, preserving IEEE terms.
    if ultosc_witness([h, l, c, prev]).is_finite() { values }
    else { ultosc_nonfinite_terms(h, l, c, prev, values[0], values[1]) }
}

#[inline(always)]
fn ultosc_values([h, l, c, prev]: [f64; 4]) -> [f64; 2] {
    [c - l.min(prev), super::super::tr_value([h, l, prev])]
}

#[inline(always)]
fn ultosc_witness([h, l, c, prev]: [f64; 4]) -> f64 {
    (h + l) + c + prev
}

#[cold]
#[inline(never)]
fn ultosc_repair_terms(terms: &mut [[f64; 2]], high: &[f64], low: &[f64], close: &[f64]) {
    for (j, values) in terms.iter_mut().enumerate() {
        let i = j + 1;
        *values = ultosc_nonfinite_terms(high[i], low[i], close[i], close[i - 1], values[0], values[1]);
    }
}

#[cold]
#[inline(never)]
fn ultosc_nonfinite_terms(h: f64, l: f64, c: f64, prev: f64, bp: f64, tr: f64) -> [f64; 2] {
    let tr = missing::term(&[h, l, prev], tr);
    missing::terms(&[c, l, prev], [bp, tr])
}

/// One row of [`ultosc`] (its terms are term `row - 1`; add, read, drop per period),
/// advancing the three periods' slides.
#[allow(clippy::too_many_arguments)]
fn ultosc_row<'a, const BOUNDED: bool>(
    term: impl Fn(usize) -> [f64; 2], bar: impl Fn(usize) -> [f64; 4], periods: [usize; 3], lookback: usize,
    row: usize, slides: &mut [Slide<2>; 3], wide: &mut [Option<SlidingWideSums<'a, 2>>; 3],
    slide_recovery: &mut [Option<SlidingWideSums<'a, 2>>; 3],
    budget: Option<&'a volas_numeric::SpillBudget>,
) -> Result<f64, volas_numeric::SpillExhausted> {
    if row == 0 {
        return Ok(f64::NAN);
    }
    let j = row - 1;
    let mut sums = [0.0; 6];
    let admits = |i| all_finite(term(i));
    let failure = std::cell::Cell::new(false);
    for (k, (slide, p)) in slides.iter_mut().zip(periods).enumerate() {
        let mut w = match slide.row_with_recovery(Order::AddReadDrop, p, j, admits, |_| {
            crate::guard::try_recover_slide_sums(&mut slide_recovery[k], p, j, budget, admits)
                .unwrap_or_else(|_| {
                    failure.set(true);
                    [Csum::default(); 2]
                })
        }) {
            Window::Partial => [f64::NAN; 2],
            Window::Sums(s) => s.map(|c| c.value()),
            Window::Bad => [f64::NAN; 2],
        };
        if failure.get() {
            return Err(volas_numeric::SpillExhausted);
        }
        if !BOUNDED && row >= lookback && (!w[0].is_finite() | !w[1].is_finite()) {
            w = ultosc_wide(&bar, p, row, &mut wide[k], budget)?;
        }
        sums[2 * k..2 * k + 2].copy_from_slice(&w);
    }
    Ok(if row >= lookback { ultosc_value(sums) } else { f64::NAN })
}

#[cold]
#[inline(never)]
fn ultosc_wide<'a>(
    bar: impl Fn(usize) -> [f64; 4], period: usize, row: usize,
    wide: &mut Option<SlidingWideSums<'a, 2>>, budget: Option<&'a volas_numeric::SpillBudget>,
) -> Result<[f64; 2], volas_numeric::SpillExhausted> {
    let scale = volas_numeric::algebra::fit(period.saturating_mul(2));
    try_difference_window(wide, period, row - 1, budget, |j| {
        let reads = bar(j + 1);
        let [bp, tr] = ultosc_values(reads.map(|x| x * scale));
        ultosc_nonfinite_terms(reads[0], reads[1], reads[2], reads[3], bp, tr)
    })
}

/// [`ultosc`]'s state after the rows (row 0 at absolute position `origin`): its three
/// periods' [`Slide`]s.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub fn ultosc_state(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    p1: usize,
    p2: usize,
    p3: usize,
    origin: usize,
) -> Option<Vec<f64>> {
    if [p1, p2, p3].contains(&0) { return None; }
    if !crate::missing::same_len(&[high, low, close]) { return None; }
    state_after(Slide::<2>::initial(origin).repeat(3), close.len(), |row, prev, next| {
        ultosc_step(high, low, close, p1, p2, p3, row, prev, next)
    })
}

/// One row of [`ultosc`] at `row`, from `state` into `next`.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub fn ultosc_step(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    p1: usize,
    p2: usize,
    p3: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if !crate::missing::same_len(&[high, low, close]) { return None; }
    const S: usize = Slide::<2>::STATE;
    let periods = [p1, p2, p3];
    if periods.contains(&0) || row >= close.len() || state.len() != 3 * S || next.len() != 3 * S {
        return None;
    }
    ultosc_step_at(periods, row, |i| [high[i], low[i], close[i], close[i - 1]], state, next, None, 0)
        .ok()
        .flatten()
}

pub(crate) fn ultosc_step_at(
    periods: [usize; 3], row: usize, bar: impl Fn(usize) -> [f64; 4], state: &[f64], next: &mut [f64],
    workspace: Option<&volas_core::materialization::AdmittedWorkspace>, resident: u128,
) -> volas_core::Result<Option<f64>> {
    const S: usize = Slide::<2>::STATE;
    let term = |j: usize| ultosc_term_at(bar(j + 1));
    let mut slides = [Slide::<2>::at(0); 3];
    for (k, slide) in slides.iter_mut().enumerate() {
        let Some(parsed) = Slide::from_state_for(Order::AddReadDrop, periods[k], &state[k * S..(k + 1) * S]) else {
            return Ok(None);
        };
        *slide = parsed;
        if let Some(j) = row.checked_sub(1) {
            let Some(counted) = slide.counting(Order::AddReadDrop, periods[k], j, |i| all_finite(term(i)).1) else {
                return Ok(None);
            };
            *slide = counted;
        }
    }
    let lookback = *periods.iter().max().expect("three periods");
    let spill = crate::admission::admit_wide_spill(
        lookback, workspace, resident, "ultimate oscillator recovery",
    )?;
    let value = ultosc_row::<false>(
        term, &bar, periods, lookback, row, &mut slides,
        &mut [None, None, None], &mut [None, None, None], Some(&spill),
    )
    .map_err(|_| volas_core::VolasError::Memory("cannot reserve ultimate oscillator recovery".into()))?;
    for (k, slide) in slides.iter().enumerate() {
        slide.write_state(&mut next[k * S..(k + 1) * S]);
    }
    Ok(Some(value))
}

/// ULTOSC from its three window sums `[a1, b1, a2, b2, a3, b3]`: `100·(4·a₁/b₁ +
/// 2·a₂/b₂ + a₃/b₃)/7`, dropping a term whose TR-sum is zero — the exact window sum of
/// non-negative ranges, tested exactly (TA-Lib's `< 1e-14` would drop every term of
/// prices below about `1e-14`). A NaN sum is kept (it is not zero), so a window holding a
/// bad bar is NaN rather than silently losing a term.
#[inline]
fn ultosc_value([a1, b1, a2, b2, a3, b3]: [f64; 6]) -> f64 {
    weighted_average_ratio_product([(a1, b1, 4.0), (a2, b2, 2.0), (a3, b3, 1.0)], 7.0, 100.0)
}

#[inline]
fn weighted_average_ratio_product(
    terms: [(f64, f64, f64); 3],
    divisor: f64,
    factor: f64,
) -> f64 {
    let mut sum = 0.0;
    let mut tiny = false;
    for (a, b, weight) in terms {
        if b != 0.0 {
            let ratio = a / b;
            let term = weight * ratio;
            tiny |= volas_numeric::algebra::ratio_needs_recovery(ratio, a, b)
                || volas_numeric::algebra::product_needs_recovery(term, weight, ratio);
            sum += term;
        }
    }
    if tiny {
        wide_weighted_average_ratio_product(terms, divisor, factor)
    } else {
        volas_numeric::algebra::ratio_product(sum, divisor, factor)
    }
}

#[cold]
#[inline(never)]
fn wide_weighted_average_ratio_product(
    terms: [(f64, f64, f64); 3],
    divisor: f64,
    factor: f64,
) -> f64 {
    use volas_numeric::wide::Wide;
    let weighted = terms
        .into_iter()
        .filter(|&(_, b, _)| b != 0.0)
        .map(|(a, b, weight)| (Wide::of(a) / Wide::of(b)) * Wide::of(weight));
    ((volas_numeric::wide::wide_mean(weighted, 1) / Wide::of(divisor)) * Wide::of(factor)).value()
}

pub fn ultosc_state_admits(periods: [usize; 3], state: &[f64]) -> bool {
    const S: usize = Slide::<2>::STATE;
    state.len() == 3 * S
        && state
            .chunks_exact(S)
            .zip(periods)
            .all(|(w, p)| Slide::<2>::from_state_for(Order::AddReadDrop, p, w).is_some())
}
