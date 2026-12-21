//! Moving averages: SMA / EMA / SMMA / WMA / BBI, with the EMA / SMMA state-carry
//! resumes (their steps are [`smoothing`]'s, shared with the cascade and MACD families).

mod wma;

use volas_core::budget::{try_alloc_exact_vec, MemoryReservation};
use volas_core::Result as VolasResult;
use volas_numeric::exact::Csum;
use volas_numeric::wide::{Wide, WideExpansion};
use volas_numeric::{SpillBudget, SpillExhausted};

mod alma;
pub(crate) use alma::alma_in;
pub(crate) use crate::raw::smoothing::Smoothed;
pub use crate::raw::smoothing::SmoothingCodec;

/// Exponential moving average (TA-Lib: SMA-seeded, `k = 2/(period+1)`).
pub fn ema(close: &[f64], period: usize, res: &mut MemoryReservation) -> VolasResult<Vec<f64>> {
    ema_pass(close, period, res)
}

/// EMA batch values admitted under `res`.
pub fn ema_pass(close: &[f64], period: usize, res: &mut MemoryReservation) -> VolasResult<Vec<f64>> {
    crate::raw::smoothing::ema_values(close, period, res)
}

/// Restore, advance and freeze an EMA at an explicit one-row snapshot boundary.
pub(crate) fn ema_resume_one(data: &[f64], period: usize, row: usize, state: &[f64], next: &mut [f64]) -> Option<f64> {
    step_smoothing(SmoothingCodec::ema(period), *data.get(row)?, state, next)
}

fn step_smoothing(codec: SmoothingCodec, price: f64, state: &[f64], next: &mut [f64]) -> Option<f64> {
    let mut live = codec.restore(state)?;
    let value = codec.step(&mut live, price);
    live.write_snapshot(next).then_some(value)
}

pub fn ema_state_admits(state: &[f64]) -> bool {
    SmoothingCodec::ema(1).restore(state).is_some()
}

/// WMA batch pass admitted under `res`.
pub fn wma_pass(
    data: &[f64],
    period: usize,
    res: &mut MemoryReservation,
) -> VolasResult<Vec<f64>> {
    let n = data.len();
    if period == 0 || period > n {
        return crate::buf::alloc_filled(res, n, f64::NAN, "weighted moving average");
    }
    // Skip a leading-NaN warm-up prefix (derived inputs — e.g. the stochastic %K line —
    // warm up with NaN): compute from the first finite value onward, mirroring sma/ema.
    let start = data.iter().position(|x| !x.is_nan()).unwrap_or(n);
    if period > n - start {
        return crate::buf::alloc_filled(res, n, f64::NAN, "weighted moving average");
    }
    let spill = crate::buf::dynamic_spill(res, "weighted moving average recovery")?;
    let (values, finite) = wma_dense(&data[start..], period, res, &spill)?;
    let values = if finite {
        values
    } else {
        crate::buf::drop_vec(values, res);
        wma_nonfinite(data, period, res, start)?
    };
    if start == 0 {
        Ok(values)
    } else {
        let mut out = match crate::buf::alloc_filled(res, n, f64::NAN, "weighted moving average") {
            Ok(out) => out,
            Err(err) => {
                crate::buf::drop_vec(values, res);
                return Err(err);
            }
        };
        out[start..].copy_from_slice(&values);
        crate::buf::drop_vec(values, res);
        Ok(out)
    }
}

#[cold]
#[inline(never)]
fn wma_nonfinite(
    data: &[f64],
    period: usize,
    res: &mut MemoryReservation,
    start: usize,
) -> VolasResult<Vec<f64>> {
    let data_tail = &data[start..];
    if !data_tail.iter().any(|value| value.is_infinite()) {
        return wma::wma_careful(data_tail, period, res);
    }
    // The finite accumulator excludes infinities. Preserve their IEEE results
    // and the exact same cache words as single-row continuation.
    let mut out = try_alloc_exact_vec::<f64>(data_tail.len(), res, "weighted moving average")?;
    let spill = match crate::buf::dynamic_spill(res, "weighted moving average recovery") {
        Ok(spill) => spill,
        Err(err) => {
            crate::buf::drop_vec(out, res);
            return Err(err);
        }
    };
    let mut prev = WMA_INITIAL;
    let mut next = WMA_INITIAL;
    for i in 0..data_tail.len() {
        let row = start + i;
        let value = match wma_row_in(period, row, &|j| data[j], &prev, &mut next, &spill) {
            Ok(Some(value)) => value,
            Ok(None) => {
                crate::buf::drop_vec(out, res);
                return Ok(Vec::new());
            }
            Err(_) => {
                crate::buf::drop_vec(out, res);
                return Err(res.spill_refusal_error("weighted moving average recovery"));
            }
        };
        std::mem::swap(&mut prev, &mut next);
        out.push(value);
    }
    Ok(out)
}

/// Dense finite WMA within the caller's already-admitted output and spill headroom.
pub(crate) fn wma_finite_admitted(
    data: &[f64],
    period: usize, res: &mut MemoryReservation,
    budget: &SpillBudget,
) -> VolasResult<Vec<f64>> {
    let (mut values, finite) = wma_dense(data, period, res, budget)?;
    if finite { return Ok(values); }
    wma::wma_finite_wide_into(data, period, &mut values);
    Ok(values)
}

volas_numeric::fma_dispatch! {
/// Slide the dense WMA and report whether its running sums stayed finite.
fn wma_dense(data: &[f64], period: usize, res: &mut MemoryReservation, budget: &SpillBudget) -> VolasResult<(Vec<f64>, bool)> {
    let n = data.len();
    let mut out = crate::buf::alloc_filled(res, n, f64::NAN, "weighted moving average")?;
    let denom = wma_weight_sum(period);
    let pf = period as f64;
    let status: Result<bool, SpillExhausted> = (|| {
        let dst = out.as_mut_slice();
        let mut finite = true;
        // Re-sum at an anchor or when a sum went inexact. The fast pass stops once a
        // non-finite row has poisoned it (the careful pass recomputes every row); the
        // careful pass, whose sums hold finite rows only, always re-sums.
        let mut reanchor = |sum: &mut Csum, wsum: &mut Csum, end: usize| -> Result<bool, SpillExhausted> {
            finite &= sum.value().is_finite() && wsum.value().is_finite();
            (*sum, *wsum) = wma_sums_in_budget(data[end + 1 - period..=end].iter().copied(),
                |_| true, budget)?;
            finite &= sum.is_exact() && wsum.is_exact();
            Ok(!finite)
        };
        let exact = |a: &Csum, b: &Csum| a.is_exact() && b.is_exact();
        // Seed the first full window directly.
        let mut sum = Csum::default(); // plain window sum
        let mut wsum = Csum::default(); // weighted sum: newest bar * period ... oldest * 1
        #[allow(clippy::needless_range_loop)] // numeric kernel: index-loop kept for hot-path codegen stability
        for j in 0..period {
            wma_seed(&mut sum, &mut wsum, j, data[j]);
            if !exact(&sum, &wsum) && j + 1 == period && reanchor(&mut sum, &mut wsum, j)? {
                return Ok(false);
            }
        }
        // SAFETY: both callers admit `1 <= period <= n`, so row `period - 1` is inside the buffer.
        dst[period - 1] = wma_mean_in(&wsum, denom, true, data[..period].iter().copied(), budget)?;
        // Slide: dropping the oldest (weight 1) raises every retained weight by one.
        for i in period..n {
            let entering = data[i];
            let leaving = data[i - period];
            wma_slide(&mut sum, &mut wsum, pf, Some(entering), Some(leaving));
            if !exact(&sum, &wsum) && reanchor(&mut sum, &mut wsum, i)? {
                return Ok(false);
            }
            // SAFETY: `i < n`, the buffer's length.
            dst[i] = wma_mean_in(&wsum, denom, true, data[i + 1 - period..=i].iter().copied(), budget)?;
        }
        if !(finite && sum.value().is_finite()) {
            // An input NaN may carry the debug buffer's unwritten-slot marker.
            return Ok(false);
        }
        Ok(crate::guard::finite_means(dst, period - 1))
    })();
    match status {
        Ok(finite) => Ok((out, finite)),
        Err(_) => {
            crate::buf::drop_vec(out, res);
            Err(res.spill_refusal_error("weighted moving average recovery"))
        }
    }
}
}

/// The weighted mean `Σw·x / denom` of a clean window from its exact weighted sum — or,
/// where finite rows carried that sum past the `f64` range, from the window's own `rows`
/// (oldest first, weight `1..`) scaled into it ([`volas_numeric::algebra::mean`]). The `fast` pass
/// reads its sum as it is: a poisoned one is left to the careful pass.
#[inline(always)]
fn wma_mean_in(
    wsum: &Csum, denom: f64, fast: bool, rows: impl Iterator<Item = f64>,
    budget: &SpillBudget,
) -> Result<f64, SpillExhausted> {
    let mean = wsum.mean(denom);
    if fast || mean.is_finite() { return Ok(mean); }
    wma_wide_mean(denom, rows, budget)
}

#[cold]
#[inline(never)]
fn wma_wide_mean(
    denom: f64, rows: impl Iterator<Item = f64>, budget: &SpillBudget,
) -> Result<f64, SpillExhausted> {
    let mut weighted = WideExpansion::with_budget(budget);
    let mut ieee = 0.0;
    for (j, value) in rows.enumerate() {
        if value.is_finite() {
            weighted.try_add_float_product(Wide::of(value), Wide::of((j + 1) as f64))?;
        } else {
            ieee += value;
        }
    }
    if ieee != 0.0 { Ok(ieee) } else { weighted.try_divided_by(Wide::of(denom)) }
}

/// The WMA sums `(Σx, Σw·x)` of one window, oldest first (weight `1..`).
#[cold]
pub(super) fn wma_sums_in_budget(
    rows: impl Iterator<Item = f64> + Clone, admit: impl Fn(f64) -> bool,
    budget: &SpillBudget,
) -> Result<(Csum, Csum), SpillExhausted> {
    let [mut sum, mut weighted] = wma_sums_in(rows.clone(), &admit);
    if sum.is_exact() && weighted.is_exact() { return Ok((sum, weighted)); }
    let mut exact = WideExpansion::with_budget(budget);
    let mut weighted_exact = WideExpansion::with_budget(budget);
    let mut ieee = 0.0;
    for (j, value) in rows.enumerate().filter(|(_, value)| admit(*value)) {
        if value.is_finite() {
            if !sum.is_exact() { exact.try_add_f64(value)?; }
            if !weighted.is_exact() {
                weighted_exact.try_add_float_product(Wide::of(value), Wide::of((j + 1) as f64))?;
            }
        } else {
            ieee += value;
        }
    }
    let project = |sum: &mut Csum, expansion: WideExpansion<'_>| -> Result<(), SpillExhausted> {
        if !sum.is_exact() {
            let (hi, lo, exact) = if ieee != 0.0 { (ieee, 0.0, false) } else { expansion.try_csum_words()? };
            *sum = Csum::from_parts(hi, lo, exact);
        }
        Ok(())
    };
    project(&mut sum, exact)?;
    project(&mut weighted, weighted_exact)?;
    Ok((sum, weighted))
}

volas_numeric::fma_dispatch! {
/// Compensated sums for the selected rows of a weighted window.
fn wma_sums_in(rows: impl Iterator<Item = f64>, admit: &impl Fn(f64) -> bool) -> [Csum; 2] {
    let (mut sum, mut wsum) = (Csum::default(), Csum::default());
    for (j, x) in rows.enumerate() {
        if admit(x) {
            wma_seed(&mut sum, &mut wsum, j, x);
        }
    }
    [sum, wsum]
}
}

/// The sum of the WMA weights `1..=period`, `period·(period+1)/2`, formed in `u128` —
/// exact for every `period` — and rounded to `f64` once.
pub(super) fn wma_weight_sum(period: usize) -> f64 {
    let q = period as u128;
    (q * (q + 1) / 2) as f64
}

/// Seed the first WMA window with its `j`-th row (weight `j + 1`), the weighted term
/// exact.
#[inline(always)]
fn wma_seed(sum: &mut Csum, wsum: &mut Csum, j: usize, x: f64) {
    sum.add(x);
    wsum.add_prod(x, (j + 1) as f64);
}

/// Slide the WMA sums one row: the entering row (if in the sums) joins `Σw·x` at
/// weight `period` (exactly), every retained weight drops by one (`Σw·x` loses the old
/// `Σx`, both its words), then `Σx` takes the entering row and drops the leaving one.
#[inline(always)]
fn wma_slide(sum: &mut Csum, wsum: &mut Csum, pf: f64, entering: Option<f64>, leaving: Option<f64>) {
    if let Some(e) = entering {
        wsum.add_prod(pf, e);
    }
    wsum.sub_sum(sum);
    if let Some(e) = entering {
        sum.add(e);
    }
    if let Some(l) = leaving {
        sum.sub(l);
    }
}

pub(crate) fn vwma_recover_window(
    rows: impl Iterator<Item = (f64, f64)> + Clone,
    budget: &SpillBudget, res: &mut MemoryReservation,
) -> volas_core::Result<f64> {
    use volas_numeric::wide::{try_wide_mean_in, Wide};

    if rows.clone().any(|(price, volume)| crate::missing::any_of(&[price, volume])) {
        return Ok(f64::NAN);
    }
    let memory = |_| res.spill_refusal_error("VWMA recovery");
    let pv = try_wide_mean_in(rows.clone().map(|(price, volume)| Wide::of(price) * Wide::of(volume)), 1, budget).map_err(memory)?;
    let vv = try_wide_mean_in(rows.map(|(_, volume)| Wide::of(volume)), 1, budget).map_err(memory)?;
    Ok(if vv.is_zero() { f64::NAN } else { (pv / vv).value() })
}

/// Fallible reservation-admitted version of [`swma_with`].
pub(crate) fn swma_in(
    close: &[f64], bounded: bool, res: &mut MemoryReservation,
) -> VolasResult<Vec<f64>> {
    if close.iter().any(|x| x.abs() < 6.0 * f64::MIN_POSITIVE && *x != 0.0) {
        swma_series::<true>(close, bounded, res)
    } else {
        swma_series::<false>(close, bounded, res)
    }
}

fn swma_series<const SMALL: bool>(
    close: &[f64], bounded: bool, res: &mut MemoryReservation,
) -> VolasResult<Vec<f64>> {
    let n = close.len();
    let start = 3.min(n);
    let mut out = try_alloc_exact_vec::<f64>(n, res, "SWMA")?;
    out.resize(start, f64::NAN);
    let rows = |i: usize| [close[i - 3], close[i - 2], close[i - 1], close[i]];
    let mut recover = false;
    for i in start..n {
        let value = swma_mean::<SMALL>(rows(i));
        recover |= !bounded && !value.is_finite();
        out.push(value);
    }
    if recover {
        for (offset, slot) in out[start..].iter_mut().enumerate() {
            if !slot.is_finite() {
                let window = rows(start + offset);
                *slot = if window.iter().all(|x| x.is_finite()) {
                    symmetric_four_mean_wide(window, swma_mean::<false>)
                } else {
                    let has_nan = window.iter().any(|x| x.is_nan());
                    let has_pos = window.contains(&f64::INFINITY);
                    let has_neg = window.contains(&f64::NEG_INFINITY);
                    if has_nan || (has_pos && has_neg) {
                        f64::NAN
                    } else if has_pos {
                        f64::INFINITY
                    } else {
                        f64::NEG_INFINITY
                    }
                };
            }
        }
    }
    Ok(out)
}

#[inline(always)]
fn swma_mean<const SMALL: bool>(rows: [f64; 4]) -> f64 {
    symmetric_four_mean(rows, |[a, b, c, d]| {
        let value = a / 6.0 + b * 2.0 / 6.0 + c * 2.0 / 6.0 + d / 6.0;
        if SMALL && value.abs() < volas_numeric::algebra::WEIGHTED_FLOOR && rows.iter().any(|x| x.abs() < 6.0 * f64::MIN_POSITIVE && *x != 0.0) {
            swma_small(rows)
        } else { value }
    }, f64::is_finite)
}

#[inline(always)]
pub(crate) fn symmetric_four_mean(
    rows: [f64; 4],
    plain: impl Fn([f64; 4]) -> f64,
    can_cancel: impl Fn(f64) -> bool,
) -> f64 {
    let [a, b, c, d] = rows;
    let value = plain(rows);
    let sign = (-0.0f64).to_bits();
    if ((a.to_bits() ^ d.to_bits()) == sign) & ((b.to_bits() ^ c.to_bits()) == sign) & can_cancel(value) {
        0.0
    } else {
        value
    }
}

#[cold]
#[inline(never)]
pub(crate) fn symmetric_four_mean_wide(rows: [f64; 4], plain: impl Fn([f64; 4]) -> f64) -> f64 {
    if rows.iter().all(|x| x.is_finite()) && rows.iter().any(|&x| x > 0.0) && rows.iter().any(|&x| x < 0.0) {
        let terms = [1.0, 2.0, 2.0, 1.0].into_iter().zip(rows)
            .map(|(w, x)| volas_numeric::wide::Wide::of(w) * volas_numeric::wide::Wide::of(x));
        let inline = SpillBudget::new(0);
        volas_numeric::wide::try_wide_mean_in(terms, 6, &inline).expect("4-term inline wide mean").value()
    } else {
        volas_numeric::algebra::fitted_value::<6, 4>(rows, plain)
    }
}

#[cold]
#[inline(never)]
fn swma_small(rows: [f64; 4]) -> f64 {
    use volas_numeric::wide::Wide;
    rows.into_iter().zip([1.0, 2.0, 2.0, 1.0]).fold(Wide::of(0.0), |sum, (price, weight)| {
        sum + (Wide::of(price) * Wide::of(weight)) / Wide::of(6.0)
    }).value()
}

// ---------------------------------------------------------------------------
// Resumable forms: each finite-window average carries the running sums of its full
// computation (in its exact operation order), so a resume of one row at a time is
// bit-identical to recomputing the whole column — and replacing the newest row costs
// one step.
// ---------------------------------------------------------------------------

/// The resumable state of [`wma`]: `[Σx, Σw·x]` (each a [`Csum`]), the non-finite rows
/// in the window, the rows since the first non-NaN value (the seed of the first window,
/// then the slide).
pub(crate) const WMA_STATE: usize = 2 * Csum::STATE + 2;
const WMA_INITIAL: [f64; WMA_STATE] = [0.0; WMA_STATE];

/// The state of a WMA before its first row.
pub(crate) fn wma_initial() -> Vec<f64> {
    WMA_INITIAL.to_vec()
}

pub(crate) fn read_wma_state(period: usize, state: &[f64]) -> Option<(Csum, Csum, usize, usize)> {
    if period == 0 { return None; }
    let [sum, sum_error, weighted, weighted_error, bad, seen] = *<&[f64; WMA_STATE]>::try_from(state).ok()?;
    let bad = crate::guard::decode_state_count(bad)?;
    let seen = crate::guard::decode_state_count(seen)?;
    if seen > period || bad > seen { return None; }
    Some((
        Csum::from_state(&[sum, sum_error])?,
        Csum::from_state(&[weighted, weighted_error])?,
        bad,
        seen,
    ))
}

volas_numeric::fma_dispatch! {
/// One row of [`wma`] over the series `term` (the careful [`wma_dense`] loop, its
/// leading-NaN skip included), from `state` into `next`.
pub(crate) fn wma_row_in(
    period: usize, row: usize, term: &impl Fn(usize) -> f64, state: &[f64], next: &mut [f64],
    budget: &SpillBudget,
) -> Result<Option<f64>, SpillExhausted> {
    // Every caller (`MaStage::step`, the HMA / DKX / Coppock steps) checks both lengths.
    debug_assert!(state.len() == WMA_STATE && next.len() == WMA_STATE);
    let Some((mut sum, mut wsum, mut bad, seen)) = read_wma_state(period, state) else { return Ok(None); };
    if !crate::guard::holds_window(row, seen, period) {
        return Ok(None);
    }
    let x = term(row);
    if seen == 0 && x.is_nan() {
        // the leading-NaN warm-up: skipped (not a row of the average yet)
        next.copy_from_slice(state);
        return Ok(Some(f64::NAN));
    }
    let denom = wma_weight_sum(period);
    let pf = period as f64;
    let value = if seen < period {
        // seed the first full window directly
        if !crate::missing::is_nan(x) {
            wma_seed(&mut sum, &mut wsum, seen, x);
        } else {
            bad += 1;
        }
        if seen + 1 == period {
            if !(sum.is_exact() && wsum.is_exact()) {
                (sum, wsum) = wma_sums_in_budget((row + 1 - period..=row).map(term), |v| !crate::missing::is_nan(v), budget)?;
            }
            if bad == 0 { wma_mean_in(&wsum, denom, false, (row + 1 - period..=row).map(term), budget)? } else { f64::NAN }
        } else {
            f64::NAN
        }
    } else {
        let leaving = term(row - period);
        let came_in = !crate::missing::is_nan(x);
        let went_out = !crate::missing::is_nan(leaving);
        if !went_out {
            // a state counting no non-finite row against one leaving is not this window's
            let Some(remaining) = bad.checked_sub(1) else { return Ok(None); };
            bad = remaining;
        }
        if !came_in {
            bad += 1;
        }
        wma_slide(&mut sum, &mut wsum, pf, came_in.then_some(x), went_out.then_some(leaving));
        if !(sum.is_exact() && wsum.is_exact()) {
            (sum, wsum) = wma_sums_in_budget((row + 1 - period..=row).map(term), |v| !crate::missing::is_nan(v), budget)?;
        }
        if bad == 0 { wma_mean_in(&wsum, denom, false, (row + 1 - period..=row).map(term), budget)? } else { f64::NAN }
    };
    next[..2].copy_from_slice(&sum.state());
    next[2..4].copy_from_slice(&wsum.state());
    next[4] = bad as f64;
    next[5] = (seen + 1).min(period) as f64;
    Ok(Some(value))
}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wma_leading_nan_terminal_states_match_the_row_owner() {
        for data in [vec![f64::NAN; 3], vec![f64::NAN, f64::NAN, 2.0]] {
            let mut expected_after = wma_initial();
            let budget = SpillBudget::new(32 * 1024);
            for row in 0..data.len() {
                let mut next = wma_initial();
                wma_row_in(2, row, &|j| data[j], &expected_after, &mut next, &budget).unwrap().unwrap();
                expected_after = next;
            }
            let ws_budget = volas_core::test_support::ar7_tracked_budget();
            let mut ws = ws_budget.try_reserve(0, "indicator codec test").unwrap();
            let values = wma_pass(&data, 2, &mut ws).unwrap();
            assert!(values.iter().all(|value| value.is_nan()));
            crate::buf::drop_vec(values, &mut ws);
            drop(ws);
            volas_core::test_support::assert_ar7_reclaimed(&ws_budget, 0);
        }
    }

    #[test]
    fn wma_finite_reanchor_and_mean_use_the_same_spill_budget() {
        let data: Vec<_> = (-1000..=1000).step_by(71).map(|exp| 2.0_f64.powi(exp))
            .chain([f64::MAX, f64::MAX]).collect();
        let period = data.len();
        let row = period - 1;
        let at = |index| data[index];
        let mut previous = WMA_INITIAL;
        let mut next = WMA_INITIAL;
        let admitted = SpillBudget::new(32 * 1024);
        for i in 0..row {
            wma_row_in(period, i, &at, &previous, &mut next, &admitted).unwrap().unwrap();
            std::mem::swap(&mut previous, &mut next);
        }
        let expected = wma_row_in(period, row, &at, &previous, &mut next, &admitted).unwrap().unwrap();
        assert!(expected.is_finite());
        let mut candidate = [17.0; WMA_STATE];
        let zero = SpillBudget::new(0);
        assert_eq!(wma_row_in(period, row, &at, &previous, &mut candidate, &zero), Err(SpillExhausted));
        assert_eq!(candidate, [17.0; WMA_STATE]);
        let actual = wma_row_in(period, row, &at, &previous, &mut candidate, &admitted).unwrap().unwrap();
        assert_eq!(actual.to_bits(), expected.to_bits());
        assert_eq!(candidate.map(f64::to_bits), next.map(f64::to_bits));
        let mut input = data.clone();
        input.extend([-f64::MAX, -f64::MAX, 0.0, 1.0]);
        let ws_budget = volas_core::test_support::ar7_tracked_budget();
        let mut ws = ws_budget.try_reserve(0, "indicator codec test").unwrap();
        assert!(matches!(wma_finite_admitted(&input, period, &mut ws, &zero), Err(volas_core::VolasError::Memory(_))));
        let bounded = wma_finite_admitted(&input, period, &mut ws, &admitted).unwrap();
        let batch = wma_pass(&input, period, &mut ws).unwrap();
        assert_eq!(bounded.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            batch.iter().map(|x| x.to_bits()).collect::<Vec<_>>());

        use volas_core::budget::MemoryBudget;
        use volas_core::{Column, VolasError};
        let ordinary = Column::f64(vec![1.0; input.len()]);
        let spanning = Column::f64(input);
        let run = |column: &Column, budget: &mut MemoryBudget| {
            crate::indicators::wma(column, period, 0, Default::default(), budget)
        };
        let (mut low, mut high) = (0u64, 32 * 1024);
        while high - low > 1 {
            let cap = (low + high) / 2;
            let mut probe = volas_core::test_support::ar7_capped_budget_with_quantum(cap, 1);
            if run(&ordinary, &mut probe).is_ok() { high = cap; }
            else { low = cap; }
        }
        let mut budget = volas_core::test_support::ar7_capped_budget_with_quantum(high, 1);
        assert!(matches!(run(&spanning, &mut budget), Err(VolasError::Memory(message)) if message.message.contains("weighted moving average recovery")));
        assert_eq!(budget.report().reserved_bytes, 0);
        assert!(budget.report().refusal_count >= 1);
        let mut wide_budget = volas_core::test_support::ar7_capped_budget_with_quantum(32 * 1024, 1);
        let output = run(&spanning, &mut wide_budget).unwrap();
        assert_eq!(output.null_count(), period - 1);
        assert!(batch[period - 1..].iter().enumerate().all(|(i, &want)| {
            output.get_f64(i + period - 1).to_bits() == want.to_bits()
        }));
        drop(output);
        volas_core::test_support::assert_ar7_reclaimed(&wide_budget, 0);
        crate::buf::drop_vec(bounded, &mut ws);
        crate::buf::drop_vec(batch, &mut ws);
        drop(ws);
        volas_core::test_support::assert_ar7_reclaimed(&ws_budget, 0);
    }

    #[test]
    fn wma_prefix_anchors_and_fallback_states_match_the_row_owner() {
        use crate::raw::codec_test_support::capture_words_with;
        use crate::raw::indicators::test_support::{col, prop_options};
        use crate::{IndicatorCodec, IndicatorKernel};
        let stage = crate::raw::indicators::MaStage::new(2, 2).unwrap();
        let opt = prop_options();
        let codec = IndicatorCodec::new(IndicatorKernel::MovingAverage(stage), opt).unwrap();
        let ws_budget = volas_core::test_support::ar7_tracked_budget();
        let mut ws = ws_budget.try_reserve(0, "indicator codec test").unwrap();
        let bits = |v: &[f64]| v.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
        for data in [vec![f64::NAN; 8], vec![f64::NAN, f64::NAN, f64::NAN, f64::NAN, 2.0, 3.0, f64::INFINITY, 4.0]] {
            let dc = col(&data);
            let cols = [&dc];
            let marks = [
                volas_core::PhysicalRow(2),
                volas_core::PhysicalRow(4),
                volas_core::PhysicalRow(6),
            ];
            let plan = codec.prepare_capture(crate::CaptureRequest {
                input: crate::IndicatorInput { columns: &cols, origin: volas_core::PhysicalRow(0) },
                rows: volas_core::PhysicalRow(0)..volas_core::PhysicalRow(data.len()),
                marks: &marks,
                initial: None,
            }).unwrap();
            let captured = plan.capture(&mut ws).unwrap();
            let expected = |end| capture_words_with(IndicatorKernel::MovingAverage(stage), opt, &[&data[..end]], 0).unwrap();
            for (end, state) in captured.marks.as_slice() {
                let mut words = vec![0.0; state.word_len()];
                codec.write_words(state, &mut words).unwrap();
                assert_eq!(bits(&words), bits(&expected(*end)));
            }
        }
    }

    /// `hma:1` is degenerate (`half = period / 2 = 0`); like every other MA at period 1
    /// (`sma` / `ema` / `wma` / `vwma` / `alma`), it returns the source rather than the
    /// all-NaN that `wma(close, 0)` used to produce.
    #[test]
    fn hma_period_one_returns_source() {
        use crate::raw::indicators::test_support::{budget, col, prop_options, values};
        assert_eq!(
            values(crate::indicators::hma(&col(&[1.0, 2.0, 3.0]), 1, 0, prop_options(), &mut budget()).unwrap()),
            vec![1.0, 2.0, 3.0],
        );
    }
}
