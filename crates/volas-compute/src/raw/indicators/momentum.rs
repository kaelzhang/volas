use volas_numeric::exact::Csum;
use volas_numeric::window::SlidingWideSums;
use volas_numeric::algebra::{relative_change, relative_change_rounded};
use crate::guard::{all_finite, state_after, Order, Slide, Window};
use crate::missing;
use crate::raw::kernels;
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
        if i < period || i >= data.len() { f64::NAN } else { self.value(data[i], data[i - period]) }
    }

    /// The whole series: NaN warm-up `[0, period)`, then [`Momentum::value`] per row —
    /// the valid region written once (no `vec![NaN; n]` re-write; these tiny
    /// division-bound kernels are dominated by their result-buffer writes).
    fn series(self, data: &[f64], period: usize) -> Vec<f64> {
        self.series_with(data, period, false)
    }

    /// Batch evaluation using the caller's input admission fact. `complete` requires
    /// every input to be finite; otherwise admission is folded into this pass.
    pub fn series_with(self, data: &[f64], period: usize, complete: bool) -> Vec<f64> {
        let n = data.len();
        if period >= n {
            return vec![f64::NAN; n];
        }
        let reads = |i| [data[i], data[i - period]];
        match self {
            Self::Mom => missing::map_terms(n, period, complete, reads, |_, [c, p]| Self::Mom.ieee_value(c, p)),
            Self::Roc => if complete { roc_with::<false, true>(data, period) } else { roc_with::<false, false>(data, period) },
            Self::Rocp => {
                let mut out = missing::map_terms(n, period, complete, reads, |_, [c, p]| rocp_fast(c, p));
                if volas_core::missing::any_nonfinite(&out[period..]) {
                    volas_numeric::algebra::settle(&mut out, period, |i| Self::Rocp.value(data[i], data[i - period]));
                }
                out
            }
            Self::Rocr => missing::map_terms(n, period, complete, reads, |_, [c, p]| Self::Rocr.ieee_value(c, p)),
            Self::Rocr100 => volas_numeric::algebra::percentages(period, data[period..].iter().copied().zip(data.iter().copied().take(n - period)),
                |i| self.value(data[i], data[i - period])),
        }
    }
}

/// Momentum: `data[i] - data[i-period]` (TA-Lib MOM). NaN during warm-up.
pub fn mom(data: &[f64], period: usize) -> Vec<f64> {
    Momentum::Mom.series(data, period)
}

/// Rate of change: `100 * (data/data[period ago] - 1)` (TA-Lib ROC).
pub fn roc(data: &[f64], period: usize) -> Vec<f64> {
    roc_with::<false, false>(data, period)
}

// One call per column keeps dispatch temporaries outside the numerical frame.
#[inline(never)]
fn roc_with<const INTERNAL: bool, const COMPLETE: bool>(data: &[f64], period: usize) -> Vec<f64> {
    let n = data.len();
    if period >= n {
        return vec![f64::NAN; n];
    }
    // ROC is a coverage hot spot by itself, so keep the canonical line specialized:
    // one explicit loop avoids the generic closure/iterator adapter used by ROCP/ROCR.
    // Single-write: NaN warm-up `[0, period)`, valid region written once via the
    // walking output pointer (no prefill memset); `out.finish()` proves it was filled.
    let mut out = crate::buf::OutBuf::warmup(n, period);
    let data_ptr = data.as_ptr();
    let out_ptr = out.ptr();
    let mut cur_ptr = unsafe { data_ptr.add(period) };
    let mut prior_ptr = data_ptr;
    let mut out_write = unsafe { out_ptr.add(period) };
    let mut remaining = n - period;
    let mut inputs = missing::Finiteness::default();
    while remaining > 0 {
        // The three pointers advance together over `[period, n)`, `[0, n-period)`,
        // and the valid output region. This keeps the hot loop in TA-Lib's
        // trailing-index shape without recomputing `i` and `i-period` addresses.
        let current = unsafe { *cur_ptr };
        let prior = unsafe { *prior_ptr };
        let value = if INTERNAL { roc_internal_value(current, prior) } else { Momentum::Roc.ieee_value(current, prior) };
        if !INTERNAL && !COMPLETE {
            inputs.record(current);
            inputs.record(prior);
        }
        unsafe {
            *out_write = value;
            cur_ptr = cur_ptr.add(1);
            prior_ptr = prior_ptr.add(1);
            out_write = out_write.add(1);
        }
        remaining -= 1;
    }
    if !inputs.all_finite() {
        // SAFETY: `repair_slots` writes rows `period..n`, inside the buffer's `n` rows.
        missing::repair_slots(n, period, |i| [data[i], data[i - period]], |i, value| unsafe { out.set(i, value) });
    }
    out.finish()
}

/// ROC of an internal cascade term: warm-up NaN is unpublished; infinity
/// produced by the cascade retains the indicator's IEEE arithmetic.
#[inline(always)]
fn roc_internal_value(current: f64, prior: f64) -> f64 {
    // A select keeps the batch loop vectorisable even when period is the known
    // constant 1 in TRIX. Canonical NaN and the internal infinity/zero rules are
    // identical to the scalar branch, including a NaN over a zero prior.
    std::hint::select_unpredictable(current.is_nan() | prior.is_nan(), f64::NAN, Momentum::Roc.ieee_value(current, prior))
}

/// Internal ROC keeps IEEE zero-base division and can reuse batch input admission.
#[inline]
pub(super) fn unguarded_roc<const COMPLETE: bool>(close: &[f64], p: usize, i: usize) -> f64 {
    if i < p { return f64::NAN; }
    let value = unguarded_roc_value(close[i], close[i - p]);
    if COMPLETE { value } else { missing::term(&[close[i], close[i - p]], value) }
}
#[inline(always)]
pub(super) fn unguarded_roc_value(current: f64, prior: f64) -> f64 {
    (current / prior - 1.0) * 100.0
}

/// Accumulate a weighted ROC term, retaining the exact quotient and offset when
/// `(current / prior - 1) * 100` overflows float64. Returns `false` on missing
/// inputs or zero prior.
pub(super) fn add_wide_roc(
    sum: &mut volas_numeric::quotient::QuotientSum,
    close: &[f64],
    lag: usize,
    row: usize,
    weight: f64,
) -> bool {
    use volas_numeric::wide::Wide;
    let (current, prior) = (close[row], close[row - lag]);
    let value = missing::term(&[current, prior], unguarded_roc_value(current, prior));
    if value.is_infinite() && prior != 0.0 {
        let scaled = Wide::of(weight * 100.0);
        sum.add_weighted_ratio(Wide::of(current), Wide::of(prior), scaled);
        sum.add_wide(Wide::of(-weight * 100.0));
        true
    } else {
        sum.add_product(Wide::of(value), Wide::of(weight));
        value.is_finite()
    }
}

/// Branchless bounded or first-pass ROCP, with TA-Lib's zero-base convention.
#[inline(always)]
fn rocp_fast(current: f64, prior: f64) -> f64 {
    std::hint::select_unpredictable(prior == 0.0, 0.0, relative_change_rounded(current, prior) + 0.0)
}

/// Rate of change percentage: `(data - data[period ago]) / data[period ago]` (TA-Lib ROCP).
pub fn rocp(data: &[f64], period: usize) -> Vec<f64> {
    Momentum::Rocp.series(data, period)
}

/// Rate of change ratio: `data/data[period ago]` (TA-Lib ROCR).
pub fn rocr(data: &[f64], period: usize) -> Vec<f64> {
    Momentum::Rocr.series(data, period)
}

/// Rate of change ratio ×100: `100 * data/data[period ago]` (TA-Lib ROCR100).
pub fn rocr100(data: &[f64], period: usize) -> Vec<f64> {
    Momentum::Rocr100.series(data, period)
}

/// Williams %R: `-100 * (HH - close) / (HH - LL)` over `period`, where HH/LL are
/// the highest high / lowest low (TA-Lib WILLR). A flat range (HH == LL) yields 0; a
/// window holding a missing value is NaN. Lookback `period-1`; the tracker preserves
/// TA-Lib's window and tie semantics.
pub fn willr(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Vec<f64> {
    willr_with(high, low, close, period, false)
}

/// Williams %R with an optional proof that every price is finite and every
/// nonzero magnitude is within `[2^-400, 2^400]`.
pub fn willr_with(high: &[f64], low: &[f64], close: &[f64], period: usize, within_band: bool) -> Vec<f64> {
    if within_band {
        willr_kernel::<true>(high, low, close, period)
    } else {
        willr_kernel::<false>(high, low, close, period)
    }
}

fn willr_kernel<const BANDED: bool>(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Vec<f64> {
    // The tracker reads its inputs unchecked: inputs of unequal length line up no row.
    if !crate::missing::same_len(&[high, low, close]) {
        return Vec::new();
    }
    let n = close.len();
    if period == 0 || period > n {
        return vec![f64::NAN; n];
    }
    let lookback = period - 1;
    // Single-write: NaN warm-up, valid region written once via `out.set`.
    let mut out = crate::buf::OutBuf::warmup(n, lookback);
    let mut today = lookback;
    let mut trailing = 0usize;
    let mut highest_idx = usize::MAX;
    let mut lowest_idx = usize::MAX;
    let mut highest = 0.0;
    let mut lowest = 0.0;
    while today < n {
        // `today < n`, `trailing <= today`, and rescan `idx <= today`, so all
        // unchecked loads below stay inside the input slices.
        let low_today = unsafe { *low.get_unchecked(today) };
        if lowest_idx == usize::MAX || lowest_idx < trailing {
            lowest_idx = trailing;
            lowest = unsafe { *low.get_unchecked(trailing) };
            let mut idx = trailing + 1;
            while idx <= today {
                let value = unsafe { *low.get_unchecked(idx) };
                if value < lowest {
                    lowest_idx = idx;
                    lowest = value;
                }
                idx += 1;
            }
        } else if low_today <= lowest {
            lowest_idx = today;
            lowest = low_today;
        }

        let high_today = unsafe { *high.get_unchecked(today) };
        if highest_idx == usize::MAX || highest_idx < trailing {
            highest_idx = trailing;
            highest = unsafe { *high.get_unchecked(trailing) };
            let mut idx = trailing + 1;
            while idx <= today {
                let value = unsafe { *high.get_unchecked(idx) };
                if value > highest {
                    highest_idx = idx;
                    highest = value;
                }
                idx += 1;
            }
        } else if high_today >= highest {
            highest_idx = today;
            highest = high_today;
        }

        // SAFETY: `today < n`, the buffer's length (the loop condition).
        unsafe { out.set(today, willr_value::<BANDED>(highest, lowest, *close.get_unchecked(today))) };
        trailing += 1;
        today += 1;
    }
    let mut out = out.finish();
    // The finite-window rule: the tracker steps over a missing high / low, and a flat
    // range reads no close — so blank every window holding one, and a missing close.
    if !BANDED {
        missing::blank_windows(&mut out, high, period);
        missing::blank_windows(&mut out, low, period);
        missing::blank_windows(&mut out, close, 1);
    }
    out
}

/// Evaluate one Williams %R row over its retained high and low windows.
#[doc(hidden)]
pub fn willr_step(high: &[f64], low: &[f64], close: &[f64], period: usize, row: usize) -> Option<f64> {
    let end = row.checked_add(1)?;
    if period == 0 || !crate::missing::same_len(&[high, low, close]) { return None; }
    let close = *close.get(row)?;
    let Some(start) = end.checked_sub(period) else { return Some(f64::NAN); };
    let (high, low) = (high.get(start..end)?, low.get(start..end)?);
    if !close.is_finite() { return Some(f64::NAN); }
    let mut highest = f64::NEG_INFINITY;
    let mut lowest = f64::INFINITY;
    for (&high, &low) in high.iter().zip(low) {
        if !high.is_finite() || !low.is_finite() { return Some(f64::NAN); }
        highest = highest.max(high);
        lowest = lowest.min(low);
    }
    Some(willr_value::<false>(highest, lowest, close))
}

/// Williams %R from a window's extremes and the close: `(HH − close) · (−100 / (HH − LL))`,
/// `0` for a flat range — TA-Lib's formula with one range reciprocal instead of its
/// `(range / −100)` and second division. The extremes' zeros are made `+0` first
/// ([`kernels::canonical_zero`]): which signed zero the tracker kept depends on where it
/// last rebuilt, and a recomputed window (the live refresh) rebuilds elsewhere.
#[inline(always)]
pub(crate) fn willr_value<const BANDED: bool>(highest: f64, lowest: f64, close: f64) -> f64 {
    let (highest, lowest) = (kernels::canonical_zero(highest), kernels::canonical_zero(lowest));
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

/// Intraday Momentum Index (TA-Lib IMI): `100·upSum/(upSum+downSum)` over `period`,
/// where each up bar (`close>open`) adds `close-open` to upSum and each down bar adds
/// `open-close` to downSum. Lookback `period-1`. (An all-doji window yields NaN, as in
/// TA-Lib — no divide-by-zero guard.) Row 0 is at absolute position `origin`.
pub fn imi(open: &[f64], close: &[f64], period: usize, origin: usize) -> Vec<f64> {
    imi_pass(open, close, period, origin, &mut ())
}

/// Batch computation with terminal-state publication.
pub fn imi_pass<S: crate::pass::StateSink>(open: &[f64], close: &[f64], period: usize, origin: usize, states: &mut S) -> Vec<f64> {
    imi_pass_with(open, close, period, origin, false, states)
}

/// The IMI batch pass, using an available input magnitude bound.
pub fn imi_pass_with<S: crate::pass::StateSink>(open: &[f64], close: &[f64], period: usize, origin: usize, bounded: bool, states: &mut S) -> Vec<f64> {
    if open.len() != close.len() { return Vec::new(); }
    if bounded {
        imi_slide::<true, S>(open, close, period, origin, states)
    } else {
        imi_slide::<false, S>(open, close, period, origin, states)
    }
}

fn imi_slide<const BOUNDED: bool, S: crate::pass::StateSink>(open: &[f64], close: &[f64], period: usize, origin: usize, states: &mut S) -> Vec<f64> {
    let n = close.len();
    if period == 0 || period > n || origin.checked_add(n).is_none() {
        return vec![f64::NAN; n];
    }
    let lookback = period - 1;
    // Each bar's up / down move; the window sums slide (add the entering bar, drop the leaving
    // one) -> O(n) instead of re-scanning the window each bar, exact ([`Csum`], re-anchored
    // at absolute positions) so a window's sums are its own however long the slide.
    let updown = |i: usize| -> (f64, f64) {
        let [u, d] = imi_updown(open[i], close[i]);
        (u, d)
    };
    let (mut up_sum, mut down_sum) = (Csum::default(), Csum::default());
    for i in 0..lookback {
        let (u, d) = updown(i);
        up_sum.add(u);
        down_sum.add(d);
        states.record(i, n, |out| Slide::append_components(out, [up_sum, down_sum], 0, origin + i + 1));
    }
    let mut out = crate::buf::OutBuf::warmup(n, lookback);
    let mut wide = None;
    for today in lookback..n {
        let (u, d) = updown(today);
        up_sum.add(u);
        down_sum.add(d);
        if !(up_sum.is_exact() && down_sum.is_exact()) {
            return imi_nonfinite(open, close, period, origin, states);
        }
        let (up, down) = (up_sum.value(), down_sum.value());
        let value = if BOUNDED { imi_value(up, down) } else { imi_read(open, close, period, today, [up, down], &mut wide) };
        // SAFETY: `today < n`, the buffer's length.
        unsafe { out.set(today, value) };
        let (lu, ld) = updown(today - lookback);
        up_sum.sub(lu);
        down_sum.sub(ld);
        states.record(today, n, |out| Slide::append_components(out, [up_sum, down_sum], 0, origin + today + 1));
    }
    if up_sum.value().is_finite() && down_sum.value().is_finite() {
        return out.finish();
    }
    imi_nonfinite(open, close, period, origin, states)
}

#[cold]
#[inline(never)]
fn imi_nonfinite(open: &[f64], close: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    let n = close.len();
    let lookback = period - 1;
    states.restart();
    // A non-finite bar entered: window-local careful path (see `crate::guard`).
    let mut out = crate::buf::OutBuf::warmup(n, lookback);
    let mut slide = Slide::at(origin);
    let mut wide = None;
    let term = |i| all_finite(imi_term(open[i], close[i]));
    let mut slide_recovery = None;
    for i in 0..n {
        let value = match slide.row_with_recovery(Order::AddReadDrop, period, i, term, |_| {
            crate::guard::recover_slide_sums(&mut slide_recovery, period, i, term)
        }) {
            Window::Partial => {
                states.record(i, n, |out| slide.append_state(out));
                continue;
            }
            Window::Sums(sums) => imi_read(open, close, period, i, sums.map(|s| s.value()), &mut wide),
            Window::Bad => imi_wide(open, close, period, i, &mut wide),
        };
        // SAFETY: full rows start at the buffer's warm-up and end below its length.
        unsafe { out.set(i, value) };
        states.record(i, n, |out| slide.append_state(out));
    }
    out.finish()
}

mod cci;
use cci::typical_checked;
pub use cci::*;

mod trix;
pub use trix::*;

/// Ultimate Oscillator (TA-Lib ULTOSC): a weighted blend of buying-pressure / true-
/// range ratios over three periods. Per bar, BP = `close − min(low, prevClose)` and
/// TR = the true range; with sliding sums `aₖ/bₖ` over `pₖ` bars, the value is
/// `100·(4·a₁/b₁ + 2·a₂/b₂ + a₃/b₃)/7` (a term is dropped if its TR-sum is ~0). The
/// 4/2/1 weights follow argument position, not magnitude. Row 0 is at absolute position
/// `origin` (term `j`, of bar `j + 1`, at `origin + j`). Default 7/14/28; lookback
/// = max period. Each period's sums slide window-locally ([`Slide`], see
/// `crate::guard`), one row at a time exactly as [`ultosc_step`] resumes them.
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
#[doc(hidden)]
pub fn ultosc_workset(rows: usize, periods: [usize; 3]) -> crate::raw::KernelWorkset {
    let realizable = !periods.contains(&0) && periods.into_iter().all(|period| period < rows);
    let terms = if realizable { rows - 1 } else { 0 };
    crate::raw::KernelWorkset::with_scratch::<[f64; 2]>(rows, terms)
}

#[doc(hidden)]
pub const ULTOSC_STATE_WORDS: usize = 3 * Slide::<2>::STATE;

fn ultosc_slide<const BOUNDED: bool, S: crate::pass::StateSink>(
    terms: &[[f64; 2]], bars: [&[f64]; 3], periods: [usize; 3], lookback: usize, origin: usize, states: &mut S,
) -> Vec<f64> {
    let n = terms.len() + 1;
    let mut slides = [Slide::<2>::at(origin); 3];
    let mut wide = [None, None, None];
    let mut slide_recovery = [None, None, None];
    let Some(mut values) = states.output(n, f64::NAN) else { return Vec::new(); };
    for (row, value) in values.iter_mut().enumerate() {
        *value = ultosc_row::<BOUNDED>(
            |j| terms[j], bars, periods, lookback, row, &mut slides, &mut wide, &mut slide_recovery,
        );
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
fn ultosc_term(high: &[f64], low: &[f64], close: &[f64], i: usize) -> [f64; 2] {
    let (h, l, c, prev) = (high[i], low[i], close[i], close[i - 1]);
    let values = ultosc_values([h, l, c, prev]);
    // Any missing input makes this witness non-finite. Finite-input overflow
    // can do so too: only the cold path checks admission, preserving IEEE terms.
    if ultosc_witness([h, l, c, prev]).is_finite() { values }
    else { ultosc_nonfinite_terms(h, l, c, prev, values[0], values[1]) }
}

#[inline(always)]
fn ultosc_values([h, l, c, prev]: [f64; 4]) -> [f64; 2] {
    [c - l.min(prev), super::tr_value([h, l, prev])]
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
fn ultosc_row<const BOUNDED: bool>(
    term: impl Fn(usize) -> [f64; 2], bars: [&[f64]; 3], periods: [usize; 3], lookback: usize,
    row: usize, slides: &mut [Slide<2>; 3], wide: &mut [Option<SlidingWideSums<2>>; 3],
    slide_recovery: &mut [Option<SlidingWideSums<2>>; 3],
) -> f64 {
    if row == 0 {
        return f64::NAN;
    }
    let j = row - 1;
    let mut sums = [0.0; 6];
    let admits = |i| all_finite(term(i));
    for (k, (slide, p)) in slides.iter_mut().zip(periods).enumerate() {
        let mut w = match slide.row_with_recovery(Order::AddReadDrop, p, j, admits, |_| {
            crate::guard::recover_slide_sums(&mut slide_recovery[k], p, j, admits)
        }) {
            Window::Partial => [f64::NAN; 2],
            Window::Sums(s) => s.map(|c| c.value()),
            Window::Bad => [f64::NAN; 2],
        };
        if !BOUNDED && row >= lookback && (!w[0].is_finite() | !w[1].is_finite()) {
            w = ultosc_wide(bars, p, row, &mut wide[k]);
        }
        sums[2 * k..2 * k + 2].copy_from_slice(&w);
    }
    if row >= lookback { ultosc_value(sums) } else { f64::NAN }
}

#[cold]
#[inline(never)]
fn ultosc_wide(
    [h, l, c]: [&[f64]; 3], period: usize, row: usize, wide: &mut Option<SlidingWideSums<2>>,
) -> [f64; 2] {
    let scale = volas_numeric::algebra::fit(period.saturating_mul(2));
    difference_window(wide, period, row - 1, |j| {
        let i = j + 1;
        let reads = [h[i], l[i], c[i], c[i - 1]];
        let [bp, tr] = ultosc_values(reads.map(|x| x * scale));
        ultosc_nonfinite_terms(reads[0], reads[1], reads[2], reads[3], bp, tr)
    })
}

/// [`ultosc`]'s state after the rows (row 0 at absolute position `origin`): its three
/// periods' [`Slide`]s.
#[allow(clippy::too_many_arguments)]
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
    let term = |j: usize| ultosc_term(high, low, close, j + 1);
    let mut slides = [Slide::<2>::at(0); 3];
    for (k, slide) in slides.iter_mut().enumerate() {
        *slide = Slide::from_state_for(Order::AddReadDrop, periods[k], &state[k * S..(k + 1) * S])?;
        if let Some(j) = row.checked_sub(1) {
            *slide = slide.counting(Order::AddReadDrop, periods[k], j, |i| all_finite(term(i)).1)?;
        }
    }
    let value = ultosc_row::<false>(
        term, [high, low, close], periods, p1.max(p2).max(p3), row, &mut slides,
        &mut [None, None, None], &mut [None, None, None],
    );
    for (k, slide) in slides.iter().enumerate() {
        slide.write_state(&mut next[k * S..(k + 1) * S]);
    }
    Some(value)
}

/// [`imi`]'s state after the rows (row 0 at absolute position `origin`): the [`Slide`]
/// of its up / down sums.
pub fn imi_state(open: &[f64], close: &[f64], period: usize, origin: usize) -> Option<Vec<f64>> {
    if open.len() != close.len() || period == 0 { return None; }
    state_after(Slide::<2>::initial(origin), close.len(), |row, prev, next| {
        imi_step(open, close, period, row, prev, next)
    })
}

/// One row of [`imi`] at `row` (add, read, drop), from `state` into `next`.
pub fn imi_step(open: &[f64], close: &[f64], period: usize, row: usize, state: &[f64], next: &mut [f64]) -> Option<f64> {
    if period == 0 || row >= close.len() || open.len() != close.len() || next.len() != Slide::<2>::STATE {
        return None;
    }
    let mut slide = Slide::<2>::from_state(state)?.counting(Order::AddReadDrop, period, row, |j| all_finite(imi_updown(open[j], close[j])).1)?;
    let sums = match slide.row(Order::AddReadDrop, period, row, |j| {
        // A missing price makes the selected difference non-finite. The slide
        // rejects it; only the cold re-sum needs original-price admission.
        all_finite(imi_updown(open[j], close[j]))
    }) {
        Window::Partial => [f64::NAN; 2],
        Window::Sums(sums) => sums.map(|s| s.value()),
        Window::Bad => {
            slide.write_state(next);
            return Some(imi_wide(open, close, period, row, &mut None));
        }
    };
    slide.write_state(next);
    Some(imi_read(open, close, period, row, sums, &mut None))
}

/// IMI's `[up, down]` move of a bar: `close − open` on an up bar, `open − close` else.
#[inline]
fn imi_updown(o: f64, c: f64) -> [f64; 2] {
    if c > o { [c - o, 0.0] } else { [0.0, o - c] }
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
fn imi_read(
    open: &[f64], close: &[f64], period: usize, row: usize, [up, down]: [f64; 2],
    wide: &mut Option<SlidingWideSums<2>>,
) -> f64 {
    if (up + down).is_infinite() { imi_wide(open, close, period, row, wide) }
    else { imi_value(up, down) }
}

#[cold]
#[inline(never)]
fn imi_wide(
    open: &[f64], close: &[f64], period: usize, row: usize, wide: &mut Option<SlidingWideSums<2>>,
) -> f64 {
    let scale = volas_numeric::algebra::fit(period.saturating_mul(2));
    let [up, down] = difference_window(wide, period, row, |i| imi_term(open[i] * scale, close[i] * scale));
    imi_value(up, down)
}

fn difference_window(
    wide: &mut Option<SlidingWideSums<2>>, period: usize, row: usize, term: impl Fn(usize) -> [f64; 2],
) -> [f64; 2] {
    let wide = wide.get_or_insert_with(|| SlidingWideSums::new(period));
    wide.step_values(row, term);
    wide.values()
}

/// ULTOSC from its three window sums `[a1, b1, a2, b2, a3, b3]`: `100·(4·a₁/b₁ +
/// 2·a₂/b₂ + a₃/b₃)/7`, dropping a term whose TR-sum is zero — the exact window sum of
/// non-negative ranges, tested exactly (TA-Lib's `< 1e-14` would drop every term of
/// prices below about `1e-14`). A NaN sum is kept (it is not zero), so a window holding a
/// bad bar is NaN rather than silently losing a term.
#[inline]
fn ultosc_value([a1, b1, a2, b2, a3, b3]: [f64; 6]) -> f64 {
    volas_numeric::algebra::weighted_average_ratio_product([(a1, b1, 4.0), (a2, b2, 2.0), (a3, b3, 1.0)], 7.0, 100.0)
}


mod mfi;
pub use mfi::*;
mod bop;
pub use bop::{bop, bop_value};
mod aroon;
pub use aroon::*;

/// Momentum over inputs already admitted as finite.
pub fn mom_complete(data: &[f64], period: usize) -> Vec<f64> { Momentum::Mom.series_with(data, period, true) }
/// ROCP over inputs already admitted as finite.
pub fn rocp_complete(data: &[f64], period: usize) -> Vec<f64> { Momentum::Rocp.series_with(data, period, true) }
/// ROCP over inputs already admitted as bounded (`|x| <= INPUT_MAGNITUDE_LIMIT`),
/// so `current - prior` cannot overflow and no post-pass scan is needed.
#[doc(hidden)]
pub fn rocp_bounded(data: &[f64], period: usize) -> Vec<f64> {
    let n = data.len();
    if period >= n {
        return vec![f64::NAN; n];
    }
    missing::map_terms(n, period, true, |i| [data[i], data[i - period]], |_, [c, p]| rocp_fast(c, p))
}

#[doc(hidden)]
pub fn ultosc_state_admits(periods: [usize; 3], state: &[f64]) -> bool {
    const S: usize = Slide::<2>::STATE;
    state.len() == 3 * S
        && state
            .chunks_exact(S)
            .zip(periods)
            .all(|(w, p)| Slide::<2>::from_state_for(Order::AddReadDrop, p, w).is_some())
}
#[doc(hidden)]
pub fn imi_state_admits(period: usize, state: &[f64]) -> bool {
    Slide::<2>::from_state_for(Order::AddReadDrop, period, state).is_some()
}

#[cfg(test)]
mod imi_tests {
    use super::imi;

    #[test]
    fn imi_reads_an_all_up_window_with_an_overflowing_rounded_sum() {
        // The two small gains sum to half an ulp of MAX; the leading flat
        // bar leaves after reading and does not reduce the accumulated sum.
        let half_of_half_ulp = f64::from_bits(1992u64 << 52);
        let close = [0.0, f64::MAX, half_of_half_ulp, half_of_half_ulp];
        let out = imi(&[0.0; 4], &close, 4, 0);
        assert!(out[..3].iter().all(|value| value.is_nan()));
        assert_eq!(out[3], 100.0);
    }

}
