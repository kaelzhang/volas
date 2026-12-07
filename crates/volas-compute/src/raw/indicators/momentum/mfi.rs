//! Money flow: the batch loop, row terms, and continuation state.
use super::*;
use volas_core::missing::InputFact;
use volas_numeric::window::SlidingWideSums;

/// Money Flow Index (TA-Lib MFI): `100·posMF/(posMF+negMF)` over `period`, where each
/// bar's money flow `tp·volume` (tp = (h+l+c)/3) is signed by `tp`'s direction vs the
/// prior bar. A window whose flows sum to exactly 0 yields 0 — TA-Lib's result there,
/// which TA-Lib reaches through an absolute `total < 1.0` threshold instead (a
/// deliberate divergence: that threshold makes TA-Lib's MFI depend on the volume's
/// unit; the exact sums make the zero test exact). Row 0 is at absolute
/// position `origin` (flow `j`, of bar `j + 1`, at `origin + j`). First value at index
/// `period` (lookback = period). The sliding sums recompute the leaving bar's flow,
/// which is bit-identical to TA-Lib's stored value.
pub fn mfi(high: &[f64], low: &[f64], close: &[f64], volume: &[f64], period: usize, origin: usize) -> Vec<f64> {
    mfi_pass(high, low, close, volume, period, origin, &mut ())
}

/// MFI batch pass with terminal-state publication.
pub fn mfi_pass<S: crate::pass::StateSink>(high: &[f64], low: &[f64], close: &[f64], volume: &[f64], period: usize, origin: usize, states: &mut S) -> Vec<f64> {
    mfi_pass_with(high, low, close, volume, period, origin, None, states)
}

/// Batch pass using the caller's input fact. Prices and volumes inside
/// the magnitude band keep every flow, subtotal and percentage numerator in range.
#[allow(clippy::too_many_arguments)]
pub fn mfi_pass_with<S: crate::pass::StateSink>(high: &[f64], low: &[f64], close: &[f64], volume: &[f64], period: usize, origin: usize, fact: Option<InputFact>, states: &mut S) -> Vec<f64> {
    match fact {
        Some(InputFact::WithinBand) => mfi_pass_rows::<true, S>(high, low, close, volume, period, origin, states),
        _ => mfi_pass_rows::<false, S>(high, low, close, volume, period, origin, states),
    }
}

/// MFI on input columns already admitted as finite.
pub fn mfi_complete(high: &[f64], low: &[f64], close: &[f64], volume: &[f64], period: usize, origin: usize) -> Vec<f64> {
    mfi_pass_rows::<false, ()>(high, low, close, volume, period, origin, &mut ())
}

fn mfi_pass_rows<const BANDED: bool, S: crate::pass::StateSink>(high: &[f64], low: &[f64], close: &[f64], volume: &[f64], period: usize, origin: usize, states: &mut S) -> Vec<f64> {
    // The flow loop reads its inputs unchecked: inputs of unequal length line up no row.
    if !super::super::same_len(&[high, low, close, volume]) {
        return Vec::new();
    }
    let n = close.len();
    if period == 0 || period >= n || origin.checked_add(n - 1).is_none() {
        return vec![f64::NAN; n];
    }
    // Single-write: NaN warm-up `[0, period)`, valid region written once via
    // `out.set` (no prefill memset); `out.finish()` proves every slot was written.
    let mut out = crate::buf::OutBuf::warmup(n, period);
    // Single pass over O(period) memory (TA-Lib's shape): a ring buffer holds the last
    // `period` per-bar (positive, negative) money flows so the window can drop the
    // departing bar without an n-sized side array. The typical price is carried across
    // bars (`prev_tp`), so `(high+low+close)/3` is divided exactly once per bar, and the
    // slide keeps the subtract-then-add order — bit-identical to the per-bar-flow form.
    let mut ring = vec![[0.0; 2]; period];
    // `period + 1 <= n` and both loops keep `i < n` (every span ends at most at `n`:
    // the sealed `StateSink` schedule's contract), so the unchecked OHLCV loads
    // stay in bounds while removing checks from MFI's hot path.
    let (h0, l0, c0) = (
        unsafe { *high.get_unchecked(0) },
        unsafe { *low.get_unchecked(0) },
        unsafe { *close.get_unchecked(0) },
    );
    let mut prev_tp = (h0 + l0 + c0) / 3.0;
    let mut sums = [Csum::default(); 2];
    // Observe the flow already computed by the loop. If every flow fits this
    // limit, both subtotals, their sum and the percentage numerator fit too.
    // This proves the plain outputs without a separate scan of four columns.
    let flow_limit = volas_numeric::algebra::fit(period) * (f64::MAX / 128.0);
    let flow_span = flow_limit.to_bits() - f64::MIN_POSITIVE.to_bits();
    let mut clean = (BANDED
        || (prev_tp.is_finite()
            && (prev_tp > f64::MIN_POSITIVE || (h0 == 0.0 && l0 == 0.0 && c0 == 0.0))))
        && (h0 >= 0.0)
        && (l0 >= 0.0)
        && (c0 >= 0.0);
    let bars = [high, low, close, volume];
    // Warm up in spans ending at requested snapshots, including the first bar,
    // which has no flow. The value-only path warms the entire first window at once.
    let mut warm = |rows: std::ops::Range<usize>, sums: &mut [Csum; 2], prev_tp: &mut f64, clean: &mut bool| {
        for i in rows {
            let (h, l, c) = (
                unsafe { *high.get_unchecked(i) },
                unsafe { *low.get_unchecked(i) },
                unsafe { *close.get_unchecked(i) },
            );
            *clean &= (h >= 0.0) & (l >= 0.0) & (c >= 0.0);
            let tp = (h + l + c) / 3.0;
            // Match TA-Lib's signed-flow branch shape; on real price series adjacent
            // typical-price direction is predictable enough to beat boolean-to-float masks.
            let volume = unsafe { *volume.get_unchecked(i) };
            let flow = observed_flow::<BANDED>(h, l, c, tp, volume, flow_span, clean);
            let signed = signed_flow_at(tp, *prev_tp, flow, &bars, i);
            ring[i - 1] = signed;
            for (sum, value) in sums.iter_mut().zip(signed) {
                sum.add(value);
            }
            *prev_tp = tp;
        }
    };
    let mut from = 1;
    if S::CAPTURE {
        let mut end = states.next_end(1, n);
        while end <= period {
            warm(from..end, &mut sums, &mut prev_tp, &mut clean);
            states.record(end - 1, n, |out| Slide::append_components(out, sums, 0, origin + (end - 1)));
            from = end;
            end = states.next_end(from + 1, n);
        }
    }
    warm(from..period + 1, &mut sums, &mut prev_tp, &mut clean);
    // Re-anchor from the ring: the window's flows, oldest (slot `oldest`) first.
    if !sums.iter().all(Csum::is_exact) {
        mfi_reanchor(&mut clean, &mut sums, &ring, 0);
    }
    // SAFETY: `period < n`, the buffer's length (the entry guard).
    unsafe { out.set(period, mfi_value::<true>(sums.map(|sum| sum.value()))) };
    states.record(period, n, |out| Slide::append_components(out, sums, 0, origin + period));
    let mut running = MfiLoop { out, ring, sums, prev_tp, slot: 0, clean };
    let mut from = period + 1;
    while from < n {
        let end = states.next_end(from + 1, n);
        running = mfi_span::<BANDED>(running, bars, flow_span, from..end);
        states.record(end - 1, n, |out| Slide::append_components(out, running.sums, 0, origin + (end - 1)));
        from = end;
    }
    if running.clean && running.sums.iter().all(|sum| sum.value().is_finite()) {
        return running.out.finish();
    }
    mfi_nonfinite(high, low, close, volume, period, origin, states)
}

#[cold]
#[inline(never)]
fn mfi_nonfinite<S: crate::pass::StateSink>(high: &[f64], low: &[f64], close: &[f64], volume: &[f64], period: usize, origin: usize, states: &mut S) -> Vec<f64> {
    let n = close.len();
    states.restart();
    // A non-finite flow entered: window-local careful path (see `crate::guard`). Flows
    // exist for bars `1..n`; flow `j` is bar `j + 1`'s.
    let flow = |j: usize| mfi_flow(high, low, close, volume, j);
    let mut out = crate::buf::OutBuf::warmup(n, period);
    let mut slide = Slide::<2>::at(origin);
    let mut wide = None;
    let mut slide_recovery = None;
    let terms = |j| all_finite(flow(j));
    states.record(0, n, |out| slide.append_state(out));
    for j in 0..n - 1 {
        let sums = match slide.row_with_recovery(Order::DropAdd, period, j, terms, |_| {
            crate::guard::recover_slide_sums(&mut slide_recovery, period, j, terms)
        }) {
            Window::Partial => None,
            Window::Sums(sums) => Some(mfi_value::<false>(sums.map(|sum| sum.value()))),
            Window::Bad => Some(f64::NAN),
        };
        if let Some(value) = sums {
            // SAFETY: `j < n - 1`, so `j + 1 < n`, the buffer's length.
            unsafe { out.set(j + 1, mfi_settled([high, low, close, volume], period, j, value, &mut wide)) };
        }
        states.record(j + 1, n, |out| slide.append_state(out));
    }
    out.finish()
}

/// Re-anchor the window from its ring in the original subtract-then-add order.
#[cold]
#[inline(never)]
fn mfi_reanchor(clean: &mut bool, sums: &mut [Csum; 2], ring: &[[f64; 2]], oldest: usize) {
    *clean &= sums.iter().all(|sum| sum.value().is_finite());
    if *clean {
        let (before, after) = ring.split_at(oldest);
        *sums = Csum::of_rows(after.iter().chain(before).copied());
        // A sum that still needs more than two words belongs to the
        // removable expansion used by the careful pass.
        *clean = sums.iter().all(Csum::is_exact);
    }
}

/// Numerical continuation across publication spans; the output remains write-once.
struct MfiLoop {
    out: crate::buf::OutBuf,
    ring: Vec<[f64; 2]>,
    sums: [Csum; 2],
    prev_tp: f64,
    slot: usize,
    clean: bool,
}

// The publication arena must not share the numerical loop's register frame.
// Both value-only and capturing calls run this same arithmetic owner.
#[inline(never)]
fn mfi_span<const BANDED: bool>(running: MfiLoop, bars @ [high, low, close, volume]: [&[f64]; 4], flow_span: u64, rows: std::ops::Range<usize>) -> MfiLoop {
    let MfiLoop { mut out, mut ring, mut sums, mut prev_tp, mut slot, mut clean } = running;
    let period = ring.len();
    for i in rows {
        let (h, l, c) = (
            unsafe { *high.get_unchecked(i) },
            unsafe { *low.get_unchecked(i) },
            unsafe { *close.get_unchecked(i) },
        );
        clean &= (h >= 0.0) & (l >= 0.0) & (c >= 0.0);
        let tp = (h + l + c) / 3.0;
        let volume = unsafe { *volume.get_unchecked(i) };
        let flow = observed_flow::<BANDED>(h, l, c, tp, volume, flow_span, &mut clean);
        let signed = signed_flow_at(tp, prev_tp, flow, &bars, i);
        let departing = std::mem::replace(&mut ring[slot], signed);
        for ((sum, leaving), entering) in sums.iter_mut().zip(departing).zip(signed) {
            sum.slide(leaving, entering);
        }
        prev_tp = tp;
        slot += 1;
        if slot == period {
            slot = 0;
        }
        if !sums.iter().all(Csum::is_exact) {
            mfi_reanchor(&mut clean, &mut sums, &ring, slot);
        }
        // SAFETY: every span ends at most at `n` (the sealed schedule), so `i < n`.
        unsafe { out.set(i, mfi_value::<true>(sums.map(|sum| sum.value()))) };
    }
    MfiLoop { out, ring, sums, prev_tp, slot, clean }
}

/// MFI's signed money flow of bar `j + 1` (term `j`): `[positive, negative]`.
#[inline]
fn mfi_flow(high: &[f64], low: &[f64], close: &[f64], volume: &[f64], j: usize) -> [f64; 2] {
    let cur = [high[j + 1], low[j + 1], close[j + 1]];
    let prev = [high[j], low[j], close[j]];
    let vol = volume[j + 1];
    if missing::any_of(&cur) || missing::any_of(&prev) || missing::is_missing(vol) {
        return [f64::NAN; 2];
    }
    let now = typical_checked(cur);
    let prev_tp = typical_checked(prev);
    let flow = if now.abs() <= f64::MIN_POSITIVE && cur.iter().any(|&x| x != 0.0) {
        if vol == 0.0 { 0.0 } else { f64::NAN }
    } else {
        volas_numeric::algebra::checked_product(now, vol)
    };
    let bars = [high, low, close, volume];
    signed_flow_at(now, prev_tp, flow, &bars, j + 1)
}

// The sliding loop witnesses the range of all products, even flat bars whose
// zero terms would hide a non-finite typical price or volume.
#[inline(always)]
fn observed_flow<const BANDED: bool>(h: f64, l: f64, c: f64, tp: f64, volume: f64, flow_span: u64, clean: &mut bool) -> f64 {
    let flow = tp * volume;
    if !BANDED {
        let min = f64::MIN_POSITIVE.to_bits();
        if (flow.abs().to_bits().wrapping_sub(min) > flow_span) | (tp.abs().to_bits() <= min)
            | volas_numeric::algebra::product_needs_recovery(flow, tp, volume)
        {
            // Only an exact zero can pass outside the normal band. A nonzero
            // subnormal, an underflowed typical price or product, and an
            // overflowing flow all recover.
            let true_zero_tp = tp == 0.0 && h == 0.0 && l == 0.0 && c == 0.0;
            *clean &= (tp.abs().to_bits() > min || true_zero_tp || volume == 0.0)
                && ((flow.abs().to_bits() > min && flow.abs().to_bits().wrapping_sub(min) <= flow_span)
                    || (flow == 0.0 && (true_zero_tp || volume == 0.0)));
        }
    }
    flow
}

/// Sign `flow` by comparing the bar's typical price against the prior bar's.
/// When the rounded difference lies within the rounding error of `(H+L+C)/3`,
/// decide direction from the exact unrounded triple sums instead.
#[inline(always)]
fn signed_flow_at(tp: f64, prev_tp: f64, flow: f64, bars: &[&[f64]; 4], i: usize) -> [f64; 2] {
    let diff = tp - prev_tp;
    let tol = (tp.abs() + prev_tp.abs()) * (8.0 * f64::EPSILON);
    if diff > tol {
        [flow, 0.0]
    } else if diff < -tol {
        [0.0, flow]
    } else {
        match compare_typical_at(bars, i) {
            std::cmp::Ordering::Greater => [flow, 0.0],
            std::cmp::Ordering::Less => [0.0, flow],
            std::cmp::Ordering::Equal => [0.0, 0.0],
        }
    }
}

#[cold]
#[inline(never)]
fn compare_typical_at(bars: &[&[f64]; 4], i: usize) -> std::cmp::Ordering {
    let [high, low, close, _] = *bars;
    volas_numeric::algebra::compare_sum3(
        [high[i], low[i], close[i]],
        [high[i - 1], low[i - 1], close[i - 1]],
    ).unwrap_or(std::cmp::Ordering::Equal)
}

/// A window's MFI `value` (flows `j + 1 - period ..= j`) from its sums, or — where
/// finite prices and volumes carried a flow or subtotal outside float64 — from
/// the original bars. A window reading a missing input keeps its value.
#[inline]
fn mfi_settled(
    bars: [&[f64]; 4], period: usize, j: usize, value: f64, wide: &mut Option<SlidingWideSums<2>>,
) -> f64 {
    if value.is_finite() { value } else { mfi_wide(bars, period, j, value, wide) }
}

#[cold]
#[inline(never)]
fn mfi_wide(
    [high, low, close, volume]: [&[f64]; 4], period: usize, j: usize, value: f64,
    wide: &mut Option<SlidingWideSums<2>>,
) -> f64 {
    use std::cmp::Ordering;
    use volas_numeric::quotient::QuotientSum;
    use volas_numeric::wide::{Wide, WideSum};

    let sums = wide.get_or_insert_with(|| SlidingWideSums::new(period));
    sums.step(j, |i| {
        let b = i + 1;
        let cur = [high[b], low[b], close[b]];
        let prev = [high[i], low[i], close[i]];
        if missing::any_of(&cur) || missing::any_of(&prev) || missing::is_missing(volume[b]) {
            return [None, None];
        }
        let mut terms = [WideSum::default(), WideSum::default()];
        let direction = volas_numeric::algebra::compare_sum3(cur, prev).unwrap();
        if direction != Ordering::Equal {
            let target = &mut terms[usize::from(direction == Ordering::Less)];
            let v = Wide::of(volume[b]);
            for price in cur {
                target.add_float_product(Wide::of(price), v);
            }
        }
        terms.map(Some)
    });
    let (Some(pos), Some(neg)) = (sums.sum(0), sums.sum(1)) else {
        return value;
    };
    let mut total = pos.clone();
    total.add_scaled(neg, 1.0);
    if total.is_empty() { 0.0 } else { QuotientSum::ratio_of_sums(pos.scaled(100.0), total) }
}

/// MFI from its window's flow sums: `100·pos/(pos+neg)`, 0 when no money flowed (both
/// sums are non-negative and exact, so their total is zero exactly when they are).
#[inline]
fn mfi_value<const BOUNDED: bool>([pos, neg]: [f64; 2]) -> f64 {
    let total = pos + neg;
    if total == 0.0 {
        return 0.0;
    }
    let numerator = 100.0 * pos;
    if !BOUNDED && numerator.abs().max(total.abs()) == f64::INFINITY {
        mfi_ratio_wide(pos, neg)
    } else {
        numerator / total
    }
}

#[cold]
#[inline(never)]
fn mfi_ratio_wide(pos: f64, neg: f64) -> f64 {
    if !pos.is_finite() || !neg.is_finite() {
        // The subtotals themselves overflowed. Recover from the original rows.
        return f64::NAN;
    }
    let [pos, neg] = volas_numeric::algebra::fitted::<100, 2>([pos, neg]);
    100.0 * pos / (pos + neg)
}

/// [`mfi`]'s state after the rows: the [`Slide`] of the flow sums `[Σpos, Σneg]`.
pub fn mfi_state(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
    period: usize,
    origin: usize,
) -> Option<Vec<f64>> {
    if !crate::raw::indicators::same_len(&[high, low, close, volume]) { return None; }
    if period == 0 { return None; }
    state_after(Slide::<2>::initial(origin), close.len(), |row, prev, next| {
        mfi_step(high, low, close, volume, period, row, prev, next)
    })
}

/// One row of [`mfi`] at `row` (its flow is term `row - 1`; drop, then add), from
/// `state` into `next`.
#[allow(clippy::too_many_arguments)]
pub fn mfi_step(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
    period: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if !crate::raw::indicators::same_len(&[high, low, close, volume]) { return None; }
    if period == 0 || row >= close.len() || next.len() != Slide::<2>::STATE || state.len() != next.len() {
        return None;
    }
    let slide = Slide::<2>::from_state_for(Order::DropAdd, period, state)?;
    if row == 0 {
        next.copy_from_slice(state);
        return Some(f64::NAN);
    }
    let flow = |j: usize| mfi_flow(high, low, close, volume, j);
    let j = row - 1;
    let mut slide = slide.counting(Order::DropAdd, period, j, |k| all_finite(flow(k)).1)?;
    let out = match slide.row(Order::DropAdd, period, j, |k| all_finite(flow(k))) {
        Window::Partial => f64::NAN,
        Window::Sums(s) => mfi_settled([high, low, close, volume], period, j, mfi_value::<false>(s.map(|c| c.value())), &mut None),
        Window::Bad => mfi_settled([high, low, close, volume], period, j, f64::NAN, &mut None),
    };
    slide.write_state(next);
    Some(out)
}

#[doc(hidden)]
pub fn mfi_state_admits(period: usize, state: &[f64]) -> bool {
    Slide::<2>::from_state_for(Order::DropAdd, period, state).is_some()
}
