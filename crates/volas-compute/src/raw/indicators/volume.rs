// ---------------------------------------------------------------------------
// Volume
// ---------------------------------------------------------------------------

use crate::missing;
use crate::range::{Scaled, Total};
use crate::raw::smoothing;

/// On Balance Volume (TA-Lib OBV): a running total that adds the bar's volume when
/// `real` rises vs the prior bar, subtracts it when `real` falls, and is unchanged
/// when flat. Seeded with `volume[0]`; lookback 0 (no warm-up).
pub fn obv(real: &[f64], volume: &[f64]) -> Vec<f64> {
    let n = real.len();
    if n == 0 {
        return Vec::new();
    }
    obv_totals(real, volume).0
}

/// OBV's batch pass and its total as of the last row ([`crate::range::totals`]).
fn obv_totals(real: &[f64], volume: &[f64]) -> (Vec<f64>, Total) {
    crate::range::totals(real.len(), volume[0], false, |i| obv_move(real[i - 1], real[i], volume[i]),
        |obv, i| *obv = obv_step(*obv, real[i - 1], real[i], volume[i]))
}

/// One OBV step (TA-Lib `ta_OBV.c`) of the running [`Total`]: add the bar's volume when `real` rose vs `prev`,
/// subtract it when it fell, and leave the total unchanged when flat. The comparison
/// selects the addend — `+volume`, `−volume`, or `−0.0` (`x + −0.0 == x` for every `x`,
/// signed zeros included) — so a flat bar never multiplies its volume (`0·inf` would turn
/// the line NaN for good), the selection compiles branch-free (the up / down outcome is
/// unpredictable on real prices) and stays off the running total's dependency chain,
/// which is one add per bar. The one owner of the step, shared by the full compute and
/// every resume.
#[inline(always)]
fn obv_step(obv: Total, prev: f64, real: f64, volume: f64) -> Total {
    obv.plus(obv_move(prev, real, volume))
}

/// The addend of one [`obv_step`].
#[inline(always)]
fn obv_move(prev: f64, real: f64, volume: f64) -> f64 {
    use std::hint::select_unpredictable;
    let moved = select_unpredictable(real > prev, volume, -volume);
    // not `real != prev`: an unordered (NaN) comparison is no move, as in TA-Lib
    #[allow(clippy::double_comparisons)]
    let ordered_move = real > prev || real < prev;
    select_unpredictable(ordered_move, moved, -0.0)
}

/// Final OBV state `[running_obv, prev_real]` after a full [`obv`] compute over
/// `real`/`volume` — the seed an [`obv_resume`] needs to continue at row `n`.
/// Mirrors [`obv`]'s recurrence exactly (seed `obv = volume[0]`, `prev = real[0]`).
/// `None` for an empty series (no state to carry).
pub fn obv_final_state(real: &[f64], volume: &[f64]) -> Option<Vec<f64>> {
    let n = real.len();
    if n == 0 {
        return None;
    }
    Some(obv_totals(real, volume).1.state_with(&[real[n - 1]]))
}

/// Final AD state `[running_ad]` after a full [`ad`] compute. `None` for an empty
/// series.
pub fn ad_final_state(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
) -> Option<Vec<f64>> {
    let n = close.len();
    if n == 0 {
        return None;
    }
    Some(ad_totals(high, low, close, volume).1.state_with(&[]))
}

/// Final ADOSC state `[ad_line, fast_ema, slow_ema, scale]` ([`Scaled`]) after a full [`adosc`]
/// compute. Mirrors [`adosc`]'s exact fused EMA recurrence so an [`adosc_resume`]
/// continues on identical bits. `None` for an empty series.
pub fn adosc_final_state(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
    fast: usize,
    slow: usize,
) -> Option<Vec<f64>> {
    if close.is_empty() {
        return None;
    }
    let mut a = Adosc::seed(high, low, close, volume);
    let weights = adosc_weights(fast, slow);
    for i in 1..close.len() {
        a.step(high, low, close, volume, i, weights);
    }
    Some(a.state())
}

/// Resume OBV from a carried state over the new rows `[from, n)`, bit-identical to
/// a full [`obv`] recompute. `state = [running_obv, prev_real]` is the internal
/// state as of row `from - 1` (the last valid row). Appends rows `[from, n)` to
/// `out` and returns the new `[running_obv, prev_real]` state as of row `n - 1`.
///
/// `from >= 1` always (a fresh compute, `from == 0`, uses [`obv`] directly), and
/// the recurrence reads only `real[from..]`/`volume[from..]` plus the carried
/// `prev_real`, so it never reaches before `from` — sound after a head-dropping
/// slice that retained none of the pre-`from` rows.
/// Appends rows `[from, n)` to `out` and returns the carried state.
pub fn obv_resume(
    real: &[f64],
    volume: &[f64],
    from: usize,
    state: &[f64; 3],
    out: &mut Vec<f64>,
) -> Vec<f64> {
    let n = real.len();
    let mut obv = Total::from_state(state);
    let mut prev = state[2];
    out.reserve(n.saturating_sub(from));
    for i in from..n {
        obv = obv_step(obv, prev, real[i], volume[i]);
        out.push(obv.value());
        prev = real[i];
    }
    obv.state_with(&[prev])
}

/// Resume AD (Chaikin A/D line) from a carried state over the new rows `[from, n)`,
/// bit-identical to a full [`ad`] recompute. `state = [running_ad]` as of row
/// `from - 1`. AD's per-bar money-flow term is independent of prior bars, so only
/// the running total is carried. Appends rows `[from, n)` to `out` and returns
/// the updated `[running_ad]`.
/// Appends rows `[from, n)` to `out` and returns the carried state.
pub fn ad_resume(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
    from: usize,
    state: &[f64; 2],
    out: &mut Vec<f64>,
) -> Vec<f64> {
    let n = close.len();
    let mut ad = Total::from_state(state);
    out.reserve(n.saturating_sub(from));
    for i in from..n {
        ad.add(money_flow_volume(high[i], low[i], close[i], volume[i]));
        out.push(ad.value());
    }
    ad.state_with(&[])
}

/// Resume ADOSC (Chaikin A/D Oscillator) from a carried state over the new rows
/// `[from, n)`, bit-identical to a full [`adosc`] recompute.
/// `state = [ad_line, fast_ema, slow_ema, scale]` ([`Scaled`]) as of row `from - 1`. The two EMAs are
/// advanced with TA-Lib's exact `(price − prev)·k + prev` (fused) recurrence — the
/// same step ([`Adosc`]) as [`adosc`], so the carried-state continuation lands on
/// identical bits, and the same warm-up mask (a state captured inside the warm-up
/// resumes to NaN there, as the full compute is).
// One parameter per series/state the resume reads; a struct would only repackage them.
#[allow(clippy::too_many_arguments)]
/// Appends rows `[from, n)` to `out` and returns the carried state.
pub fn adosc_resume(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
    fast: usize,
    slow: usize,
    from: usize,
    state: &[f64; 4],
    out: &mut Vec<f64>,
) -> Vec<f64> {
    let mut a = Adosc(Scaled::from_state(state));
    let weights = adosc_weights(fast, slow);
    out.reserve(close.len().saturating_sub(from));
    out.extend((from..close.len()).map(|i| {
        a.step(high, low, close, volume, i, weights);
        a.value(i, fast, slow)
    }));
    a.state()
}

/// A bar's range-normalised volume flow `location / (high − low) · volume` — the
/// per-bar term of AD / ADOSC / CMF / III (`location` = the close location
/// `(close − low) − (high − close)`, [`money_flow_volume`]) and of WVAD (`location` =
/// `close − open`). A bar without a positive range carries no flow: TA-Lib AD's guard
/// (`high − low > 0`, else 0), so a limit bar (`high == low`) adds 0 instead of 0/0 and
/// does not blank the windows that hold it. Missing when an input is (the per-row term
/// rule, [`missing::term`]): with a positive range a missing input propagates through
/// the arithmetic; without one, the "no flow" branch would launder it, so that branch
/// checks the original high, low and volume operands. `location` and `range` are
/// internal arithmetic and retain IEEE; callers admit their original close/open
/// inputs. The flow is of degree 0 in the prices: callers form `location`, `high` and
/// `low` from the bar's prices fitted into range ([`crate::range::fitted`]), so a
/// finite bar's location or range never overflows. The one owner of that convention.
#[inline]
pub(super) fn range_flow(location: f64, high: f64, low: f64, volume: f64) -> f64 {
    range_flow_with::<false>(location, high, low, volume)
}

/// Range flow after admission of the original inputs, including a generated
/// infinite location or range: the no-flow branch is still exactly zero.
#[inline]
pub(super) fn range_flow_complete(location: f64, high: f64, low: f64, volume: f64) -> f64 {
    range_flow_with::<true>(location, high, low, volume)
}

#[inline(always)]
fn range_flow_with<const COMPLETE: bool>(location: f64, high: f64, low: f64, volume: f64) -> f64 {
    let range = high - low;
    if COMPLETE {
        // Evaluate before selecting: the clean batch loop can use vector division.
        // A non-positive range still selects exactly +0, including internal NaN.
        std::hint::select_unpredictable(range > 0.0, range_flow_value(location, range, volume), 0.0)
    }
    else if range > 0.0 { range_flow_value(location, range, volume) }
    else { missing::nonfinite_term3(high, low, volume, 0.0) }
}

#[inline(always)]
fn range_flow_value(location: f64, range: f64, volume: f64) -> f64 {
    location / range * volume
}

#[inline(always)]
fn money_flow_location(high: f64, low: f64, close: f64) -> f64 {
    (close - low) - (high - close)
}

#[inline]
pub(super) fn money_flow_volume_complete(high: f64, low: f64, close: f64, volume: f64) -> f64 {
    money_flow_volume_parts(high, low, close, volume).0
}

/// The same flow and its already-computed close location. A missing original
/// price always makes the location non-finite, even when no range carries flow.
#[inline(always)]
pub(super) fn money_flow_volume_parts(high: f64, low: f64, close: f64, volume: f64) -> (f64, f64) {
    let [high, low, close] = crate::range::fitted::<4, _>([high, low, close]);
    let location = money_flow_location(high, low, close);
    (range_flow_complete(location, high, low, volume), location)
}

/// Money flow volume for one bar (TA-Lib AD's term): the close location
/// `((close − low) − (high − close))` as a [`range_flow`].
#[inline]
pub(super) fn money_flow_volume(high: f64, low: f64, close: f64, volume: f64) -> f64 {
    let [h, l, c] = crate::range::fitted::<4, _>([high, low, close]);
    let range = h - l;
    if range > 0.0 { range_flow_value(money_flow_location(h, l, c), range, volume) }
    else { money_flow_no_range(high, low, close, volume) }
}

// A no-flow branch can conceal a missing original input. Keep admission here,
// outside the positive-range arithmetic used by every normal AD / ADOSC row.
#[cold]
#[inline(never)]
fn money_flow_no_range(high: f64, low: f64, close: f64, volume: f64) -> f64 {
    missing::term(&[high, low, close, volume], 0.0)
}

/// Chaikin Accumulation/Distribution line (TA-Lib AD): the running total of each
/// bar's money flow volume. Lookback 0 (no warm-up).
pub fn ad(high: &[f64], low: &[f64], close: &[f64], volume: &[f64]) -> Vec<f64> {
    let n = close.len();
    if n == 0 {
        return Vec::new();
    }
    ad_totals(high, low, close, volume).0
}

/// AD's batch pass and its line as of the last row ([`crate::range::totals`]); `n >= 1`.
fn ad_totals(high: &[f64], low: &[f64], close: &[f64], volume: &[f64]) -> (Vec<f64>, Total) {
    let flow = |i: usize| money_flow_volume(high[i], low[i], close[i], volume[i]);
    // the line starts from zero (`0 + flow` — a `-0.0` flow reads `+0.0`, as TA-Lib's)
    crate::range::totals(close.len(), 0.0 + flow(0), false, flow, |ad, i| ad.add(flow(i)))
}

/// Chaikin A/D Oscillator (TA-Lib ADOSC): `fastEMA - slowEMA` of the A/D line.
/// Unlike a standalone EMA, both EMAs are seeded with the first A/D value and run
/// from index 0 (TA-Lib's exact scheme); the output is masked until index
/// `max(fast, slow) - 1`.
pub fn adosc(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
    fast: usize,
    slow: usize,
) -> Vec<f64> {
    let n = close.len();
    let mut out = vec![f64::NAN; n];
    if n == 0 || fast == 0 || slow == 0 {
        return out; // an EMA over no bar is no average
    }
    // Fuse the Chaikin A/D line into the oscillator's single pass: accumulate the A/D
    // value on the fly and feed both EMAs, so the intermediate A/D array is never
    // materialised (TA-Lib computes ADOSC in one pass).
    // The plain line and averages; an overflow on the way stays in them for good, so
    // only where the last ones are not numbers does the pass run on the lowered line.
    let weights = adosc_weights(fast, slow);
    let [fastk, slowk] = weights;
    let mut line = money_flow_volume(high[0], low[0], close[0], volume[0]);
    let (mut f, mut s) = (line, line);
    let lookback = fast.max(slow).saturating_sub(1);
    let masked = |i: usize, v: f64| if i >= lookback { v } else { f64::NAN };
    out[0] = masked(0, f - s);
    for (i, o) in out.iter_mut().enumerate().skip(1) {
        line += money_flow_volume(high[i], low[i], close[i], volume[i]);
        f = fastk.plain(f, line);
        s = slowk.plain(s, line);
        *o = masked(i, f - s);
    }
    if line.is_finite() && f.is_finite() && s.is_finite() {
        return out;
    }
    adosc_scaled(high, low, close, volume, fast, slow, out)
}

/// [`adosc`] on its line and averages carried at their scale ([`Scaled`]) — where the
/// plain line or its averages left the range.
#[cold]
#[inline(never)]
fn adosc_scaled(high: &[f64], low: &[f64], close: &[f64], volume: &[f64], fast: usize, slow: usize, mut out: Vec<f64>) -> Vec<f64> {
    let mut a = Adosc::seed(high, low, close, volume);
    let weights = adosc_weights(fast, slow);
    out[0] = a.value(0, fast, slow);
    for (i, o) in out.iter_mut().enumerate().skip(1) {
        a.step(high, low, close, volume, i, weights);
        *o = a.value(i, fast, slow);
    }
    out
}

/// ADOSC's running state — the A/D line and its fast / slow EMAs — and the one owner of
/// its seed, step and warm-up mask, shared by [`adosc`], [`adosc_final_state`] and
/// [`adosc_resume`].
struct Adosc(Scaled<3>);

/// Fixed coefficients for one full pass or continuation.
#[inline]
fn adosc_weights(fast: usize, slow: usize) -> [smoothing::Weighted; 2] {
    [fast, slow].map(|p| smoothing::Weighted::new(smoothing::ema_k(p)))
}

impl Adosc {
    /// The state at bar 0: both EMAs seeded with the first A/D value.
    fn seed(high: &[f64], low: &[f64], close: &[f64], volume: &[f64]) -> Self {
        let line = money_flow_volume(high[0], low[0], close[0], volume[0]);
        Adosc(Scaled::plain([line, line, line]))
    }

    /// Advance over bar `i`. The EMAs use `ta_ADOSC.c`'s weighted form
    /// `(k·ad) + ((1 − k)·ema)` ([`smoothing::Weighted`]); the two independent chains
    /// interleave (ILP).
    #[inline(always)]
    fn step(&mut self, high: &[f64], low: &[f64], close: &[f64], volume: &[f64], i: usize, weights: [smoothing::Weighted; 2]) {
        let [fastk, slowk] = weights;
        let flow = money_flow_volume(high[i], low[i], close[i], volume[i]);
        // the EMAs follow the line at its scale (an exact scaling they commute with)
        self.0.advance(|[line, fast, slow], scale| {
            let line = line + flow * scale;
            [line, fastk.plain(fast, line), slowk.plain(slow, line)]
        });
    }

    /// The oscillator at bar `i`: NaN within the warm-up (`i < max(fast, slow) − 1`).
    #[inline]
    fn value(&self, i: usize, fast: usize, slow: usize) -> f64 {
        if i >= fast.max(slow).saturating_sub(1) { self.0.read(|[_, fast, slow]| fast - slow) } else { f64::NAN }
    }

    fn state(&self) -> Vec<f64> {
        self.0.state_with(&[])
    }
}

/// Intraday Intensity Index (TradingView `ta.iii`, David Bostian): per-bar
/// `((2·close - high - low) / (high - low)) · volume` — the close-location money flow
/// of AD ([`money_flow_volume`]), so a bar without range yields `0.0` as there. No
/// window — a pointwise transform.
pub fn iii(high: &[f64], low: &[f64], close: &[f64], volume: &[f64]) -> Vec<f64> {
    iii_with(high, low, close, volume, None)
}

/// Intraday intensity with the common numeric fact of its input columns.
pub fn iii_with(high: &[f64], low: &[f64], close: &[f64], volume: &[f64], fact: Option<volas_core::missing::InputFact>) -> Vec<f64> {
    use volas_core::missing::InputFact;
    match fact {
        Some(InputFact::Bounded) => iii_bounded(high, low, close, volume),
        Some(InputFact::Finite) => (0..close.len()).map(|i| money_flow_volume_complete(high[i], low[i], close[i], volume[i])).collect(),
        _ => iii_unclassified(high, low, close, volume),
    }
}

#[inline(never)]
fn iii_bounded(high: &[f64], low: &[f64], close: &[f64], volume: &[f64]) -> Vec<f64> {
    (0..close.len()).map(|i| {
        let (h, l, c) = (high[i], low[i], close[i]);
        range_flow_complete(money_flow_location(h, l, c), h, l, volume[i])
    }).collect()
}

#[cold]
#[inline(never)]
fn iii_unclassified(high: &[f64], low: &[f64], close: &[f64], volume: &[f64]) -> Vec<f64> {
    // The close location and volume witness the original reads. Overflow
    // from finite prices remains arithmetic when the cold check runs.
    missing::map_terms_with(close.len(), 0, false, |i| [high[i], low[i], close[i], volume[i]], |_, [h, l, c, v]| {
        let (flow, location) = money_flow_volume_parts(h, l, c, v);
        (flow, location + v)
    })
}

/// Single-row OBV resume: the value at `row` from `state = [running_obv,
/// prev_real]` (as of `row - 1`), bit-identical to one [`obv_resume`] loop
/// iteration, with NO allocation (the live tf-fold forming-row fast path).
/// `from >= 1` on every resume, so `row == 0` declines; the carried `prev_real`
/// is the direction reference (never `real[row - 1]`), matching the Vec kernel. The
/// state as of `row` (`[running_obv, real[row]]`) is written into `next`.
pub fn obv_resume_one(
    real: &[f64],
    volume: &[f64],
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if row == 0 || state.len() != Total::WORDS + 1 || next.len() != state.len() || row >= real.len() {
        return None;
    }
    let prev = state[2];
    let obv = obv_step(Total::from_state(state), prev, real[row], volume[row]);
    obv.write_state(&[real[row]], next);
    Some(obv.value())
}

/// Single-row AD (Chaikin A/D line) resume: the value at `row` from
/// `state = [running_ad]` (as of `row - 1`), bit-identical to one [`ad_resume`]
/// loop iteration, with NO allocation. AD's per-bar money-flow term is
/// independent of prior bars, so the running total plus this bar's money flow is
/// the whole step. The state as of `row` (`[running_ad]`) is written into `next`.
pub fn ad_resume_one(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if state.len() != Total::WORDS || next.len() != state.len() || row >= close.len() {
        return None;
    }
    let ad = Total::from_state(state).plus(money_flow_volume(high[row], low[row], close[row], volume[row]));
    ad.write_state(&[], next);
    Some(ad.value())
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::raw::indicators::test_support::*;

    /// Empty-series guards: every `*_final_state` declines to carry state for `n == 0`
    /// (the `return None` arms — no first bar to seed from).
    #[test]
    fn final_state_declines_on_empty() {
        assert!(obv_final_state(&[], &[]).is_none()); // volume.rs:38
        assert!(ad_final_state(&[], &[], &[], &[]).is_none()); // volume.rs:55
        assert!(adosc_final_state(&[], &[], &[], &[], 3, 10).is_none()); // volume.rs:77
    }

    /// Each resume, fed the carried state of a full compute over the head, reproduces
    /// the tail of a full compute over the whole input — bit-for-bit.
    #[test]
    fn resume_is_bit_identical_to_full() {
        let (high, low, close) = ohlc(120);
        // A volume track that rises and falls (so OBV's up/down/flat sign all fire).
        let vol: Vec<f64> = (0..120)
            .map(|i| 1000.0 + 300.0 * ((i as f64) * 0.27).sin())
            .collect();
        let (fast, slow) = (3usize, 10usize);

        let obv_full = obv(&close, &vol);
        let ad_full = ad(&high, &low, &close, &vol);
        let adosc_full = adosc(&high, &low, &close, &vol, fast, slow);

        // OBV / AD carry no warm-up (lookback 0), so any `from >= 1` matches the full.
        for &from in &[1usize, 2, 30, 60, 119] {
            let head = &close[..from];

            let st = obv_final_state(head, &vol[..from]).unwrap();
            let mut tail = Vec::new();
            let _ = obv_resume(&close, &vol, from, st.as_slice().try_into().unwrap(), &mut tail);
            assert_bits(&tail, &obv_full[from..], "obv");

            let st = ad_final_state(&high[..from], &low[..from], head, &vol[..from]).unwrap();
            let mut tail = Vec::new();
            let _ = ad_resume(&high, &low, &close, &vol, from, st.as_slice().try_into().unwrap(), &mut tail);
            assert_bits(&tail, &ad_full[from..], "ad");
        }

        // ADOSC resumes only past its `max(fast,slow)-1` warm-up (the cached tail starts
        // at `valid_rows == lookback + 1`), where the full output is already finite.
        let lookback = fast.max(slow) - 1;
        for &from in &[lookback + 1, lookback + 5, 60, 119] {
            let st = adosc_final_state(
                &high[..from],
                &low[..from],
                &close[..from],
                &vol[..from],
                fast,
                slow,
            )
            .unwrap();
            let mut tail = Vec::new();
            let _ = adosc_resume(&high, &low, &close, &vol, fast, slow, from, st.as_slice().try_into().unwrap(), &mut tail);
            assert_bits(&tail, &adosc_full[from..], "adosc");
        }
    }

    /// A zero high-low range bar contributes nothing to the A/D line (the `range > 0`
    /// guard's `else` arm), so a flat bar leaves the running total unchanged.
    #[test]
    fn flat_bar_adds_zero_money_flow() {
        let high = [10.0, 10.0];
        let low = [10.0, 10.0];
        let close = [10.0, 10.0];
        let vol = [5.0, 5.0];
        assert_eq!(ad(&high, &low, &close, &vol), vec![0.0, 0.0]);
    }
}
