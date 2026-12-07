// ---------------------------------------------------------------------------
// Volume
// ---------------------------------------------------------------------------

use crate::missing;
use volas_numeric::scale::{ScaledState, Total};
use crate::raw::smoothing;

/// On Balance Volume (TA-Lib OBV): a running total that adds the bar's volume when
/// `real` rises vs the prior bar, subtracts it when `real` falls, and is unchanged
/// when flat. Seeded with `volume[0]`; lookback 0 (no warm-up).
pub fn obv(real: &[f64], volume: &[f64]) -> Vec<f64> {
    if real.len() != volume.len() { return Vec::new(); }
    let n = real.len();
    if n == 0 {
        return Vec::new();
    }
    obv_totals(real, volume).0
}

/// OBV's batch pass and its total as of the last row ([`volas_numeric::scale::totals`]).
fn obv_totals(real: &[f64], volume: &[f64]) -> (Vec<f64>, Total) {
    volas_numeric::scale::totals(real.len(), volume[0], false, |i| obv_move(real[i - 1], real[i], volume[i]),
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

/// Final OBV state `[running_obv, scale_lo, scale_hi, prev_real]` after a full [`obv`] compute over
/// `real`/`volume` — the seed an [`obv_resume`] needs to continue at row `n`.
/// Mirrors [`obv`]'s recurrence exactly (seed `obv = volume[0]`, `prev = real[0]`).
/// `None` for an empty series (no state to carry).
pub fn obv_final_state(real: &[f64], volume: &[f64]) -> Option<Vec<f64>> {
    if real.len() != volume.len() { return None; }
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
    if !crate::raw::indicators::same_len(&[high, low, close, volume]) { return None; }
    let n = close.len();
    if n == 0 {
        return None;
    }
    Some(ad_totals(high, low, close, volume).1.state_with(&[]))
}

/// Final ADOSC state `[ad_line, fast_ema, slow_ema, scale_lo, scale_hi]` ([`ScaledState`]) after a full [`adosc`]
/// compute. Mirrors [`adosc`]'s exact fused EMA recurrence so an [`adosc_resume`]
/// continues on identical bits. `None` for an empty series or zero period.
pub fn adosc_final_state(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
    fast: usize,
    slow: usize,
) -> Option<Vec<f64>> {
    if !crate::raw::indicators::same_len(&[high, low, close, volume]) { return None; }
    if close.is_empty() || fast == 0 || slow == 0 {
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
/// a full [`obv`] recompute. `state = [running_obv, scale_lo, scale_hi, prev_real]` is the internal
/// state as of row `from - 1` (the last valid row). Appends rows `[from, n)` to
/// `out` and returns the updated state as of row `n - 1`.
///
/// `from >= 1` always (a fresh compute, `from == 0`, uses [`obv`] directly), and
/// the recurrence reads only `real[from..]`/`volume[from..]` plus the carried
/// `prev_real`, so it never reaches before `from` — sound after a head-dropping
/// slice that retained none of the pre-`from` rows.
/// Appends rows `[from, n)` to `out` and returns the carried state.
fn obv_decode<const COMPLETE: bool>(state: &[f64]) -> Option<(Total, f64)> {
    if state.len() != Total::WORDS + 1 { return None; }
    let obv = Total::from_upper_state_in::<COMPLETE>(state)?;
    let prev = state[Total::WORDS];
    if COMPLETE && !prev.is_finite() { return None; }
    Some((obv, prev))
}

pub fn obv_resume(
    real: &[f64],
    volume: &[f64],
    from: usize,
    state: &[f64; Total::WORDS + 1],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    if from == 0 || from > real.len() || volume.len() != real.len() { return None; }
    let (obv, prev) = obv_decode::<false>(state)?;
    if !obv.is_lowered() {
        let start = out.len();
        let mut total = obv.value();
        let mut prev = prev;
        out.extend((from..real.len()).map(|i| {
            total += obv_move(prev, real[i], volume[i]);
            prev = real[i];
            total
        }));
        // A non-finite sum stays non-finite in plain arithmetic. Only this span
        // needs to run again with the recoverable running total.
        if total.is_finite() {
            return Some(Total::of(total).state_with(&[prev]));
        }
        out.truncate(start);
    }
    Some(obv_resume_scaled(real, volume, from, obv, prev, out))
}

#[cold]
#[inline(never)]
fn obv_resume_scaled(
    real: &[f64],
    volume: &[f64],
    from: usize,
    mut obv: Total,
    mut prev: f64,
    out: &mut Vec<f64>,
) -> Vec<f64> {
    let n = real.len();
    out.reserve(n.saturating_sub(from));
    for i in from..n {
        obv = obv_step(obv, prev, real[i], volume[i]);
        out.push(obv.value());
        prev = real[i];
    }
    obv.state_with(&[prev])
}

/// Resume AD (Chaikin A/D line) from a carried state over the new rows `[from, n)`,
/// bit-identical to a full [`ad`] recompute. `state = [running_ad, scale_lo, scale_hi]` as of row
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
    state: &[f64; Total::WORDS],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    if from > close.len() || [high, low, volume].iter().any(|s| s.len() != close.len()) { return None; }
    let n = close.len();
    let mut ad = Total::from_upper_state_in::<false>(state)?;
    out.reserve(n.saturating_sub(from));
    for i in from..n {
        ad.add(money_flow_volume(high[i], low[i], close[i], volume[i]));
        out.push(ad.value());
    }
    Some(ad.state_with(&[]))
}

/// Resume ADOSC (Chaikin A/D Oscillator) from a carried state over the new rows
/// `[from, n)`, bit-identical to a full [`adosc`] recompute.
/// `state = [ad_line, fast_ema, slow_ema, scale_lo, scale_hi]` ([`ScaledState`]) as of row `from - 1`. The two EMAs are
/// advanced with TA-Lib's exact `(price − prev)·k + prev` (fused) recurrence — the
/// same step ([`Adosc`]) as [`adosc`], so the carried-state continuation lands on
/// identical bits, and the same warm-up mask (a state captured inside the warm-up
/// resumes to NaN there, as the full compute is).
// One parameter per series/state the resume reads; a struct would only repackage them.
#[allow(clippy::too_many_arguments)]
/// Appends rows `[from, n)` to `out` and returns the carried state.
/// Returns `None` without appending if either period is zero or the state has the wrong length.
pub fn adosc_resume(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
    fast: usize,
    slow: usize,
    from: usize,
    state: &[f64],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    if !crate::raw::indicators::same_len(&[high, low, close, volume]) { return None; }
    // Only the period-one oscillator has no warm-up rows in the resumed input.
    if fast == 0 || slow == 0 || (from == 0 && fast.max(slow) != 1) || from > close.len() { return None; }
    let state = <&[f64; ScaledState::<3>::WORDS]>::try_from(state).ok()?;
    let mut a = Adosc(ScaledState::from_upper_state_in::<false>(state)?);
    let weights = adosc_weights(fast, slow);
    out.reserve(close.len().saturating_sub(from));
    out.extend((from..close.len()).map(|i| {
        a.step(high, low, close, volume, i, weights);
        a.value(i, fast, slow)
    }));
    Some(a.state())
}

/// A bar's range-normalised flow. A nonpositive range carries zero flow.
#[inline(always)]
pub(super) fn range_flow_plain(location: f64, range: f64, volume: f64) -> f64 {
    std::hint::select_unpredictable(range > 0.0, location / range * volume, 0.0)
}

#[inline(always)]
fn money_flow_location(high: f64, low: f64, close: f64) -> f64 {
    let location = money_flow_location_plain(high, low, close);
    if location == 0.0 && close != 0.0 { money_flow_location_wide(high, low, close).value() }
    else { location }
}

#[inline(always)]
fn money_flow_location_plain(high: f64, low: f64, close: f64) -> f64 {
    (close - low) - (high - close)
}

/// Combine the original prices so a cancellation of the high and low can
/// expose a close that rounded away in both distances.
#[cold]
#[inline(never)]
fn money_flow_location_wide(high: f64, low: f64, close: f64) -> volas_numeric::wide::Wide {
    use volas_numeric::wide::{wide_mean, Wide};
    let twice_close = Wide::new(close, 1);
    wide_mean([twice_close, Wide::of(-high), Wide::of(-low)], 1)
}

/// Money flow before recovery, and the close location used as a witness for
/// missing prices. Form the differences unscaled, preserving subnormal inputs.
#[inline(always)]
pub(super) fn money_flow_volume_parts(high: f64, low: f64, close: f64, volume: f64) -> (f64, f64) {
    let location = money_flow_location(high, low, close);
    let range = high - low;
    let flow = volas_numeric::algebra::checked_ratio_product(location, range, volume);
    let flow = std::hint::select_unpredictable(range > 0.0, flow, 0.0);
    // An overflowing range can also hide a recoverable flow by rounding it to zero.
    (std::hint::select_unpredictable(range == f64::INFINITY, f64::NAN, flow), location)
}

/// Money flow for a running total's first pass. A non-finite flow leaves the
/// total non-finite, so the ordinary loop needs no check on its quotient.
#[inline(always)]
fn money_flow_plain(high: f64, low: f64, close: f64, volume: f64) -> f64 {
    let range = high - low;
    // A positive finite result has a bit pattern in 1..INFINITY. A single
    // unsigned comparison excludes both signed zeros and non-finite ranges.
    if range.to_bits().wrapping_sub(1) < f64::INFINITY.to_bits() - 1 {
        volas_numeric::algebra::ratio_product(money_flow_location(high, low, close), range, volume)
    } else {
        money_flow_exception(high, low, close, volume, range)
    }
}

#[cold]
#[inline(never)]
fn money_flow_exception(high: f64, low: f64, close: f64, volume: f64, range: f64) -> f64 {
    if range == f64::INFINITY { f64::NAN } else { missing::term(&[high, low, close, volume], 0.0) }
}

/// Money flow for a continuation or for the repair of a non-finite batch term.
#[inline]
pub(super) fn money_flow_volume(high: f64, low: f64, close: f64, volume: f64) -> f64 {
    let value = money_flow_plain(high, low, close, volume);
    if value.is_finite() { value } else { money_flow_wide(high, low, close, volume).value() }
}

/// Recompute the close location and range independently, keeping their
/// exponents through division and volume scaling.
#[cold]
#[inline(never)]
pub(super) fn money_flow_wide(high: f64, low: f64, close: f64, volume: f64) -> volas_numeric::wide::Wide {
    use volas_numeric::wide::Wide;

    if missing::any_of(&[high, low, close, volume]) { return Wide::of(f64::NAN); }
    if high <= low { return Wide::of(0.0); }
    let range = Wide::difference(high, low);
    (money_flow_location_wide(high, low, close) / range) * Wide::of(volume)
}

/// Accumulate one bar's exact money-flow quotient `((2C − H − L) · V) / (H − L)`
/// for finite inputs.
#[cold]
#[inline(never)]
pub(super) fn add_money_flow_quotient(
    sum: &mut volas_numeric::quotient::QuotientSum,
    high: f64,
    low: f64,
    close: f64,
    volume: f64,
) {
    use volas_numeric::wide::{Wide, WideSum};
    if high <= low || volume == 0.0 {
        return;
    }
    let mut location = WideSum::default();
    location.add(Wide::new(close, 1));
    location.add(Wide::of(-high));
    location.add(Wide::of(-low));
    let mut range = WideSum::default();
    range.add(Wide::of(high));
    range.add(Wide::of(-low));
    sum.add_weighted_sum_ratio(location, range, Wide::of(volume));
}

/// Chaikin Accumulation/Distribution line (TA-Lib AD): the running total of each
/// bar's money flow volume. Lookback 0 (no warm-up).
pub fn ad(high: &[f64], low: &[f64], close: &[f64], volume: &[f64]) -> Vec<f64> {
    if !crate::raw::indicators::same_len(&[high, low, close, volume]) { return Vec::new(); }
    let n = close.len();
    if n == 0 {
        return Vec::new();
    }
    ad_totals(high, low, close, volume).0
}

/// AD's batch pass and its line as of the last row ([`volas_numeric::scale::totals`]); `n >= 1`.
fn ad_totals(high: &[f64], low: &[f64], close: &[f64], volume: &[f64]) -> (Vec<f64>, Total) {
    let flow = |i: usize| money_flow_volume(high[i], low[i], close[i], volume[i]);
    // the line starts from zero (`0 + flow` — a `-0.0` flow reads `+0.0`, as TA-Lib's)
    volas_numeric::scale::totals(close.len(), 0.0 + flow(0), false,
        |i| money_flow_plain(high[i], low[i], close[i], volume[i]), |ad, i| ad.add(flow(i)))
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
    if !crate::raw::indicators::same_len(&[high, low, close, volume]) { return Vec::new(); }
    let n = close.len();
    let lookback = fast.max(slow).saturating_sub(1);
    if fast == 0 || slow == 0 || lookback >= n {
        return vec![f64::NAN; n];
    }
    let (high, low, volume) = (&high[..n], &low[..n], &volume[..n]);
    // Fuse the Chaikin A/D line into the oscillator's single pass: accumulate the A/D
    // value on the fly and feed both EMAs, so the intermediate A/D array is never
    // materialised (TA-Lib computes ADOSC in one pass).
    // The plain line and averages; an overflow on the way stays in them for good, so
    // only where the last ones are not numbers does the pass run on the lowered line.
    let weights = adosc_weights(fast, slow);
    let [fastk, slowk] = weights;
    let mut line = money_flow_volume(high[0], low[0], close[0], volume[0]);
    let (mut f, mut s) = (line, line);
    let mut out = Vec::with_capacity(n);
    out.resize(lookback, f64::NAN);
    if lookback == 0 {
        out.push(f - s);
    }
    let mut step = |[h, l, c, v]: [f64; 4]| {
        line += money_flow_plain(h, l, c, v);
        f = fastk.underflow_checked(f, line);
        s = slowk.underflow_checked(s, line);
        f - s
    };
    for i in 1..lookback {
        step([high[i], low[i], close[i], volume[i]]);
    }
    let start = lookback.max(1);
    let bars = high[start..].iter().zip(&low[start..]).zip(&close[start..]).zip(&volume[start..]);
    out.extend(bars.map(|(((&h, &l), &c), &v)| step([h, l, c, v])));
    if line.is_finite() && f.is_finite() && s.is_finite() {
        return out;
    }
    adosc_scaled(high, low, close, volume, fast, slow, out)
}

/// [`adosc`] on its line and averages carried at their scale ([`ScaledState`]) — where the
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
struct Adosc(ScaledState<3>);

/// Fixed coefficients for one full pass or continuation.
#[inline]
fn adosc_weights(fast: usize, slow: usize) -> [smoothing::Weighted; 2] {
    [fast, slow].map(|p| smoothing::Weighted::new(smoothing::ema_k(p)))
}

impl Adosc {
    /// The state at bar 0: both EMAs seeded with the first A/D value.
    fn seed(high: &[f64], low: &[f64], close: &[f64], volume: &[f64]) -> Self {
        let line = money_flow_volume(high[0], low[0], close[0], volume[0]);
        Adosc(ScaledState::plain([line, line, line]))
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
            [line, fastk.underflow_checked(fast, line), slowk.underflow_checked(slow, line)]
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
    if !crate::raw::indicators::same_len(&[high, low, close, volume]) { return Vec::new(); }
    use volas_core::missing::InputFact;
    if fact.is_some_and(InputFact::is_bounded) {
        return iii_bounded(high, low, close, volume);
    }
    let reads = |i: usize| [high[i], low[i], close[i], volume[i]];
    missing::map_terms_recover(close.len(), fact == Some(InputFact::Finite), reads, |_, [h, l, c, v]| {
        let (flow, location) = money_flow_volume_parts(h, l, c, v);
        (flow, location + v)
    }, |i| money_flow_volume(high[i], low[i], close[i], volume[i]))
}

/// Keep the bounded calculation vectorizable. The volume bound identifies
/// outputs that could have come from a rounded tiny quotient. Zero may also
/// conceal a cancelled close location, so repair from the original OHLCV.
#[inline(never)]
fn iii_bounded(high: &[f64], low: &[f64], close: &[f64], volume: &[f64]) -> Vec<f64> {
    let n = close.len();
    let mut out: Vec<_> = high[..n].iter().zip(&low[..n]).zip(close).zip(&volume[..n])
        .map(|(((&h, &l), &c), &v)| range_flow_plain(money_flow_location_plain(h, l, c), h - l, v))
        .collect();
    volas_numeric::algebra::repair_ratio_products::<false>(&mut out, 0, volas_core::missing::INPUT_MAGNITUDE_LIMIT,
        |i, _| money_flow_volume(high[i], low[i], close[i], volume[i]));
    out
}

/// Single-row OBV resume: the value at `row` from `state = [running_obv,
/// scale_lo, scale_hi, prev_real]` (as of `row - 1`), bit-identical to one [`obv_resume`] loop
/// iteration, with NO allocation (the live tf-fold forming-row fast path).
/// `from >= 1` on every resume, so `row == 0` declines; the carried `prev_real`
/// is the direction reference (never `real[row - 1]`), matching the Vec kernel. The
/// state as of `row` (`[running_obv, scale_lo, scale_hi, real[row]]`) is written into `next`.
pub fn obv_resume_one(
    real: &[f64],
    volume: &[f64],
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if real.len() != volume.len() { return None; }
    if row == 0 || next.len() != Total::WORDS + 1 || row >= real.len() {
        return None;
    }
    let (obv, prev) = obv_decode::<false>(state)?;
    let obv = obv_step(obv, prev, real[row], volume[row]);
    obv.write_state_with(&[real[row]], next);
    Some(obv.value())
}

/// Single-row AD (Chaikin A/D line) resume: the value at `row` from
/// `state = [running_ad, scale_lo, scale_hi]` (as of `row - 1`), bit-identical to one [`ad_resume`]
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
    if !crate::raw::indicators::same_len(&[high, low, close, volume]) { return None; }
    if state.len() != Total::WORDS || next.len() != state.len() || row >= close.len() {
        return None;
    }
    let ad = Total::from_upper_state_in::<false>(state)?.plus(money_flow_volume(high[row], low[row], close[row], volume[row]));
    ad.write_state(next);
    Some(ad.value())
}

#[doc(hidden)]
pub fn obv_state_admits(state: &[f64]) -> bool {
    obv_decode::<true>(state).is_some()
}
#[doc(hidden)]
pub fn ad_state_admits(state: &[f64]) -> bool {
    state.len() == Total::WORDS && Total::from_upper_state_in::<true>(state).is_some()
}
#[doc(hidden)]
pub fn adosc_state_admits(state: &[f64]) -> bool {
    state.len() == ScaledState::<3>::WORDS && ScaledState::<3>::from_upper_state_in::<true>(state).is_some()
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::raw::indicators::test_support::*;

    #[test]
    fn iii_bounded_and_generic_recover_a_tiny_quotient() {
        let high = 2.0_f64.powi(400);
        let close = [2.0_f64.powi(-700), 3.0 * 2.0_f64.powi(-675)];
        let generic = iii(&[high; 2], &[-high; 2], &close, &[high; 2]);
        let bounded = iii_with(&[high; 2], &[-high; 2], &close, &[high; 2],
            Some(volas_core::missing::InputFact::Bounded));
        assert_bits(&generic, &close, "III generic");
        assert_bits(&bounded, &close, "III bounded");
    }

    /// Empty-series guards: every `*_final_state` declines to carry state for `n == 0`
    /// (the `return None` arms — no first bar to seed from).
    #[test]
    fn final_state_declines_on_empty() {
        assert!(obv_final_state(&[], &[]).is_none()); // volume.rs:38
        assert!(ad_final_state(&[], &[], &[], &[]).is_none()); // volume.rs:55
        assert!(adosc_final_state(&[], &[], &[], &[], 3, 10).is_none()); // volume.rs:77
    }

    #[test]
    fn obv_resume_preserves_an_output_prefix_and_a_scale_crossing() {
        let large = 2.0_f64.powi(1022);
        let close = [1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0, 2.0];
        let volume = [large, large, large, large, large, large, large, 1.0];
        let full = obv(&close, &volume);
        assert_eq!(full[3], f64::INFINITY);
        assert_eq!(full[4], 3.0 * large);
        let wanted_state = obv_final_state(&close, &volume).unwrap();
        for from in 1..=close.len() {
            let state = obv_final_state(&close[..from], &volume[..from]).unwrap();
            let mut out = vec![-1.0];
            let next = obv_resume(&close, &volume, from, state.as_slice().try_into().unwrap(), &mut out).unwrap();
            assert_eq!(out[0], -1.0);
            assert_bits(&out[1..], &full[from..], "OBV resumed values");
            assert_bits(&next, &wanted_state, "OBV resumed state");
        }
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
            adosc_resume(&high, &low, &close, &vol, fast, slow, from, &st, &mut tail).unwrap();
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
