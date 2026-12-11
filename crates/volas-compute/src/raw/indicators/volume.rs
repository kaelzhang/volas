#[cfg(test)]
use volas_numeric::scale::Total;
// ---------------------------------------------------------------------------
// Volume
// ---------------------------------------------------------------------------

use crate::missing;
use crate::raw::smoothing;
use volas_numeric::scale::ScaledState;

/// Cumulative volume kernels and the layout of their seeded activity.
#[derive(Clone, Copy)]
pub enum CumulativeVolume {
    Ad,
    AdOsc { fast: usize, slow: usize },
    Obv,
    Pvt,
    Nvi,
    Pvi,
    Wad,
}

impl CumulativeVolume {
    pub(crate) fn parameters(self) -> volas_core::Result<(usize, usize, usize)> {
        Ok(match self {
            Self::Ad => (0, 0, 0),
            Self::AdOsc { fast, slow } => {
                if fast == 0 || slow == 0 {
                    return Err(volas_core::VolasError::Value(
                        "window must be at least 1".into(),
                    ));
                }
                (1, fast, slow)
            }
            Self::Obv => (2, 0, 0),
            Self::Pvt => (3, 0, 0),
            Self::Nvi => (4, 0, 0),
            Self::Pvi => (5, 0, 0),
            Self::Wad => (6, 0, 0),
        })
    }

    pub(crate) fn inputs(self) -> usize {
        match self {
            Self::Ad | Self::AdOsc { .. } => 4,
            Self::Wad => 3,
            _ => 2,
        }
    }
}

/// On Balance Volume (TA-Lib OBV): a running total that adds the bar's volume when
/// `real` rises vs the prior bar, subtracts it when `real` falls, and is unchanged
/// when flat. Seeded with `volume[0]`; lookback 0 (no warm-up).
#[cfg(test)]
pub fn obv(real: &[f64], volume: &[f64]) -> Vec<f64> {
    if real.len() != volume.len() {
        return Vec::new();
    }
    let n = real.len();
    let mut out = Vec::with_capacity(n);
    if n == 0 {
        return out;
    }
    let mut obv = Total::of(volume[0]);
    out.push(volume[0]);
    for i in 1..n {
        obv = obv_step(obv, real[i - 1], real[i], volume[i]);
        out.push(obv.value());
    }
    out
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
#[cfg(test)]
fn obv_step(obv: Total, prev: f64, real: f64, volume: f64) -> Total {
    obv.plus(obv_move(prev, real, volume))
}

/// The addend of one [`obv_step`].
#[inline(always)]
pub(crate) fn obv_move(prev: f64, real: f64, volume: f64) -> f64 {
    use std::hint::select_unpredictable;
    let moved = select_unpredictable(real > prev, volume, -volume);
    // not `real != prev`: an unordered (NaN) comparison is no move, as in TA-Lib
    #[allow(clippy::double_comparisons)]
    let ordered_move = real > prev || real < prev;
    select_unpredictable(ordered_move, moved, -0.0)
}

/// A bar's range-normalised flow. A nonpositive range carries zero flow.
#[inline(always)]
pub(super) fn range_flow_plain(location: f64, range: f64, volume: f64) -> f64 {
    std::hint::select_unpredictable(range > 0.0, location / range * volume, 0.0)
}

/// The rounded flow and whether its original inputs require recovery.
#[inline(always)]
pub(crate) fn money_flow_checked(high: f64, low: f64, close: f64, volume: f64) -> (f64, bool) {
    use volas_numeric::algebra::{product_needs_recovery, ratio_needs_recovery};
    if missing::any_of(&[high, low, close, volume]) {
        return (f64::NAN, false);
    }
    if high <= low {
        return (0.0, false);
    }
    let left = close - low;
    let right = high - close;
    let location = left - right;
    let range = high - low;
    let ratio = location / range;
    let flow = ratio * volume;
    if [high, low, close, volume]
        .iter()
        .any(|value| !value.is_finite())
    {
        return (flow, false);
    }
    let bound = left.abs().max(right.abs()) * (4.0 * f64::EPSILON);
    let cancellation = location.abs() <= bound && (left != 0.0 || right != 0.0);
    if location == 0.0 && cancellation {
        // Equal rounded distances alone can hide a nonzero close location.
        let (_, left_error) = volas_numeric::ieee::two_diff(close, low);
        let (_, right_error) = volas_numeric::ieee::two_diff(high, close);
        if left_error == right_error {
            return (if volume == 0.0 { volume } else { 0.0 }, false);
        }
    }
    // A zero volume times an overflowed location quotient is a signed zero, not NaN.
    let doubtful = !range.is_finite()
        || !location.is_finite()
        || (volume == 0.0 && ratio.is_infinite())
        || (volume != 0.0
            && (cancellation
                || ratio_needs_recovery(ratio, location, range)
                || product_needs_recovery(flow, ratio, volume)));
    (flow, doubtful)
}

/// Whether CMF must retain this term's numerator and denominator.
#[inline]
pub(super) fn money_flow_needs_recovery([high, low, close, volume]: [f64; 4]) -> bool {
    money_flow_checked(high, low, close, volume).1
}

/// One close-location flow, shared by AD, ADOSC, III and CMF.
#[inline]
pub(super) fn money_flow_volume(high: f64, low: f64, close: f64, volume: f64) -> f64 {
    let cell = std::cell::OnceCell::new();
    money_flow_volume_in([high, low, close, volume], || {
        crate::admission::lazy_sum_recovery(&cell, 1, None, 0)
    })
    .expect("money flow recovery within host budget")
}

/// Compute CMF's rounded bar term, asking for spill capacity only on recovery.
#[inline]
pub(crate) fn money_flow_volume_in<'a>(
    [high, low, close, volume]: [f64; 4],
    budget: impl FnOnce() -> volas_core::Result<&'a volas_numeric::SpillBudget>,
) -> volas_core::Result<f64> {
    let (value, doubtful) = money_flow_checked(high, low, close, volume);
    if !doubtful {
        return Ok(value);
    }
    let location = exact_flow_location(high, low, close);
    if volume == 0.0 {
        return Ok(if location.is_negative() {
            -volume
        } else {
            volume
        });
    }
    if location.is_empty() {
        return Ok(0.0);
    }
    let budget = budget()?;
    let mut term = volas_numeric::quotient::QuotientSum::default();
    add_money_flow_quotient_in(&mut term, location, high, low, volume, budget)
        .and_then(|()| term.try_total_in(budget))
        .map_err(|_| volas_core::VolasError::Memory("cannot reserve money flow recovery".into()))
}

pub(super) fn exact_flow_location(high: f64, low: f64, close: f64) -> volas_numeric::wide::WideSum {
    use volas_numeric::wide::{Wide, WideSum};
    let mut location = WideSum::from_wide(Wide::new(close, 1));
    location.add_f64(-high);
    location.add_f64(-low);
    location
}

/// Accumulate one bar's exact money-flow quotient `((2C − H − L) · V) / (H − L)`
/// for finite inputs.
pub(super) fn add_money_flow_quotient_in(
    sum: &mut volas_numeric::quotient::QuotientSum,
    location: volas_numeric::wide::WideSum,
    high: f64,
    low: f64,
    volume: f64,
    budget: &volas_numeric::SpillBudget,
) -> Result<(), volas_numeric::SpillExhausted> {
    use volas_numeric::wide::{Wide, WideSum};
    // The range and location together contain at most five input words.
    let mut range = WideSum::of(high);
    range.add_f64(-low);
    sum.try_add_weighted_sum_ratio_in(location, range, Wide::of(volume), budget)
}

/// Chaikin Accumulation/Distribution line (TA-Lib AD): the running total of each
/// bar's money flow volume. Lookback 0 (no warm-up).
#[cfg(test)]
pub fn ad(high: &[f64], low: &[f64], close: &[f64], volume: &[f64]) -> Vec<f64> {
    if !crate::missing::same_len(&[high, low, close, volume]) {
        return Vec::new();
    }
    let n = close.len();
    let mut out = Vec::with_capacity(n);
    if n == 0 {
        return out;
    }
    let flow = |i: usize| money_flow_volume(high[i], low[i], close[i], volume[i]);
    let first = 0.0 + flow(0);
    let mut ad = Total::of(first);
    out.push(first);
    for i in 1..n {
        ad.add(flow(i));
        out.push(ad.value());
    }
    out
}

/// Chaikin A/D Oscillator (TA-Lib ADOSC): `fastEMA - slowEMA` of the A/D line.
/// Unlike a standalone EMA, both EMAs are seeded with the first A/D value and run
/// from index 0 (TA-Lib's exact scheme); the output is masked until index
/// `max(fast, slow) - 1`.
#[cfg(test)]
pub fn adosc(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
    fast: usize,
    slow: usize,
) -> Vec<f64> {
    if !crate::missing::same_len(&[high, low, close, volume]) {
        return Vec::new();
    }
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
        line += money_flow_volume(h, l, c, v);
        f = fastk.underflow_checked(f, line);
        s = slowk.underflow_checked(s, line);
        f - s
    };
    for i in 1..lookback {
        step([high[i], low[i], close[i], volume[i]]);
    }
    let start = lookback.max(1);
    let bars = high[start..]
        .iter()
        .zip(&low[start..])
        .zip(&close[start..])
        .zip(&volume[start..]);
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
#[cfg(test)]
fn adosc_scaled(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
    fast: usize,
    slow: usize,
    mut out: Vec<f64>,
) -> Vec<f64> {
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
pub(crate) struct Adosc(pub(crate) ScaledState<3>);

/// Fixed coefficients for one full pass or continuation.
#[inline]
pub(crate) fn adosc_weights(fast: usize, slow: usize) -> [smoothing::Weighted; 2] {
    [fast, slow].map(|p| smoothing::Weighted::new(smoothing::ema_k(p)))
}

impl Adosc {
    /// The state at bar 0: both EMAs seeded with the first A/D value.
    #[cfg(test)]
    fn seed(high: &[f64], low: &[f64], close: &[f64], volume: &[f64]) -> Self {
        let line = money_flow_volume(high[0], low[0], close[0], volume[0]);
        Adosc(ScaledState::plain([line, line, line]))
    }

    /// Advance over bar `i`. The EMAs use `ta_ADOSC.c`'s weighted form
    /// `(k·ad) + ((1 − k)·ema)` ([`smoothing::Weighted`]); the two independent chains
    /// interleave (ILP).
    #[inline(always)]
    #[cfg(test)]
    fn step(
        &mut self,
        high: &[f64],
        low: &[f64],
        close: &[f64],
        volume: &[f64],
        i: usize,
        weights: [smoothing::Weighted; 2],
    ) {
        let flow = money_flow_volume(high[i], low[i], close[i], volume[i]);
        self.step_flow(flow, weights);
    }

    pub(crate) fn step_flow(&mut self, flow: f64, [fastk, slowk]: [smoothing::Weighted; 2]) {
        // the EMAs follow the line at its scale (an exact scaling they commute with)
        self.0.advance(|[line, fast, slow], scale| {
            let line = line + flow * scale;
            [
                line,
                fastk.underflow_checked(fast, line),
                slowk.underflow_checked(slow, line),
            ]
        });
    }

    /// The oscillator at bar `i`: NaN within the warm-up (`i < max(fast, slow) − 1`).
    #[inline]
    pub(crate) fn value(&self, i: usize, fast: usize, slow: usize) -> f64 {
        if i >= fast.max(slow).saturating_sub(1) {
            self.0.read(|[_, fast, slow]| fast - slow)
        } else {
            f64::NAN
        }
    }
}

/// Intraday Intensity Index (TradingView `ta.iii`, David Bostian): per-bar
/// `((2·close - high - low) / (high - low)) · volume` — the close-location money flow
/// of AD ([`money_flow_volume`]), so a bar without range yields `0.0` as there. No
/// window — a pointwise transform.
#[cfg(test)]
pub fn iii(high: &[f64], low: &[f64], close: &[f64], volume: &[f64]) -> Vec<f64> {
    iii_with_workspace(high, low, close, volume, None).expect("iii allocation")
}

/// Fallible workspace-admitted version of [`iii`].
pub(crate) fn iii_with_workspace(
    high: &[f64], low: &[f64], close: &[f64], volume: &[f64],
    workspace: Option<&volas_core::materialization::AdmittedWorkspace>,
) -> volas_core::Result<Vec<f64>> {
    if !crate::missing::same_len(&[high, low, close, volume]) {
        return Ok(Vec::new());
    }
    let mut out = match workspace {
        Some(workspace) => workspace.alloc_vec(close.len(), 0)?,
        None => volas_core::reserve_rows(close.len(), "iii output")?,
    };
    out.extend((0..close.len()).map(|i| money_flow_volume(high[i], low[i], close[i], volume[i])));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raw::indicators::test_support::*;

    #[test]
    fn iii_recovers_a_tiny_quotient() {
        let high = 2.0_f64.powi(400);
        let close = [2.0_f64.powi(-700), 3.0 * 2.0_f64.powi(-675)];
        let generic = iii(&[high; 2], &[-high; 2], &close, &[high; 2]);
        let repeated = iii(&[high; 2], &[-high; 2], &close, &[high; 2]);
        assert_bits(&generic, &close, "III generic");
        assert_bits(&repeated, &close, "III repeated");
    }

    #[test]
    fn final_state_on_empty_resumes_full() {
        use crate::raw::codec_test_support::{capture_words, resume_batch};
        use crate::IndicatorKernel;
        let (high, low, close) = ohlc(20);
        let vol = vec![100.0; 20];
        let obv_k = IndicatorKernel::CumulativeVolume(CumulativeVolume::Obv);
        let st = capture_words(obv_k.clone(), &[&[], &[]], 0).unwrap();
        assert_bits(&resume_batch(obv_k, &[&close, &vol], 0, 0, &st).unwrap().0, &obv(&close, &vol), "obv empty");

        let ad_k = IndicatorKernel::CumulativeVolume(CumulativeVolume::Ad);
        let st = capture_words(ad_k.clone(), &[&[], &[], &[], &[]], 0).unwrap();
        assert_bits(&resume_batch(ad_k, &[&high, &low, &close, &vol], 0, 0, &st).unwrap().0, &ad(&high, &low, &close, &vol), "ad empty");

        let adosc_k = IndicatorKernel::CumulativeVolume(CumulativeVolume::AdOsc { fast: 3, slow: 10 });
        let st = capture_words(adosc_k.clone(), &[&[], &[], &[], &[]], 0).unwrap();
        assert_bits(&resume_batch(adosc_k, &[&high, &low, &close, &vol], 0, 0, &st).unwrap().0, &adosc(&high, &low, &close, &vol, 3, 10), "adosc empty");
    }

    #[test]
    fn obv_resume_preserves_an_output_prefix_and_a_scale_crossing() {
        use crate::raw::codec_test_support::{capture_words, resume_batch};
        use crate::IndicatorKernel;
        let large = 2.0_f64.powi(1022);
        let close = [1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0, 2.0];
        let volume = [large, large, large, large, large, large, large, 1.0];
        let full = obv(&close, &volume);
        assert_eq!(full[3], f64::INFINITY);
        assert_eq!(full[4], 3.0 * large);
        let obv_k = IndicatorKernel::CumulativeVolume(CumulativeVolume::Obv);
        let wanted_state = capture_words(obv_k.clone(), &[&close, &volume], 0).unwrap();
        for from in 1..=close.len() {
            let state = capture_words(obv_k.clone(), &[&close[..from], &volume[..from]], 0).unwrap();
            let (tail, next) = resume_batch(obv_k.clone(), &[&close, &volume], 0, from, &state).unwrap();
            assert_bits(&tail, &full[from..], "OBV resumed values");
            assert_bits(&next, &wanted_state, "OBV resumed state");
        }
    }

    #[test]
    fn resume_is_bit_identical_to_full() {
        use crate::raw::codec_test_support::{capture_words, resume_batch};
        use crate::IndicatorKernel;
        let (high, low, close) = ohlc(120);
        let vol: Vec<f64> = (0..120).map(|i| 1000.0 + 300.0 * ((i as f64) * 0.27).sin()).collect();
        let (fast, slow) = (3usize, 10usize);

        let obv_full = obv(&close, &vol);
        let ad_full = ad(&high, &low, &close, &vol);
        let adosc_full = adosc(&high, &low, &close, &vol, fast, slow);
        let obv_k = IndicatorKernel::CumulativeVolume(CumulativeVolume::Obv);
        let ad_k = IndicatorKernel::CumulativeVolume(CumulativeVolume::Ad);
        let adosc_k = IndicatorKernel::CumulativeVolume(CumulativeVolume::AdOsc { fast, slow });

        for &from in &[1usize, 2, 30, 60, 119] {
            let head = &close[..from];
            let st = capture_words(obv_k.clone(), &[head, &vol[..from]], 0).unwrap();
            let (tail, _) = resume_batch(obv_k.clone(), &[&close, &vol], 0, from, &st).unwrap();
            assert_bits(&tail, &obv_full[from..], "obv");

            let st = capture_words(ad_k.clone(), &[&high[..from], &low[..from], head, &vol[..from]], 0).unwrap();
            let (tail, _) = resume_batch(ad_k.clone(), &[&high, &low, &close, &vol], 0, from, &st).unwrap();
            assert_bits(&tail, &ad_full[from..], "ad");
        }

        let lookback = fast.max(slow) - 1;
        for &from in &[lookback + 1, lookback + 5, 60, 119] {
            let st = capture_words(adosc_k.clone(), &[&high[..from], &low[..from], &close[..from], &vol[..from]], 0).unwrap();
            let (tail, _) = resume_batch(adosc_k.clone(), &[&high, &low, &close, &vol], 0, from, &st).unwrap();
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
