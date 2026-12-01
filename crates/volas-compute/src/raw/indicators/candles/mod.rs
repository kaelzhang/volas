// ---------------------------------------------------------------------------
// Candlestick patterns (TA-Lib CDL*)
// ---------------------------------------------------------------------------
//
// A cohesive sub-domain of `indicators`: candlestick-pattern recognition. This module
// owns the shared candle-settings framework (TA-Lib's `TA_CANDLE*`); the patterns
// themselves live in bar-count submodules (`one_bar`, `two_bar`, …) and are re-exported.
//
// Each pattern tests a candle's geometry against adaptive thresholds derived from a
// rolling average of a chosen "range" (real body / high-low / shadows) over the prior
// `avg_period` bars, scaled by a `factor`. Output is f64: `+100` bullish, `-100`
// bearish, `0` no pattern; the warm-up is NaN (volas's uniform convention — TA-Lib
// fills its integer outputs with 0, which is indistinguishable from "no pattern").
// Parity holds on the valid region. A bar whose open / high / low / close is missing or
// infinite is a missing candle: every pattern is NaN on the bars whose lookback holds it
// and exactly its clean value elsewhere (`each_bar`), and each average is its own
// window's sum (`candle_average`), never a running total that would carry a bad bar on.

// Each pattern's warm-up is `max()` over the avg_periods of the settings it uses,
// expressing "the longest required lookback". That one constant currently dominates
// is incidental — keep the `max` so a future settings change stays correct.
#![allow(clippy::unnecessary_min_or_max)]

mod entry;
pub use entry::*;
mod precision;
use precision::{Price, WidePrice};
mod multi_bar;
mod one_bar;
mod three_bar;
mod two_bar;
use multi_bar::*;
use one_bar::*;
use three_bar::*;
use two_bar::*;

use crate::accum::Csum;
use crate::missing;
use crate::raw::kernels;

/// An OHLC candle recogniser: `(open, high, low, close) -> signal`.
type PlainFn = fn(&[f64], &[f64], &[f64], &[f64], usize) -> Vec<f64>;
/// An OHLC recogniser that also takes TA-Lib's `penetration` ratio.
type PenetrationFn = fn(&[f64], &[f64], &[f64], &[f64], f64, usize) -> Vec<f64>;

/// A candlestick-pattern recogniser. Most take only `(open, high, low, close)`; a few
/// also take TA-Lib's `penetration` ratio (with a pattern-specific default).
pub enum CandlePattern {
    /// `(open, high, low, close)`.
    Plain(PlainFn),
    /// `(open, high, low, close, penetration)`, plus the TA-Lib default penetration.
    Penetration {
        f: PenetrationFn,
        default: f64,
    },
}

/// Resolve a pattern and its lookback without a numeric input guarantee.
pub fn candle_pattern(name: &str) -> Option<(CandlePattern, usize)> {
    candle_pattern_with_input_fact(name, None)
}

/// Resolve a pattern for OHLC inputs already admitted as finite.
pub fn candle_pattern_complete(name: &str) -> Option<(CandlePattern, usize)> {
    candle_pattern_with_input_fact(name, Some(InputFact::Finite))
}

use volas_core::missing::InputFact;

/// Every candlestick-pattern name (the `style.<pattern>` / `cdl.<pattern>`
/// vocabulary), as an enumerable list — the single source the indicator-count
/// script derives the pattern total from. A test keeps it in lock-step with
/// `candle_pattern`, so a pattern can never be in one and not the other.
pub const CANDLE_PATTERNS: &[&str] = &[
    "doji", "marubozu", "closingmarubozu", "longline", "shortline", "highwave",
    "spinningtop", "dragonflydoji", "gravestonedoji", "longleggeddoji", "rickshawman",
    "belthold", "hammer", "hangingman", "invertedhammer", "shootingstar", "takuri",
    "engulfing", "harami", "haramicross", "piercing", "darkcloudcover", "dojistar",
    "homingpigeon", "matchinglow", "inneck", "onneck", "thrusting", "kicking",
    "kickingbylength", "separatinglines", "counterattack", "morningstar", "eveningstar",
    "3inside", "3outside", "3whitesoldiers", "3blackcrows", "morningdojistar",
    "eveningdojistar", "abandonedbaby", "2crows", "upsidegap2crows", "advanceblock",
    "stalledpattern", "identical3crows", "sticksandwich", "tristar", "unique3river",
    "gapsidesidewhite", "tasukigap", "3starsinsouth", "3linestrike", "breakaway",
    "ladderbottom", "concealbabyswall", "mathold", "risefall3methods", "xsidegap3methods",
    "hikkake", "hikkakemod",
];

/// The range a candle-setting measures (TA-Lib's `TA_RangeType`).
#[derive(Clone, Copy, PartialEq)]
enum RangeType {
    RealBody,
    HighLow,
    Shadows,
}

/// One candle-setting: which range, the averaging period (0 = the bar itself), and the
/// scaling factor. Values are TA-Lib's defaults (ta_global.c). Visible to the pattern
/// submodules (descendants) without `pub`.
#[derive(Clone, Copy)]
struct Setting {
    range: RangeType,
    avg_period: usize,
    factor: f64,
}

use RangeType::{HighLow, RealBody, Shadows};
const BODY_LONG: Setting = Setting {
    range: RealBody,
    avg_period: 10,
    factor: 1.0,
};
const BODY_SHORT: Setting = Setting {
    range: RealBody,
    avg_period: 10,
    factor: 1.0,
};
const BODY_DOJI: Setting = Setting {
    range: HighLow,
    avg_period: 10,
    factor: 0.1,
};
const SHADOW_LONG: Setting = Setting {
    range: RealBody,
    avg_period: 0,
    factor: 1.0,
};
const SHADOW_VERY_LONG: Setting = Setting {
    range: RealBody,
    avg_period: 0,
    factor: 2.0,
};
const SHADOW_SHORT: Setting = Setting {
    range: Shadows,
    avg_period: 10,
    factor: 1.0,
};
const SHADOW_VERY_SHORT: Setting = Setting {
    range: HighLow,
    avg_period: 10,
    factor: 0.1,
};
const NEAR: Setting = Setting {
    range: HighLow,
    avg_period: 5,
    factor: 0.2,
};
const FAR: Setting = Setting {
    range: HighLow,
    avg_period: 5,
    factor: 0.6,
};
const EQUAL: Setting = Setting {
    range: HighLow,
    avg_period: 5,
    factor: 0.05,
};

#[inline]
fn realbody<P: Price>(o: &[P], c: &[P], i: usize) -> P {
    (c[i] - o[i]).abs()
}
#[inline]
fn uppershadow<P: Price>(o: &[P], h: &[P], c: &[P], i: usize) -> P {
    h[i] - o[i].max(c[i])
}
#[inline]
fn lowershadow<P: Price>(o: &[P], l: &[P], c: &[P], i: usize) -> P {
    o[i].min(c[i]) - l[i]
}
/// `+1.0` white (close ≥ open), `-1.0` black.
#[inline]
fn color<P: Price>(o: &[P], c: &[P], i: usize) -> f64 {
    if c[i] >= o[i] {
        1.0
    } else {
        -1.0
    }
}

/// Real-body gap up between bar `i` and an earlier bar `j` (TA-Lib `TA_REALBODYGAPUP`):
/// the whole real body of `i` sits above that of `j`.
#[inline]
fn realbody_gap_up<P: Price>(o: &[P], c: &[P], i: usize, j: usize) -> bool {
    o[i].min(c[i]) > o[j].max(c[j])
}
/// Real-body gap down (TA-Lib `TA_REALBODYGAPDOWN`).
#[inline]
fn realbody_gap_down<P: Price>(o: &[P], c: &[P], i: usize, j: usize) -> bool {
    o[i].max(c[i]) < o[j].min(c[j])
}
/// Candle (high-low) gap up between bar `i` and an earlier bar `j` (TA-Lib
/// `TA_CANDLEGAPUP`): bar `i`'s low is above bar `j`'s high.
#[inline]
fn candle_gap_up<P: Price>(h: &[P], l: &[P], i: usize, j: usize) -> bool {
    l[i] > h[j]
}
/// Candle gap down (TA-Lib `TA_CANDLEGAPDOWN`).
#[inline]
fn candle_gap_down<P: Price>(h: &[P], l: &[P], i: usize, j: usize) -> bool {
    h[i] < l[j]
}

/// The divisor of a setting's average: `2` for the Shadows range (two shadows per bar),
/// else `1` (TA-Lib's `TA_CANDLERANGETYPE == Shadows ? 2.0 : 1.0`).
#[inline(always)]
fn divisor(s: Setting) -> f64 {
    if matches!(s.range, RangeType::Shadows) { 2.0 } else { 1.0 }
}

/// The range of type `range` at bar `i` (TA-Lib `TA_CANDLERANGE`): the real body, the
/// high − low span, or both shadows.
#[inline(always)]
fn range_at<P: Price>(range: RangeType, o: &[P], h: &[P], l: &[P], c: &[P], i: usize) -> P {
    match range {
        RangeType::RealBody => (c[i] - o[i]).abs(),
        RangeType::HighLow => h[i] - l[i],
        RangeType::Shadows => uppershadow(o, h, c, i) + lowershadow(o, l, c, i),
    }
}

/// The mean of the `range` over the `p`-bar window ending at every bar — exactly
/// [`kernels::sma`] of the ranges (NaN before the first full window), in one fused pass:
/// each range is formed as it enters and leaves, and the exact sum ([`Csum`]) is re-summed
/// only where it could not hold its sum, so no ranges array is materialized. A
/// non-finite range takes `sma`'s window-local careful path. Row 0 is at absolute
/// position `origin`. With `p == 0`, the range of the bar itself.
fn range_mean(range: RangeType, p: usize, o: &[f64], h: &[f64], l: &[f64], c: &[f64], origin: usize) -> Vec<f64> {
    match range {
        RangeType::RealBody => range_mean_for::<0>(p, o, h, l, c, origin),
        RangeType::HighLow => range_mean_for::<1>(p, o, h, l, c, origin),
        RangeType::Shadows => range_mean_for::<2>(p, o, h, l, c, origin),
    }
}

// Keep the geometry in the function's type, including the re-sum iterator.
// Capturing a local enum by reference lets the iterator call obscure its value
// from alias analysis, leaving a range dispatch in every sliding-window row.
#[inline(always)]
fn range_at_for<const R: u8>(o: &[f64], h: &[f64], l: &[f64], c: &[f64], i: usize) -> f64 {
    range_at(match R { 0 => RangeType::RealBody, 1 => RangeType::HighLow, _ => RangeType::Shadows }, o, h, l, c, i)
}

volas_core::fma_dispatch! {
fn range_mean_for[const R: u8]::[R](p: usize, o: &[f64], h: &[f64], l: &[f64], c: &[f64], origin: usize) -> Vec<f64> {
    let n = c.len();
    let r = |i: usize| range_at_for::<R>(o, h, l, c, i);
    if p == 0 {
        return (0..n).map(r).collect();
    }
    if p > n {
        return vec![f64::NAN; n];
    }
    let pf = p as f64;
    let mut out = Vec::with_capacity(n);
    out.resize(p - 1, f64::NAN);
    let mut sum = Csum::of((0..p).map(r));
    let mut clean = sum.value().is_finite();
    if clean {
        out.push(sum.mean(pf));
        // The first complete window has been written. Every subsequent row
        // both admits and retires a term and emits one average.
        for i in p..n {
            sum.add(range_at_for::<R>(o, h, l, c, i));
            sum.sub(range_at_for::<R>(o, h, l, c, i - p));
            if !sum.is_exact() {
                clean = sum.value().is_finite();
                if !clean {
                    break;
                }
                sum = Csum::of((i + 1 - p..=i).map(r));
            }
            out.push(sum.mean(pf));
        }
    }
    if clean && sum.value().is_finite() {
        return out;
    }
    let ranges: Vec<f64> = (0..n).map(r).collect();
    kernels::sma_internal(&ranges, p, origin)
}
}

/// A setting's average at bar `i` from its range's mean series `mean` ([`range_mean`]):
/// `factor · mean[i − 1] · inv_div` — the window of the `avg_period` bars before `i` —
/// or `factor · range(i) · inv_div` for a per-bar setting; NaN before the first window.
/// `inv_div` is `1 / divisor(s)` (`/ div`, 1 or 2, a power of two, is exactly that
/// product).
#[inline(always)]
fn setting_average<P: Price>(s: Setting, inv_div: f64, mean: &[P], i: usize) -> P {
    let at = if s.avg_period == 0 { Some(i) } else { i.checked_sub(1) };
    at.map_or(P::NAN, |j| mean[j] * s.factor * inv_div)
}

/// TA-Lib's `TA_CANDLEAVERAGE` of setting `s` at every bar (NaN before the first full
/// window): `factor · (Σ range over the prior `avg_period` bars [i − avg_period, i − 1])
/// / avg_period / div`, or `factor · range(i) / div` when `avg_period == 0`. Row 0 is at
/// absolute position `origin` (the frame's). The one definition of a candle average: the
/// sum slides like TA-Lib's running total (O(1) per bar), but it is the sliding mean every
/// moving average uses ([`kernels::sma`]: an exact sum, window-local — a non-finite range
/// reaches only the windows holding it) — so a bad candle never outlives the windows
/// holding it, and a recomputed window (the live refresh) gives the full computation's
/// bits. On near-tie bars this follows the exact arithmetic where TA-Lib's plain running
/// total has drifted.
fn candle_average_series<P: Price>(s: Setting, o: &[P], h: &[P], l: &[P], c: &[P], origin: usize) -> Vec<P> {
    let mut mean = P::range_mean(s.range, s.avg_period, o, h, l, c, origin);
    let inv_div = 1.0 / divisor(s);
    // In place, last bar first: bar `i` reads the mean at `i − 1` (or `i` itself).
    for i in (0..mean.len()).rev() {
        mean[i] = setting_average(s, inv_div, &mean, i);
    }
    mean
}

/// Read a candle average only after a sparse pattern's other conditions match.
/// The window's own exact sum has the same words as the sliding mean.
fn candle_average_at<P: Price>(s: Setting, o: &[P], h: &[P], l: &[P], c: &[P], i: usize) -> P {
    P::candle_mean(s, [o, h, l, c], i) * s.factor * (1.0 / divisor(s))
}

/// The averages of `settings` at every bar, as [`candle_average_series`] gives them, from
/// one mean series per distinct (range, period) — settings that differ only in their
/// factor share it — read at each bar without materializing a series per setting.
struct Averages<const K: usize, P> {
    means: Vec<Vec<P>>,
    which: [usize; K],
}

impl<const K: usize, P: Price> Averages<K, P> {
    fn new(settings: [Setting; K], o: &[P], h: &[P], l: &[P], c: &[P], origin: usize) -> Self {
        let mut keys: Vec<(RangeType, usize)> = Vec::with_capacity(K);
        let mut means = Vec::with_capacity(K);
        let which = settings.map(|s| {
            let key = (s.range, s.avg_period);
            keys.iter().position(|k| *k == key).unwrap_or_else(|| {
                keys.push(key);
                means.push(P::range_mean(s.range, s.avg_period, o, h, l, c, origin));
                keys.len() - 1
            })
        });
        Averages { means, which }
    }

    /// Prepare the fixed settings and mean slices once, outside the bar loop.
    #[inline(always)]
    fn views(&self, settings: [Setting; K]) -> AverageView<'_, K, P> {
        AverageView {
            settings,
            inv_div: settings.map(|s| 1.0 / divisor(s)),
            means: std::array::from_fn(|k| self.means[self.which[k]].as_slice()),
        }
    }
}

/// Borrowed means with their fixed scales and lags. Each bar borrows this record;
/// the array builder never copies settings or slice arrays for each lag.
struct AverageView<'a, const K: usize, P> {
    settings: [Setting; K],
    inv_div: [f64; K],
    means: [&'a [P]; K],
}

impl<const K: usize, P: Price> AverageView<'_, K, P> {
    /// Read one setting when a pattern reaches a price-dependent condition.
    #[inline(always)]
    fn get(&self, setting: usize, i: usize) -> P {
        setting_average(self.settings[setting], self.inv_div[setting], self.means[setting], i)
    }

    /// The averages at bar `i`, in the original multiplication order.
    #[inline(always)]
    fn at(&self, i: usize) -> [P; K] {
        std::array::from_fn(|k| self.get(k, i))
    }
}

/// Build a pattern column: NaN before `lookback`, then `f(i)` (0 / ±100 / ±80 / ±200)
/// per bar — and NaN while the bars a pattern reads, `[i − lookback, i]`, hold a missing
/// candle (any open / high / low / close that is not finite): a pattern has no value
/// over a bar it cannot see, and is exactly what clean data gives once that bar has
/// left its reach. The one builder every pattern goes through.
#[inline]
fn each_bar<P: Price>(
    lookback: usize,
    _o: &[P],
    _h: &[P],
    _l: &[P],
    c: &[P],
    mut f: impl FnMut(usize) -> f64,
) -> Vec<f64> {
    let n = c.len();
    let warm = lookback.min(n);
    // Single-write: NaN warm-up then one write per valid bar, no prefill memset
    // of the valid region. `build_f64` keeps it safe (debug poison + write-all assert).
    let out = crate::buf::build_f64(n, |out| {
        for slot in &mut out[..warm] {
            slot.write(f64::NAN);
        }
        #[allow(clippy::needless_range_loop)] // numeric kernel: index-loop kept for hot-path codegen stability
        for i in warm..n {
            out[i].write(f(i));
        }
    });
    out
}

/// Apply the input rule around a numerical candle kernel. Clean frame inputs
/// bypass this wrapper; unclassified/raw inputs use the one missing owner.
#[cold]
#[inline(never)]
fn admit_candles(mut out: Vec<f64>, o: &[f64], h: &[f64], l: &[f64], c: &[f64], lookback: usize) -> Vec<f64> {
    for x in [o, h, l, c] { missing::blank_windows(&mut out, x, lookback + 1); }
    out
}

/// [`each_bar`] for a pattern that reads the averages of `settings` at the bar itself:
/// `f(i, avgs)`, `avgs[k]` = the average of `settings[k]` at `i` ([`candle_average_series`]).
#[inline]
#[allow(clippy::too_many_arguments)] // the four prices, their origin, the settings, the reach, the test
fn each_bar_avg<const K: usize, P: Price>(
    settings: [Setting; K],
    lookback: usize,
    o: &[P],
    h: &[P],
    l: &[P],
    c: &[P],
    origin: usize,
    f: impl Fn(usize, &[P; K]) -> f64,
) -> Vec<f64> {
    let avg = Averages::new(settings, o, h, l, c, origin);
    let view = avg.views(settings);
    each_bar(lookback, o, h, l, c, |i| f(i, &view.at(i)))
}

/// [`each_bar_avg`] for a two-bar pattern: `f(i, cur, prev)` with the averages at `i`
/// and at `i − 1`.
#[inline]
#[allow(clippy::too_many_arguments)] // the four prices, their origin, the settings, the reach, the test
fn each_bar_avg2<const K: usize, P: Price>(
    settings: [Setting; K],
    lookback: usize,
    o: &[P],
    h: &[P],
    l: &[P],
    c: &[P],
    origin: usize,
    f: impl Fn(usize, &[P; K], &[P; K]) -> f64,
) -> Vec<f64> {
    let avg = Averages::new(settings, o, h, l, c, origin);
    let view = avg.views(settings);
    each_bar(lookback, o, h, l, c, |i| f(i, &view.at(i), &view.at(i - 1)))
}

/// [`each_bar_avg`] for a pattern that reads averages up to `L − 1` bars back:
/// `f(i, hist)`, `hist[lag][k]` = the average of `settings[k]` at `i − lag`.
#[inline]
#[allow(clippy::too_many_arguments)] // the four prices, their origin, the settings, the reach, the test
fn each_bar_avg_n<const K: usize, const L: usize, P: Price>(
    settings: [Setting; K],
    lookback: usize,
    o: &[P],
    h: &[P],
    l: &[P],
    c: &[P],
    origin: usize,
    f: impl Fn(usize, &[[P; K]; L]) -> f64,
) -> Vec<f64> {
    let avg = Averages::new(settings, o, h, l, c, origin);
    let view = avg.views(settings);
    each_bar(lookback, o, h, l, c, |i| f(i, &std::array::from_fn(|lag| view.at(i - lag))))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `CANDLE_PATTERNS` must stay in lock-step with `candle_pattern`: every listed
    /// name resolves (so the indicator count never lists a phantom pattern), and the
    /// list is duplicate-free. The reverse (every `candle_pattern` arm is listed) is
    /// guarded by the count being pinned in the test suite.
    #[test]
    fn candle_patterns_list_matches_registry() {
        for name in CANDLE_PATTERNS {
            assert!(candle_pattern(name).is_some(), "CANDLE_PATTERNS has a phantom {name:?}");
        }
        let mut sorted = CANDLE_PATTERNS.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), CANDLE_PATTERNS.len(), "CANDLE_PATTERNS has duplicates");
    }

    fn ohlc(n: usize) -> [Vec<f64>; 4] {
        let c: Vec<f64> = (0..n).map(|i| 100.0 + (i as f64 * 0.37).sin() * 3.0 + 0.1 * i as f64).collect();
        let o: Vec<f64> = c.iter().enumerate().map(|(i, x)| x + (i as f64 * 0.71).cos()).collect();
        let h = o.iter().zip(&c).enumerate().map(|(i, (a, b))| a.max(*b) + (i as f64 * 0.3).sin().abs()).collect();
        let l = o.iter().zip(&c).enumerate().map(|(i, (a, b))| a.min(*b) - (i as f64 * 0.2).cos().abs()).collect();
        [o, h, l, c]
    }

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| if x.is_nan() { u64::MAX } else { x.to_bits() }).collect()
    }

    #[test]
    fn sparse_near_averages_match_the_sliding_series() {
        let [o, h, l, c] = ohlc(60);
        for mut high in [h, vec![f64::MAX; 60]] {
            for i in [4, 21, 40] {
                high[i] = [f64::NAN, f64::INFINITY, -f64::MAX][i % 3];
            }
            let series = candle_average_series(NEAR, &o, &high, &l, &c, 17);
            let sparse = (NEAR.avg_period..c.len())
                .map(|i| candle_average_at(NEAR, &o, &high, &l, &c, i))
                .collect::<Vec<_>>();
            assert_eq!(bits(&sparse), bits(&series[NEAR.avg_period..]));
        }
    }

    /// Every setting's average is TA-Lib's: the mean range over the prior `avg_period`
    /// bars (to the exact sum's last bit), ÷2 for Shadows, the bar's own range for
    /// `avg_period == 0`; NaN before the first full window, nothing on a short series.
    /// And a recomputed tail (the live refresh: a slice keeps its rows' absolute
    /// positions) gives the full series' bits.
    #[test]
    fn the_average_series_is_the_window_mean_and_a_tail_recompute_matches_it() {
        for n in [3, 10, 11, 14, 60] {
            let [o, h, l, c] = ohlc(n);
            for s in [BODY_LONG, BODY_DOJI, SHADOW_SHORT, SHADOW_LONG, NEAR] {
                let r: Vec<f64> = (0..n).map(|i| range_at(s.range, &o, &h, &l, &c, i)).collect();
                let series = candle_average_series(s, &o, &h, &l, &c, 0);
                for (i, v) in series.iter().enumerate() {
                    if i < s.avg_period {
                        assert!(v.is_nan());
                        continue;
                    }
                    let base = if s.avg_period == 0 {
                        r[i]
                    } else {
                        r[i - s.avg_period..i].iter().sum::<f64>() / s.avg_period as f64
                    };
                    let want = s.factor * base / divisor(s);
                    assert!((v - want).abs() <= 1e-12 * want.abs(), "n {n} bar {i}: {v} vs {want}");
                }
                if n == 60 {
                    for start in [7, 13, 20] {
                        let tail = |x: &[f64]| x[start..].to_vec();
                        let part = candle_average_series(s, &tail(&o), &tail(&h), &tail(&l), &tail(&c), start);
                        let settled = start + 2 * s.avg_period.max(1) + 1;
                        assert_eq!(bits(&part[settled - start..]), bits(&series[settled..]), "start {start}");
                    }
                }
            }
        }
    }

    /// A missing or infinite candle makes a pattern NaN on exactly the bars whose reach
    /// holds it, the bars before are untouched, and once it has left every bar is what
    /// clean data gives — an average never
    /// carries it further. Every builder shape.
    #[test]
    fn a_missing_candle_reaches_only_the_bars_that_read_it() {
        let [o, h, l, c] = ohlc(80);
        let run = |o: &[f64], h: &[f64], l: &[f64], c: &[f64]| {
            [
                admit_candles(each_bar_avg([BODY_DOJI], 10, o, h, l, c, 0, |i, a| realbody(o, c, i) - a[0]), o, h, l, c, 10),
                admit_candles(each_bar_avg2([BODY_LONG, SHADOW_SHORT], 11, o, h, l, c, 0, |_, a, b| a[0] + b[1]), o, h, l, c, 11),
                admit_candles(each_bar_avg_n::<2, 3, _>([NEAR, SHADOW_LONG], 12, o, h, l, c, 0, |_, x| x[2][0] + x[1][1]), o, h, l, c, 12),
                admit_candles(each_bar(5, o, h, l, c, |i| c[i] - o[i - 5]), o, h, l, c, 5),
            ]
        };
        let clean = run(&o, &h, &l, &c);
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for col in 0..4 {
                let mut x = [o.clone(), h.clone(), l.clone(), c.clone()];
                x[col][30] = bad;
                let got = run(&x[0], &x[1], &x[2], &x[3]);
                for ((g, cl), lb) in got.iter().zip(&clean).zip([10, 11, 12, 5]) {
                    for i in 0..80 {
                        if (30..=30 + lb).contains(&i) {
                            assert!(g[i].is_nan(), "bar {i} reads the bad candle");
                        } else if i < 30 || i > 30 + lb + 20 {
                            assert_eq!(bits(&g[i..=i]), bits(&cl[i..=i]), "bar {i}");
                        }
                    }
                }
            }
        }
    }
}
