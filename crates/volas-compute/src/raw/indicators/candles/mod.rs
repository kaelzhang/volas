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
// Each average depends only on the prices in its own window. A NaN candle affects
// the bars that read it, and the column entry point classifies missing bars before
// the numerical pattern runs.

// Each pattern's warm-up is `max()` over the avg_periods of the settings it uses,
// expressing "the longest required lookback". That one constant currently dominates
// is incidental — keep the `max` so a future settings change stays correct.
#![allow(clippy::unnecessary_min_or_max)]

use volas_core::materialization::AdmittedWorkspace;
#[cfg(test)]
use volas_core::missing::{INPUT_MAGNITUDE_FLOOR, INPUT_MAGNITUDE_LIMIT, InputFact};

mod precision;
use precision::Price;
use volas_numeric::wide::Wide;
mod multi_bar;
mod one_bar;
mod three_bar;
mod two_bar;
use multi_bar::*;
use one_bar::*;
use three_bar::*;
use two_bar::*;

type Bars<'a, P> = [&'a [P]; 4];
type CandleEval<'a, P> =
    dyn Fn(Bars<'_, P>, usize, Vec<f64>, &mut CandleMem<'_>) -> volas_core::Result<Vec<f64>> + 'a;

const SUM_LIMIT: f64 = f64::MAX * volas_numeric::algebra::fit(40);
const PRICE_FLOOR: f64 = f64::from_bits((1023 - 950) << 52);

pub(super) struct CandleMem<'a> {
    workspace: Option<&'a AdmittedWorkspace>,
    live: u128,
}

impl<'a> CandleMem<'a> {
    fn new(workspace: Option<&'a AdmittedWorkspace>, live: u128) -> Self {
        Self { workspace, live }
    }

    fn alloc<T>(&mut self, len: usize) -> volas_core::Result<Vec<T>> {
        let buf = match self.workspace {
            Some(workspace) => workspace.alloc_vec(len, self.live)?,
            None => volas_core::reserve_rows(len, "candle indicator scratch")?,
        };
        self.live = self.live.saturating_add(buf.capacity() as u128 * size_of::<T>() as u128);
        Ok(buf)
    }

    fn release(&mut self, bytes: u128) {
        self.live = self.live.saturating_sub(bytes);
    }

    fn with_resident(&self) -> Option<AdmittedWorkspace> {
        self.workspace.map(|workspace| workspace.with_resident(self.live))
    }
}

fn reserve_output(n: usize, workspace: Option<&AdmittedWorkspace>, live: u128) -> volas_core::Result<Vec<f64>> {
    match workspace {
        Some(workspace) => workspace.alloc_vec(n, live),
        None => volas_core::reserve_rows(n, "candle indicator output"),
    }
}

#[inline]
fn detect<const CLEAN: bool>(
    bars: Bars<'_, f64>,
    reach: usize,
    origin: usize,
    penetration: f64,
    workspace: Option<&AdmittedWorkspace>,
    plain: impl Fn(Bars<'_, f64>, usize, Vec<f64>, &mut CandleMem<'_>) -> volas_core::Result<Vec<f64>>,
    wide: impl Fn(Bars<'_, Wide>, usize, Vec<f64>, &mut CandleMem<'_>) -> volas_core::Result<Vec<f64>>,
) -> volas_core::Result<Vec<f64>> {
    if !crate::missing::same_len(&bars) { return Ok(Vec::new()); }
    let factor = if penetration.is_finite() { penetration.abs().max(1.0) } else { 1.0 };
    let low_factor = if penetration == 0.0 || !penetration.is_finite() { 1.0 } else { penetration.abs().min(1.0) };
    let mut out = check_range(bars, reach, origin, PRICE_FLOOR / low_factor..=SUM_LIMIT / factor, workspace, &plain, &wide)?;
    if !CLEAN {
        let [o, h, l, c] = bars;
        out = admit_candles(out, o, h, l, c, reach);
    }
    Ok(out)
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn check_range(
    bars: Bars<'_, f64>,
    reach: usize,
    origin: usize,
    band: std::ops::RangeInclusive<f64>,
    workspace: Option<&AdmittedWorkspace>,
    plain: &CandleEval<'_, f64>,
    wide: &CandleEval<'_, Wide>,
) -> volas_core::Result<Vec<f64>> {
    let n = bars[3].len();
    if origin.checked_add(n).is_none() {
        let reserved = reserve_output(n, workspace, 0)?;
        return Ok(crate::buf::OutBuf::from_reserved(reserved, n, n).finish());
    }
    let mut risks = (0..n).filter(|&i| bars.iter().any(|x| {
        let price = x[i].abs();
        price != 0.0 && price.is_finite() && !band.contains(&price)
    })).peekable();
    if n <= reach || risks.peek().is_none() {
        let mut mem = CandleMem::new(workspace, 0);
        let reserved = mem.alloc::<f64>(n)?;
        return plain(bars, origin, reserved, &mut mem);
    }
    let mut out = reserve_output(n, workspace, 0)?;
    out.resize(reach, f64::NAN);
    let out_live = out.capacity() as u128 * size_of::<f64>() as u128;
    let mut next = reach;
    let slice = |start, end| bars.map(|x| &x[start..end]);
    while let Some(first) = risks.next() {
        let start = first.max(reach);
        let mut end = (first + reach + 1).min(n);
        while let Some(&row) = risks.peek().filter(|&&row| row <= end) {
            risks.next();
            end = (row + reach + 1).min(n);
        }
        if next < start {
            let start_of_slice = next - reach;
            let mut mem = CandleMem::new(workspace, out_live);
            let reserved = mem.alloc::<f64>(start - start_of_slice)?;
            let ordinary = plain(slice(start_of_slice, start), origin + start_of_slice, reserved, &mut mem)?;
            out.extend_from_slice(&ordinary[reach..]);
        }
        let start_of_slice = start - reach;
        let slice_len = end - start_of_slice;
        let mut mem = CandleMem::new(workspace, out_live);
        let raw_slices = slice(start_of_slice, end);
        let mut extended = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for (dst, src) in extended.iter_mut().zip(raw_slices) {
            let mut buf = mem.alloc::<Wide>(slice_len)?;
            buf.extend(src.iter().copied().map(Wide::of));
            *dst = buf;
        }
        let reserved = mem.alloc::<f64>(slice_len)?;
        let recovered = wide(extended.each_ref().map(Vec::as_slice), origin + start_of_slice, reserved, &mut mem)?;
        out.extend_from_slice(&recovered[reach..]);
        next = end;
    }
    if next < n {
        let start_of_slice = next - reach;
        let mut mem = CandleMem::new(workspace, out_live);
        let reserved = mem.alloc::<f64>(n - start_of_slice)?;
        let tail = plain(slice(start_of_slice, n), origin + start_of_slice, reserved, &mut mem)?;
        out.extend_from_slice(&tail[reach..]);
    }
    Ok(out)
}

macro_rules! candle_entry {
    ($entry:ident, $kernel:ident, $reach:literal) => {
        #[doc = concat!("Recognize `", stringify!($entry), "` from OHLC prices.")]
        pub(crate) fn $entry(
            o: &[f64], h: &[f64], l: &[f64], c: &[f64], origin: usize, workspace: &AdmittedWorkspace,
        ) -> volas_core::Result<Vec<f64>> {
            candle_entry!(@plain false, $kernel, $reach, o, h, l, c, origin, Some(workspace))
        }
    };
    ($entry:ident, $kernel:ident, $reach:literal, $default:literal) => {
        #[doc = concat!("Recognize `", stringify!($entry), "` from OHLC prices and a penetration ratio.")]
        pub(crate) fn $entry(
            o: &[f64], h: &[f64], l: &[f64], c: &[f64], pen: f64, origin: usize, workspace: &AdmittedWorkspace,
        ) -> volas_core::Result<Vec<f64>> {
            candle_entry!(@pen false, $kernel, $reach, o, h, l, c, pen, origin, Some(workspace))
        }
    };
    (@plain $clean:literal, $kernel:ident, $reach:literal, $o:ident, $h:ident, $l:ident, $c:ident, $origin:ident, $workspace:expr) => {
        detect::<$clean>(
            [$o, $h, $l, $c], $reach, $origin, 1.0, $workspace,
            |[o, h, l, c], origin, reserved, mem| $kernel(o, h, l, c, origin, reserved, mem),
            |[o, h, l, c], origin, reserved, mem| $kernel(o, h, l, c, origin, reserved, mem),
        )
    };
    (@pen $clean:literal, $kernel:ident, $reach:literal, $o:ident, $h:ident, $l:ident, $c:ident, $pen:ident, $origin:ident, $workspace:expr) => {
        detect::<$clean>(
            [$o, $h, $l, $c], $reach, $origin, $pen, $workspace,
            |[o, h, l, c], origin, reserved, mem| $kernel(o, h, l, c, $pen, origin, reserved, mem),
            |[o, h, l, c], origin, reserved, mem| $kernel(o, h, l, c, $pen, origin, reserved, mem),
        )
    };
}

#[allow(unused_macros)]
macro_rules! candle_resolve {
    ($fact:ident, $entry:ident, $kernel:ident, $reach:literal) => {{
        fn plain(o: &[f64], h: &[f64], l: &[f64], c: &[f64], origin: usize) -> Vec<f64> {
            candle_entry!(@plain false, $kernel, $reach, o, h, l, c, origin, None).expect("candle test allocation")
        }
        fn finite(o: &[f64], h: &[f64], l: &[f64], c: &[f64], origin: usize) -> Vec<f64> {
            candle_entry!(@plain true, $kernel, $reach, o, h, l, c, origin, None).expect("candle test allocation")
        }
        fn bounded(o: &[f64], h: &[f64], l: &[f64], c: &[f64], origin: usize) -> Vec<f64> {
            if !crate::missing::same_len(&[o, h, l, c]) { return Vec::new(); }
            if origin.checked_add(c.len()).is_none() { return vec![f64::NAN; c.len()]; }
            let mut mem = CandleMem::new(None, 0);
            let reserved = mem.alloc::<f64>(c.len()).expect("candle test allocation");
            $kernel(o, h, l, c, origin, reserved, &mut mem).expect("candle test allocation")
        }
        CandlePattern::Plain(match $fact {
            Some(InputFact::WithinBand) => bounded,
            Some(InputFact::Bounded | InputFact::Finite) => finite,
            _ => plain,
        })
    }};
    ($fact:ident, $entry:ident, $kernel:ident, $reach:literal, $default:literal) => {{
        fn plain(o: &[f64], h: &[f64], l: &[f64], c: &[f64], pen: f64, origin: usize) -> Vec<f64> {
            candle_entry!(@pen false, $kernel, $reach, o, h, l, c, pen, origin, None).expect("candle test allocation")
        }
        fn finite(o: &[f64], h: &[f64], l: &[f64], c: &[f64], pen: f64, origin: usize) -> Vec<f64> {
            candle_entry!(@pen true, $kernel, $reach, o, h, l, c, pen, origin, None).expect("candle test allocation")
        }
        fn bounded(o: &[f64], h: &[f64], l: &[f64], c: &[f64], pen: f64, origin: usize) -> Vec<f64> {
            if !crate::missing::same_len(&[o, h, l, c]) { return Vec::new(); }
            if origin.checked_add(c.len()).is_none() { return vec![f64::NAN; c.len()]; }
            if pen == 0.0 || (INPUT_MAGNITUDE_FLOOR..=INPUT_MAGNITUDE_LIMIT).contains(&pen.abs()) {
                let mut mem = CandleMem::new(None, 0);
                let reserved = mem.alloc::<f64>(c.len()).expect("candle test allocation");
                $kernel(o, h, l, c, pen, origin, reserved, &mut mem).expect("candle test allocation")
            } else {
                finite(o, h, l, c, pen, origin)
            }
        }
        CandlePattern::Penetration {
            f: match $fact {
                Some(InputFact::WithinBand) => bounded,
                Some(InputFact::Bounded | InputFact::Finite) => finite,
                _ => plain,
            },
            default: $default,
        }
    }};
}

macro_rules! candle_registry {
    ($($name:literal => $entry:ident, $kernel:ident, $reach:literal $(, $default:literal)?;)*) => {
        $(candle_entry!($entry, $kernel, $reach $(, $default)?);)*

        /// Resolve a recognizer and its lookback using the recorded OHLC input fact.
        /// A supplied fact must apply to all four price slices given to the recognizer.
        #[cfg(test)]
        pub fn candle_pattern_with_input_fact(name: &str, fact: Option<InputFact>) -> Option<(CandlePattern, usize)> {
            match name {
                $($name => Some((candle_resolve!(fact, $entry, $kernel, $reach $(, $default)?), $reach)),)*
                _ => None,
            }
        }
    };
}

candle_registry! {
    "doji" => cdl_doji, cdl_doji_raw, 10;
    "marubozu" => cdl_marubozu, cdl_marubozu_raw, 10;
    "closingmarubozu" => cdl_closingmarubozu, cdl_closingmarubozu_raw, 10;
    "longline" => cdl_longline, cdl_longline_raw, 10;
    "shortline" => cdl_shortline, cdl_shortline_raw, 10;
    "highwave" => cdl_highwave, cdl_highwave_raw, 10;
    "spinningtop" => cdl_spinningtop, cdl_spinningtop_raw, 10;
    "dragonflydoji" => cdl_dragonflydoji, cdl_dragonflydoji_raw, 10;
    "gravestonedoji" => cdl_gravestonedoji, cdl_gravestonedoji_raw, 10;
    "longleggeddoji" => cdl_longleggeddoji, cdl_longleggeddoji_raw, 10;
    "rickshawman" => cdl_rickshawman, cdl_rickshawman_raw, 10;
    "belthold" => cdl_belthold, cdl_belthold_raw, 10;
    "hammer" => cdl_hammer, cdl_hammer_raw, 11;
    "hangingman" => cdl_hangingman, cdl_hangingman_raw, 11;
    "invertedhammer" => cdl_invertedhammer, cdl_invertedhammer_raw, 11;
    "shootingstar" => cdl_shootingstar, cdl_shootingstar_raw, 11;
    "takuri" => cdl_takuri, cdl_takuri_raw, 10;
    "engulfing" => cdl_engulfing, cdl_engulfing_raw, 2;
    "harami" => cdl_harami, cdl_harami_raw, 11;
    "haramicross" => cdl_haramicross, cdl_haramicross_raw, 11;
    "piercing" => cdl_piercing, cdl_piercing_raw, 11;
    "darkcloudcover" => cdl_darkcloudcover, cdl_darkcloudcover_raw, 11, 0.5;
    "dojistar" => cdl_dojistar, cdl_dojistar_raw, 11;
    "homingpigeon" => cdl_homingpigeon, cdl_homingpigeon_raw, 11;
    "matchinglow" => cdl_matchinglow, cdl_matchinglow_raw, 6;
    "inneck" => cdl_inneck, cdl_inneck_raw, 11;
    "onneck" => cdl_onneck, cdl_onneck_raw, 11;
    "thrusting" => cdl_thrusting, cdl_thrusting_raw, 11;
    "kicking" => cdl_kicking, cdl_kicking_raw, 11;
    "kickingbylength" => cdl_kickingbylength, cdl_kickingbylength_raw, 11;
    "separatinglines" => cdl_separatinglines, cdl_separatinglines_raw, 11;
    "counterattack" => cdl_counterattack, cdl_counterattack_raw, 11;
    "morningstar" => cdl_morningstar, cdl_morningstar_raw, 12, 0.3;
    "eveningstar" => cdl_eveningstar, cdl_eveningstar_raw, 12, 0.3;
    "3inside" => cdl_3inside, cdl_3inside_raw, 12;
    "3outside" => cdl_3outside, cdl_3outside_raw, 3;
    "3whitesoldiers" => cdl_3whitesoldiers, cdl_3whitesoldiers_raw, 12;
    "3blackcrows" => cdl_3blackcrows, cdl_3blackcrows_raw, 13;
    "morningdojistar" => cdl_morningdojistar, cdl_morningdojistar_raw, 12, 0.3;
    "eveningdojistar" => cdl_eveningdojistar, cdl_eveningdojistar_raw, 12, 0.3;
    "abandonedbaby" => cdl_abandonedbaby, cdl_abandonedbaby_raw, 12, 0.3;
    "2crows" => cdl_2crows, cdl_2crows_raw, 12;
    "upsidegap2crows" => cdl_upsidegap2crows, cdl_upsidegap2crows_raw, 12;
    "advanceblock" => cdl_advanceblock, cdl_advanceblock_raw, 12;
    "stalledpattern" => cdl_stalledpattern, cdl_stalledpattern_raw, 12;
    "identical3crows" => cdl_identical3crows, cdl_identical3crows_raw, 12;
    "sticksandwich" => cdl_sticksandwich, cdl_sticksandwich_raw, 7;
    "tristar" => cdl_tristar, cdl_tristar_raw, 12;
    "unique3river" => cdl_unique3river, cdl_unique3river_raw, 12;
    "gapsidesidewhite" => cdl_gapsidesidewhite, cdl_gapsidesidewhite_raw, 7;
    "tasukigap" => cdl_tasukigap, cdl_tasukigap_raw, 7;
    "3starsinsouth" => cdl_3starsinsouth, cdl_3starsinsouth_raw, 12;
    "3linestrike" => cdl_3linestrike, cdl_3linestrike_raw, 8;
    "breakaway" => cdl_breakaway, cdl_breakaway_raw, 14;
    "ladderbottom" => cdl_ladderbottom, cdl_ladderbottom_raw, 14;
    "concealbabyswall" => cdl_concealbabyswall, cdl_concealbabyswall_raw, 13;
    "mathold" => cdl_mathold, cdl_mathold_raw, 14, 0.5;
    "risefall3methods" => cdl_risefall3methods, cdl_risefall3methods_raw, 14;
    "xsidegap3methods" => cdl_xsidegap3methods, cdl_xsidegap3methods_raw, 2;
    "hikkake" => cdl_hikkake, cdl_hikkake_raw, 5;
    "hikkakemod" => cdl_hikkakemod, cdl_hikkakemod_raw, 10;
}

use volas_numeric::exact::Csum;
use crate::missing;
use crate::raw::kernels;

/// An OHLC candle recogniser: `(open, high, low, close) -> signal`.
#[cfg(test)]
type PlainFn = fn(&[f64], &[f64], &[f64], &[f64], usize) -> Vec<f64>;
/// An OHLC recogniser that also takes TA-Lib's `penetration` ratio.
#[cfg(test)]
type PenetrationFn = fn(&[f64], &[f64], &[f64], &[f64], f64, usize) -> Vec<f64>;

/// A candlestick-pattern recogniser. Most take only `(open, high, low, close)`; a few
/// also take TA-Lib's `penetration` ratio (with a pattern-specific default).
#[cfg(test)]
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
#[cfg(test)]
pub fn candle_pattern(name: &str) -> Option<(CandlePattern, usize)> {
    candle_pattern_with_input_fact(name, None)
}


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
#[allow(clippy::too_many_arguments)]
fn range_mean(
    range: RangeType, p: usize, o: &[f64], h: &[f64], l: &[f64], c: &[f64], origin: usize,
    mem: &mut CandleMem<'_>,
) -> volas_core::Result<Vec<f64>> {
    match range {
        RangeType::RealBody => range_mean_for::<0>(p, o, h, l, c, origin, mem),
        RangeType::HighLow => range_mean_for::<1>(p, o, h, l, c, origin, mem),
        RangeType::Shadows => range_mean_for::<2>(p, o, h, l, c, origin, mem),
    }
}

// Keep the geometry in the function's type, including the re-sum iterator.
// Capturing a local enum by reference lets the iterator call obscure its value
// from alias analysis, leaving a range dispatch in every sliding-window row.
#[inline(always)]
fn range_at_for<const R: u8>(o: &[f64], h: &[f64], l: &[f64], c: &[f64], i: usize) -> f64 {
    range_at(match R { 0 => RangeType::RealBody, 1 => RangeType::HighLow, _ => RangeType::Shadows }, o, h, l, c, i)
}

volas_numeric::fma_dispatch! {
#[allow(clippy::too_many_arguments)]
fn range_mean_for[const R: u8]::[R](
    p: usize, o: &[f64], h: &[f64], l: &[f64], c: &[f64], origin: usize, mem: &mut CandleMem<'_>,
) -> volas_core::Result<Vec<f64>> {
    let n = c.len();
    let r = |i: usize| range_at_for::<R>(o, h, l, c, i);
    if p == 0 {
        let mut out = mem.alloc::<f64>(n)?;
        out.extend((0..n).map(r));
        return Ok(out);
    }
    if p > n {
        let mut out = mem.alloc::<f64>(n)?;
        out.resize(n, f64::NAN);
        return Ok(out);
    }
    let pf = p as f64;
    let mut out = mem.alloc::<f64>(n)?;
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
        return Ok(out);
    }
    let out_bytes = out.capacity() as u128 * size_of::<f64>() as u128;
    drop(out);
    mem.release(out_bytes);
    let mut ranges = mem.alloc::<f64>(n)?;
    ranges.extend((0..n).map(r));
    let sma = crate::pass::ValueSink::run(mem.with_resident(), |sink| {
        Ok(kernels::sma_internal_pass(&ranges, p, origin, sink))
    })?;
    let ranges_bytes = ranges.capacity() as u128 * size_of::<f64>() as u128;
    drop(ranges);
    mem.release(ranges_bytes);
    mem.live = mem.live.saturating_add(sma.capacity() as u128 * size_of::<f64>() as u128);
    Ok(sma)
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
#[allow(clippy::too_many_arguments)]
fn candle_average_series<P: Price>(
    s: Setting, o: &[P], h: &[P], l: &[P], c: &[P], origin: usize, mem: &mut CandleMem<'_>,
) -> volas_core::Result<Vec<P>> {
    let mut mean = P::range_mean(s.range, s.avg_period, o, h, l, c, origin, mem)?;
    let inv_div = 1.0 / divisor(s);
    // In place, last bar first: bar `i` reads the mean at `i − 1` (or `i` itself).
    for i in (0..mean.len()).rev() {
        mean[i] = setting_average(s, inv_div, &mean, i);
    }
    Ok(mean)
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
    #[allow(clippy::too_many_arguments)]
    fn new(
        settings: [Setting; K], o: &[P], h: &[P], l: &[P], c: &[P], origin: usize,
        mem: &mut CandleMem<'_>,
    ) -> volas_core::Result<Self> {
        let mut keys: Vec<(RangeType, usize)> = Vec::with_capacity(K);
        let mut means = Vec::with_capacity(K);
        let mut which = [0; K];
        for (slot, s) in which.iter_mut().zip(settings) {
            let key = (s.range, s.avg_period);
            *slot = match keys.iter().position(|k| *k == key) {
                Some(idx) => idx,
                None => {
                    keys.push(key);
                    means.push(P::range_mean(s.range, s.avg_period, o, h, l, c, origin, mem)?);
                    keys.len() - 1
                }
            };
        }
        Ok(Averages { means, which })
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
/// candle (any open / high / low / close that is NaN): a pattern has no value
/// over a bar it cannot see, and is exactly what clean data gives once that bar has
/// left its reach. The one builder every pattern goes through.
#[inline]
fn each_bar<P: Price>(
    lookback: usize,
    _o: &[P],
    _h: &[P],
    _l: &[P],
    c: &[P],
    reserved: Vec<f64>,
    mut f: impl FnMut(usize) -> f64,
) -> Vec<f64> {
    let n = c.len();
    let warm = lookback.min(n);
    let mut out = crate::buf::OutBuf::from_reserved(reserved, n, warm);
    for (offset, slot) in out.writable(warm..n).iter_mut().enumerate() {
        slot.write(f(warm + offset));
    }
    out.finish()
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
    reserved: Vec<f64>,
    mem: &mut CandleMem<'_>,
    f: impl Fn(usize, &[P; K]) -> f64,
) -> volas_core::Result<Vec<f64>> {
    let avg = Averages::new(settings, o, h, l, c, origin, mem)?;
    let view = avg.views(settings);
    Ok(each_bar(lookback, o, h, l, c, reserved, |i| f(i, &view.at(i))))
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
    reserved: Vec<f64>,
    mem: &mut CandleMem<'_>,
    f: impl Fn(usize, &[P; K], &[P; K]) -> f64,
) -> volas_core::Result<Vec<f64>> {
    let avg = Averages::new(settings, o, h, l, c, origin, mem)?;
    let view = avg.views(settings);
    Ok(each_bar(lookback, o, h, l, c, reserved, |i| f(i, &view.at(i), &view.at(i - 1))))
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
    reserved: Vec<f64>,
    mem: &mut CandleMem<'_>,
    f: impl Fn(usize, &[[P; K]; L]) -> f64,
) -> volas_core::Result<Vec<f64>> {
    let avg = Averages::new(settings, o, h, l, c, origin, mem)?;
    let view = avg.views(settings);
    Ok(each_bar(lookback, o, h, l, c, reserved, |i| f(i, &std::array::from_fn(|lag| view.at(i - lag)))))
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
            let mut mem = CandleMem::new(None, 0);
            let series = candle_average_series(NEAR, &o, &high, &l, &c, 17, &mut mem).unwrap();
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
                let mut mem = CandleMem::new(None, 0);
                let series = candle_average_series(s, &o, &h, &l, &c, 0, &mut mem).unwrap();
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
                        let mut mem = CandleMem::new(None, 0);
                        let part = candle_average_series(s, &tail(&o), &tail(&h), &tail(&l), &tail(&c), start, &mut mem).unwrap();
                        let settled = start + 2 * s.avg_period.max(1) + 1;
                        assert_eq!(bits(&part[settled - start..]), bits(&series[settled..]), "start {start}");
                    }
                }
            }
        }
    }

    /// A NaN candle makes a pattern NaN on exactly the bars whose reach
    /// holds it, the bars before are untouched, and once it has left every bar is what
    /// clean data gives — an average never
    /// carries it further. Every builder shape.
    #[test]
    fn a_missing_candle_reaches_only_the_bars_that_read_it() {
        let [o, h, l, c] = ohlc(80);
        let run = |o: &[f64], h: &[f64], l: &[f64], c: &[f64]| {
            let mut mem = CandleMem::new(None, 0);
            [
                admit_candles(each_bar_avg([BODY_DOJI], 10, o, h, l, c, 0, Vec::with_capacity(c.len()), &mut mem, |i, a| realbody(o, c, i) - a[0]).unwrap(), o, h, l, c, 10),
                admit_candles(each_bar_avg2([BODY_LONG, SHADOW_SHORT], 11, o, h, l, c, 0, Vec::with_capacity(c.len()), &mut mem, |_, a, b| a[0] + b[1]).unwrap(), o, h, l, c, 11),
                admit_candles(each_bar_avg_n::<2, 3, _>([NEAR, SHADOW_LONG], 12, o, h, l, c, 0, Vec::with_capacity(c.len()), &mut mem, |_, x| x[2][0] + x[1][1]).unwrap(), o, h, l, c, 12),
                admit_candles(each_bar(5, o, h, l, c, Vec::with_capacity(c.len()), |i| c[i] - o[i - 5]), o, h, l, c, 5),
            ]
        };
        let clean = run(&o, &h, &l, &c);
        for col in 0..4 {
            let mut x = [o.clone(), h.clone(), l.clone(), c.clone()];
            x[col][30] = f64::NAN;
            let got = run(&x[0], &x[1], &x[2], &x[3]);
            for ((g, cl), lb) in got.iter().zip(&clean).zip([10, 11, 12, 5]) {
                for i in 0..80 {
                    if (30..=30 + lb).contains(&i) {
                        assert!(g[i].is_nan(), "bar {i} reads the NaN candle");
                    } else if i < 30 || i > 30 + lb + 20 {
                        assert_eq!(bits(&g[i..=i]), bits(&cl[i..=i]), "bar {i}");
                    }
                }
            }
        }
    }
}
