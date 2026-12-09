//! Dispatch and missing-candle admission for the shared candle geometry kernels.
use super::*;
use volas_core::missing::{INPUT_MAGNITUDE_FLOOR, INPUT_MAGNITUDE_LIMIT};

type Bars<'a, P> = [&'a [P]; 4];

/// Each arithmetic pattern uses at most ten terms of up to four prices in
/// a window sum, or at most four prices in a threshold expression. Reserve
/// headroom for the window sum and any user-supplied penetration.
const SUM_LIMIT: f64 = f64::MAX * volas_numeric::algebra::fit(40);
// Reserve room below an input for cancellation, window means and factors.
const PRICE_FLOOR: f64 = f64::from_bits((1023 - 950) << 52);

#[inline]
fn detect<const CLEAN: bool>(
    bars: Bars<'_, f64>,
    reach: usize,
    origin: usize,
    penetration: f64,
    plain: impl Fn(Bars<'_, f64>, usize) -> Vec<f64>,
    wide: impl Fn(Bars<'_, Wide>, usize) -> Vec<f64>,
) -> Vec<f64> {
    if !crate::missing::same_len(&bars) { return Vec::new(); }
    let factor = if penetration.is_finite() { penetration.abs().max(1.0) } else { 1.0 };
    let low_factor = if penetration == 0.0 || !penetration.is_finite() { 1.0 } else { penetration.abs().min(1.0) };
    let mut out = check_range(bars, reach, origin, PRICE_FLOOR / low_factor..=SUM_LIMIT / factor, &plain, &wide);
    if !CLEAN {
        let [o, h, l, c] = bars;
        out = admit_candles(out, o, h, l, c, reach);
    }
    out
}

/// Only windows exposed to extreme finite prices use the extended exponent.
/// Overlap each recomputed segment by the pattern's full reach, which includes
/// all three possible confirmation steps for modified Hikkake.
#[cold]
#[inline(never)]
fn check_range(
    bars: Bars<'_, f64>,
    reach: usize,
    origin: usize,
    band: std::ops::RangeInclusive<f64>,
    plain: &dyn Fn(Bars<'_, f64>, usize) -> Vec<f64>,
    wide: &dyn Fn(Bars<'_, Wide>, usize) -> Vec<f64>,
) -> Vec<f64> {
    let n = bars[3].len();
    if origin.checked_add(n).is_none() { return vec![f64::NAN; n]; }
    let mut risks = (0..n).filter(|&i| bars.iter().any(|x| {
        let price = x[i].abs();
        price != 0.0 && price.is_finite() && !band.contains(&price)
    })).peekable();
    if n <= reach || risks.peek().is_none() {
        return plain(bars, origin);
    }
    let mut out = Vec::with_capacity(n);
    out.resize(reach, f64::NAN);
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
            let ordinary = plain(slice(start_of_slice, start), origin + start_of_slice);
            out.extend_from_slice(&ordinary[reach..]);
        }
        let start_of_slice = start - reach;
        let extended = slice(start_of_slice, end)
            .map(|x| x.iter().copied().map(Wide::of).collect::<Vec<_>>());
        let recovered = wide(extended.each_ref().map(Vec::as_slice), origin + start_of_slice);
        out.extend_from_slice(&recovered[reach..]);
        next = end;
    }
    if next < n {
        let start_of_slice = next - reach;
        let tail = plain(slice(start_of_slice, n), origin + start_of_slice);
        out.extend_from_slice(&tail[reach..]);
    }
    out
}

// Specify a pattern once. Keep the admitted native function pointer for a
// recorded range proof and use the same kernel for direct Rust callers.
macro_rules! candle_entry {
    ($entry:ident, $kernel:ident, $reach:literal) => {
        #[doc = concat!("Recognize `", stringify!($entry), "` from OHLC prices.")]
        pub fn $entry(o: &[f64], h: &[f64], l: &[f64], c: &[f64], origin: usize) -> Vec<f64> {
            candle_entry!(@plain false, $kernel, $reach, o, h, l, c, origin)
        }
    };
    ($entry:ident, $kernel:ident, $reach:literal, $default:literal) => {
        #[doc = concat!("Recognize `", stringify!($entry), "` from OHLC prices and a penetration ratio.")]
        pub fn $entry(o: &[f64], h: &[f64], l: &[f64], c: &[f64], pen: f64, origin: usize) -> Vec<f64> {
            candle_entry!(@pen false, $kernel, $reach, o, h, l, c, pen, origin)
        }
    };
    (@plain $clean:literal, $kernel:ident, $reach:literal, $o:ident, $h:ident, $l:ident, $c:ident, $origin:ident) => {
        detect::<$clean>(
            [$o, $h, $l, $c], $reach, $origin, 1.0,
            |[o, h, l, c], origin| $kernel(o, h, l, c, origin),
            |[o, h, l, c], origin| $kernel(o, h, l, c, origin),
        )
    };
    (@pen $clean:literal, $kernel:ident, $reach:literal, $o:ident, $h:ident, $l:ident, $c:ident, $pen:ident, $origin:ident) => {
        detect::<$clean>(
            [$o, $h, $l, $c], $reach, $origin, $pen,
            |[o, h, l, c], origin| $kernel(o, h, l, c, $pen, origin),
            |[o, h, l, c], origin| $kernel(o, h, l, c, $pen, origin),
        )
    };
}

macro_rules! candle_resolve {
    ($fact:ident, $entry:ident, $kernel:ident, $reach:literal) => {{
        fn finite(o: &[f64], h: &[f64], l: &[f64], c: &[f64], origin: usize) -> Vec<f64> {
            candle_entry!(@plain true, $kernel, $reach, o, h, l, c, origin)
        }
        fn bounded(o: &[f64], h: &[f64], l: &[f64], c: &[f64], origin: usize) -> Vec<f64> {
            if !crate::missing::same_len(&[o, h, l, c]) { return Vec::new(); }
            if origin.checked_add(c.len()).is_none() { return vec![f64::NAN; c.len()]; }
            $kernel(o, h, l, c, origin)
        }
        CandlePattern::Plain(match $fact {
            Some(InputFact::WithinBand) => bounded,
            Some(InputFact::Bounded | InputFact::Finite) => finite,
            _ => $entry,
        })
    }};
    ($fact:ident, $entry:ident, $kernel:ident, $reach:literal, $default:literal) => {{
        fn finite(o: &[f64], h: &[f64], l: &[f64], c: &[f64], pen: f64, origin: usize) -> Vec<f64> {
            candle_entry!(@pen true, $kernel, $reach, o, h, l, c, pen, origin)
        }
        fn bounded(o: &[f64], h: &[f64], l: &[f64], c: &[f64], pen: f64, origin: usize) -> Vec<f64> {
            if !crate::missing::same_len(&[o, h, l, c]) { return Vec::new(); }
            if origin.checked_add(c.len()).is_none() { return vec![f64::NAN; c.len()]; }
            if pen == 0.0 || (INPUT_MAGNITUDE_FLOOR..=INPUT_MAGNITUDE_LIMIT).contains(&pen.abs()) {
                $kernel(o, h, l, c, pen, origin)
            } else {
                finite(o, h, l, c, pen, origin)
            }
        }
        CandlePattern::Penetration {
            f: match $fact {
                Some(InputFact::WithinBand) => bounded,
                Some(InputFact::Bounded | InputFact::Finite) => finite,
                _ => $entry,
            },
            default: $default,
        }
    }};
}

macro_rules! candle_column {
    ($entry:ident, $reach:literal) => {
        pub fn $entry(
            o: &Column, h: &Column, l: &Column, c: &Column, origin: usize,
            options: IndicatorOptions, budget: &mut MemoryBudget,
        ) -> Result<Column> {
            evaluate([o, h, l, c], Footprint::Trailing($reach), options, budget, |[o, h, l, c], workspace| {
                workspace.check(o.len(), crate::raw::KernelWorkset::values(o.len()).peak_bytes)?;
                Ok(super::$entry(o, h, l, c, origin))
            })
        }
    };
    ($entry:ident, $reach:literal, $default:literal) => {
        #[allow(clippy::too_many_arguments)]
        pub fn $entry(
            o: &Column, h: &Column, l: &Column, c: &Column, pen: f64, origin: usize,
            options: IndicatorOptions, budget: &mut MemoryBudget,
        ) -> Result<Column> {
            if !pen.is_finite() {
                return Err(VolasError::Value("indicator parameters must be finite".into()));
            }
            evaluate([o, h, l, c], Footprint::Trailing($reach), options, budget, |[o, h, l, c], workspace| {
                workspace.check(o.len(), crate::raw::KernelWorkset::values(o.len()).peak_bytes)?;
                Ok(super::$entry(o, h, l, c, pen, origin))
            })
        }
    };
}

macro_rules! candle_column_pattern {
    ($entry:ident) => { CandleColumnPattern::Plain($entry) };
    ($entry:ident, $default:literal) => { CandleColumnPattern::Penetration { f: $entry, default: $default } };
}

macro_rules! candle_registry {
    ($($name:literal => $entry:ident, $kernel:ident, $reach:literal $(, $default:literal)?;)*) => {
        $(candle_entry!($entry, $kernel, $reach $(, $default)?);)*

        pub(crate) mod candle_columns {
            use crate::column_kernel::batch::{Footprint, evaluate};
            use volas_core::{Column, IndicatorOptions, MemoryBudget, Result, VolasError};

            type Plain = fn(&Column, &Column, &Column, &Column, usize, IndicatorOptions, &mut MemoryBudget) -> Result<Column>;
            type Penetration = fn(&Column, &Column, &Column, &Column, f64, usize, IndicatorOptions, &mut MemoryBudget) -> Result<Column>;

            /// Typed candle entry and, where applicable, its default penetration.
            pub enum CandleColumnPattern {
                Plain(Plain),
                Penetration { f: Penetration, default: f64 },
            }

            /// Resolve a typed candle entry and the number of preceding rows it reads.
            pub fn candle_column_pattern(name: &str) -> Option<(CandleColumnPattern, usize)> {
                match name {
                    $($name => Some((candle_column_pattern!($entry $(, $default)?), $reach)),)*
                    _ => None,
                }
            }

            $(candle_column!($entry, $reach $(, $default)?);)*
        }

        /// Resolve a recognizer and its lookback using the recorded OHLC input fact.
        /// A supplied fact must apply to all four price slices given to the recognizer.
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
