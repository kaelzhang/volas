//! Typed column entry points for candlestick pattern recognizers.


use volas_core::budget::{BudgetArg, MemoryBudget, MemoryReservation};
use volas_core::{Column, Result, VolasError};
use crate::IndicatorOptions;

use crate::column_kernel::batch::evaluate;
use crate::raw::indicators as raw;

type Plain = fn(&Column, &Column, &Column, &Column, usize, IndicatorOptions, &mut dyn BudgetArg) -> Result<Column>;
type Penetration = fn(&Column, &Column, &Column, &Column, f64, usize, IndicatorOptions, &mut dyn BudgetArg) -> Result<Column>;

/// Typed candle entry and, where applicable, its default penetration.
pub enum CandleColumnPattern {
    Plain(Plain),
    Penetration { f: Penetration, default: f64 },
}

fn evaluate_candle(
    inputs: [&Column; 4], reach: usize, origin: usize, options: IndicatorOptions,
    budget: &MemoryBudget,
    kernel: impl FnOnce([&[f64]; 4], &mut MemoryReservation) -> Result<Vec<f64>>,
) -> Result<Column> {
    evaluate(inputs, reach, origin, options, budget, kernel)
}

macro_rules! candle_column {
    ($entry:ident, $reach:literal) => {
        pub fn $entry(
            o: &Column, h: &Column, l: &Column, c: &Column, origin: usize,
            options: IndicatorOptions, budget: &mut impl BudgetArg,
        ) -> Result<Column> {
            let budget = budget.ar7_budget();
            evaluate_candle([o, h, l, c], $reach, origin, options, &budget, |[o, h, l, c], res| {
                raw::$entry(o, h, l, c, origin, res)
            })
        }
    };
    ($entry:ident, $reach:literal, $default:literal) => {
        #[allow(clippy::too_many_arguments)]
        pub fn $entry(
            o: &Column, h: &Column, l: &Column, c: &Column, pen: f64, origin: usize,
            options: IndicatorOptions, budget: &mut impl BudgetArg,
        ) -> Result<Column> {
            if !pen.is_finite() {
                return Err(VolasError::Value("indicator parameters must be finite".into()));
            }
            let budget = budget.ar7_budget();
            evaluate_candle([o, h, l, c], $reach, origin, options, &budget, |[o, h, l, c], res| {
                raw::$entry(o, h, l, c, pen, origin, res)
            })
        }
    };
}

macro_rules! candle_column_pattern {
    ($entry:ident) => {
        CandleColumnPattern::Plain(|o, h, l, c, origin, options, budget| {
            let mut b = budget.ar7_budget();
            $entry(o, h, l, c, origin, options, &mut b)
        })
    };
    ($entry:ident, $default:literal) => {
        CandleColumnPattern::Penetration {
            f: |o, h, l, c, pen, origin, options, budget| {
                let mut b = budget.ar7_budget();
                $entry(o, h, l, c, pen, origin, options, &mut b)
            },
            default: $default,
        }
    };
}

macro_rules! candle_column_registry {
    ($($name:literal => $entry:ident, $reach:literal $(, $default:literal)?;)*) => {
        /// Resolve a typed candle entry and the number of preceding rows it reads.
        pub fn candle_column_pattern(name: &str) -> Option<(CandleColumnPattern, usize)> {
            match name {
                $($name => Some((candle_column_pattern!($entry $(, $default)?), $reach)),)*
                _ => None,
            }
        }

        $(candle_column!($entry, $reach $(, $default)?);)*
    };
}

candle_column_registry! {
    "doji" => cdl_doji, 10;
    "marubozu" => cdl_marubozu, 10;
    "closingmarubozu" => cdl_closingmarubozu, 10;
    "longline" => cdl_longline, 10;
    "shortline" => cdl_shortline, 10;
    "highwave" => cdl_highwave, 10;
    "spinningtop" => cdl_spinningtop, 10;
    "dragonflydoji" => cdl_dragonflydoji, 10;
    "gravestonedoji" => cdl_gravestonedoji, 10;
    "longleggeddoji" => cdl_longleggeddoji, 10;
    "rickshawman" => cdl_rickshawman, 10;
    "belthold" => cdl_belthold, 10;
    "hammer" => cdl_hammer, 11;
    "hangingman" => cdl_hangingman, 11;
    "invertedhammer" => cdl_invertedhammer, 11;
    "shootingstar" => cdl_shootingstar, 11;
    "takuri" => cdl_takuri, 10;
    "engulfing" => cdl_engulfing, 2;
    "harami" => cdl_harami, 11;
    "haramicross" => cdl_haramicross, 11;
    "piercing" => cdl_piercing, 11;
    "darkcloudcover" => cdl_darkcloudcover, 11, 0.5;
    "dojistar" => cdl_dojistar, 11;
    "homingpigeon" => cdl_homingpigeon, 11;
    "matchinglow" => cdl_matchinglow, 6;
    "inneck" => cdl_inneck, 11;
    "onneck" => cdl_onneck, 11;
    "thrusting" => cdl_thrusting, 11;
    "kicking" => cdl_kicking, 11;
    "kickingbylength" => cdl_kickingbylength, 11;
    "separatinglines" => cdl_separatinglines, 11;
    "counterattack" => cdl_counterattack, 11;
    "morningstar" => cdl_morningstar, 12, 0.3;
    "eveningstar" => cdl_eveningstar, 12, 0.3;
    "3inside" => cdl_3inside, 12;
    "3outside" => cdl_3outside, 3;
    "3whitesoldiers" => cdl_3whitesoldiers, 12;
    "3blackcrows" => cdl_3blackcrows, 13;
    "morningdojistar" => cdl_morningdojistar, 12, 0.3;
    "eveningdojistar" => cdl_eveningdojistar, 12, 0.3;
    "abandonedbaby" => cdl_abandonedbaby, 12, 0.3;
    "2crows" => cdl_2crows, 12;
    "upsidegap2crows" => cdl_upsidegap2crows, 12;
    "advanceblock" => cdl_advanceblock, 12;
    "stalledpattern" => cdl_stalledpattern, 12;
    "identical3crows" => cdl_identical3crows, 12;
    "sticksandwich" => cdl_sticksandwich, 7;
    "tristar" => cdl_tristar, 12;
    "unique3river" => cdl_unique3river, 12;
    "gapsidesidewhite" => cdl_gapsidesidewhite, 7;
    "tasukigap" => cdl_tasukigap, 7;
    "3starsinsouth" => cdl_3starsinsouth, 12;
    "3linestrike" => cdl_3linestrike, 8;
    "breakaway" => cdl_breakaway, 14;
    "ladderbottom" => cdl_ladderbottom, 14;
    "concealbabyswall" => cdl_concealbabyswall, 13;
    "mathold" => cdl_mathold, 14, 0.5;
    "risefall3methods" => cdl_risefall3methods, 14;
    "xsidegap3methods" => cdl_xsidegap3methods, 2;
    "hikkake" => cdl_hikkake, 5;
    "hikkakemod" => cdl_hikkakemod, 10;
}
