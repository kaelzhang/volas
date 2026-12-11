//! Typed column entry points for candlestick pattern recognizers.

use std::borrow::Cow;

use volas_core::materialization::AdmittedWorkspace;
use volas_core::{Column, IndicatorOptions, MemoryBudget, Result, VolasError};

use crate::column_kernel::batch::evaluate;
use crate::column_kernel::{contiguous_input, contiguous_input_bytes, dense_output};
use crate::missing::{KernelClock, is_dense_float, validate_inputs_at};
use crate::raw::indicators as raw;

type Plain = fn(&Column, &Column, &Column, &Column, usize, IndicatorOptions, &mut MemoryBudget) -> Result<Column>;
type Penetration = fn(&Column, &Column, &Column, &Column, f64, usize, IndicatorOptions, &mut MemoryBudget) -> Result<Column>;

/// Typed candle entry and, where applicable, its default penetration.
pub enum CandleColumnPattern {
    Plain(Plain),
    Penetration { f: Penetration, default: f64 },
}

fn evaluate_candle(
    inputs: [&Column; 4], reach: usize, origin: usize, options: IndicatorOptions,
    budget: &mut MemoryBudget,
    kernel: impl FnOnce([&[f64]; 4], &AdmittedWorkspace) -> Result<Vec<f64>>,
) -> Result<Column> {
    if inputs.iter().all(|input| is_dense_float(input)) {
        let len = inputs[0].len();
        let clock = KernelClock::Window { span: reach.saturating_add(1) };
        validate_inputs_at(&inputs, &(0..len), origin, clock, volas_core::NanPolicy::Propagate)?;
        let staging: u128 = inputs.iter().map(|input| contiguous_input_bytes(input)).sum();
        let output_bytes = len as u128 * size_of::<f64>() as u128;
        return dense_output(len, reach, staging + output_bytes, budget, |workspace| {
            let mut operands: [Cow<'_, [f64]>; 4] = std::array::from_fn(|_| Cow::Borrowed(&[] as &[f64]));
            let mut live = 0;
            for (destination, input) in operands.iter_mut().zip(inputs) {
                *destination = contiguous_input(input, workspace, live)?;
                live += contiguous_input_bytes(input);
            }
            kernel(std::array::from_fn(|i| operands[i].as_ref()), &workspace.with_resident(live))
        });
    }
    evaluate(inputs, reach, origin, options, budget, |slices, workspace| kernel(slices, &workspace))
}

macro_rules! candle_column {
    ($entry:ident, $reach:literal) => {
        pub fn $entry(
            o: &Column, h: &Column, l: &Column, c: &Column, origin: usize,
            options: IndicatorOptions, budget: &mut MemoryBudget,
        ) -> Result<Column> {
            evaluate_candle([o, h, l, c], $reach, origin, options, budget, |[o, h, l, c], workspace| {
                raw::$entry(o, h, l, c, origin, workspace)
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
            evaluate_candle([o, h, l, c], $reach, origin, options, budget, |[o, h, l, c], workspace| {
                raw::$entry(o, h, l, c, pen, origin, workspace)
            })
        }
    };
}

macro_rules! candle_column_pattern {
    ($entry:ident) => { CandleColumnPattern::Plain($entry) };
    ($entry:ident, $default:literal) => { CandleColumnPattern::Penetration { f: $entry, default: $default } };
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
