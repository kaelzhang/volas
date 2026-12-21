//! Bridge bound directive commands onto Compute's locked `IndicatorCodec`.

use std::borrow::Cow;
use std::ops::Range;

use volas_compute::metadata::{SmoothingCodec, VolatilityCodec};
use volas_compute::resume::{
    CaptureRequest, HistoryNeed, IndicatorCapture, IndicatorCodec, IndicatorInput, IndicatorKernel,
    IndicatorState, IndicatorStep, KernelSpec, KERNEL_SPECS,
};
use volas_compute::{Clock, IndicatorOptions};
use volas_core::{Column, MemoryBudget, PhysicalRow, Reduction, Result, VolasError};

use crate::exec::operands::Operands;
use crate::exec::{arg_f64, arg_usize, ExecResult};
use crate::live::ServiceError;

pub(crate) fn sum_kernel(period: usize) -> IndicatorKernel {
    IndicatorKernel::WindowReduction {
        period,
        reduction: Reduction::Sum,
    }
}

/// Look up a canonical Compute kernel specification by command name.
pub(crate) fn kernel_spec(name: &str) -> Option<&'static KernelSpec> {
    KERNEL_SPECS.iter().find(|spec| spec.name == name)
}

/// Map a bound directive command to its Compute `IndicatorKernel`.
pub(crate) fn kernel(cmd: &super::BoundCommand<'_>) -> Result<Option<IndicatorKernel>> {
    use volas_compute::metadata::{
        oscillator_order, BollLine, CumulativeVolume, DirectionalLine, FiniteComposition,
        GainLossCodec, HilbertLine, KdjLine, LinregLine, MaKind, MaStage, Momentum, RecursivePpo,
    };

    if cmd.sub.is_none() && cmd.args.is_empty() {
        if let Some(spec) = kernel_spec(cmd.name) {
            return Ok(Some(spec.id.clone()));
        }
    }

    let p = |slot| arg_usize(cmd.args, slot);
    let times = |slot| arg_f64(cmd.args, slot);
    let ma = |period, matype| {
        MaStage::new(period, matype)
            .ok_or_else(|| VolasError::Value("invalid moving average".into()))
    };
    let kernel = match (cmd.name, cmd.sub) {
        ("ema", _) => IndicatorKernel::Smoothing(SmoothingCodec::ema(p(0))),
        ("smma", _) => IndicatorKernel::Smoothing(SmoothingCodec::wilder(p(0))),
        ("keltner", None) => IndicatorKernel::Smoothing(SmoothingCodec::keltner_middle(p(0))),
        ("atr", _) => IndicatorKernel::Volatility(VolatilityCodec::atr(p(0))),
        ("natr", _) => IndicatorKernel::Volatility(VolatilityCodec::natr(p(0))),
        ("keltner", Some(band)) => IndicatorKernel::Volatility(VolatilityCodec::keltner(
            p(0),
            p(1),
            times(2),
            band == "upper",
        )),
        ("kcw", _) => IndicatorKernel::Volatility(VolatilityCodec::width(p(0), p(1), times(2))),
        ("supertrend", sub) => IndicatorKernel::Volatility(VolatilityCodec::supertrend(
            p(0),
            times(1),
            sub.is_some(),
        )),
        ("apo" | "dma" | "macdext", sub) => {
            let (fast, slow, signal) = match cmd.name {
                "apo" => {
                    let (fast, slow) = oscillator_order((p(0), p(2)), (p(1), p(2)));
                    (ma(fast.0, fast.1)?, ma(slow.0, slow.1)?, None)
                }
                "dma" => (
                    ma(p(0), 0)?,
                    ma(p(1), 0)?,
                    sub.map(|_| ma(p(2), 0)).transpose()?,
                ),
                _ => {
                    let (fast, slow) = oscillator_order((p(0), p(1)), (p(2), p(3)));
                    let signal = sub.map(|_| ma(p(4), p(5))).transpose()?;
                    (ma(fast.0, fast.1)?, ma(slow.0, slow.1)?, signal)
                }
            };
            IndicatorKernel::MovingAverageDifference {
                fast,
                slow,
                signal,
                histogram: sub == Some("histogram"),
            }
        }
        ("macd" | "macdfix", sub) => {
            let (fast, slow, signal_slot) = if cmd.name == "macdfix" {
                (12, 26, 0)
            } else {
                (p(0).min(p(1)), p(0).max(p(1)), 2)
            };
            IndicatorKernel::Macd {
                fast,
                slow,
                signal: sub.map(|_| p(signal_slot)),
                histogram: sub == Some("histogram"),
            }
        }
        ("kdj", sub) => {
            let (line, period_d, init) = match sub {
                Some("k") => (KdjLine::K, 1, times(2)),
                Some("d") => (KdjLine::D, p(2), times(3)),
                _ => (KdjLine::J, p(2), times(3)),
            };
            IndicatorKernel::Kdj {
                period_rsv: p(0),
                period_k: p(1),
                period_d,
                init,
                line,
            }
        }
        ("crsi", _) => IndicatorKernel::ConnorsRsi {
            rsi_len: p(0),
            streak_len: p(1),
            rank_len: p(2),
        },
        ("sar", _) => IndicatorKernel::Sar {
            acceleration: times(0),
            maximum: times(1),
        },
        ("sarext", _) => IndicatorKernel::SarExt {
            start_value: times(0),
            offset_on_reverse: times(1),
            long: [times(2), times(3), times(4)],
            short: [times(5), times(6), times(7)],
        },
        ("asi", _) => IndicatorKernel::AccumulativeSwing { limit: times(0) },
        ("efi", _) => IndicatorKernel::ElderForce { period: p(0) },
        ("hv", _) => IndicatorKernel::HistoricalVolatility {
            period: p(0),
            annualization: crate::exec::hv_annualization(cmd.args),
        },
        ("mom" | "roc" | "rocp" | "rocr" | "rocr100", _) => {
            let metric = match cmd.name {
                "mom" => Momentum::Mom,
                "roc" => Momentum::Roc,
                "rocp" => Momentum::Rocp,
                "rocr" => Momentum::Rocr,
                _ => Momentum::Rocr100,
            };
            IndicatorKernel::LaggedMomentum {
                period: p(0),
                metric,
            }
        }
        ("change", _) => IndicatorKernel::LaggedMomentum {
            period: p(0) - 1,
            metric: Momentum::Change,
        },
        ("increase", _) => IndicatorKernel::Increase {
            repeat: p(0),
            direction: cmd.args[1].as_i64() as i32,
        },
        ("vwma", _) => IndicatorKernel::VolumeWeightedAverage { period: p(0) },
        ("dpo", _) => IndicatorKernel::DetrendedPrice { period: p(0) },
        ("willr", _) => IndicatorKernel::WilliamsR { period: p(0) },
        ("maxindex" | "minindex" | "minmaxindex", sub) => IndicatorKernel::ExtremeIndex {
            period: p(0),
            maximum: cmd.name == "maxindex" || sub == Some("max"),
        },
        ("linearreg" | "linearreg_slope" | "linearreg_intercept" | "linearreg_angle" | "tsf", _) => {
            let line = match cmd.name {
                "linearreg_slope" => LinregLine::Slope,
                "linearreg_intercept" => LinregLine::Intercept,
                "linearreg_angle" => LinregLine::Angle,
                "tsf" => LinregLine::Forecast,
                _ => LinregLine::Value,
            };
            IndicatorKernel::LinearRegression { period: p(0), line }
        }
        ("correl", _) => IndicatorKernel::Correlation { period: p(0) },
        ("stddev", _) => IndicatorKernel::StandardDeviation {
            period: p(0),
            multiplier: times(1),
        },
        ("cog", _) => IndicatorKernel::CenterOfGravity { period: p(0) },
        ("cci", _) => IndicatorKernel::CommodityChannel { period: p(0) },
        ("cmf", _) => IndicatorKernel::ChaikinMoneyFlow { period: p(0) },
        ("vr", _) => IndicatorKernel::VolumeRatio { period: p(0) },
        ("coppock", _) => IndicatorKernel::Coppock {
            period: p(0),
            long: p(1),
            short: p(2),
        },
        ("mfi", _) => IndicatorKernel::MoneyFlowIndex { period: p(0) },
        ("mass_index", _) => IndicatorKernel::MassIndex { period: p(0) },
        ("kst", _) => IndicatorKernel::Kst,
        ("tsi", _) => IndicatorKernel::Tsi {
            long: p(0),
            short: p(1),
        },
        ("trix", _) => IndicatorKernel::Trix { period: p(0) },
        ("accbands", Some(line @ ("upper" | "lower"))) => IndicatorKernel::AccelerationBand {
            period: p(0),
            upper: line == "upper",
        },
        ("imi", _) => IndicatorKernel::IntradayMomentum { period: p(0) },
        ("emv", _) => IndicatorKernel::EaseOfMovement { period: p(0) },
        ("ultosc", _) => IndicatorKernel::UltimateOscillator {
            periods: [p(0), p(1), p(2)],
        },
        ("wvad", _) => IndicatorKernel::WilliamsVariableAccumulationDistribution { period: p(0) },
        ("beta", _) => IndicatorKernel::Beta { period: p(0) },
        ("relative_vigor", sub) => IndicatorKernel::RelativeVigor {
            period: p(0),
            signal: sub == Some("signal"),
        },
        ("avgprice", _) => IndicatorKernel::AveragePrice,
        ("medprice", _) => IndicatorKernel::MedianPrice,
        ("typprice", _) => IndicatorKernel::TypicalPrice,
        ("wclprice", _) => IndicatorKernel::WeightedClosePrice,
        ("bop", _) => IndicatorKernel::BalanceOfPower,
        ("hma" | "bbi" | "dkx", sub) => {
            let composition = match cmd.name {
                "hma" => FiniteComposition::hma(p(0)),
                "bbi" => FiniteComposition::bbi([p(0), p(1), p(2), p(3)]),
                _ => FiniteComposition::dkx(sub.map(|_| p(0))),
            }
            .ok_or_else(|| VolasError::Value("invalid finite indicator stages".into()))?;
            IndicatorKernel::FiniteComposition(composition)
        }
        ("ppo" | "bias", _) => {
            let (fast, slow, matype) = if cmd.name == "bias" {
                (1, p(0), 0)
            } else {
                (p(0).min(p(1)), p(0).max(p(1)), p(2))
            };
            if let Some(ppo) = RecursivePpo::new(fast, slow, matype) {
                IndicatorKernel::RecursivePpo(ppo)
            } else {
                let composition =
                    FiniteComposition::percentage(ma(fast, matype)?, ma(slow, matype)?)
                        .ok_or_else(|| {
                            VolasError::Value("invalid percentage oscillator stages".into())
                        })?;
                IndicatorKernel::FiniteComposition(composition)
            }
        }
        ("rsv", _) => IndicatorKernel::Rsv { period: p(0) },
        ("stoch" | "stochf" | "stochrsi", sub) => {
            let (period, stages, rsi_period) = match (cmd.name, sub) {
                ("stoch", Some("d")) => {
                    (p(0), [Some(ma(p(1), p(2))?), Some(ma(p(3), p(4))?)], None)
                }
                ("stoch", _) | ("stochf", Some("d")) => {
                    (p(0), [Some(ma(p(1), p(2))?), None], None)
                }
                ("stochrsi", sub) => (
                    p(1),
                    [
                        sub.filter(|line| *line == "d")
                            .map(|_| ma(p(2), p(3)))
                            .transpose()?,
                        None,
                    ],
                    Some(p(0)),
                ),
                _ => (p(0), [None; 2], None),
            };
            IndicatorKernel::Stochastic {
                period,
                stages,
                rsi_period,
            }
        }
        ("stoch_momentum", sub) => IndicatorKernel::StochasticMomentum {
            period: p(0),
            smoothing: p(1),
            signal: sub.map(|_| p(2)),
        },
        ("rsi", _) => IndicatorKernel::GainLoss(GainLossCodec::rsi(p(0))),
        ("cmo", _) => IndicatorKernel::GainLoss(GainLossCodec::cmo(p(0))),
        ("plus_dm" | "minus_dm" | "plus_di" | "minus_di" | "dx" | "adx" | "adxr", _) => {
            let line = match cmd.name {
                "plus_dm" => DirectionalLine::PlusMovement,
                "minus_dm" => DirectionalLine::MinusMovement,
                "plus_di" => DirectionalLine::PlusIndicator,
                "minus_di" => DirectionalLine::MinusIndicator,
                "dx" => DirectionalLine::Dx,
                "adx" => DirectionalLine::Adx,
                _ => DirectionalLine::Adxr,
            };
            IndicatorKernel::Directional {
                line,
                period: p(0),
            }
        }
        (
            "ht_dcperiod" | "ht_dcphase" | "ht_phasor" | "ht_sine" | "ht_trendline"
            | "ht_trendmode" | "mama",
            sub,
        ) => {
            let line = match cmd.name {
                "ht_dcperiod" => HilbertLine::DcPeriod,
                "ht_dcphase" => HilbertLine::DcPhase,
                "ht_phasor" => HilbertLine::Phasor,
                "ht_sine" => HilbertLine::Sine,
                "ht_trendline" => HilbertLine::TrendLine,
                "ht_trendmode" => HilbertLine::TrendMode,
                _ => HilbertLine::Mama {
                    fast_limit: times(0),
                    slow_limit: times(1),
                },
            };
            IndicatorKernel::Hilbert {
                line,
                second: sub.is_some(),
            }
        }
        ("ad" | "adosc" | "obv" | "pvt" | "nvi" | "pvi" | "wad", _) => {
            let kind = match cmd.name {
                "ad" => CumulativeVolume::Ad,
                "adosc" => CumulativeVolume::AdOsc {
                    fast: p(0),
                    slow: p(1),
                },
                "obv" => CumulativeVolume::Obv,
                "pvt" => CumulativeVolume::Pvt,
                "nvi" => CumulativeVolume::Nvi,
                "pvi" => CumulativeVolume::Pvi,
                _ => CumulativeVolume::Wad,
            };
            IndicatorKernel::CumulativeVolume(kind)
        }
        ("t3", _) if times(1) != 0.7 => IndicatorKernel::Tillson {
            period: p(0),
            vfactor: times(1),
        },
        ("ma" | "wma" | "dema" | "tema" | "trima" | "kama" | "t3", _)
        | ("boll" | "accbands", None) => {
            let matype = match cmd.name {
                "ma" => p(1),
                "wma" => 2,
                "dema" => 3,
                "tema" => 4,
                "trima" => 5,
                "kama" => 6,
                "t3" => 8,
                _ => 0,
            };
            IndicatorKernel::MovingAverage(ma(p(0), matype)?)
        }
        ("boll", Some(line @ ("upper" | "lower"))) => IndicatorKernel::Bollinger {
            period: p(0),
            times: times(1),
            line: if line == "upper" {
                BollLine::Upper
            } else {
                BollLine::Lower
            },
        },
        ("bbw", _) => IndicatorKernel::Bollinger {
            period: p(0),
            times: 2.0,
            line: BollLine::Width,
        },
        ("sum", _) => sum_kernel(p(0)),
        ("hhv", _) | ("donchian", Some("upper")) | ("minmax", Some("max")) => {
            IndicatorKernel::WindowReduction {
                period: p(0),
                reduction: Reduction::Max,
            }
        }
        ("llv", _) | ("donchian", Some("lower")) | ("minmax", Some("min")) => {
            IndicatorKernel::WindowReduction {
                period: p(0),
                reduction: Reduction::Min,
            }
        }
        ("var", _) => IndicatorKernel::WindowReduction {
            period: p(0),
            reduction: Reduction::Var { ddof: 0 },
        },
        ("mavp", _) => {
            let min_period = p(0);
            let max_period = p(1);
            let matype_code = p(2);
            volas_compute::resume::check_mavp_periods(min_period, max_period)?;
            let matype = MaKind::from_matype(matype_code).ok_or_else(|| {
                VolasError::Value(format!("invalid MAVP matype {matype_code}"))
            })?;
            IndicatorKernel::Mavp {
                min_period,
                max_period,
                matype,
            }
        }
        ("ttm_squeeze", sub) => IndicatorKernel::TtmSqueeze {
            period: p(0),
            bb_mult: times(1),
            kc_mult: times(2),
            on: sub == Some("on"),
        },
        _ => return Ok(None),
    };
    Ok(Some(kernel))
}

/// The Compute codec and clock for a bound command's real operand slots.
pub(crate) fn typed_codec(
    cmd: &super::BoundCommand<'_>,
    options: IndicatorOptions,
) -> Result<Option<(IndicatorCodec, Clock)>> {
    let Some(kernel) = kernel(cmd)? else {
        return Ok(None);
    };
    let codec = IndicatorCodec::new(kernel, options)?;
    let clock = codec.clock();
    Ok(Some((codec, clock)))
}

/// Resolved operand columns aligned to a common absolute origin.
pub(crate) struct TypedInputs<'a> {
    columns: [Option<(Cow<'a, Column>, usize)>; crate::operands::SLOTS],
    len: usize,
}

impl<'a> TypedInputs<'a> {
    pub(crate) fn resolve(
        ops: &'a Operands<'_>,
        cmd: &super::BoundCommand<'_>,
        budget: &mut MemoryBudget,
    ) -> ExecResult<Self> {
        let names = cmd.spec.series;
        let mut scalar_slots: [Option<(usize, crate::types::Number)>; crate::operands::SLOTS] =
            [None; crate::operands::SLOTS];
        let mut scalar_count = 0usize;
        for slot in 0..names.len() {
            if crate::operands::repeated_literal(cmd.series, slot).is_none() {
                if let Some(crate::types::Node::Scalar(num)) =
                    crate::operands::operand(cmd.series, slot)
                {
                    scalar_slots[scalar_count] = Some((slot, *num));
                    scalar_count += 1;
                }
            }
        }
        let mut columns: [Option<(Cow<'_, Column>, usize)>; crate::operands::SLOTS] =
            std::array::from_fn(|_| None);
        if scalar_count > 0 && ops.len() > 0 {
            use volas_core::materialization::{AllocPlan, BufferLayout, LayoutToken};
            let mut plan = AllocPlan::empty();
            type ScalarTokens<T> =
                [Option<(usize, T, LayoutToken<BufferLayout<T>>)>; crate::operands::SLOTS];
            let mut i64_tokens: ScalarTokens<i64> = [None; crate::operands::SLOTS];
            let mut f64_tokens: ScalarTokens<f64> = [None; crate::operands::SLOTS];
            for entry in scalar_slots[..scalar_count].iter().flatten() {
                match *entry {
                    (slot, crate::types::Number::Int(v)) => {
                        let tok = plan.output(BufferLayout::<i64>::new(ops.len()))?;
                        i64_tokens[slot] = Some((slot, v, tok));
                    }
                    (slot, crate::types::Number::Float(v)) => {
                        let tok = plan.output(BufferLayout::<f64>::new(ops.len()))?;
                        f64_tokens[slot] = Some((slot, v, tok));
                    }
                }
            }
            match cmd.spec.output_dtype() {
                volas_core::DType::Bool => {
                    plan.scratch(BufferLayout::<bool>::new(ops.len()))?;
                }
                volas_core::DType::F32 => {
                    plan.scratch(BufferLayout::<f32>::new(ops.len()))?;
                }
                volas_core::DType::I32 => {
                    plan.scratch(BufferLayout::<i32>::new(ops.len()))?;
                }
                _ => {
                    plan.scratch(BufferLayout::<f64>::new(ops.len()))?;
                }
            }
            let mut scope = budget.scope();
            {
                let funded = plan.fund(&mut scope, "literal values", ops.len())?;
                for (slot, v, tok) in i64_tokens.into_iter().flatten() {
                    let col = crate::exec::repeat_literal_funded(
                        v,
                        ops.len(),
                        &funded,
                        tok,
                        Column::from_i64_buffer,
                    )?;
                    columns[slot] = Some((Cow::Owned(col), 0));
                }
                for (slot, v, tok) in f64_tokens.into_iter().flatten() {
                    let col = crate::exec::repeat_literal_funded(
                        v,
                        ops.len(),
                        &funded,
                        tok,
                        Column::from_f64_buffer,
                    )?;
                    columns[slot] = Some((Cow::Owned(col), 0));
                }
            }
            scope.commit();
        }
        for (slot, name) in names.iter().enumerate() {
            if columns[slot].is_some() {
                continue;
            }
            if let Some(prior) = crate::operands::repeated_literal(cmd.series, slot) {
                columns[slot] = columns[prior].clone();
                continue;
            }
            let (input, offset) = ops.input(slot, name, budget)?;
            columns[slot] = Some((input, offset));
        }
        let mut inputs = Self {
            columns,
            len: names.len(),
        };
        if inputs.capture_range(ops).is_none() {
            for (column, offset) in inputs.columns[..inputs.len].iter_mut().flatten() {
                let end = *offset + ops.len();
                if *offset == 0 && end == column.len() {
                    continue;
                }
                let slice = crate::exec::slice_operand(column, *offset, end, budget)?;
                *column = Cow::Owned(slice);
                *offset = 0;
            }
        }
        Ok(inputs)
    }

    pub(crate) fn columns(&self) -> [&Column; crate::operands::SLOTS] {
        let first = self.columns[0]
            .as_ref()
            .expect("math kernel reads at least one column")
            .0
            .as_ref();
        self.columns
            .each_ref()
            .map(|entry| entry.as_ref().map_or(first, |(column, _)| column.as_ref()))
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn capture_range(&self, ops: &Operands<'_>) -> Option<(usize, Range<usize>)> {
        let (first, offset) = self.columns[0].as_ref()?;
        if self.columns[..self.len]
            .iter()
            .flatten()
            .any(|(column, at)| at != offset || column.len() != first.len())
        {
            return None;
        }
        let base_origin = ops.origin().checked_sub(*offset)?;
        let abs_start = ops.origin();
        let abs_end = abs_start.checked_add(ops.len())?;
        Some((base_origin, abs_start..abs_end))
    }
}

/// Evaluate a codec-backed command over `ops` in `budget`.
#[inline(never)]
pub(crate) fn typed_values(
    ops: &Operands<'_>,
    cmd: &super::BoundCommand<'_>,
    budget: &mut MemoryBudget,
) -> ExecResult<Option<Column>> {
    let Some((codec, _)) = typed_codec(cmd, ops.frame().options())? else {
        return Ok(None);
    };
    let inputs = TypedInputs::resolve(ops, cmd, budget)?;
    let (origin, rows) = inputs.capture_range(ops).expect("aligned capture range");
    let cols = inputs.columns();
    if rows.start == origin && rows.end == origin + cols[0].len() {
        return Ok(Some(codec.column(
            &cols[..inputs.len()],
            PhysicalRow(origin),
            budget,
        )?));
    }
    let mut scope = budget.scope();
    let capture = {
        let mut sink = scope.sink("indicator column");
        codec
            .prepare_capture(CaptureRequest {
                input: IndicatorInput {
                    columns: &cols[..inputs.len()],
                    origin: PhysicalRow(origin),
                },
                rows: PhysicalRow(rows.start)..PhysicalRow(rows.end),
                marks: &[],
                initial: None,
            })?
            .capture(&mut sink)?
    };
    scope.commit();
    Ok(Some(capture.values))
}

/// Capture values, terminal state, and requested absolute end-exclusive marks via `IndicatorCodec`.
pub(crate) fn capture_command(
    ops: &Operands<'_>,
    cmd: &super::BoundCommand<'_>,
    rows: Range<usize>,
    marks: &[usize],
    initial: Option<&IndicatorState>,
    budget: &mut MemoryBudget,
) -> ExecResult<Option<IndicatorCapture>> {
    let Some((codec, _)) = typed_codec(cmd, ops.frame().options())? else {
        return Ok(None);
    };
    let inputs = TypedInputs::resolve(ops, cmd, budget)?;
    let (origin, _) = inputs.capture_range(ops).expect("aligned capture range");
    let cols = inputs.columns();
    let mut scope = budget.scope();
    let capture = {
        let mut sink = scope.sink("indicator capture");
        let mut phys_marks = sink.vec::<PhysicalRow>(marks.len())?;
        for &m in marks {
            phys_marks.try_push(PhysicalRow(m), &mut sink)?;
        }
        let capture = codec
            .prepare_capture(CaptureRequest {
                input: IndicatorInput {
                    columns: &cols[..inputs.len()],
                    origin: PhysicalRow(origin),
                },
                rows: PhysicalRow(rows.start)..PhysicalRow(rows.end),
                marks: phys_marks.as_slice(),
                initial,
            })?
            .capture(&mut sink)?;
        drop(phys_marks);
        capture
    };
    scope.commit();
    Ok(Some(capture))
}

/// Step a single-command `IndicatorState` by one absolute row.
pub(crate) fn step_command(
    ops: &Operands<'_>,
    cmd: &super::BoundCommand<'_>,
    state: &mut IndicatorState,
    row: usize,
    budget: &mut MemoryBudget,
) -> ExecResult<Option<IndicatorStep>> {
    let Some((codec, _)) = typed_codec(cmd, ops.frame().options())? else {
        return Ok(None);
    };
    let inputs = TypedInputs::resolve(ops, cmd, budget)?;
    let (origin, _) = inputs.capture_range(ops).expect("aligned capture range");
    let cols = inputs.columns();
    let mut scope = budget.scope();
    let step = {
        let mut sink = scope.sink("indicator step");
        codec.step(
            state,
            IndicatorInput {
                columns: &cols[..inputs.len()],
                origin: PhysicalRow(origin),
            },
            PhysicalRow(row),
            &mut sink,
        )?
    };
    scope.commit();
    Ok(Some(step))
}

/// Query Compute's required history for a single command at absolute `row`.
pub(crate) fn required_history_command(
    ops: &Operands<'_>,
    cmd: &super::BoundCommand<'_>,
    row: usize,
    state: Option<&IndicatorState>,
    budget: &mut MemoryBudget,
) -> ExecResult<Option<HistoryNeed>> {
    let Some((codec, _)) = typed_codec(cmd, ops.frame().options())? else {
        return Ok(None);
    };
    let inputs = TypedInputs::resolve(ops, cmd, budget)?;
    let (origin, _) = inputs.capture_range(ops).expect("aligned capture range");
    let cols = inputs.columns();
    Ok(Some(codec.required_history(
        IndicatorInput {
            columns: &cols[..inputs.len()],
            origin: PhysicalRow(origin),
        },
        PhysicalRow(row),
        state,
        budget,
    )?))
}

/// Retain covered MAVP prices up to `keep_from` before raw rows are evicted.
pub(crate) fn retain_mavp_command(
    ops: &Operands<'_>,
    cmd: &super::BoundCommand<'_>,
    state: &mut IndicatorState,
    keep_from: usize,
    budget: &mut MemoryBudget,
) -> ExecResult<()> {
    if !state.is_mavp_covered() {
        return Ok(());
    }
    let Some((codec, _)) = typed_codec(cmd, ops.frame().options())? else {
        return Ok(());
    };
    let inputs = TypedInputs::resolve(ops, cmd, budget)?;
    let (origin, range) = inputs.capture_range(ops).expect("aligned capture range");
    let end = range.end;
    let cols = inputs.columns();
    let clamped = keep_from.clamp(origin, end);
    let source = volas_compute::resume::MavpSource::new(cols[0], cols[1], origin..end, clamped)?;
    let mut scope = budget.scope();
    {
        let mut sink = scope.sink("MAVP prefix retention");
        codec.retain_mavp_prefix(state, &source, &mut sink)?;
    }
    scope.commit();
    Ok(())
}

/// Decode a serialized `IndicatorState`, assembling any `MavpSource` directly in
/// `exec_resume::recurrence` and propagating errors cleanly (including `VolasError::Memory`).
pub(crate) fn decode_state_command(
    cmd: &super::BoundCommand<'_>,
    options: IndicatorOptions,
    payload: &[u8],
    frame: Option<crate::operands::Frame<'_>>,
    budget: &mut MemoryBudget,
) -> Result<(IndicatorCodec, IndicatorState)> {
    let Some((codec, _)) = typed_codec(cmd, options)? else {
        return Err(VolasError::Value("directive has no indicator codec".into()));
    };
    let state = if cmd.name == "mavp" {
        if let Some(frame) = frame {
            let ops = Operands::new(frame, cmd.series);
            let inputs = TypedInputs::resolve(&ops, cmd, budget).map_err(|err| match err {
                ServiceError::Core(core) => core,
                other => VolasError::Value(other.to_string()),
            })?;
            let (origin, range) = inputs.capture_range(&ops).expect("aligned capture range");
            let cols = inputs.columns();
            let source =
                volas_compute::resume::MavpSource::new(cols[0], cols[1], origin..range.end, origin)?;
            let mut scope = budget.scope();
            let state = {
                let mut sink = scope.sink("decoded carried state");
                codec.decode_state_with_mavp_source(payload, Some(&source), &mut sink)?
            };
            scope.commit();
            state
        } else {
            let mut scope = budget.scope();
            let state = {
                let mut sink = scope.sink("decoded carried state");
                codec.decode_state_with_mavp_source(payload, None, &mut sink)?
            };
            scope.commit();
            state
        }
    } else {
        let mut scope = budget.scope();
        let state = {
            let mut sink = scope.sink("decoded carried state");
            codec.decode_state_with_mavp_source(payload, None, &mut sink)?
        };
        scope.commit();
        state
    };
    Ok((codec, state))
}

#[cfg(test)]
mod kernel_spec_tests {
    use super::*;

    #[test]
    fn kernel_specs_arity_matches_directive_specs() {
        assert!(!KERNEL_SPECS.is_empty());
        for spec in KERNEL_SPECS {
            let cmd_spec = crate::spec::command_spec(spec.name, None).unwrap_or_else(|| {
                panic!("KERNEL_SPECS entry {:?} has no directive command_spec", spec.name)
            });
            assert_eq!(
                spec.arity,
                cmd_spec.series.len(),
                "KERNEL_SPECS arity mismatch for {}",
                spec.name
            );
        }
    }
}
