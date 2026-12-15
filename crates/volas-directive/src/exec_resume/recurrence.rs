//! Keep compute-owned recurrence state live between explicit snapshots.

use std::borrow::Cow;

use crate::exec::{arg_f64, arg_usize};
use crate::live::StateBuffer;
use crate::exec::operands::Operands;
use crate::operands::Frame;
use crate::types::{Ast, Continuation};
use volas_compute::metadata::{SmoothingCodec, VolatilityCodec};
use volas_compute::resume::{IndicatorKernel, StepOutcome};
use volas_compute::ring::RingLayout;
use volas_core::materialization::StateWorkspace;
use volas_core::{Column, DType, Reduction, Result, Scalar, Validity, VolasError};
use volas_compute::{Clock, IndicatorOptions};


pub(super) const CACHE_ENDPOINT_HEADERS: u128 = StateBuffer::FROZEN_HEADER_BYTES as u128;

pub(super) fn cache_endpoints(
    frame: Frame<'_>, after: Option<Vec<f64>>, before: Option<Vec<f64>>,
) -> Result<[Option<StateBuffer>; 2]> {
    let bytes = StateBuffer::word_pair_bytes([after.as_ref(), before.as_ref()]);
    if bytes == 0 { return Ok([None, None]); }
    let storage = frame.storage();
    let mut workspace = StateWorkspace::admit_in(&mut storage.state_credit("cache endpoints", 0, bytes)?)?;
    StateBuffer::word_pair_in_workspace([after, before], &mut workspace)
}

#[doc(hidden)]
pub fn uses_resume_cache(node: &Ast, options: IndicatorOptions) -> bool {
    let Continuation::Own(cmd) = node.continuation() else { return false; };
    let bound = super::bound(cmd);
    typed_codec(&bound, options).is_ok_and(|codec| codec.is_some())
}

/// Single owner: whether a bound directive carries continuation state across
/// compaction, slicing, and checkpoint replay.
pub(crate) fn directive_carries_continuation(node: &Ast) -> bool {
    !matches!(node.continuation(), Continuation::None)
}

pub(crate) fn sum_kernel(period: usize) -> IndicatorKernel {
    IndicatorKernel::WindowReduction { period, reduction: Reduction::Sum }
}

/// The compute kernel for the bound command's real operand slots.
pub(crate) fn kernel(cmd: &super::BoundCommand<'_>) -> Result<Option<IndicatorKernel>> {
    use volas_compute::metadata::{
        oscillator_order, BollLine, CumulativeVolume, DirectionalLine, FiniteComposition, GainLossCodec, HilbertLine,
        KdjLine, LinregLine, MaStage, Momentum, RecursivePpo,
    };

    let p = |slot| arg_usize(cmd.args, slot);
    let times = |slot| arg_f64(cmd.args, slot);
    let ma = |period, matype| {
        MaStage::new(period, matype)
        .ok_or_else(|| volas_core::VolasError::Value("invalid moving average".into()))
    };
    let kernel = match (cmd.name, cmd.sub) {
        ("ema", _) => IndicatorKernel::Smoothing(SmoothingCodec::ema(p(0))),
        ("smma", _) => IndicatorKernel::Smoothing(SmoothingCodec::wilder(p(0))),
        ("keltner", None) => IndicatorKernel::Smoothing(SmoothingCodec::keltner_middle(p(0))),
        ("atr", _) => IndicatorKernel::Volatility(VolatilityCodec::atr(p(0))),
        ("natr", _) => IndicatorKernel::Volatility(VolatilityCodec::natr(p(0))),
        ("keltner", Some(band)) => IndicatorKernel::Volatility(VolatilityCodec::keltner(
            p(0), p(1), times(2), band == "upper",
        )),
        ("kcw", _) => IndicatorKernel::Volatility(VolatilityCodec::width(p(0), p(1), times(2))),
        ("supertrend", sub) => {
            IndicatorKernel::Volatility(VolatilityCodec::supertrend(p(0), times(1), sub.is_some()))
        }
        ("apo" | "dma" | "macdext", sub) => {
            let (fast, slow, signal) = match cmd.name {
                "apo" => {
                    let (fast, slow) = oscillator_order((p(0), p(2)), (p(1), p(2)));
                    (ma(fast.0, fast.1)?, ma(slow.0, slow.1)?, None)
                }
                "dma" => (ma(p(0), 0)?, ma(p(1), 0)?, sub.map(|_| ma(p(2), 0)).transpose()?),
                _ => {
                    let (fast, slow) = oscillator_order((p(0), p(1)), (p(2), p(3)));
                    let signal = sub.map(|_| ma(p(4), p(5))).transpose()?;
                    (ma(fast.0, fast.1)?, ma(slow.0, slow.1)?, signal)
                }
            };
            IndicatorKernel::MovingAverageDifference { fast, slow, signal, histogram: sub == Some("histogram") }
        }
        ("macd" | "macdfix", sub) => {
            let (fast, slow, signal_slot) = if cmd.name == "macdfix" {
                (12, 26, 0)
            } else {
                (p(0).min(p(1)), p(0).max(p(1)), 2)
            };
            IndicatorKernel::Macd {
                fast, slow, signal: sub.map(|_| p(signal_slot)), histogram: sub == Some("histogram"),
            }
        }
        ("tr", _) => IndicatorKernel::TrueRange,
        ("kdj", sub) => {
            let (line, period_d, init) = match sub {
                Some("k") => (KdjLine::K, 1, times(2)),
                Some("d") => (KdjLine::D, p(2), times(3)),
                _ => (KdjLine::J, p(2), times(3)),
            };
            IndicatorKernel::Kdj { period_rsv: p(0), period_k: p(1), period_d, init, line }
        }
        ("crsi", _) => IndicatorKernel::ConnorsRsi { rsi_len: p(0), streak_len: p(1), rank_len: p(2) },
        ("sar", _) => IndicatorKernel::Sar { acceleration: times(0), maximum: times(1) },
        ("sarext", _) => IndicatorKernel::SarExt {
            start_value: times(0), offset_on_reverse: times(1),
            long: [times(2), times(3), times(4)], short: [times(5), times(6), times(7)],
        },
        ("asi", _) => IndicatorKernel::AccumulativeSwing { limit: times(0) },
        ("efi", _) => IndicatorKernel::ElderForce { period: p(0) },
        ("hv", _) => IndicatorKernel::HistoricalVolatility {
            period: p(0), annualization: crate::exec::hv_annualization(cmd.args),
        },
        ("mom" | "roc" | "rocp" | "rocr" | "rocr100", _) => {
            let metric = match cmd.name {
                "mom" => Momentum::Mom,
                "roc" => Momentum::Roc,
                "rocp" => Momentum::Rocp,
                "rocr" => Momentum::Rocr,
                _ => Momentum::Rocr100,
            };
            IndicatorKernel::LaggedMomentum { period: p(0), metric }
        }
        ("change", _) => IndicatorKernel::LaggedMomentum {
            period: p(0) - 1, metric: Momentum::Change,
        },
        ("increase", _) => IndicatorKernel::Increase {
            repeat: p(0), direction: cmd.args[1].as_i64() as i32,
        },
        ("vwma", _) => IndicatorKernel::VolumeWeightedAverage { period: p(0) },
        ("dpo", _) => IndicatorKernel::DetrendedPrice { period: p(0) },
        ("willr", _) => IndicatorKernel::WilliamsR { period: p(0) },
        ("maxindex" | "minindex" | "minmaxindex", sub) => IndicatorKernel::ExtremeIndex {
            period: p(0), maximum: cmd.name == "maxindex" || sub == Some("max"),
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
        ("stddev", _) => IndicatorKernel::StandardDeviation { period: p(0), multiplier: times(1) },
        ("cog", _) => IndicatorKernel::CenterOfGravity { period: p(0) },
        ("cci", _) => IndicatorKernel::CommodityChannel { period: p(0) },
        ("cmf", _) => IndicatorKernel::ChaikinMoneyFlow { period: p(0) },
        ("vr", _) => IndicatorKernel::VolumeRatio { period: p(0) },
        ("coppock", _) => IndicatorKernel::Coppock { period: p(0), long: p(1), short: p(2) },
        ("mfi", _) => IndicatorKernel::MoneyFlowIndex { period: p(0) },
        ("mass_index", _) => IndicatorKernel::MassIndex { period: p(0) },
        ("kst", _) => IndicatorKernel::Kst,
        ("tsi", _) => IndicatorKernel::Tsi { long: p(0), short: p(1) },
        ("trix", _) => IndicatorKernel::Trix { period: p(0) },
        ("accbands", Some(line @ ("upper" | "lower"))) => IndicatorKernel::AccelerationBand {
            period: p(0), upper: line == "upper",
        },
        ("imi", _) => IndicatorKernel::IntradayMomentum { period: p(0) },
        ("emv", _) => IndicatorKernel::EaseOfMovement { period: p(0) },
        ("ultosc", _) => IndicatorKernel::UltimateOscillator { periods: [p(0), p(1), p(2)] },
        ("wvad", _) => IndicatorKernel::WilliamsVariableAccumulationDistribution { period: p(0) },
        ("beta", _) => IndicatorKernel::Beta { period: p(0) },
        ("relative_vigor", sub) => IndicatorKernel::RelativeVigor {
            period: p(0), signal: sub == Some("signal"),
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
            }.ok_or_else(|| {
                volas_core::VolasError::Value("invalid finite indicator stages".into())
            })?;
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
                let composition = FiniteComposition::percentage(ma(fast, matype)?, ma(slow, matype)?)
                    .ok_or_else(|| {
                            volas_core::VolasError::Value("invalid percentage oscillator stages".into())
                        })?;
                IndicatorKernel::FiniteComposition(composition)
            }
        }
        ("rsv" | "stoch" | "stochf" | "stochrsi", sub) => {
            let (period, stages, rsi_period) = match (cmd.name, sub) {
                ("stoch", Some("d")) => {
                    (p(0), [Some(ma(p(1), p(2))?), Some(ma(p(3), p(4))?)], None)
                }
                ("stoch", _) | ("stochf", Some("d")) => (p(0), [Some(ma(p(1), p(2))?), None], None),
                ("stochrsi", sub) => (p(1), [sub.filter(|line| *line == "d").map(|_| ma(p(2), p(3))).transpose()?, None], Some(p(0))),
                _ => (p(0), [None; 2], None),
            };
            IndicatorKernel::Stochastic { period, stages, rsi_period }
        }
        ("stoch_momentum", sub) => IndicatorKernel::StochasticMomentum {
            period: p(0), smoothing: p(1), signal: sub.map(|_| p(2)),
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
            IndicatorKernel::Directional { line, period: p(0) }
        }
        ("ht_dcperiod" | "ht_dcphase" | "ht_phasor" | "ht_sine" | "ht_trendline" | "ht_trendmode" | "mama", sub) => {
            let line = match cmd.name {
                "ht_dcperiod" => HilbertLine::DcPeriod,
                "ht_dcphase" => HilbertLine::DcPhase,
                "ht_phasor" => HilbertLine::Phasor,
                "ht_sine" => HilbertLine::Sine,
                "ht_trendline" => HilbertLine::TrendLine,
                "ht_trendmode" => HilbertLine::TrendMode,
                _ => HilbertLine::Mama { fast_limit: times(0), slow_limit: times(1) },
            };
            IndicatorKernel::Hilbert { line, second: sub.is_some() }
        }
        ("ad" | "adosc" | "obv" | "pvt" | "nvi" | "pvi" | "wad", _) => {
            let kind = match cmd.name {
                "ad" => CumulativeVolume::Ad,
                "adosc" => CumulativeVolume::AdOsc { fast: p(0), slow: p(1) },
                "obv" => CumulativeVolume::Obv,
                "pvt" => CumulativeVolume::Pvt,
                "nvi" => CumulativeVolume::Nvi,
                "pvi" => CumulativeVolume::Pvi,
                _ => CumulativeVolume::Wad,
            };
            IndicatorKernel::CumulativeVolume(kind)
        }
        ("t3", _) if times(1) != 0.7 => IndicatorKernel::Tillson { period: p(0), vfactor: times(1) },
        ("ma" | "wma" | "dema" | "tema" | "trima" | "kama" | "t3", _) | ("boll" | "accbands", None) => {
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
            line: if line == "upper" { BollLine::Upper } else { BollLine::Lower },
        },
        ("bbw", _) => IndicatorKernel::Bollinger { period: p(0), times: 2.0, line: BollLine::Width },
        ("sum", _) => sum_kernel(p(0)),
        ("hhv", _) | ("donchian", Some("upper")) | ("minmax", Some("max")) => {
            IndicatorKernel::WindowReduction { period: p(0), reduction: Reduction::Max }
        }
        ("llv", _) | ("donchian", Some("lower")) | ("minmax", Some("min")) => {
            IndicatorKernel::WindowReduction { period: p(0), reduction: Reduction::Min }
        }
        ("var", _) => IndicatorKernel::WindowReduction { period: p(0), reduction: Reduction::Var { ddof: 0 } },
        ("mavp", _) => super::mavp::Mavp::new(cmd.args).kernel()?,
        _ => return Ok(None),
    };
    Ok(Some(kernel))
}

/// The math codec and clock for the bound command's real operand slots.
pub(crate) fn typed_codec(
    cmd: &super::BoundCommand<'_>, options: IndicatorOptions,
) -> Result<Option<(volas_compute::resume::IndicatorCodec, Clock)>> {
    let Some(kernel) = kernel(cmd)? else { return Ok(None); };
    let codec = volas_compute::resume::IndicatorCodec::new(kernel, options)?;
    let clock = codec.clock();
    Ok(Some((codec, clock)))
}

pub(super) fn typed_work_bytes(
    cmd: &super::BoundCommand<'_>, options: IndicatorOptions, rows: usize, prefix: usize,
) -> Result<Option<u128>> {
    let Some((codec, _)) = typed_codec(cmd, options)? else { return Ok(None); };
    if codec.retention_policy() == volas_compute::resume::RetentionPolicy::CoveredPrefix {
        return Ok(Some(0));
    }
    let words = codec.state_words_for_prefix(prefix)?.checked_add(1)
        .ok_or_else(|| volas_core::materialization::capacity_overflow("directive state words"))?;
    let endpoints = 4 * (words as u128 * 16
        + size_of::<crate::live::Checkpoint>() as u128 + volas_compute::StateWords::OWNED_HEADER_BYTES);
    // Block execution reads the typed operands directly. The row flags live
    // beside the output until they are packed into the column's validity.
    // Live ring sessions have a separate admission when a cache row opens one.
    let working = rows as u128 * (size_of::<f64>() + size_of::<bool>()) as u128
        + rows.div_ceil(64) as u128 * 8;
    Ok(Some(codec.peak_state_bytes_for_prefix(prefix)?.saturating_add(endpoints).saturating_add(working)))
}

pub(super) fn layout_buffer<'a>(
    count: usize, inline: &'a mut [RingLayout], large: &'a mut Vec<RingLayout>,
    admit: impl FnOnce(usize) -> Result<()>,
) -> Result<&'a mut [RingLayout]> {
    if count <= inline.len() { return Ok(&mut inline[..count]); }
    admit(count)?;
    volas_core::reserve_row_storage(count, "directive ring layouts", |count| {
        large.try_reserve_exact(count)
    })?;
    large.resize(count, RingLayout::default());
    Ok(large)
}

pub(super) struct TypedInputs<'a> {
    columns: [Option<(Cow<'a, Column>, usize)>; crate::operands::SLOTS],
    len: usize,
    pub(super) bytes: u128,
}

impl<'a> TypedInputs<'a> {
    fn new(ops: &'a Operands<'_>, cmd: &super::BoundCommand<'_>, borrow_range: bool) -> Result<Self> {
        let names = cmd.spec.series;
        let mut columns: [Option<(Cow<'_, Column>, usize)>; crate::operands::SLOTS] =
            std::array::from_fn(|_| None);
        let mut bytes = 0;
        for (slot, name) in names.iter().enumerate() {
            if let Some(prior) = crate::operands::repeated_literal(cmd.series, slot) {
                columns[slot] = columns[prior].clone();
                continue;
            }
            let (input, offset) = if borrow_range {
                ops.input_in(slot, name, bytes)?
            } else {
                (ops.column_in(slot, name, bytes)?, 0)
            };
            if let Cow::Owned(column) = &input { bytes += column.allocated_bytes(); }
            columns[slot] = Some((input, offset));
        }
        Ok(Self { columns, len: names.len(), bytes })
    }

    pub(super) fn columns(&self) -> [&Column; crate::operands::SLOTS] {
        let first = self.columns[0].as_ref().expect("math kernel reads at least one column").0.as_ref();
        self.columns.each_ref().map(|entry| entry.as_ref().map_or(first, |(column, _)| column.as_ref()))
    }

    pub(super) fn capture_range(&self, ops: &Operands<'_>) -> Option<(usize, std::ops::Range<usize>)> {
        let (first, offset) = self.columns[0].as_ref()?;
        if self.columns[..self.len].iter().flatten().any(|(column, at)| at != offset || column.len() != first.len()) {
            return None;
        }
        Some((ops.origin().checked_sub(*offset)?, *offset..*offset + ops.len()))
    }

    pub(super) fn for_capture(ops: &'a Operands<'_>, cmd: &super::BoundCommand<'_>) -> Result<Self> {
        let mut inputs = Self::new(ops, cmd, true)?;
        if inputs.capture_range(ops).is_some() { return Ok(inputs); }
        for (column, offset) in inputs.columns[..inputs.len].iter_mut().flatten() {
            let end = *offset + ops.len();
            if *offset == 0 && end == column.len() { continue; }
            let workspace = ops.frame().with_resident(inputs.bytes).storage();
            let slice = crate::exec::slice_operand(column, *offset, end, &workspace)?;
            if let Cow::Owned(column) = column { inputs.bytes -= column.allocated_bytes(); }
            inputs.bytes += slice.allocated_bytes();
            *column = Cow::Owned(slice);
            *offset = 0;
        }
        Ok(inputs)
    }

    fn row(&self, row: usize) -> Result<[Scalar; crate::operands::SLOTS]> {
        let mut cells = [Scalar::NA(DType::F64); crate::operands::SLOTS];
        for (cell, input) in cells.iter_mut().zip(&self.columns[..self.len]) {
            let (column, offset) = input.as_ref().expect("resolved math operand");
            *cell = column.numeric_scalar_at(offset + row)?;
        }
        Ok(cells)
    }
}

pub(super) use volas_compute::resume::input_error_at_row as row_error;

pub(super) fn resume_value(result: Result<StepOutcome>, row: usize) -> Result<Option<Option<f64>>> {
    match result {
        Ok(StepOutcome::Value(value)) => Ok(Some(value)),
        Ok(StepOutcome::RescaleDeclined) => Ok(None),
        Err(error) => Err(row_error(error, row)),
    }
}

pub(crate) fn typed_values(ops: &Operands<'_>, cmd: &super::BoundCommand<'_>) -> Result<Option<Column>> {
    let frame = ops.frame();
    let Some((codec, _)) = typed_codec(cmd, frame.options())? else { return Ok(None); };
    if let [name] = cmd.spec.series {
        let input = ops.column_in(0, name, 0)?;
        let owned = match &input {
            Cow::Owned(column) => column.allocated_bytes(),
            Cow::Borrowed(_) => 0,
        };
        let mut budget = frame.with_resident(owned).sub_budget(ops.len())?;
        return codec.column(&[&input], ops.origin(), &mut budget).map(Some);
    }
    let inputs = TypedInputs::new(ops, cmd, false)?;
    let mut budget = frame.with_resident(inputs.bytes).sub_budget(ops.len())?;
    codec.column(&inputs.columns()[..inputs.len], ops.origin(), &mut budget)
        .map(Some)
}

pub(super) fn typed_pass(
    ops: &Operands<'_>, cmd: &super::BoundCommand<'_>, marks: &[usize], periodic: bool,
) -> Result<Option<super::states::WithAnchors>> {
    let Some((codec, _)) = typed_codec(cmd, ops.frame().options())? else { return Ok(None); };
    let storage = ops.frame().storage();
    let inputs = TypedInputs::for_capture(ops, cmd)?;
    let (origin, rows) = inputs.capture_range(ops).expect("resolved capture range");
    let columns = inputs.columns();
    let mut marks = marks;
    if periodic {
        if let Some(&last) = marks.last() {
            if let Some(earliest) = codec.earliest_seeded_mark(&columns[..inputs.len], rows.start..rows.start + last) {
                marks = &marks[marks.partition_point(|&mark| mark < earliest)..];
            }
        }
    }
    let storage = storage.with_resident(inputs.bytes);
    let first_mark = marks.first().map(|&end| end - 1);
    let mut shifted = Vec::new();
    let covered = codec.retention_policy() == volas_compute::resume::RetentionPolicy::CoveredPrefix;
    let offset = if covered { ops.origin() } else { rows.start };
    let marks = if offset == 0 || marks.is_empty() { marks } else {
        shifted = storage.alloc_vec(marks.len(), 0)?;
        shifted.extend(marks.iter().map(|end| offset + end));
        &shifted
    };
    let mark_bytes = shifted.capacity() as u128 * size_of::<usize>() as u128;
    let storage = storage.with_resident(mark_bytes);
    let volas_compute::resume::KernelPass { values, after: raw_after, before: raw_before, points: raw_points } =
        if covered {
            let end = ops.origin() + ops.len();
            let keep_from = super::mavp::keep_from(ops.frame(), cmd, ops.origin(), end);
            let source = super::mavp::source(&inputs, ops, keep_from)?;
            super::mavp::capture(&codec, &source, ops.origin()..end, marks, &storage)?
        } else {
            codec.capture_pass(&columns[..inputs.len], origin, rows, marks, &storage)?
        };
    drop(shifted);
    drop(inputs);
    let output_frame = ops.frame().with_resident(values.allocated_bytes());
    let frame = output_frame.with_resident(raw_points.allocated_bytes());
    let pack = |mut words: Vec<f64>, other: u128, present| {
        (present && !words.is_empty()).then(|| {
            if words.capacity() != words.len() + 1 {
                return super::state::wrap_typed(frame.with_resident(other + words.capacity() as u128 * 8), &words);
            }
                words.insert(0, super::state::TYPED_NODE);
            Ok(words)
        }).transpose()
    };
    let after = pack(raw_after, raw_before.capacity() as u128 * 8, ops.len() > 0)?;
    let after_bytes = after.as_ref().map_or(0, Vec::capacity) as u128 * 8;
    let before = pack(raw_before, after_bytes, ops.len() > 1)?;
    if raw_points.is_empty() { return Ok(Some((values, after, before, Default::default()))); }
    let finish = output_frame.with_resident(after_bytes + before.as_ref().map_or(0, Vec::capacity) as u128 * 8)
        .storage();
    let build = finish.with_resident(raw_points.allocated_bytes());
    // Periodic checkpoints for observation-seeded kernels begin after the actual
    // seed, which can occur later than the physical lookback.
    let first_output = if periodic && codec.periodic_marks_wait_for_seed()
        && first_mark.is_some_and(|row| !values.is_valid(row))
    {
        (0..values.len()).find(|&row| values.is_valid(row)).unwrap_or(values.len())
    } else {
        0
    };
    let retained = || {
        raw_points.iter().filter(|(end, _)| *end > ops.origin() + first_output)
    };
    let (count, word_count, max_width) = retained().fold((0, 0usize, 0), |(count, total, max), (_, words)| {
        let width = words.len() + 1;
        (count + 1, total.saturating_add(width), max.max(width))
    });
    if count == 0 { return Ok(Some((values, after, before, Default::default()))); }
    let mut points = if max_width.saturating_mul(count) == word_count {
        super::state::FramedPoints::try_with_uniform(count, max_width, build)?
    } else {
        super::state::FramedPoints::try_with_plan(count, word_count, build)?
    };
    for (end, words) in retained() {
        let end = end.checked_sub(ops.origin()).ok_or_else(|| volas_core::VolasError::Value("invalid directive mark".into()))?;
        points.push_typed(end, words)?;
    }
    drop(raw_points);
    Ok(Some((values, after, before, points.finish_in(finish)?)))
}

pub(super) fn typed_capture(
    ops: &Operands<'_>, cmd: &super::BoundCommand<'_>,
) -> Result<Option<Vec<f64>>> {
    let Some((codec, _)) = typed_codec(cmd, ops.frame().options())? else { return Ok(None); };
    if codec.retention_policy() == volas_compute::resume::RetentionPolicy::CoveredPrefix {
        let inputs = TypedInputs::for_capture(ops, cmd)?;
        let storage = ops.frame().with_resident(inputs.bytes).storage();
        let end = ops.origin() + ops.len();
        let source = super::mavp::source(&inputs, ops, end)?;
        let pass = super::mavp::capture(&codec, &source, ops.origin()..end, &[], &storage)?;
        return super::state::wrap_typed(
            ops.frame().with_resident(inputs.bytes + pass.values.allocated_bytes()
                + (pass.before.capacity() + pass.after.capacity()) as u128 * 8),
            &pass.after,
        ).map(Some);
    }
    let inputs = TypedInputs::for_capture(ops, cmd)?;
    let (origin, rows) = inputs.capture_range(ops).expect("resolved capture range");
    let frame = ops.frame().with_resident(inputs.bytes);
    let storage = frame.storage();
    let state = codec.capture(&inputs.columns()[..inputs.len], origin, rows, &storage)?;
    drop(inputs);
    write_typed(ops.frame(), &codec, &state, 0).map(Some)
}

fn write_typed(
    frame: Frame<'_>, codec: &volas_compute::resume::IndicatorCodec,
    state: &volas_compute::resume::IndicatorState, resident: u128,
) -> Result<Vec<f64>> {
    let len = state.word_len().checked_add(1)
        .ok_or_else(|| volas_core::materialization::capacity_overflow("directive state words"))?;
    let cursor = state.cursor();
    let activity = codec.peak_state_bytes_for_prefix(cursor.next_row - cursor.history_start)?;
    let mut words = frame.repeat(0.0, len, "directive state words", resident.saturating_add(activity))?;
    words[0] = super::state::TYPED_NODE;
    codec.write_words(state, &mut words[1..])?;
    Ok(words)
}

/// Replay a fixed kernel over already evaluated operands and optionally keep
/// the state at a cut inside the replay span.
pub(super) fn replay_window_stage(
    ops: &Operands<'_>,
    cmd: &super::BoundCommand<'_>,
    codec: &volas_compute::resume::IndicatorCodec,
    prior: &[f64],
    mark: Option<usize>,
) -> Result<(Column, Option<Vec<f64>>)> {
    let invalid = || volas_core::VolasError::Value("invalid typed checkpoint stage".into());
    let words = super::state::typed_words(prior).ok_or_else(invalid)?;
    let inputs = TypedInputs::new(ops, cmd, false)?;
    let frame = ops.frame().with_resident(inputs.bytes);
    let storage = frame.storage();
    let mut state = codec.restore(words, &storage)?;
    if state.cursor().next_row != ops.origin() {
        return Err(invalid());
    }
    let mut saved = mark.map(|end| {
        let prefix = ops.origin() + end - state.cursor().history_start;
        let width = codec.state_words_for_prefix(prefix)?.checked_add(1)
            .ok_or_else(|| volas_core::materialization::capacity_overflow("checkpoint stage words"))?;
        let activity = codec.peak_state_bytes_for_prefix(prefix)?;
        storage.alloc_vec(width, activity)
    }).transpose()?;
    let mark_bytes = saved.as_ref().map_or(0, Vec::capacity) as u128 * size_of::<f64>() as u128;
    let output = collect_rows(0..ops.len(), codec.output_dtype(), &storage.with_resident(mark_bytes), |row, workspace| {
        let absolute = ops.origin() + row;
        let cells = inputs.row(row)?;
        let value = resume_value(codec.advance_scalar_row(&mut state, absolute, &cells[..inputs.len], codec.clock(), workspace), absolute)?;
        if mark == Some(row + 1) {
            let width = state.word_len().checked_add(1)
                .ok_or_else(|| volas_core::materialization::capacity_overflow("checkpoint stage words"))?;
            let words = saved.as_mut().expect("admitted checkpoint stage mark");
            if width > words.capacity() { return Err(invalid()); }
            words.resize(width, 0.0);
            words[0] = super::state::TYPED_NODE;
            codec.write_words(&state, &mut words[1..])?;
        }
        Ok(value)
    })?.ok_or_else(invalid)?;
    Ok((output, saved))
}

pub(super) fn resume_typed(
    frame: Frame<'_>, node: &Ast, cmd: &super::BoundCommand<'_>, prior: &[f64],
    rows: std::ops::Range<usize>, since: usize,
) -> Result<Option<(Column, Vec<f64>)>> {
    let Some((codec, clock)) = typed_codec(cmd, frame.options())? else { return Ok(None); };
    let Some(words) = super::state::typed_words(prior) else { return Ok(None); };
    let Some(first) = frame.origin().checked_add(rows.start) else { return Ok(None); };
    let Ok(cursor) = codec.inspect_words(words.len(), |i| words[i]) else { return Ok(None); };
    if cursor.history_start != since || cursor.next_row != first || rows.end > frame.height() { return Ok(None); }
    let crate::types::Continuation::Own(command) = node.continuation() else { return Ok(None); };
    if codec.retention_policy() == volas_compute::resume::RetentionPolicy::CoveredPrefix {
        let start = super::mavp::resume_start(frame, command, rows.start, since);
        let ops = Operands::rows(frame, cmd.series, start, rows.end);
        let keep = super::mavp::keep_from(frame, cmd, ops.origin(), frame.origin() + rows.end);
        let mut work = continued!(super::mavp::Continuation::restore(frame, cmd, &codec, words, &ops, keep)?);
        return work.resume_rows(rows);
    }
    let start = super::window_start(command, rows.start);
    let ops = Operands::rows(frame, cmd.series, start, rows.end);
    let inputs = TypedInputs::new(&ops, cmd, true)?;
    let advancing = frame.with_resident(inputs.bytes);
    let prefix = first - since + rows.len();
    let storage = advancing.storage();
    let mut state = codec.restore(words, &storage)?;
    // Reserve the successor record through the row loop so numerical recovery
    // cannot use the part of the request needed to return the continuation.
    let terminal = (codec.state_words_for_prefix(prefix)? as u128 + 1) * 8;
    let advance = storage.with_resident(terminal);
    let output = continued!(collect_rows(rows.start - start..rows.end - start, codec.output_dtype(), &advance, |row, workspace| {
        let cells = inputs.row(row)?;
        let absolute = ops.origin().checked_add(row)
            .ok_or_else(|| VolasError::Value("invalid observation row".into()))?;
        resume_value(codec.advance_scalar_row(&mut state, absolute, &cells[..inputs.len], clock, workspace), absolute)
    })?);
    drop(inputs);
    let next = write_typed(frame, &codec, &state, output.allocated_bytes())?;
    Ok(Some((output, next)))
}

pub(super) fn collect_rows(
    rows: std::ops::Range<usize>,
    dtype: DType,
    storage: &volas_core::materialization::AdmittedWorkspace,
    mut advance: impl FnMut(usize, &volas_core::materialization::AdmittedWorkspace) -> Result<Option<Option<f64>>>,
) -> Result<Option<Column>> {
    let rows_len = rows.len();
    let mut values = storage.with_role("directive continuation output values").alloc_vec(rows_len, 0)?;
    let allocated = values.capacity() as u128 * 8;
    let mut valid = storage.alloc_vec(rows_len, allocated)?;
    let output_bytes = row_output_bytes(&values, &valid, rows_len);
    storage.check(rows_len, output_bytes)?;
    let workspace = storage.with_resident(output_bytes);
    for row in rows {
        let value = continued!(advance(row, &workspace)?);
        valid.push(value.is_some());
        values.push(value.unwrap_or(0.0));
    }
    let valid = Validity::from_valid_iter(values.len(), valid)?;
    if dtype == DType::Bool {
        let bools: Vec<bool> = values.into_iter().map(|v| v != 0.0).collect();
        Column::bool_with(bools, valid).map(Some)
    } else {
        Column::f64_with(values, valid).map(Some)
    }
}

pub(super) fn row_output_bytes(values: &Vec<f64>, valid: &Vec<bool>, rows: usize) -> u128 {
    let output = volas_core::BufferKind::FixedColumn {
        dtype: DType::F64, rows, spare: 0,
        validity: volas_core::ValiditySpec::Bitmap { rows },
    };
    output.bytes()
        + values.capacity().saturating_sub(rows) as u128 * size_of::<f64>() as u128
        + valid.capacity() as u128
        + output.vec_column_owner_bytes().expect("fixed continuation output")
}

pub(super) fn advance_cache_rows<C>(
    ctx: &mut C,
    rows: std::ops::Range<usize>,
    mark: Option<usize>,
    values: &mut Vec<f64>,
    valid: &mut Vec<bool>,
    mut snapshot: impl FnMut(&C, u128) -> Result<Vec<f64>>,
    mut advance: impl FnMut(&mut C, usize, u128) -> Result<Option<Option<f64>>>,
) -> Result<Option<super::states::EndpointWords>> {
    let word_bytes = |words: Option<&Vec<f64>>| words.map_or(0, Vec::capacity) as u128 * 8;
    let mut before = None;
    let mut marked = None;
    for row in rows.clone() {
        let marked_bytes = word_bytes(marked.as_ref());
        if row + 1 == rows.end {
            before = Some(snapshot(ctx, marked_bytes)?);
        }
        let before_bytes = word_bytes(before.as_ref());
        let value = continued!(advance(ctx, row, marked_bytes + before_bytes)?);
        values.push(value.unwrap_or(0.0));
        valid.push(value.is_some());
        if mark == Some(row + 1) {
            marked = Some(snapshot(ctx, before_bytes)?);
        }
    }
    Ok(Some((before, marked)))
}

/// Values and the explicitly requested checkpoints from one cache continuation.
#[doc(hidden)]
pub struct CacheResume {
    pub output: Column,
    pub final_state: StateBuffer,
    pub before_last: StateBuffer,
    pub marked: Option<Vec<f64>>,
}

/// Reserve output and checkpoint slots within `budget` before advancing a seeded cache entry.
/// `resident` includes any endpoint capacity the budget does not already cover.
#[expect(clippy::too_many_arguments, reason = "the continuation entry admits an explicit range, checkpoint and workspace")]
#[doc(hidden)]
pub fn resume_cache_in(
    df: &crate::live::LiveFrame, node: &Ast, previous: &StateBuffer, rows: std::ops::Range<usize>,
    since: usize, mark: Option<usize>, options: IndicatorOptions, resident: u128,
    budget: &mut volas_core::MemoryBudget,
) -> Result<Option<CacheResume>> {
    let Continuation::Own(cmd) = node.continuation() else { return Ok(None); };
    if rows.is_empty() || rows.end > df.height()
        || mark.is_some_and(|end| end <= rows.start || end > rows.end)
        || !super::holds_operands(df.origin(), node, rows.start, since, options)
    {
        return Ok(None);
    }
    df.check_computed_positions()?;
    let bc = super::bound(cmd);
    crate::exec::special::validate_clocks(&bc, options)?;
    let Some((codec, clock)) = typed_codec(&bc, options)? else { return Ok(None); };
    let snapshot = previous.snapshot_for_resume(resident, budget)?;
    let Some(words) = super::state::typed_words(&snapshot) else { return Ok(None); };
    let Ok(cursor) = codec.inspect_words(words.len(), |i| words[i]) else { return Ok(None); };
    if cursor.history_start != since || Some(cursor.next_row) != df.origin().checked_add(rows.start) { return Ok(None); }
    let snapshot_bytes = if previous.words().is_some() { 0 } else { size_of_val(&*snapshot) as u128 };
    if codec.retention_policy() == volas_compute::resume::RetentionPolicy::CoveredPrefix {
        let ws = budget.workspace("cache resume");
        let frame = Frame::live(df, &ws).with_options(options).with_resident(resident + snapshot_bytes);
        let start = super::mavp::resume_start(frame, cmd, rows.start, since);
        return super::mavp::resume_cache(frame, &bc, &codec, words, rows, mark, start, resident, budget);
    }
    let start = super::window_start(cmd, rows.start);
    let ws = budget.workspace("cache resume");
    let frame = Frame::live(df, &ws).with_options(options);
    let working = rows.end - start;
    let live_bytes = resident + snapshot_bytes;
    let prefix = df.origin() + rows.end - cursor.history_start;
    let storage = super::plan::DirectiveExecPlan::resume_storage_in(frame, node, working, prefix, words.len(), live_bytes, budget)?;
    let frame = frame.with_storage(&storage).with_resident(live_bytes);
    let ops = Operands::rows(frame, bc.series, start, rows.end);
    let inputs = TypedInputs::new(&ops, &bc, true)?;
    let frame = frame.with_resident(inputs.bytes);
    let storage = frame.storage();
    let state = codec.restore(words, &storage)?;
    let result = finish_cache_resume(
        state,
        storage,
        0,
        codec.output_dtype(),
        rows,
        mark,
        resident,
        budget,
        |state, extra, output_bytes| write_typed(frame.with_resident(output_bytes), &codec, state, extra),
        |state, row, extra, storage| {
            let observed = inputs.row(row - start)?;
            let candidate = storage.with_resident(extra);
            let absolute = df.origin() + row;
            resume_value(
                codec.advance_scalar_row(
                    state, absolute, &observed[..inputs.len], clock, &candidate,
                ),
                absolute,
            )
        },
    );
    drop(inputs);
    drop(snapshot);
    result
}

#[expect(clippy::too_many_arguments, reason = "shared cache-resume shell for standard and mavp continuations")]
pub(super) fn finish_cache_resume<S>(
    mut state: S,
    storage: volas_core::materialization::AdmittedWorkspace,
    activity_bytes: u128,
    dtype: DType,
    rows: std::ops::Range<usize>,
    mark: Option<usize>,
    resident: u128,
    budget: &mut volas_core::MemoryBudget,
    mut write_state: impl FnMut(&S, u128, u128) -> Result<Vec<f64>>,
    mut advance_row: impl FnMut(&mut S, usize, u128, &volas_core::materialization::AdmittedWorkspace) -> Result<Option<Option<f64>>>,
) -> Result<Option<CacheResume>> {
    let mut values = storage.alloc_vec(rows.len(), 0)?;
    let mut valid = storage.alloc_vec(rows.len(), values.capacity() as u128 * 8)?;
    let output_bytes = row_output_bytes(&values, &valid, rows.len());
    storage.check(rows.len(), output_bytes + activity_bytes)?;
    let storage = storage.with_resident(output_bytes);
    let (before, marked) = continued!(advance_cache_rows(
        &mut state,
        rows.clone(),
        mark,
        &mut values,
        &mut valid,
        |state, extra| write_state(state, extra, output_bytes),
        |state, row, extra| advance_row(state, row, extra, &storage),
    )?);
    let before = before.expect("nonempty cache range");
    let marked_bytes = marked.as_ref().map_or(0, Vec::capacity) as u128 * 8;
    let after = write_state(&state, marked_bytes + before.capacity() as u128 * 8, output_bytes)?;
    drop(state);
    let valid = Validity::from_valid_iter(rows.len(), valid)?;
    let output = if dtype == DType::Bool {
        let bools: Vec<bool> = values.into_iter().map(|v| v != 0.0).collect();
        Column::bool_with(bools, valid)?
    } else {
        Column::f64_with(values, valid)?
    };
    let [Some(final_state), Some(before_last)] = StateBuffer::word_pair_in_budget(
        [Some(after), Some(before)],
        resident + output.allocated_bytes() + marked_bytes,
        budget,
    )? else {
        unreachable!("both endpoints were captured");
    };
    Ok(Some(CacheResume { output, final_state, before_last, marked }))
}
