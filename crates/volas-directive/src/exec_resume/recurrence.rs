//! Keep compute-owned recurrence state live between explicit snapshots.

use std::borrow::Cow;

use crate::exec::{arg_f64, arg_usize};
use crate::operands::{Frame, Operands};
use crate::types::{Ast, Continuation};
use volas_compute::raw::indicators::{SmoothingCodec, VolatilityCodec};
use volas_core::dataframe::{RingLayout, StateBuffer};
use volas_core::materialization::StateWorkspace;
use volas_core::{Clock, Column, DType, DataFrame, IndicatorOptions, Result, Scalar, Validity};


pub(super) const CACHE_ENDPOINT_HEADERS: u128 = 2 * StateBuffer::FROZEN_HEADER_BYTES as u128;

pub(super) fn cache_endpoints(
    frame: Frame<'_>, after: Option<Vec<f64>>, before: Option<Vec<f64>>,
) -> Result<[Option<StateBuffer>; 2]> {
    let bytes = [&after, &before].into_iter().flatten()
        .map(|words| StateBuffer::FROZEN_HEADER_BYTES as u128 + words.capacity() as u128 * 8).sum();
    if bytes == 0 { return Ok([None, None]); }
    let storage = frame.storage().expect("cache execution is admitted");
    let mut workspace = StateWorkspace::admit_in(&mut storage.state_credit("cache endpoints", 0, bytes)?)?;
    let mut place = |words: Option<Vec<f64>>| words.map(|words| StateBuffer::from_words_in(words, &mut workspace)).transpose();
    Ok([place(after)?, place(before)?])
}

#[doc(hidden)]
pub fn uses_resume_cache(node: &Ast, options: IndicatorOptions) -> bool {
    let Continuation::Own(cmd) = node.continuation() else { return false; };
    typed_codec(&super::bound(cmd), options).is_ok_and(|codec| codec.is_some())
}

/// The math codec and clock for the bound command's real operand slots.
pub(crate) fn typed_codec(
    cmd: &super::BoundCommand<'_>, options: IndicatorOptions,
) -> Result<Option<(volas_compute::resume::IndicatorCodec, Clock)>> {
    use volas_compute::resume::{IndicatorCodec, IndicatorKernel};
    use volas_compute::raw::indicators::{
        BollLine, CumulativeVolume, DirectionalLine, FiniteComposition, GainLossCodec, HilbertLine,
        KdjLine, LinregLine, MaStage, Momentum, RecursivePpo, oscillator_order,
    };
    use volas_core::Reduction;

    let p = |slot| arg_usize(cmd.args, slot);
    let times = |slot| arg_f64(cmd.args, slot);
    let ma = |period, matype| MaStage::new(period, matype)
        .ok_or_else(|| volas_core::VolasError::Value("invalid moving average".into()));
    let recursive = |kernel| (kernel, options.recursive_clock);
    let trailing = |kernel| (kernel, options.window_clock);
    let (kernel, clock) = match (cmd.name, cmd.sub) {
        ("ema", _) => recursive(IndicatorKernel::Smoothing(SmoothingCodec::ema(p(0)))),
        ("smma", _) => recursive(IndicatorKernel::Smoothing(SmoothingCodec::wilder(p(0)))),
        ("keltner", None) => recursive(IndicatorKernel::Smoothing(SmoothingCodec::keltner_middle(p(0)))),
        ("atr", _) => recursive(IndicatorKernel::Volatility(VolatilityCodec::atr(p(0)))),
        ("natr", _) => recursive(IndicatorKernel::Volatility(VolatilityCodec::natr(p(0)))),
        ("keltner", Some(band)) => recursive(IndicatorKernel::Volatility(VolatilityCodec::keltner(
            p(0), p(1), times(2), band == "upper",
        ))),
        ("kcw", _) => recursive(IndicatorKernel::Volatility(VolatilityCodec::width(p(0), p(1), times(2)))),
        ("supertrend", sub) => recursive(IndicatorKernel::Volatility(VolatilityCodec::supertrend(p(0), times(1), sub.is_some()))),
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
            recursive(IndicatorKernel::MovingAverageDifference { fast, slow, signal, histogram: sub == Some("histogram") })
        }
        ("macd" | "macdfix", sub) => {
            let (fast, slow, signal_slot) = if cmd.name == "macdfix" {
                (12, 26, 0)
            } else {
                (p(0).min(p(1)), p(0).max(p(1)), 2)
            };
            recursive(IndicatorKernel::Macd {
                fast, slow, signal: sub.map(|_| p(signal_slot)), histogram: sub == Some("histogram"),
            })
        }
        ("tr", _) => recursive(IndicatorKernel::TrueRange),
        ("kdj", sub) => {
            let (line, period_d, init) = match sub {
                Some("k") => (KdjLine::K, 1, times(2)),
                Some("d") => (KdjLine::D, p(2), times(3)),
                _ => (KdjLine::J, p(2), times(3)),
            };
            recursive(IndicatorKernel::Kdj { period_rsv: p(0), period_k: p(1), period_d, init, line })
        }
        ("crsi", _) => recursive(IndicatorKernel::ConnorsRsi { rsi_len: p(0), streak_len: p(1), rank_len: p(2) }),
        ("sar", _) => recursive(IndicatorKernel::Sar { acceleration: times(0), maximum: times(1) }),
        ("sarext", _) => recursive(IndicatorKernel::SarExt {
            start_value: times(0), offset_on_reverse: times(1),
            long: [times(2), times(3), times(4)], short: [times(5), times(6), times(7)],
        }),
        ("asi", _) => recursive(IndicatorKernel::AccumulativeSwing { limit: times(0) }),
        ("efi", _) => recursive(IndicatorKernel::ElderForce { period: p(0) }),
        ("hv", _) => recursive(IndicatorKernel::HistoricalVolatility {
            period: p(0), annualization: crate::exec::hv_annualization(cmd.args),
        }),
        ("mom" | "roc" | "rocp" | "rocr" | "rocr100", _) => {
            let metric = match cmd.name {
                "mom" => Momentum::Mom,
                "roc" => Momentum::Roc,
                "rocp" => Momentum::Rocp,
                "rocr" => Momentum::Rocr,
                _ => Momentum::Rocr100,
            };
            recursive(IndicatorKernel::LaggedMomentum { period: p(0), metric })
        }
        ("vwma", _) => trailing(IndicatorKernel::VolumeWeightedAverage { period: p(0) }),
        ("dpo", _) => recursive(IndicatorKernel::DetrendedPrice { period: p(0) }),
        ("willr", _) => recursive(IndicatorKernel::WilliamsR { period: p(0) }),
        ("maxindex" | "minindex" | "minmaxindex", sub) => trailing(IndicatorKernel::ExtremeIndex {
            period: p(0), maximum: cmd.name == "maxindex" || sub == Some("max"),
        }),
        ("linearreg" | "linearreg_slope" | "linearreg_intercept" | "linearreg_angle" | "tsf", _) => {
            let line = match cmd.name {
                "linearreg_slope" => LinregLine::Slope,
                "linearreg_intercept" => LinregLine::Intercept,
                "linearreg_angle" => LinregLine::Angle,
                "tsf" => LinregLine::Forecast,
                _ => LinregLine::Value,
            };
            trailing(IndicatorKernel::LinearRegression { period: p(0), line })
        }
        ("correl", _) => trailing(IndicatorKernel::Correlation { period: p(0) }),
        ("stddev", _) => trailing(IndicatorKernel::StandardDeviation { period: p(0), multiplier: times(1) }),
        ("cog", _) => trailing(IndicatorKernel::CenterOfGravity { period: p(0) }),
        ("avgprice", _) => recursive(IndicatorKernel::AveragePrice),
        ("medprice", _) => recursive(IndicatorKernel::MedianPrice),
        ("typprice", _) => recursive(IndicatorKernel::TypicalPrice),
        ("wclprice", _) => recursive(IndicatorKernel::WeightedClosePrice),
        ("bop", _) => recursive(IndicatorKernel::BalanceOfPower),
        ("hma" | "bbi" | "dkx", sub) => {
            let composition = match cmd.name {
                "hma" => FiniteComposition::hma(p(0)),
                "bbi" => FiniteComposition::bbi([p(0), p(1), p(2), p(3)]),
                _ => FiniteComposition::dkx(sub.map(|_| p(0))),
            }.ok_or_else(|| volas_core::VolasError::Value("invalid finite indicator stages".into()))?;
            trailing(IndicatorKernel::FiniteComposition(composition))
        }
        ("ppo" | "bias", _) => {
            let (fast, slow, matype) = if cmd.name == "bias" {
                (1, p(0), 0)
            } else {
                (p(0).min(p(1)), p(0).max(p(1)), p(2))
            };
            if let Some(ppo) = RecursivePpo::new(fast, slow, matype) {
                recursive(IndicatorKernel::RecursivePpo(ppo))
            } else {
                let composition = FiniteComposition::percentage(ma(fast, matype)?, ma(slow, matype)?)
                    .ok_or_else(|| volas_core::VolasError::Value("invalid percentage oscillator stages".into()))?;
                trailing(IndicatorKernel::FiniteComposition(composition))
            }
        }
        ("rsv" | "stoch" | "stochf" | "stochrsi", sub) => {
            let (period, stages, rsi_period) = match (cmd.name, sub) {
                ("stoch", Some("d")) => (p(0), [Some(ma(p(1), p(2))?), Some(ma(p(3), p(4))?)], None),
                ("stoch", _) | ("stochf", Some("d")) => (p(0), [Some(ma(p(1), p(2))?), None], None),
                ("stochrsi", sub) => (p(1), [sub.filter(|line| *line == "d").map(|_| ma(p(2), p(3))).transpose()?, None], Some(p(0))),
                _ => (p(0), [None; 2], None),
            };
            recursive(IndicatorKernel::Stochastic { period, stages, rsi_period })
        }
        ("stoch_momentum", sub) => recursive(IndicatorKernel::StochasticMomentum {
            period: p(0), smoothing: p(1), signal: sub.map(|_| p(2)),
        }),
        ("rsi", _) => recursive(IndicatorKernel::GainLoss(GainLossCodec::rsi(p(0)))),
        ("cmo", _) => recursive(IndicatorKernel::GainLoss(GainLossCodec::cmo(p(0)))),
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
            recursive(IndicatorKernel::Directional { line, period: p(0) })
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
            recursive(IndicatorKernel::Hilbert { line, second: sub.is_some() })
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
            recursive(IndicatorKernel::CumulativeVolume(kind))
        }
        ("t3", _) if times(1) != 0.7 => recursive(IndicatorKernel::Tillson { period: p(0), vfactor: times(1) }),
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
            let kernel = IndicatorKernel::MovingAverage(ma(p(0), matype)?);
            if volas_compute::raw::indicators::is_recursive_generic_ma(p(0), matype) {
                recursive(kernel)
            } else {
                trailing(kernel)
            }
        }
        ("boll", Some(line @ ("upper" | "lower"))) => trailing(IndicatorKernel::Bollinger {
            period: p(0),
            times: times(1),
            line: if line == "upper" { BollLine::Upper } else { BollLine::Lower },
        }),
        ("bbw", _) => trailing(IndicatorKernel::Bollinger { period: p(0), times: 2.0, line: BollLine::Width }),
        ("sum", _) => trailing(IndicatorKernel::WindowReduction { period: p(0), reduction: Reduction::Sum }),
        ("var", _) => trailing(IndicatorKernel::WindowReduction { period: p(0), reduction: Reduction::Var { ddof: 0 } }),
        ("mavp", _) => return super::mavp::Mavp::new(cmd.args).codec(options).map(Some),
        _ => return Ok(None),
    };
    Ok(Some((IndicatorCodec::new(kernel, options)?, clock)))
}

pub(super) fn typed_work_bytes(
    cmd: &super::BoundCommand<'_>, options: IndicatorOptions, rows: usize, marks: usize,
) -> Result<Option<u128>> {
    let Some((codec, _)) = typed_codec(cmd, options)? else { return Ok(None); };
    let words = codec.max_state_words()?.checked_add(1)
        .ok_or_else(|| volas_core::VolasError::Memory("directive state words overflow".into()))?;
    let endpoints = (marks as u128 + 4) * (words as u128 * 16
        + size_of::<volas_core::Checkpoint>() as u128 + volas_core::StateWords::OWNED_HEADER_BYTES);
    let cells = rows as u128 * (cmd.spec.series.len() as u128 + 1);
    let working = cells * 16 + rows.div_ceil(64) as u128 * 8;
    let count = codec.ring_node_count()?;
    let mut inline = [RingLayout::default(); RingLayout::INLINE_NODES];
    let mut large = Vec::new();
    let layouts = layout_buffer(count, &mut inline, &mut large, |count| {
        volas_core::admit_storage::<RingLayout>(count, "directive ring layouts")
    })?;
    codec.ring_layouts(layouts)?;
    let live = layouts.iter().try_fold(0u128, |bytes, layout| {
        layout.live_bytes().map(|live| bytes.saturating_add(live))
    })?;
    let opening = if count == 0 { 0 } else {
        RingLayout::HEADER_BYTES + count as u128 * RingLayout::SEED_BYTES_PER_NODE
    };
    let descriptors = large.capacity() as u128 * size_of::<RingLayout>() as u128;
    Ok(Some(codec.peak_state_bytes()?.saturating_add(endpoints).saturating_add(working)
        .saturating_add(live).saturating_add(opening).saturating_add(descriptors)))
}

pub(super) fn layout_buffer<'a>(
    count: usize, inline: &'a mut [RingLayout], large: &'a mut Vec<RingLayout>,
    admit: impl FnOnce(usize) -> Result<()>,
) -> Result<&'a mut [RingLayout]> {
    if count <= inline.len() { return Ok(&mut inline[..count]); }
    admit(count)?;
    volas_core::reserve_row_storage(count, "directive ring layouts", |count| large.try_reserve_exact(count))?;
    large.resize(count, RingLayout::default());
    Ok(large)
}

struct TypedInputs<'a> {
    columns: [Option<Cow<'a, Column>>; crate::operands::SLOTS],
    len: usize,
    bytes: u128,
}

impl<'a> TypedInputs<'a> {
    fn new(ops: &'a Operands<'_>, cmd: &super::BoundCommand<'_>) -> Result<Self> {
        let names = cmd.spec.series;
        let mut columns = std::array::from_fn(|_| None);
        let mut bytes = 0;
        for (slot, name) in names.iter().enumerate() {
            let input = ops.column_in(slot, name, bytes)?;
            if let Cow::Owned(column) = &input { bytes += column.storage_bytes(); }
            columns[slot] = Some(input);
        }
        order_kernel_inputs(cmd.name, &mut columns);
        Ok(Self { columns, len: names.len(), bytes })
    }

    fn columns(&self) -> [&Column; crate::operands::SLOTS] {
        let first = self.columns[0].as_deref().expect("math kernel reads at least one column");
        self.columns.each_ref().map(|entry| entry.as_deref().unwrap_or(first))
    }
}

pub(super) fn order_kernel_inputs<T>(name: &str, inputs: &mut [T]) {
    if name == "dkx" {
        // The directive binds O,H,L,C; the finite composition reads C,L,O,H.
        inputs[..4].reverse();
        inputs.swap(2, 3);
    }
}

fn column_inputs(columns: &[&Column], row: usize) -> Result<[Scalar; crate::operands::SLOTS]> {
    let mut cells = [Scalar::NA(DType::F64); crate::operands::SLOTS];
    for (cell, column) in cells.iter_mut().zip(columns) {
        *cell = column.numeric_scalar_at(row)?;
    }
    Ok(cells)
}

pub(super) use volas_compute::missing::input_error_at_row as row_error;

pub(crate) fn typed_values(ops: &Operands<'_>, cmd: &super::BoundCommand<'_>) -> Result<Option<Column>> {
    let Some((codec, _)) = typed_codec(cmd, ops.frame().options())? else { return Ok(None); };
    let inputs = TypedInputs::new(ops, cmd)?;
    let frame = ops.frame().with_resident(inputs.bytes);
    let cap = frame.storage().map(|workspace| workspace.remaining_bytes().unwrap_or(0));
    let mut budget = volas_core::MemoryBudget::with_cap(cap);
    codec.column(&inputs.columns()[..inputs.len], ops.origin(), &mut budget)
        .map(Some)
}

fn typed_workspace(
    cmd: &super::BoundCommand<'_>, options: IndicatorOptions, rows: usize,
) -> Result<volas_core::materialization::AdmittedWorkspace> {
    use volas_core::materialization::{MaterializationPlan, MemoryBudget};
    let bytes = typed_work_bytes(cmd, options, rows, 0)?.expect("admitting a typed command");
    let mut plan = MaterializationPlan::new("directive math state", rows);
    let slot = plan.push_workspace(0, bytes);
    let mut admitted = plan.admit(&mut MemoryBudget::host_default())?;
    let workspace = admitted.workspace(slot)?;
    admitted.finish();
    Ok(workspace)
}

pub(super) fn typed_pass(
    ops: &Operands<'_>, cmd: &super::BoundCommand<'_>, marks: &[usize],
) -> Result<Option<super::states::WithAnchors>> {
    let Some((codec, _)) = typed_codec(cmd, ops.frame().options())? else { return Ok(None); };
    let storage = ops.frame().storage().expect("checkpoint pass has an admitted workspace");
    let inputs = TypedInputs::new(ops, cmd)?;
    let storage = storage.with_resident(inputs.bytes);
    let columns = inputs.columns();
    let pass = if cmd.name == "mavp" {
        super::mavp::Mavp::new(cmd.args).with_storage(Some(storage)).pass(
            columns[0], columns[1], ops.origin(), marks, ops.frame().options(),
        )?.expect("MAVP math pass")
    } else {
        codec.capture_pass(&columns[..inputs.len], ops.origin(), 0..ops.len(), marks, &storage)?
    };
    let frame = ops.frame().with_resident(inputs.bytes + pass.allocated_bytes());
    let pack = |words: &[f64]| super::state::wrap_typed(frame, words);
    let after = (ops.len() > 0 && !pass.after.is_empty()).then(|| pack(&pass.after)).transpose()?;
    let before = (ops.len() > 1 && !pass.before.is_empty()).then(|| pack(&pass.before)).transpose()?;
    let live = (after.as_ref().map_or(0, Vec::capacity) + before.as_ref().map_or(0, Vec::capacity)) as u128 * 8;
    let frame = frame.with_resident(live);
    let mut points = frame.alloc(pass.points.len(), "directive checkpoints", 0)?;
    let mut bytes = points.capacity() as u128 * size_of::<(usize, volas_core::StateWords)>() as u128;
    for (end, words) in pass.points.iter() {
        let frame = frame.with_resident(bytes);
        let words = super::history::freeze(frame, super::state::wrap_typed(frame, words)?)?;
        bytes += size_of_val(&*words) as u128 + volas_core::StateWords::OWNED_HEADER_BYTES;
        let end = end.checked_sub(ops.origin()).ok_or_else(|| volas_core::VolasError::Value("invalid directive mark".into()))?;
        points.push((end, words));
    }
    Ok(Some((pass.values, after, before, points)))
}

pub(super) fn typed_capture(
    ops: &Operands<'_>, cmd: &super::BoundCommand<'_>,
) -> Result<Option<Vec<f64>>> {
    let Some((codec, _)) = typed_codec(cmd, ops.frame().options())? else { return Ok(None); };
    let inputs = TypedInputs::new(ops, cmd)?;
    let frame = ops.frame().with_resident(inputs.bytes);
    let storage = frame.storage().expect("checkpoint capture has an admitted workspace");
    let state = codec.capture(&inputs.columns()[..inputs.len], ops.origin(), 0..ops.len(), &storage)?;
    write_typed(frame, &codec, &state, 0).map(Some)
}

fn write_typed(
    frame: Frame<'_>, codec: &volas_compute::resume::IndicatorCodec,
    state: &volas_compute::resume::IndicatorState, resident: u128,
) -> Result<Vec<f64>> {
    let len = state.word_len().checked_add(1)
        .ok_or_else(|| volas_core::VolasError::Memory("directive state words overflow".into()))?;
    let mut words = frame.repeat(0.0, len, "directive state words", resident)?;
    words[0] = super::state::TYPED_NODE;
    codec.write_words(state, &mut words[1..])?;
    Ok(words)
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
    let start = super::window_start(command, rows.start);
    let ops = Operands::rows(frame, cmd.series, start, rows.end);
    let inputs = TypedInputs::new(&ops, cmd)?;
    let frame = frame.with_resident(inputs.bytes + size_of_val(prior) as u128);
    let storage = match frame.storage() {
        Some(storage) => storage,
        None => typed_workspace(cmd, frame.options(), rows.end - start)?.with_resident(inputs.bytes + size_of_val(prior) as u128),
    };
    if cmd.name == "mavp" {
        let columns = inputs.columns();
        let mavp = super::mavp::Mavp::new(cmd.args).with_storage(Some(storage));
        let Some((output, next)) = mavp.resume(
            columns[0], columns[1], ops.origin(), rows.start - start, words, frame.options(),
        )? else { return Ok(None); };
        return Ok(Some((output, super::state::wrap_typed(frame.with_resident(next.capacity() as u128 * 8), &next)?)));
    }
    let mut state = codec.restore(words, &storage)?;
    let output = advance_columns(
        &codec, &mut state, &inputs.columns()[..inputs.len], ops.origin(), rows.start - start..rows.end - start,
        clock, &storage,
    )?;
    let next = write_typed(frame, &codec, &state, output.storage_bytes())?;
    Ok(Some((output, next)))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn advance_columns(
    codec: &volas_compute::resume::IndicatorCodec, state: &mut volas_compute::resume::IndicatorState,
    columns: &[&Column], origin: usize, rows: std::ops::Range<usize>, clock: Clock,
    storage: &volas_core::materialization::AdmittedWorkspace,
) -> Result<Column> {
    let rows_len = rows.len();
    let mut values = storage.alloc_vec(rows_len, 0)?;
    let allocated = values.capacity() as u128 * 8;
    let mut valid = storage.alloc_vec(rows_len, allocated)?;
    let output_bytes = allocated + valid.capacity() as u128 + rows_len.div_ceil(64) as u128 * 8;
    storage.check(rows_len, output_bytes)?;
    for row in rows {
        let inputs = column_inputs(columns, row)?;
        let absolute = origin.checked_add(row)
            .ok_or_else(|| volas_core::VolasError::Value("invalid observation row".into()))?;
        let value = codec.advance_scalar_row(&mut *state, absolute, &inputs[..columns.len()], clock, &storage.with_resident(output_bytes)).map_err(|error| row_error(error, absolute))?;
        valid.push(value.is_some());
        values.push(value.unwrap_or(0.0));
    }
    let valid = Validity::from_valid_iter(values.len(), valid)?;
    Column::f64_with(values, valid)
}

pub(super) fn resume_seeded(
    frame: Frame<'_>, node: &Ast, cmd: &super::BoundCommand<'_>, state: &[f64],
    rows: std::ops::Range<usize>, since: usize,
) -> Result<Option<(Column, Vec<f64>)>> {
    resume_typed(frame, node, cmd, state, rows, since)
}

/// Values and the explicitly requested checkpoints from one cache continuation.
#[doc(hidden)]
pub struct CacheResume {
    pub output: Column,
    pub final_state: StateBuffer,
    pub before_last: StateBuffer,
    pub marked: Option<Vec<f64>>,
}

/// Reserve output and checkpoint slots before advancing a seeded cache entry.
#[doc(hidden)]
pub fn resume_cache(
    df: &DataFrame, node: &Ast, previous: &StateBuffer, rows: std::ops::Range<usize>,
    since: usize, mark: Option<usize>, options: IndicatorOptions, resident: u128,
) -> Result<Option<CacheResume>> {
    let Continuation::Own(cmd) = node.continuation() else { return Ok(None); };
    if rows.is_empty() || rows.end > df.height()
        || mark.is_some_and(|end| end <= rows.start || end > rows.end)
        || !super::holds_operands(df, node, rows.start, since, options)
    {
        return Ok(None);
    }
    df.check_computed_positions()?;
    let bc = super::bound(cmd);
    crate::exec::cycle::validate_clocks(&bc, options)?;
    let Some((codec, clock)) = typed_codec(&bc, options)? else { return Ok(None); };
    let resident = resident + previous.allocated_bytes();
    let mut budget = volas_core::MemoryBudget::host_default();
    let snapshot = previous.snapshot(resident.saturating_sub(previous.allocated_bytes()), &mut budget)?;
    let Some(words) = super::state::typed_words(&snapshot) else { return Ok(None); };
    let Ok(cursor) = codec.inspect_words(words.len(), |i| words[i]) else { return Ok(None); };
    if cursor.history_start != since || Some(cursor.next_row) != df.origin().checked_add(rows.start) { return Ok(None); }
    let start = super::window_start(cmd, rows.start);
    let frame = Frame::from(df).with_options(options);
    let working = rows.end - start;
    let live_bytes = resident + size_of_val(&*snapshot) as u128;
    let storage = super::plan::DirectiveExecPlan::resume_storage_in(frame, node, working, words.len(), live_bytes)?;
    let frame = frame.with_storage(Some(&storage)).with_resident(live_bytes);
    let ops = Operands::rows(frame, bc.series, start, rows.end);
    let inputs = TypedInputs::new(&ops, &bc)?;
    let frame = frame.with_resident(inputs.bytes);
    let storage = frame.storage().expect("admitted block continuation");
    let mut state = codec.restore(words, &storage)?;
    let mut values = storage.alloc_vec(rows.len(), 0)?;
    let mut valid = storage.alloc_vec(rows.len(), values.capacity() as u128 * 8)?;
    let values_bytes = values.capacity() as u128 * 8 + valid.capacity() as u128 + rows.len().div_ceil(64) as u128 * 8;
    let frame = frame.with_resident(values_bytes);
    let storage = frame.storage().expect("admitted block output");
    storage.check(rows.len(), 0)?;
    let columns = inputs.columns();
    let mut marked = None;
    let mut before = None;
    for row in rows.clone() {
        let marked_bytes = marked.as_ref().map_or(0, Vec::capacity) as u128 * 8;
        if row + 1 == rows.end {
            before = Some(write_typed(frame, &codec, &state, marked_bytes)?);
        }
        let observed = column_inputs(&columns[..inputs.len], row - start)?;
        let before_bytes = before.as_ref().map_or(0, Vec::capacity) as u128 * 8;
        let candidate = storage.with_resident(marked_bytes + before_bytes);
        let absolute = df.origin() + row;
        let value = codec.advance_scalar_row(&mut state, absolute, &observed[..inputs.len], clock, &candidate)
            .map_err(|error| row_error(error, absolute))?;
        values.push(value.unwrap_or(0.0));
        valid.push(value.is_some());
        if mark == Some(row + 1) {
            marked = Some(write_typed(frame, &codec, &state, before_bytes)?);
        }
    }
    let before = before.expect("nonempty cache range");
    let marked_bytes = marked.as_ref().map_or(0, Vec::capacity) as u128 * 8;
    let after = write_typed(frame, &codec, &state, marked_bytes + before.capacity() as u128 * 8)?;
    let output = Column::f64_with(values, Validity::from_valid_iter(rows.len(), valid)?)?;
    let [Some(final_state), Some(before_last)] = StateBuffer::word_pair_in_budget(
        [Some(after), Some(before)], live_bytes + output.storage_bytes() + marked_bytes, &mut budget,
    )? else { unreachable!("both endpoints were captured"); };
    Ok(Some(CacheResume { output, final_state, before_last, marked }))
}
