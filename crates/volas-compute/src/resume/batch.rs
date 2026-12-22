//! Batch output and checkpoint capture from column ranges.

use std::ops::Range;

mod capture;
mod capture_kernels;

use super::directional::DirectionalStage;
use super::ring::Rolling;
use super::{
    activity::RowInput, invalid_state, mavp,
    pipeline::{PipelineSpec, Projection},
    Activity, IndicatorCodec, IndicatorCursor, IndicatorKernel, IndicatorState, StageSpecs,
};
use crate::buf::{
    alloc_filled, bool_column_from_vec, contiguous_input, dense_batch_output,
    drop_contiguous_array, drop_vec, f64_column_from_vec, stage_contiguous_inputs,
    stage_contiguous_slice, try_dense_batch_output, HeldVec, LazyValidity,
};
use crate::missing::{validate_inputs_at, KernelClock};
use crate::raw::indicators::{DirectionalLine, MaStage};
use crate::Clock;
use volas_core::budget::{try_alloc_exact_vec, MemoryBudget, MemoryReservation};
use volas_core::{Column, DType, NanPolicy, PhysicalRow, Reduction, Result, VolasError};
use volas_numeric::moments::{Dispersion, SlidingDispersion};
use volas_numeric::wide::Wide;

/// Bound column operands anchored at an absolute `origin` row.
#[derive(Clone, Copy)]
pub struct IndicatorInput<'a> {
    pub columns: &'a [&'a Column],
    pub origin: PhysicalRow,
}

/// Request to evaluate and capture checkpoints over an absolute row range.
pub struct CaptureRequest<'a> {
    pub input: IndicatorInput<'a>,
    pub rows: Range<PhysicalRow>,
    pub marks: &'a [PhysicalRow],
    pub initial: Option<&'a IndicatorState>,
}

/// Funded output column, end state, and captured marks from a [`CapturePlan`].
pub struct IndicatorCapture {
    pub values: Column,
    pub end: IndicatorState,
    pub marks: HeldVec<(usize, IndicatorState)>,
}

/// Validated indicator capture plan ready to execute against a [`MemoryReservation`].
pub struct CapturePlan<'a> {
    codec: IndicatorCodec,
    request: CaptureRequest<'a>,
}

impl CapturePlan<'_> {
    pub fn capture(self, res: &mut MemoryReservation) -> Result<IndicatorCapture> {
        self.capture_in(res)
    }
}

impl IndicatorCodec {
    /// Validate `request` and produce a [`CapturePlan`] bound to this codec.
    pub fn prepare_capture<'a>(&self, request: CaptureRequest<'a>) -> Result<CapturePlan<'a>> {
        let origin = request.input.origin.0;
        let row_start = request.rows.start.0;
        let row_end = request.rows.end.0;
        if request.input.columns.len() != self.kernel.inputs() {
            return Err(VolasError::Shape("incorrect number of indicator operands".into()));
        }
        let len = request.input.columns.first().map_or(0, |column| column.len());
        if request.input.columns.iter().any(|column| column.len() != len) {
            return Err(VolasError::Shape("indicator operand lengths differ".into()));
        }
        let input_end = origin.checked_add(len).ok_or_else(invalid_state)?;
        if row_start > row_end || row_start < origin || row_end > input_end {
            return Err(VolasError::Shape("invalid indicator capture range".into()));
        }
        if request.marks.windows(2).any(|w| w[0].0 >= w[1].0)
            || request.marks.iter().any(|mark| mark.0 <= row_start || mark.0 > row_end)
        {
            return Err(VolasError::Value("invalid indicator capture marks".into()));
        }
        if let Some(initial) = request.initial {
            self.require_state(initial)?;
            if initial.next_row() != row_start {
                return Err(invalid_state());
            }
        }
        let local_rows = (row_start - origin)..(row_end - origin);
        if matches!(self.kernel, IndicatorKernel::TtmSqueeze { .. }) {
            crate::missing::validate_numeric_shapes(request.input.columns, &local_rows, origin)?;
        } else {
            self.validate_column_inputs(request.input.columns, origin, &local_rows)?;
        }
        Ok(CapturePlan { codec: self.clone(), request })
    }

    /// Output column dtype produced by this codec.
    pub fn output_dtype(&self) -> volas_core::DType {
        self.kernel.output_dtype()
    }

    /// Whether periodic checkpoints wait until the kernel's first seeded output.
    pub fn periodic_marks_wait_for_seed(&self) -> bool {
        matches!(self.kernel, IndicatorKernel::MovingAverage(stage) if stage.kind().is_ema())
    }

    pub fn capture(&self, inputs: &[&Column], origin: usize, rows: Range<usize>,
        res: &mut MemoryReservation) -> Result<IndicatorState> {
        self.validate_inputs(inputs, origin, &rows)?;
        if let Some(mut dense) = self.dense_mavp(inputs, origin, rows.clone(), res)? {
            for _ in rows { dense.step(); }
            let cursor = dense.cursor();
            return Ok(self.assemble(cursor, dense.into_bank(res)?));
        }
        let mut state = self.start_prefix(origin + rows.start, rows.len(), res)?;
        for row in rows {
            state.step_columns(inputs, origin, row, res)?;
        }
        Ok(state)
    }

    fn dense_mavp<'a>(&self, inputs: &[&'a Column], origin: usize, rows: Range<usize>,
        res: &mut MemoryReservation,
    ) -> Result<Option<mavp::DenseEma<'a>>> {
        if let Some(specs @ StageSpecs::Mavp { .. }) = self.kernel.stage_specs() {
            return mavp::DenseEma::new(specs, inputs, origin, rows, res);
        }
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn eval_ttm_squeeze_column(
        &self,
        high: &Column,
        low: &Column,
        close: &Column,
        origin: usize,
        period: usize,
        bb_mult: f64,
        kc_mult: f64,
        on: bool,
        res: &mut MemoryReservation,
    ) -> Result<Column> {
        if on {
            let hl = [(0, period - 1)];
            let cl = [(0, period)];
            let omit = self.options.nan_policy == NanPolicy::Omit;
            crate::column_kernel::batch::evaluate_projected_in(
                [high, low, close], period, Some([hl.as_slice(), hl.as_slice(), cl.as_slice()]),
                origin, self.options, res, !omit,
                |value| (!omit || !value.is_nan()).then_some(value),
                |bars, res, layout| {
                    crate::raw::indicators::group_b::ttm_squeeze_on_projected(
                        bars, period, [bb_mult, kc_mult], res,
                        omit && self.options.window_clock == Clock::Observations,
                        |row, range| {
                            let position = layout.position(row);
                            let prior = layout.position(row - 1);
                            if high.is_valid(position) && low.is_valid(position) && close.is_valid(prior) {
                                crate::missing::admit_value(Some(range), self.options.nan_policy)
                                    .map_err(|error| crate::missing::input_error_at_row(error, origin + position))?;
                            }
                            Ok(range)
                        },
                    )
                },
            )
        } else {
            crate::raw::indicators::group_b::validate_momentum_period(period)?;
            crate::column_kernel::batch::evaluate_projected_in(
                [high, low, close], period.saturating_sub(1).saturating_mul(2), None,
                origin, self.options, res, true, Some,
                |bars, res, _| crate::raw::indicators::group_b::ttm_squeeze_momentum_in(bars, period, res),
            )
        }
    }

    pub fn column(&self, inputs: &[&Column], origin: PhysicalRow, budget: &mut MemoryBudget) -> Result<Column> {
        let origin = origin.0;
        if let IndicatorKernel::TtmSqueeze { period, bb_mult, kc_mult, on } = self.kernel {
            if inputs.len() != 3 {
                return Err(VolasError::Shape("incorrect number of indicator operands".into()));
            }
            let mut res = budget.try_reserve(0, "indicator column bytes")?;
            return self.eval_ttm_squeeze_column(
                inputs[0], inputs[1], inputs[2], origin, period, bb_mult, kc_mult, on, &mut res,
            );
        }
        let len = inputs.first().map_or(0, |input| input.len());
        self.validate_inputs(inputs, origin, &(0..len))?;
        if len == 0 {
            return Ok(match self.kernel.output_dtype() {
                volas_core::DType::Bool => Column::bool(vec![]),
                _ => Column::f64(vec![]),
            });
        }
        if let Some(codec) = self.kernel.dense_smoothing() {
            let column = inputs[0];
            if let Some(data) = column.as_f64() {
                let period = codec.parameters().1;
                if crate::missing::is_dense_within_band(column)
                    && dense_seed_admitted(data, period) {
                    return dense_batch_output(len, period - 1, budget, |res| {
                        let mut values = alloc_filled(res, len, 0.0, "indicator column bytes")?;
                        codec.dense_values(data, values.as_mut_slice());
                        Ok(values)
                    });
                }
            }
        }
        if crate::missing::is_dense_float(inputs[0]) {
            if let Some(column) = self.contiguous_column(inputs, origin, budget)? {
                return Ok(column);
            }
        }
        self.staged_column(inputs, origin, len, budget)
    }

    fn staged_column(&self, inputs: &[&Column], origin: usize, len: usize, budget: &MemoryBudget) -> Result<Column> {
        let role = "indicator column bytes";
        let mut admitted_output = false;
        let out_dtype = self.kernel.output_dtype();
        let result = (|| {
            let mut res = budget.try_reserve(0, role)?;
            let mut state = self.start_prefix(origin, len, &mut res)?;
            let mut validity = LazyValidity::new(len);
            let col = match out_dtype {
                DType::Bool => {
                    let mut values = try_alloc_exact_vec::<bool>(len, &mut res, role)?;
                    admitted_output = true;
                    for row in 0..len {
                        let value = state.step_columns(inputs, origin, row, &mut res)?;
                        values.push(value.is_some_and(super::decode_bool_word));
                        validity.push(value.is_some(), &mut res)?;
                    }
                    let validity = validity.finish(&mut res)?;
                    bool_column_from_vec(values, validity, &mut res, role)?
                }
                _ => {
                    let mut values = try_alloc_exact_vec::<f64>(len, &mut res, role)?;
                    admitted_output = true;
                    for row in 0..len {
                        let value = state.step_columns(inputs, origin, row, &mut res)?;
                        values.push(value.unwrap_or_default());
                        validity.push(value.is_some(), &mut res)?;
                    }
                    let validity = validity.finish(&mut res)?;
                    f64_column_from_vec(values, validity, &mut res, role)?
                }
            };
            Ok(col)
        })();
        if !admitted_output && self.options.nan_policy == NanPolicy::Raise && matches!(&result, Err(VolasError::Memory(_))) {
            // A failed reservation has no value pass. Check stage-local input
            // errors before returning the budget error.
            self.validate_unadmitted_activity(inputs, origin, 0..len)?;
        }
        result
    }

    fn validate_unadmitted_activity(&self, inputs: &[&Column], origin: usize, rows: Range<usize>) -> Result<()> {
        use super::kernel::RowValidation;
        match self.kernel.row_validation() {
            RowValidation::Batch | RowValidation::UltimateOscillator => Ok(()),
            RowValidation::Rolling => {
                let rolling = self.kernel.rolling().expect("rolling kernel");
                let mut has_price = false;
                let clock = self.clock();
                let prices = rolling.prior_prices();
                let slots = self.kernel.inputs();
                for row in rows {
                    let input = rolling.input(RowInput::Columns { inputs, row }, has_price, clock, self.options.nan_policy)
                        .map_err(|error| crate::missing::input_error_at_row(error, origin + row))?;
                    if clock == Clock::Positions || input[..slots].iter().all(Option::is_some) {
                        has_price = input[prices.clone()].iter().all(Option::is_some);
                    }
                }
                Ok(())
            }
            RowValidation::Directional => {
                let IndicatorKernel::Directional { line, period } = self.kernel else { unreachable!() };
                let mut stage = DirectionalStage::new(line, period);
                for row in rows {
                    stage.advance(origin + row, RowInput::Columns { inputs, row }, self.options)
                        .map_err(|error| crate::missing::input_error_at_row(error, origin + row))?;
                }
                Ok(())
            }
            RowValidation::Activity => {
                let mut activity = Activity::new(&self.kernel).expect("stage-local activity");
                let mut cursor = IndicatorCursor::new(origin + rows.start);
                for row in rows {
                    let absolute = origin + row;
                    let observed = activity.validate_row(&self.kernel, cursor, absolute,
                        RowInput::Columns { inputs, row }, self.options)
                        .map_err(|error| crate::missing::input_error_at_row(error, absolute))?;
                    cursor = cursor.candidate(absolute, observed)?;
                }
                Ok(())
            }
        }
    }

    pub(super) fn contiguous_column(
        &self, inputs: &[&Column], origin: usize, budget: &MemoryBudget,
    ) -> Result<Option<Column>> {
        use crate::missing::{column_seed_ordinary, is_dense_float, is_dense_within_band};
        use crate::raw::indicators as raw;
        let source = inputs[0];
        let len = source.len();
        match &self.kernel {
            IndicatorKernel::Volatility(codec) if inputs.iter().all(|input| is_dense_float(input)) => {
                let cols = <[&Column; 3]>::try_from(inputs).expect("admitted HLC operands");
                let bounded = cols.iter().all(|input| input.input_fact().is_bounded());
                let within_band = cols.iter().all(|input| is_dense_within_band(input));
                dense_batch_output(len, codec.seed_rows().saturating_sub(1), budget, |res| {
                    let [high, low, close] = stage_contiguous_inputs(cols, res)?;
                    let out = codec.dense_pass([&high, &low, &close], bounded, within_band, res);
                    drop_contiguous_array([high, low, close], res);
                    out
                }).map(Some)
            }
            IndicatorKernel::Directional { line, period }
                if inputs.iter().all(|input| is_dense_float(input))
                    && (self.options.nan_policy == NanPolicy::Propagate
                        || inputs.iter().all(|input| input.input_fact().is_bounded()))
                    && (!matches!(line, DirectionalLine::Adxr)
                        || volas_numeric::state_words::decode_unsigned(
                            (origin + len.saturating_sub(1)) as f64,
                        ) == Some(origin + len.saturating_sub(1))) =>
            {
                let bounded = inputs.iter().all(|input| input.input_fact().is_bounded());
                let within_band = inputs.iter().all(|input| is_dense_within_band(input));
                let lookback = match line {
                    DirectionalLine::PlusMovement | DirectionalLine::MinusMovement => {
                        (period - 1).max(1)
                    }
                    DirectionalLine::PlusIndicator
                    | DirectionalLine::MinusIndicator
                    | DirectionalLine::Dx => *period,
                    DirectionalLine::Adx => period.saturating_mul(2).saturating_sub(1),
                    DirectionalLine::Adxr => period.saturating_mul(3).saturating_sub(2),
                };
                if line.movement() {
                    let cols = <[&Column; 2]>::try_from(inputs).expect("admitted HL operands");
                    dense_batch_output(len, lookback, budget, |res| {
                        let [high, low] = stage_contiguous_inputs(cols, res)?;
                        let out = raw::directional_pass(
                            *line, *period, [&high, &low, &[]], within_band, bounded, res,
                        );
                        drop_contiguous_array([high, low], res);
                        out
                    }).map(Some)
                } else {
                    let cols = <[&Column; 3]>::try_from(inputs).expect("admitted HLC operands");
                    dense_batch_output(len, lookback, budget, |res| {
                        let [high, low, close] = stage_contiguous_inputs(cols, res)?;
                        let out = raw::directional_pass(
                            *line, *period, [&high, &low, &close], within_band, bounded, res,
                        );
                        drop_contiguous_array([high, low, close], res);
                        out
                    }).map(Some)
                }
            }
            IndicatorKernel::Sar { acceleration, maximum }
                if inputs.iter().all(|input| is_dense_float(input)) =>
            {
                let cols = <[&Column; 2]>::try_from(inputs).expect("admitted HL operands");
                let proven = cols[0].input_fact().is_bounded()
                    && cols[1].input_fact().is_bounded()
                    && *maximum < 1.0;
                dense_batch_output(len, 1, budget, |res| {
                    let [high, low] = stage_contiguous_inputs(cols, res)?;
                    let out = raw::sar_pass(&high, &low, *acceleration, *maximum, proven, res);
                    drop_contiguous_array([high, low], res);
                    out
                }).map(Some)
            }
            IndicatorKernel::GainLoss(codec) if is_dense_float(source) => {
                let (period, cmo) = codec.parameters();
                let bounded = source.input_fact().is_bounded();
                let within_band = is_dense_within_band(source);
                dense_batch_output(len, period, budget, |res| {
                    let data = contiguous_input(source, res)?;
                    let out = raw::gain_loss_pass(&data, period, cmo, within_band, bounded, res);
                    data.drop_in(res);
                    out
                }).map(Some)
            }
            IndicatorKernel::StandardDeviation { period, multiplier } if is_dense_float(source) => {
                dense_batch_output(len, period - 1, budget, |res| {
                    let data = contiguous_input(source, res)?;
                    let out = dense_stddev_vec(&data, *period, *multiplier, res);
                    data.drop_in(res);
                    out
                }).map(Some)
            }
            IndicatorKernel::WindowReduction { period, reduction: Reduction::Sum }
                if source.as_f64().is_some() && source.input_fact().is_bounded() =>
            {
                dense_sum(source.as_f64().expect("dense F64 input"), *period, budget)
            }
            IndicatorKernel::WindowReduction { period, reduction: Reduction::Mean }
                if is_dense_float(source) =>
            {
                if let Some(data) = source.as_f64().filter(|_| is_dense_within_band(source)) {
                    return dense_batch_output(len, period - 1, budget, |res| {
                        crate::raw::kernels::sma_in_band(data, *period, res)
                    }).map(Some);
                }
                dense_batch_output(len, period - 1, budget, |res| {
                    let data = contiguous_input(source, res)?;
                    let out = crate::raw::kernels::sma_value_kernel(&data, *period, res);
                    data.drop_in(res);
                    out
                }).map(Some)
            }
            IndicatorKernel::WindowReduction {
                period,
                reduction:
                    reduction @ (Reduction::Var { ddof } | Reduction::Std { ddof } | Reduction::Sem { ddof }),
            } if is_dense_float(source) && *period > *ddof => {
                let kind = match reduction {
                    Reduction::Var { .. } => Dispersion::Variance,
                    Reduction::Sem { .. } => Dispersion::StandardError,
                    _ => Dispersion::StandardDeviation,
                };
                let ddof = *ddof;
                dense_batch_output(len, period - 1, budget, |res| {
                    let data = contiguous_input(source, res)?;
                    let out = dense_dispersion_vec(&data, *period, ddof, kind, res);
                    data.drop_in(res);
                    out
                }).map(Some)
            }
            IndicatorKernel::MovingAverage(stage) => {
                if !dense_ma_admitted(stage.kind(), source)
                    || ((stage.kind().is_ema() || stage.kind().is_cascade())
                        && !column_seed_ordinary(source, stage.lookback().saturating_add(1)))
                {
                    return Ok(None);
                }
                let (period, _) = stage.parameters();
                if let Some(data) = source.as_f64().filter(|_| stage.kind().is_sma() && is_dense_within_band(source)) {
                    return dense_batch_output(len, stage.lookback(), budget, |res| {
                        crate::raw::kernels::sma_in_band(data, period, res)
                    }).map(Some);
                }
                dense_batch_output(len, stage.lookback(), budget, |res| {
                    let data = contiguous_input(source, res)?;
                    let out = admitted_generic_ma_vec(&data, *stage, res);
                    data.drop_in(res);
                    out
                }).map(Some)
            }
            IndicatorKernel::Macd { fast, slow, signal, histogram }
                if is_dense_within_band(source)
                    && column_seed_ordinary(
                        source,
                        (slow - 1).saturating_add(signal.map_or(0, |period| period - 1)).saturating_add(1),
                    ) =>
            {
                let lookback = (slow - 1).saturating_add(signal.map_or(0, |period| period - 1));
                dense_batch_output(len, lookback, budget, |res| {
                    let data = contiguous_input(source, res)?;
                    let out = match signal {
                        Some(period) if *histogram => raw::macd_histogram_pass(&data, *fast, *slow, *period, res),
                        Some(period) => raw::macd_signal_pass(&data, *fast, *slow, *period, res),
                        None => raw::macd_pass(&data, *fast, *slow, res),
                    };
                    data.drop_in(res);
                    out
                }).map(Some)
            }
            IndicatorKernel::Bollinger { period, times, line } if is_dense_float(source) => {
                dense_batch_output(len, period - 1, budget, |res| {
                    let data = contiguous_input(source, res)?;
                    let out = raw::boll_band_admitted(&data, *period, *times, *line, res);
                    data.drop_in(res);
                    out
                }).map(Some)
            }
            IndicatorKernel::CommodityChannel { period } if inputs.iter().all(|input| is_dense_within_band(input)) => {
                let cols = <[&Column; 3]>::try_from(inputs).expect("admitted HLC operands");
                dense_batch_output(len, period - 1, budget, |res| {
                    let [high, low, close] = stage_contiguous_inputs(cols, res)?;
                    let out = raw::cci_pass(&high, &low, &close, *period, res);
                    drop_contiguous_array([high, low, close], res);
                    out
                }).map(Some)
            }
            IndicatorKernel::LinearRegression { period, line } if is_dense_float(source) => {
                let bounded = source.input_fact().is_bounded();
                dense_batch_output(len, period - 1, budget, |res| {
                    let data = contiguous_input(source, res)?;
                    let out = raw::linreg_admitted_with(&data, *period, *line, bounded, res);
                    data.drop_in(res);
                    out
                }).map(Some)
            }
            IndicatorKernel::UltimateOscillator { periods } if inputs.iter().all(|input| is_dense_float(input)) => {
                let cols = <[&Column; 3]>::try_from(inputs).expect("admitted HLC operands");
                let lookback = periods[0].max(periods[1]).max(periods[2]);
                dense_batch_output(len, lookback, budget, |res| {
                    let [high, low, close] = stage_contiguous_inputs(cols, res)?;
                    let out = raw::ultosc_pass_with([&high, &low, &close], *periods, origin, false, res);
                    drop_contiguous_array([high, low, close], res);
                    out
                }).map(Some)
            }
            IndicatorKernel::MoneyFlowIndex { period } if inputs.iter().all(|input| is_dense_float(input)) => {
                let cols = <[&Column; 4]>::try_from(inputs).expect("admitted HLCV operands");
                dense_batch_output(len, *period, budget, |res| {
                    let [high, low, close, volume] = stage_contiguous_inputs(cols, res)?;
                    let out = raw::mfi_pass(&high, &low, &close, &volume, *period, origin, res);
                    drop_contiguous_array([high, low, close, volume], res);
                    out
                }).map(Some)
            }
            IndicatorKernel::EaseOfMovement { period } if inputs.iter().all(|input| is_dense_float(input)) => {
                let cols = <[&Column; 3]>::try_from(inputs).expect("admitted HLV operands");
                dense_batch_output(len, *period, budget, |res| {
                    let [high, low, volume] = stage_contiguous_inputs(cols, res)?;
                    let out = raw::emv_pass(&high, &low, &volume, *period, res);
                    drop_contiguous_array([high, low, volume], res);
                    out
                }).map(Some)
            }
            IndicatorKernel::VolumeRatio { period } if inputs.iter().all(|input| is_dense_float(input)) => {
                let cols = <[&Column; 2]>::try_from(inputs).expect("admitted CV operands");
                dense_batch_output(len, *period, budget, |res| {
                    let [close, volume] = stage_contiguous_inputs(cols, res)?;
                    let out = raw::vr_pass_with(&close, &volume, *period, origin, true, res);
                    drop_contiguous_array([close, volume], res);
                    out
                }).map(Some)
            }
            IndicatorKernel::FiniteComposition(composition) => {
                if inputs.iter().any(|input| !is_dense_float(input)) { return Ok(None); }
                dense_batch_output(len, composition.lookback(), budget, |res| {
                    let operands = stage_contiguous_slice(inputs, res)?;
                    let out = composition.series(len, |slot, row| Some(operands[slot][row]), res);
                    drop_contiguous_array(operands, res);
                    out
                }).map(Some)
            }
            IndicatorKernel::MovingAverageDifference { fast, slow, signal, .. } => {
                if !is_dense_within_band(source) { return Ok(None); }
                if signal.is_some() {
                    return Ok(None);
                }
                let lookback = fast.lookback().max(slow.lookback());
                let ema_seeded = |stage: MaStage| stage.kind().is_ema() || stage.kind().is_cascade();
                if (ema_seeded(*fast) || ema_seeded(*slow))
                    && !column_seed_ordinary(source, lookback.saturating_add(1))
                {
                    return Ok(None);
                }
                let (fp, _) = fast.parameters();
                let (sp, _) = slow.parameters();
                if fast.kind().is_ema() && slow.kind().is_ema() && fp <= sp && origin == 0 {
                    return dense_batch_output(len, fp.max(sp) - 1, budget, |res| {
                        let data = contiguous_input(source, res)?;
                        let out = raw::macd_pass(&data, fp, sp, res);
                        data.drop_in(res);
                        out
                    }).map(Some);
                }
                dense_batch_output(len, lookback, budget, |res| {
                    let data = contiguous_input(source, res)?;
                    let out = Self::contiguous_difference(&data, *fast, *slow, res);
                    data.drop_in(res);
                    out
                }).map(Some)
            }
            IndicatorKernel::RecursivePpo(ppo) => {
                crate::column_kernel::technical::ppo_dense_column(*ppo, inputs[0], origin, budget)
            }
            IndicatorKernel::Mavp { min_period, max_period, matype } => {
                if !is_dense_float(inputs[1]) || !dense_ma_admitted(*matype, source) {
                    return Ok(None);
                }
                let stages = (*min_period..=*max_period).map(|period| {
                    MaStage::from_kind(period, *matype).expect("validated moving average period bank")
                });
                let specs = self.kernel.stage_specs().expect("MAVP stages");
                let lookback = stages.clone().next_back().expect("nonempty MAVP bank").lookback();
                if (matype.is_ema() || matype.is_cascade())
                    && !column_seed_ordinary(source, lookback.saturating_add(1))
                {
                    return Ok(None);
                }
                dense_batch_output(len, lookback, budget, |res| {
                    let [data, selectors] = stage_contiguous_inputs([source, inputs[1]], res)?;
                    let result = (|| -> Result<Vec<f64>> {
                        let mut out = alloc_filled(res, len, f64::NAN, "indicator column bytes")?;
                        for stage in stages {
                            let (period, _) = stage.parameters();
                            let selected = |row: usize| {
                                crate::params::mavp_period(selectors[row], *min_period, *max_period) == Some(period)
                            };
                            if !(lookback..len).any(selected) { continue; }
                            let start = mavp::covered::alignment(specs, period - min_period);
                            let values = match admitted_generic_ma_vec(&data[start..], stage, res) {
                                Ok(v) => v,
                                Err(err) => {
                                    drop_vec(out, res);
                                    return Err(err);
                                }
                            };
                            for row in (lookback..len).filter(|&row| selected(row)) {
                                out[row] = values[row - start];
                            }
                            drop_vec(values, res);
                        }
                        Ok(out)
                    })();
                    drop_contiguous_array([data, selectors], res);
                    result
                }).map(Some)
            }
            IndicatorKernel::Tillson { period, vfactor }
                if is_dense_within_band(source)
                    && column_seed_ordinary(source, (period - 1).saturating_mul(6).saturating_add(1)) => {
                dense_batch_output(len, (period - 1).saturating_mul(6), budget, |res| {
                    let data = contiguous_input(source, res)?;
                    let out = raw::t3_admitted_pass(&data, *period, *vfactor, source.input_fact().is_bounded(), res);
                    data.drop_in(res);
                    out
                }).map(Some)
            }
            _ => Ok(None),
        }
    }

    fn contiguous_difference(
        data: &[f64], fast: MaStage, slow: MaStage,
        res: &mut MemoryReservation,
    ) -> Result<Vec<f64>> {
        use crate::raw::exact_average::RollingNumerator;
        let (fp, _) = fast.parameters();
        let (sp, _) = slow.parameters();
        let mut main = admitted_generic_ma_vec(data, fast, res)?;
        let slower = match admitted_generic_ma_vec(data, slow, res) {
            Ok(v) => v,
            Err(err) => {
                drop_vec(main, res);
                return Err(err);
            }
        };
        let mut fast_exact = RollingNumerator::new(data, fp, fast.kind().finite());
        let mut slow_exact = RollingNumerator::new(data, sp, slow.kind().finite());
        for (row, (fast, slow)) in main.iter_mut().zip(slower.iter().copied()).enumerate() {
            let left = fast_exact.as_mut().and_then(|state| state.advance(row));
            let right = slow_exact.as_mut().and_then(|state| state.advance(row));
            *fast = Projection::average(*fast, left).difference(Projection::average(slow, right)).value;
        }
        drop_vec(slower, res);
        Ok(main)
    }

    fn validate_inputs(&self, inputs: &[&Column], origin: usize, rows: &Range<usize>) -> Result<()> {
        if inputs.len() != self.kernel.inputs() {
            return Err(VolasError::Shape("incorrect number of indicator operands".into()));
        }
        origin.checked_add(rows.end).ok_or_else(invalid_state)?;
        self.validate_column_inputs(inputs, origin, rows)
    }

    fn validate_column_inputs(&self, inputs: &[&Column], origin: usize, rows: &Range<usize>) -> Result<()> {
        use super::kernel::RowValidation;
        if let Some(spec) = PipelineSpec::of(&self.kernel) {
            return spec.validate_inputs(inputs, origin, rows, self.options);
        }
        if matches!(self.kernel, IndicatorKernel::Increase { .. }) {
            return crate::missing::validate_numeric_shapes(inputs, rows, origin);
        }
        let validation = self.kernel.row_validation();
        if validation != RowValidation::Batch {
            // Validate the integer domain before stage-local participation.
            validate_inputs_at(inputs, rows, origin, KernelClock::Pointwise, NanPolicy::Propagate)?;
            if validation == RowValidation::UltimateOscillator
                && self.options.nan_policy == NanPolicy::Raise
            {
                let mut close = [0.0; Rolling::CLOSE_WORDS];
                for row in rows.clone() {
                    let (_, next) = Rolling::ultimate_input(row, RowInput::Columns { inputs, row },
                        self.options.window_clock, self.options.nan_policy, &close)
                        .map_err(|error| crate::missing::input_error_at_row(error, origin + row))?;
                    close = next;
                }
            }
            return Ok(());
        }
        validate_inputs_at(inputs, rows, origin, KernelClock::Recursive, self.options.nan_policy)
    }
}

fn dense_ma_admitted(kind: crate::raw::indicators::MaKind, input: &Column) -> bool {
    use crate::raw::indicators::{MaKind, RecursiveKind};
    !matches!(kind, MaKind::Recursive(RecursiveKind::Kama | RecursiveKind::T3))
        || crate::missing::is_dense_within_band(input)
}

fn admitted_generic_ma_vec(
    data: &[f64], stage: MaStage,
    res: &mut MemoryReservation,
) -> Result<Vec<f64>> {
    use crate::raw::indicators::{self as raw, FiniteKind, MaKind, RecursiveKind};
    let (period, _) = stage.parameters();
    match stage.kind() {
        MaKind::Finite(FiniteKind::Wma) => {
            let spill = crate::buf::dynamic_spill(res, "WMA recovery")?;
            raw::wma_finite_admitted(data, period, res, &spill)
        }
        MaKind::Finite(FiniteKind::Trima) => raw::trima_pass_admitted(data, period, res),
        MaKind::Finite(FiniteKind::Sma) => crate::raw::kernels::sma_value_kernel(data, period, res),
        MaKind::Recursive(RecursiveKind::Ema) => raw::ema_pass(data, period, res),
        MaKind::Recursive(RecursiveKind::Dema) => raw::dema_pass(data, period, res),
        MaKind::Recursive(RecursiveKind::Tema) => raw::tema_pass(data, period, res),
        MaKind::Recursive(RecursiveKind::Kama) => raw::kama_pass(data, period, res),
        MaKind::Recursive(RecursiveKind::Mama) => raw::mama_pass(data, 0.5, 0.05, false, res),
        MaKind::Recursive(RecursiveKind::T3) => raw::t3_pass(data, period, 0.7, res),
    }
}

fn dense_sum(data: &[f64], period: usize, budget: &MemoryBudget) -> Result<Option<Column>> {
    try_dense_batch_output(data.len(), period - 1, budget, |res| {
        let mut reserved = alloc_filled(res, data.len(), 0.0, "indicator column bytes")?;
        if crate::raw::indicators::sum_without_recovery_into(data, period, reserved.as_mut_slice()) {
            Ok(Some(reserved))
        } else {
            drop_vec(reserved, res);
            Ok(None)
        }
    })
}

fn dense_dispersion_vec(
    data: &[f64],
    period: usize,
    ddof: usize,
    kind: Dispersion,
    res: &mut MemoryReservation,
) -> Result<Vec<f64>> {
    let mut out = alloc_filled(res, data.len(), f64::NAN, "indicator column bytes")?;
    if period == 0 || period > data.len() || period <= ddof {
        return Ok(out);
    }
    if period <= 256 {
        volas_numeric::moments::rolling_dispersion_slice(
            data,
            period,
            ddof,
            kind,
            out.as_mut_slice(),
        );
        return Ok(out);
    }
    volas_numeric::fma_dispatch! {
    #[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
    fn run(data: &[f64], period: usize, ddof: usize, kind: Dispersion, dst: &mut [f64]) {
        let mut moments = SlidingDispersion::new();
        let mut run = 0usize;
        for (row, &value) in data.iter().enumerate() {
            run = crate::raw::kernels::flat_run_length(data, row, run, period);
            let leaving = (row >= period).then(|| data[row - period]);
            moments.update(leaving, Some(value));
            if row + 1 < period {
                continue;
            }
            dst[row] = if run == period {
                0.0
            } else {
                let start = row + 1 - period;
                moments.project_certified(period, ddof, kind, |f| {
                    for &x in &data[start..=row] {
                        f(x);
                    }
                })
            };
        }
    }
    }
    run(data, period, ddof, kind, out.as_mut_slice());
    Ok(out)
}

fn dense_stddev_vec(
    data: &[f64],
    period: usize,
    multiplier: f64,
    res: &mut MemoryReservation,
) -> Result<Vec<f64>> {
    let mut out = alloc_filled(res, data.len(), f64::NAN, "indicator column bytes")?;
    if period == 0 || period > data.len() {
        return Ok(out);
    }
    volas_numeric::fma_dispatch! {
    #[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
    fn run(data: &[f64], period: usize, multiplier: f64, dst: &mut [f64]) {
        let mut moments = SlidingDispersion::new();
        let mut run = 0usize;
        let mult_normal = multiplier.is_normal();
        let mult_wide = Wide::of(multiplier);
        for (row, &value) in data.iter().enumerate() {
            run = crate::raw::kernels::flat_run_length(data, row, run, period);
            let leaving = (row >= period).then(|| data[row - period]);
            moments.update(leaving, Some(value));
            if row + 1 < period {
                continue;
            }
            dst[row] = if run == period {
                0.0
            } else {
                let start = row + 1 - period;
                let var = moments.project_certified(period, 0, Dispersion::Variance, |f| {
                    for &x in &data[start..=row] {
                        f(x);
                    }
                });
                if var.is_normal() {
                    let sd = var.sqrt();
                    if multiplier == 1.0 {
                        sd
                    } else {
                        let prod = sd * multiplier;
                        if mult_normal && prod.is_finite() && prod.abs() >= 2.0 * f64::MIN_POSITIVE
                        {
                            prod
                        } else {
                            Wide::of(sd).product_value(mult_wide)
                        }
                    }
                } else {
                    let sample = moments
                        .readout_exact(period, |f| {
                            for &x in &data[start..=row] {
                                f(x);
                            }
                        })
                        .expect("complete finite window");
                    sample
                        .variance_wide(0)
                        .map_or(f64::NAN, |v| v.sqrt().product_value(mult_wide))
                }
            };
        }
    }
    }
    run(data, period, multiplier, out.as_mut_slice());
    Ok(out)
}

fn dense_seed_admitted(data: &[f64], period: usize) -> bool {
    if period == 1 || period > data.len() { return true; }
    if !crate::missing::dense_seed_ordinary(data, period) { return false; }
    let sum = data[..period].iter().sum::<f64>();
    let seed = sum / period as f64;
    seed.is_finite() && seed != 0.0 && !volas_numeric::ieee::near_decay(seed)
}
