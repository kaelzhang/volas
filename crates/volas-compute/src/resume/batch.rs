//! Batch output and checkpoint capture from column ranges.

use std::ops::Range;

use super::directional::DirectionalStage;
use super::ring::Rolling;
use super::{
    activity::RowInput, invalid_state, mavp,
    pipeline::{Pipeline, PipelineSpec, Projection},
    Activity, Body, IndicatorCodec, IndicatorCursor, IndicatorKernel, IndicatorState, StageSpecs,
};
use crate::buf::{
    AdmittedValidity, admit_f64_vec, bool_column_from_admitted, contiguous_input,
    dense_batch_output, f64_column_from_admitted, stage_contiguous_inputs,
    stage_contiguous_slice, try_dense_batch_output,
};
use crate::missing::{validate_inputs_at, KernelClock};
use crate::raw::indicators::MaStage;
use volas_core::materialization::{AdmittedVec, AdmittedWorkspace};
use volas_core::{Column, DType, MemoryBudget, NanPolicy, PhysicalRow, Reduction, Result, VolasError};
use crate::Clock;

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
    pub marks: AdmittedVec<(usize, IndicatorState)>,
}

/// Validated indicator capture plan ready to execute against an [`AdmittedWorkspace`].
pub struct CapturePlan<'a> {
    codec: IndicatorCodec,
    request: CaptureRequest<'a>,
}

impl CapturePlan<'_> {
    pub fn capture(self, workspace: &AdmittedWorkspace) -> Result<IndicatorCapture> {
        let request = self.request;
        let origin = request.input.origin.0;
        let row_start = request.rows.start.0;
        let row_end = request.rows.end.0;
        let out_len = row_end - row_start;
        let local_start = row_start - origin;
        let local_end = row_end - origin;
        let local_rows = local_start..local_end;
        let mut marks_out = workspace.vec::<(usize, IndicatorState)>(request.marks.len())?;

        if let IndicatorKernel::TtmSqueeze { period, bb_mult, kc_mult, on } = self.codec.kernel {
            return self.codec.capture_ttm_squeeze(
                request, period, bb_mult, kc_mult, on, marks_out, workspace,
            );
        }

        if matches!(self.codec.kernel, IndicatorKernel::Mavp { .. })
            && request.initial.is_none_or(|s| matches!(s.body, Body::MavpCovered(_)))
        {
            return self.codec.capture_mavp_covered(request, marks_out, workspace);
        }

        let out_dtype = self.codec.output_dtype();
        let mut f64_values = if out_dtype == DType::F64 {
            workspace.vec::<f64>(out_len)?
        } else {
            workspace.vec::<f64>(0)?
        };
        let mut bool_values = if out_dtype == DType::Bool {
            workspace.vec::<bool>(out_len)?
        } else {
            workspace.vec::<bool>(0)?
        };
        let mut validity = AdmittedValidity::new(out_len, workspace)?;

        let scalar_tail = PipelineSpec::of(&self.codec.kernel).filter(|spec| spec.can_finish_from_scalar_tail());
        let fresh_mavp_warmup = request.initial.is_some_and(|initial| {
            matches!(&initial.body, Body::MavpWarmup(w) if w.is_empty())
                && initial.cursor == IndicatorCursor::new(row_start)
        });
        let mut state = if let Some(initial) = request.initial.filter(|_| !fresh_mavp_warmup) {
            CaptureState::Owned(initial.fork(workspace)?)
        } else if let Some(dense) = self.codec.dense_mavp(
            request.input.columns, origin, local_rows.clone(), workspace,
        )? {
            CaptureState::DenseMavp(dense)
        } else if let Some(initial) = request.initial {
            CaptureState::Owned(initial.fork(workspace)?)
        } else if let Some(spec) = scalar_tail {
            let pipeline = Pipeline::start_scalar_capture(spec, out_len, workspace)?;
            CaptureState::Owned(self.codec.assemble(
                IndicatorCursor::new(row_start),
                Body::Pipeline(Box::new(pipeline)),
            ))
        } else {
            CaptureState::Owned(self.codec.start_prefix(row_start, out_len, workspace)?)
        };

        let mut marks_iter = request.marks.iter().map(|m| m.0).peekable();
        let mut observers: [_; 8] = std::array::from_fn(|slot| {
            request.input.columns.get(slot).and_then(|column| column.capture_nan_fact(local_rows.clone()))
        });

        for local_row in local_rows {
            let value = state.step(request.input.columns, origin, local_row, workspace)?;
            for observe in observers.iter_mut().flatten() {
                observe(local_row);
            }
            if out_dtype == DType::Bool {
                bool_values.try_push(value.is_some_and(super::decode_bool_word), workspace)?;
            } else {
                f64_values.try_push(value.unwrap_or_default(), workspace)?;
            }
            validity.push(value.is_some());
            let abs_end = origin + local_row + 1;
            if marks_iter.next_if_eq(&abs_end).is_some() {
                let mark_state = state.fork_owned(&self.codec, workspace)?;
                marks_out.try_push((abs_end, mark_state), workspace)?;
            }
        }

        let end = state.into_owned(&self.codec, workspace)?;
        let validity = validity.finish(workspace)?;
        let values = if out_dtype == DType::Bool {
            bool_column_from_admitted(bool_values, validity, workspace)?
        } else {
            f64_column_from_admitted(f64_values, validity, workspace)?
        };
        Ok(IndicatorCapture { values, end, marks: marks_out })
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

    fn capture_mavp_covered(
        &self,
        request: CaptureRequest<'_>,
        mut marks_out: AdmittedVec<(usize, IndicatorState)>,
        workspace: &AdmittedWorkspace,
    ) -> Result<IndicatorCapture> {
        let origin = request.input.origin.0;
        let row_start = request.rows.start.0;
        let row_end = request.rows.end.0;
        let out_len = row_end - row_start;
        let input_end = origin + request.input.columns[0].len();
        let local_start = row_start - origin;
        let local_end = row_end - origin;
        let keep_from = match request.initial {
            Some(initial) if initial.is_mavp_packed() => input_end,
            _ => origin,
        };
        let source = mavp::covered::MavpSource::new(
            request.input.columns[0],
            request.input.columns[1],
            origin..input_end,
            keep_from,
        )?;
        let specs = self.kernel.stage_specs().expect("MAVP stages");
        let mut state = match request.initial {
            Some(initial) => initial.fork(workspace)?,
            None => self.assemble(
                IndicatorCursor::new(row_start),
                Body::MavpCovered(mavp::covered::Covered::new(row_start)),
            ),
        };
        if out_len == 0 {
            let values = f64_column_from_admitted(
                workspace.vec(0)?,
                volas_core::Validity::dense(),
                workspace,
            )?;
            return Ok(IndicatorCapture { values, end: state, marks: marks_out });
        }
        let mut f64_values = workspace.vec::<f64>(out_len)?;
        let mut validity = AdmittedValidity::new(out_len, workspace)?;
        let mut marks_iter = request.marks.iter().map(|m| m.0).peekable();
        let mut observers: [_; 2] = std::array::from_fn(|slot| {
            request.input.columns[slot].capture_nan_fact(local_start..local_end)
        });
        for row in row_start..row_end {
            let local_row = row - origin;
            let Body::MavpCovered(activity) = &mut state.body else {
                return Err(invalid_state());
            };
            let (next_cursor, value) =
                activity.advance(specs, state.cursor, &source, self.options, workspace)?;
            state.cursor = next_cursor;
            for observe in observers.iter_mut().flatten() {
                observe(local_row);
            }
            f64_values.try_push(value.unwrap_or_default(), workspace)?;
            validity.push(value.is_some());
            let abs_end = row + 1;
            if marks_iter.next_if_eq(&abs_end).is_some() {
                marks_out.try_push((abs_end, state.fork(workspace)?), workspace)?;
            }
        }
        let validity = validity.finish(workspace)?;
        let values = f64_column_from_admitted(f64_values, validity, workspace)?;
        Ok(IndicatorCapture { values, end: state, marks: marks_out })
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_ttm_squeeze_column(
        &self,
        high: &Column,
        low: &Column,
        close: &Column,
        origin: usize,
        period: usize,
        bb_mult: f64,
        kc_mult: f64,
        on: bool,
        workspace: &AdmittedWorkspace,
    ) -> Result<Column> {
        if on {
            let hl = [(0, period - 1)];
            let cl = [(0, period)];
            let omit = self.options.nan_policy == NanPolicy::Omit;
            crate::column_kernel::batch::evaluate_projected_in_workspace(
                [high, low, close], period, Some([hl.as_slice(), hl.as_slice(), cl.as_slice()]),
                origin, self.options, workspace, !omit,
                |value| (!omit || !value.is_nan()).then_some(value),
                |bars, ws, layout| {
                    crate::raw::indicators::group_b::ttm_squeeze_on_projected(
                        bars, period, [bb_mult, kc_mult], &ws,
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
            crate::column_kernel::batch::evaluate_projected_in_workspace(
                [high, low, close], period.saturating_sub(1).saturating_mul(2), None,
                origin, self.options, workspace, true, Some,
                |bars, ws, _| crate::raw::indicators::group_b::ttm_squeeze_momentum_with_workspace(bars, period, &ws),
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn capture_ttm_squeeze(
        &self,
        request: CaptureRequest<'_>,
        period: usize,
        bb_mult: f64,
        kc_mult: f64,
        on: bool,
        mut marks_out: AdmittedVec<(usize, IndicatorState)>,
        workspace: &AdmittedWorkspace,
    ) -> Result<IndicatorCapture> {
        let origin = request.input.origin.0;
        let row_start = request.rows.start.0;
        let row_end = request.rows.end.0;
        let out_len = row_end - row_start;
        let local_start = row_start - origin;
        let local_end = row_end - origin;
        let make_state = |end_row: usize| {
            let mut cursor = IndicatorCursor::new(row_start);
            cursor.next_row = end_row;
            self.assemble(cursor, Body::TtmSqueeze)
        };
        if out_len == 0 {
            let end = match request.initial {
                Some(initial) => initial.fork(workspace)?,
                None => make_state(row_start),
            };
            let values = f64_column_from_admitted(
                workspace.vec(0)?, volas_core::Validity::dense(), workspace,
            )?;
            return Ok(IndicatorCapture { values, end, marks: marks_out });
        }
        let [high, low, close] = [request.input.columns[0], request.input.columns[1], request.input.columns[2]];
        let full_len = high.len();
        let (h_col, l_col, c_col) = if local_end == full_len {
            (high.clone(), low.clone(), close.clone())
        } else {
            (high.slice(0, local_end)?, low.slice(0, local_end)?, close.slice(0, local_end)?)
        };
        let full_out = self.eval_ttm_squeeze_column(
            &h_col, &l_col, &c_col, origin, period, bb_mult, kc_mult, on, workspace,
        )?;
        let mut f64_values = workspace.vec::<f64>(out_len)?;
        let mut validity = AdmittedValidity::new(out_len, workspace)?;
        for local_row in local_start..local_end {
            let valid = full_out.is_valid(local_row);
            f64_values.try_push(if valid { full_out.get_f64(local_row) } else { 0.0 }, workspace)?;
            validity.push(valid);
        }
        for mark in request.marks {
            marks_out.try_push((mark.0, make_state(mark.0)), workspace)?;
        }
        let validity = validity.finish(workspace)?;
        let values = f64_column_from_admitted(f64_values, validity, workspace)?;
        Ok(IndicatorCapture { values, end: make_state(row_end), marks: marks_out })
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
        workspace: &AdmittedWorkspace) -> Result<IndicatorState> {
        self.validate_inputs(inputs, origin, &rows)?;
        if let Some(mut dense) = self.dense_mavp(inputs, origin, rows.clone(), workspace)? {
            for _ in rows { dense.step(); }
            let cursor = dense.cursor();
            return Ok(self.assemble(cursor, dense.into_bank(workspace)?));
        }
        let mut state = self.start_prefix(origin + rows.start, rows.len(), workspace)?;
        for row in rows {
            state.step_columns(inputs, origin, row, workspace)?;
        }
        Ok(state)
    }

    fn dense_mavp<'a>(&self, inputs: &[&'a Column], origin: usize, rows: Range<usize>,
        workspace: &AdmittedWorkspace,
    ) -> Result<Option<mavp::DenseEma<'a>>> {
        if let Some(specs @ StageSpecs::Mavp { .. }) = self.kernel.stage_specs() {
            return mavp::DenseEma::new(specs, inputs, origin, rows, workspace);
        }
        Ok(None)
    }

    pub fn column(&self, inputs: &[&Column], origin: PhysicalRow, budget: &mut MemoryBudget) -> Result<Column> {
        let origin = origin.0;
        if let IndicatorKernel::TtmSqueeze { period, bb_mult, kc_mult, on } = self.kernel {
            if inputs.len() != 3 {
                return Err(VolasError::Shape("incorrect number of indicator operands".into()));
            }
            let scope = budget.scope();
            let workspace = scope.workspace("indicator column bytes");
            let col = self.eval_ttm_squeeze_column(
                inputs[0], inputs[1], inputs[2], origin, period, bb_mult, kc_mult, on, &workspace,
            )?;
            scope.commit();
            return Ok(col);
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
                    return dense_batch_output(len, period - 1, budget, |workspace| {
                        let mut values = workspace.vec(len)?;
                        for _ in 0..len { values.try_push(0.0, workspace)?; }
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

    fn staged_column(&self, inputs: &[&Column], origin: usize, len: usize, budget: &mut MemoryBudget) -> Result<Column> {
        let mut admitted_output = false;
        let out_dtype = self.kernel.output_dtype();
        let result = (|| {
            let scope = budget.scope();
            let workspace = scope.workspace("indicator column bytes");
            let mut state = self.start_prefix(origin, len, &workspace)?;
            let mut validity = AdmittedValidity::new(len, &workspace)?;
            let col = match out_dtype {
                DType::Bool => {
                    let mut values = workspace.vec(len)?;
                    admitted_output = true;
                    for row in 0..len {
                        let value = state.step_columns(inputs, origin, row, &workspace)?;
                        values.try_push(value.is_some_and(super::decode_bool_word), &workspace)?;
                        validity.push(value.is_some());
                    }
                    let validity = validity.finish(&workspace)?;
                    bool_column_from_admitted(values, validity, &workspace)?
                }
                _ => {
                    let mut values = workspace.vec(len)?;
                    admitted_output = true;
                    for row in 0..len {
                        let value = state.step_columns(inputs, origin, row, &workspace)?;
                        values.try_push(value.unwrap_or_default(), &workspace)?;
                        validity.push(value.is_some());
                    }
                    let validity = validity.finish(&workspace)?;
                    f64_column_from_admitted(values, validity, &workspace)?
                }
            };
            scope.commit();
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

    fn contiguous_column(
        &self, inputs: &[&Column], origin: usize, budget: &mut MemoryBudget,
    ) -> Result<Option<Column>> {
        use crate::missing::{is_dense_float, is_dense_within_band};
        use crate::raw::indicators as raw;
        let source = inputs[0];
        let len = source.len();
        match &self.kernel {
            IndicatorKernel::WindowReduction { period, reduction: Reduction::Sum }
                if source.as_f64().is_some() && source.input_fact().is_bounded() =>
            {
                dense_sum(source.as_f64().expect("dense F64 input"), *period, budget)
            }
            IndicatorKernel::MovingAverage(stage) => {
                if !dense_ma_admitted(stage.kind(), source) {
                    return Ok(None);
                }
                let (period, _) = stage.parameters();
                if let Some(data) = source.as_f64().filter(|_| stage.kind().is_sma() && is_dense_within_band(source)) {
                    return dense_batch_output(len, stage.lookback(), budget, |workspace| {
                        crate::raw::kernels::sma_in_band(data, period, workspace)
                    }).map(Some);
                }
                dense_batch_output(len, stage.lookback(), budget, |workspace| {
                    let data = contiguous_input(source, workspace)?;
                    admitted_generic_ma_vec(&data, *stage, workspace)
                }).map(Some)
            }
            IndicatorKernel::Macd { fast, slow, signal, histogram }
                if is_dense_within_band(source) =>
            {
                let lookback = (slow - 1).saturating_add(signal.map_or(0, |period| period - 1));
                dense_batch_output(len, lookback, budget, |workspace| {
                    let data = contiguous_input(source, workspace)?;
                    match signal {
                        Some(period) if *histogram => raw::macd_histogram_pass(&data, *fast, *slow, *period, workspace),
                        Some(period) => raw::macd_signal_pass(&data, *fast, *slow, *period, workspace),
                        None => raw::macd_pass(&data, *fast, *slow, workspace),
                    }
                }).map(Some)
            }
            IndicatorKernel::Bollinger { period, times, line } if is_dense_float(source) => {
                dense_batch_output(len, period - 1, budget, |workspace| {
                    let data = contiguous_input(source, workspace)?;
                    raw::boll_band_admitted(&data, *period, *times, *line, workspace)
                }).map(Some)
            }
            IndicatorKernel::CommodityChannel { period } if inputs.iter().all(|input| is_dense_within_band(input)) => {
                let cols = <[&Column; 3]>::try_from(inputs).expect("admitted HLC operands");
                dense_batch_output(len, period - 1, budget, |workspace| {
                    let [high, low, close] = stage_contiguous_inputs(cols, workspace)?;
                    admit_f64_vec(raw::cci_pass(&high, &low, &close, *period, workspace)?, workspace)
                }).map(Some)
            }
            IndicatorKernel::LinearRegression { period, line } if is_dense_float(source) => {
                let bounded = source.input_fact().is_bounded();
                dense_batch_output(len, period - 1, budget, |workspace| {
                    let data = contiguous_input(source, workspace)?;
                    raw::linreg_admitted_with(&data, *period, *line, bounded, workspace)
                }).map(Some)
            }
            IndicatorKernel::UltimateOscillator { periods } if inputs.iter().all(|input| is_dense_float(input)) => {
                let cols = <[&Column; 3]>::try_from(inputs).expect("admitted HLC operands");
                let lookback = periods[0].max(periods[1]).max(periods[2]);
                dense_batch_output(len, lookback, budget, |workspace| {
                    let [high, low, close] = stage_contiguous_inputs(cols, workspace)?;
                    admit_f64_vec(raw::ultosc_pass_with([&high, &low, &close], *periods, origin, false, workspace)?, workspace)
                }).map(Some)
            }
            IndicatorKernel::MoneyFlowIndex { period } if inputs.iter().all(|input| is_dense_float(input)) => {
                let cols = <[&Column; 4]>::try_from(inputs).expect("admitted HLCV operands");
                dense_batch_output(len, *period, budget, |workspace| {
                    let [high, low, close, volume] = stage_contiguous_inputs(cols, workspace)?;
                    admit_f64_vec(raw::mfi_pass(&high, &low, &close, &volume, *period, origin, workspace)?, workspace)
                }).map(Some)
            }
            IndicatorKernel::EaseOfMovement { period } if inputs.iter().all(|input| is_dense_float(input)) => {
                let cols = <[&Column; 3]>::try_from(inputs).expect("admitted HLV operands");
                dense_batch_output(len, *period, budget, |workspace| {
                    let [high, low, volume] = stage_contiguous_inputs(cols, workspace)?;
                    admit_f64_vec(raw::emv_pass(&high, &low, &volume, *period, workspace)?, workspace)
                }).map(Some)
            }
            IndicatorKernel::VolumeRatio { period } if inputs.iter().all(|input| is_dense_float(input)) => {
                let cols = <[&Column; 2]>::try_from(inputs).expect("admitted CV operands");
                dense_batch_output(len, *period, budget, |workspace| {
                    let [close, volume] = stage_contiguous_inputs(cols, workspace)?;
                    admit_f64_vec(raw::vr_pass_with(&close, &volume, *period, origin, true, workspace)?, workspace)
                }).map(Some)
            }
            IndicatorKernel::FiniteComposition(composition) => {
                if inputs.iter().any(|input| !is_dense_float(input)) { return Ok(None); }
                dense_batch_output(len, composition.lookback(), budget, |workspace| {
                    let operands = stage_contiguous_slice(inputs, workspace)?;
                    admit_f64_vec(composition.series(len, |slot, row| Some(operands[slot][row]), workspace)?, workspace)
                }).map(Some)
            }
            IndicatorKernel::MovingAverageDifference { fast, slow, signal, .. } => {
                if !is_dense_within_band(source) { return Ok(None); }
                if signal.is_some() {
                    return Ok(None);
                }
                let (fp, _) = fast.parameters();
                let (sp, _) = slow.parameters();
                if fast.kind().is_ema() && slow.kind().is_ema() && fp <= sp && origin == 0 {
                    return dense_batch_output(len, fp.max(sp) - 1, budget, |workspace| {
                        let data = contiguous_input(source, workspace)?;
                        raw::macd_pass(&data, fp, sp, workspace)
                    }).map(Some);
                }
                let lookback = fast.lookback().max(slow.lookback());
                dense_batch_output(len, lookback, budget, |workspace| {
                    let data = contiguous_input(source, workspace)?;
                    admit_f64_vec(Self::contiguous_difference(&data, *fast, *slow, workspace)?, workspace)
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
                dense_batch_output(len, lookback, budget, |workspace| {
                    let [data, selectors] = stage_contiguous_inputs([source, inputs[1]], workspace)?;
                    let mut out = crate::buf::alloc_filled(workspace, len, f64::NAN)?;
                    for stage in stages {
                        let (period, _) = stage.parameters();
                        let selected = |row: usize| {
                            crate::params::mavp_period(selectors[row], *min_period, *max_period) == Some(period)
                        };
                        if !(lookback..len).any(selected) { continue; }
                        let start = mavp::covered::alignment(specs, period - min_period);
                        let values = admitted_generic_ma(&data[start..], stage, workspace)?;
                        let dst = out.as_mut_slice();
                        for row in (lookback..len).filter(|&row| selected(row)) {
                            dst[row] = values[row - start];
                        }
                    }
                    Ok(out)
                }).map(Some)
            }
            IndicatorKernel::Tillson { period, vfactor } if is_dense_within_band(source) => {
                dense_batch_output(len, (period - 1).saturating_mul(6), budget, |workspace| {
                    let data = contiguous_input(source, workspace)?;
                    admit_f64_vec(
                        raw::t3_admitted_pass(&data, *period, *vfactor, source.input_fact().is_bounded(), workspace)?,
                        workspace,
                    )
                }).map(Some)
            }
            _ => Ok(None),
        }
    }

    fn contiguous_difference(
        data: &[f64], fast: MaStage, slow: MaStage,
        workspace: &AdmittedWorkspace,
    ) -> Result<Vec<f64>> {
        use crate::raw::exact_average::RollingNumerator;
        let (fp, _) = fast.parameters();
        let (sp, _) = slow.parameters();
        let mut main = admitted_generic_ma(data, fast, workspace)?;
        let slower = admitted_generic_ma(data, slow, workspace)?;
        let mut fast_exact = RollingNumerator::new(data, fp, fast.kind().finite());
        let mut slow_exact = RollingNumerator::new(data, sp, slow.kind().finite());
        for (row, (fast, slow)) in main.iter_mut().zip(slower).enumerate() {
            let left = fast_exact.as_mut().and_then(|state| state.advance(row));
            let right = slow_exact.as_mut().and_then(|state| state.advance(row));
            *fast = Projection::average(*fast, left).difference(Projection::average(slow, right)).value;
        }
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
    workspace: &AdmittedWorkspace,
) -> Result<AdmittedVec<f64>> {
    use crate::raw::indicators::{self as raw, FiniteKind, MaKind};
    let (period, _) = stage.parameters();
    match stage.kind() {
        MaKind::Finite(FiniteKind::Wma) => {
            let spill = workspace.admit_wide_spill()?;
            raw::wma_finite_admitted(data, period, workspace, &spill)
        }
        MaKind::Finite(FiniteKind::Trima) => raw::trima_pass_admitted(data, period, workspace),
        _ => admit_f64_vec(admitted_generic_ma(data, stage, workspace)?, workspace),
    }
}

fn admitted_generic_ma(
    data: &[f64], stage: MaStage,
    workspace: &AdmittedWorkspace,
) -> Result<Vec<f64>> {
    use crate::raw::indicators::{self as raw, FiniteKind, MaKind, RecursiveKind};
    let (period, _) = stage.parameters();
    match stage.kind() {
        MaKind::Finite(FiniteKind::Sma) => crate::raw::kernels::sma_value_kernel(data, period, workspace),
        MaKind::Recursive(RecursiveKind::Ema) => raw::ema_pass(data, period, workspace),
        MaKind::Finite(FiniteKind::Wma) => {
            let spill = workspace.admit_wide_spill()?;
            raw::wma_finite_in(data, period, workspace, &spill)
        }
        MaKind::Recursive(RecursiveKind::Dema) => raw::dema_pass(data, period, workspace),
        MaKind::Recursive(RecursiveKind::Tema) => raw::tema_pass(data, period, workspace),
        MaKind::Finite(FiniteKind::Trima) => raw::trima_pass(data, period, workspace),
        MaKind::Recursive(RecursiveKind::Kama) => raw::kama_pass(data, period, workspace),
        MaKind::Recursive(RecursiveKind::Mama) => raw::mama_pass(data, 0.5, 0.05, false, workspace),
        MaKind::Recursive(RecursiveKind::T3) => raw::t3_pass(data, period, 0.7, workspace),
    }
}

fn dense_sum(data: &[f64], period: usize, budget: &mut MemoryBudget) -> Result<Option<Column>> {
    try_dense_batch_output(data.len(), period - 1, budget, |workspace| {
        let mut reserved = workspace.vec(data.len())?;
        for _ in 0..data.len() {
            reserved.try_push(0.0, workspace)?;
        }
        if crate::raw::indicators::sum_without_recovery_into(data, period, reserved.as_mut_slice()) {
            Ok(Some(reserved))
        } else {
            Ok(None)
        }
    })
}

fn dense_seed_admitted(data: &[f64], period: usize) -> bool {
    if period == 1 || period > data.len() { return true; }
    let sum = data[..period].iter().sum::<f64>();
    let seed = sum / period as f64;
    seed.is_finite() && seed != 0.0 && !volas_numeric::ieee::near_decay(seed)
}

#[allow(clippy::large_enum_variant, reason = "retain inline storage without an additional heap allocation")]
enum CaptureState<'a> {
    Owned(IndicatorState),
    DenseMavp(mavp::DenseEma<'a>),
}

impl CaptureState<'_> {
    fn step(&mut self, inputs: &[&Column], origin: usize, row: usize, workspace: &AdmittedWorkspace) -> Result<Option<f64>> {
        match self {
            Self::Owned(state) => state.step_columns(inputs, origin, row, workspace),
            Self::DenseMavp(state) => Ok(state.step()),
        }
    }

    fn fork_owned(&self, codec: &IndicatorCodec, workspace: &AdmittedWorkspace) -> Result<IndicatorState> {
        match self {
            Self::Owned(state) => state.fork(workspace),
            Self::DenseMavp(state) => {
                let width = state.word_len();
                let mut words = workspace.vec(width)?;
                for _ in 0..width {
                    words.try_push(0.0, workspace)?;
                }
                state.write(&codec.binding, codec.options, words.as_mut_slice());
                codec.restore(words.as_slice(), workspace)
            }
        }
    }

    fn into_owned(self, codec: &IndicatorCodec, workspace: &AdmittedWorkspace) -> Result<IndicatorState> {
        match self {
            Self::Owned(state) => Ok(state),
            Self::DenseMavp(state) => {
                let cursor = state.cursor();
                Ok(codec.assemble(cursor, state.into_bank(workspace)?))
            }
        }
    }
}
