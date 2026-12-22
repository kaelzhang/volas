//! Batch output and checkpoint capture from column ranges.

use std::ops::Range;

use super::directional::DirectionalStage;
use super::ring::Rolling;
use super::{
    activity::RowInput, invalid_state, mavp,
    pipeline::{Pipeline, PipelineSpec, Projection},
    Activity, Body, IndicatorCodec, IndicatorCursor, IndicatorKernel, IndicatorState,
    StageSpecs,
};
use crate::buf::{
    alloc_filled, bool_column_from_vec, contiguous_input, dense_batch_output,
    drop_contiguous_array, drop_vec, f64_column_from_vec, stage_contiguous_inputs,
    stage_contiguous_slice, try_dense_batch_output, HeldVec, LazyValidity,
};
use crate::missing::{validate_inputs_at, KernelClock};
use crate::raw::indicators::MaStage;
use volas_core::budget::{try_alloc_exact_vec, MemoryBudget, MemoryReservation};
use volas_core::{Column, DType, NanPolicy, PhysicalRow, Reduction, Result, VolasError};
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

    fn capture_in(self, res: &mut MemoryReservation) -> Result<IndicatorCapture> {
        let role = "indicator column bytes";
        let request = self.request;
        let origin = request.input.origin.0;
        let row_start = request.rows.start.0;
        let row_end = request.rows.end.0;
        let out_len = row_end - row_start;
        let local_start = row_start - origin;
        let local_end = row_end - origin;
        let local_rows = local_start..local_end;
        let mut marks_out = HeldVec::try_alloc(request.marks.len(), res, "indicator capture marks")?;

        if let IndicatorKernel::TtmSqueeze { period, bb_mult, kc_mult, on } = self.codec.kernel {
            return self.codec.capture_ttm_squeeze(
                request, period, bb_mult, kc_mult, on, marks_out, res,
            );
        }

        if matches!(self.codec.kernel, IndicatorKernel::Mavp { .. })
            && request.initial.is_none_or(|s| matches!(s.body, Body::MavpCovered(_)))
        {
            return self.codec.capture_mavp_covered(request, marks_out, res);
        }

        let out_dtype = self.codec.output_dtype();
        let mut f64_values = if out_dtype == DType::F64 {
            try_alloc_exact_vec::<f64>(out_len, res, role)?
        } else {
            Vec::new()
        };
        let mut bool_values = if out_dtype == DType::Bool {
            match try_alloc_exact_vec::<bool>(out_len, res, role) {
                Ok(v) => v,
                Err(err) => {
                    drop_vec(f64_values, res);
                    return Err(err);
                }
            }
        } else {
            Vec::new()
        };
        let mut validity = LazyValidity::new(out_len);

        let step_result = (|| -> Result<IndicatorState> {
            let scalar_tail = PipelineSpec::of(&self.codec.kernel).filter(|spec| spec.can_finish_from_scalar_tail());
            let fresh_mavp_warmup = request.initial.is_some_and(|initial| {
                matches!(&initial.body, Body::MavpWarmup(w) if w.is_empty())
                    && initial.cursor == IndicatorCursor::new(row_start)
            });
            let mut state = if let Some(initial) = request.initial.filter(|_| !fresh_mavp_warmup) {
                CaptureState::Owned(initial.fork_in(res)?)
            } else if let Some(dense) = self.codec.dense_mavp(
                request.input.columns, origin, local_rows.clone(), res,
            )? {
                CaptureState::DenseMavp(dense)
            } else if let Some(initial) = request.initial {
                CaptureState::Owned(initial.fork_in(res)?)
            } else if let Some(spec) = scalar_tail {
                let pipeline = Pipeline::start_scalar_capture(spec, out_len, res)?;
                CaptureState::Owned(self.codec.assemble(
                    IndicatorCursor::new(row_start),
                    Body::Pipeline(Box::new(pipeline)),
                ))
            } else {
                CaptureState::Owned(self.codec.start_prefix(row_start, out_len, res)?)
            };

            let mut marks_iter = request.marks.iter().map(|m| m.0).peekable();
            let mut observers: [_; 8] = std::array::from_fn(|slot| {
                request.input.columns.get(slot).and_then(|column| column.capture_nan_fact(local_rows.clone()))
            });

            for local_row in local_rows {
                let value = state.step(request.input.columns, origin, local_row, res)?;
                for observe in observers.iter_mut().flatten() {
                    observe(local_row);
                }
                if out_dtype == DType::Bool {
                    bool_values.push(value.is_some_and(super::decode_bool_word));
                } else {
                    f64_values.push(value.unwrap_or_default());
                }
                validity.push(value.is_some(), res)?;
                let abs_end = origin + local_row + 1;
                if marks_iter.next_if_eq(&abs_end).is_some() {
                    let mark_state = state.fork_owned(&self.codec, res)?;
                    marks_out.try_push((abs_end, mark_state), res, "indicator capture marks")?;
                }
            }

            state.into_owned(&self.codec, res)
        })();
        let end = match step_result {
            Ok(end) => end,
            Err(err) => {
                drop_vec(f64_values, res);
                drop_vec(bool_values, res);
                let _ = validity.finish(res);
                return Err(err);
            }
        };
        let validity = match validity.finish(res) {
            Ok(v) => v,
            Err(err) => {
                drop_vec(f64_values, res);
                drop_vec(bool_values, res);
                return Err(err);
            }
        };
        let values = if out_dtype == DType::Bool {
            drop_vec(f64_values, res);
            bool_column_from_vec(bool_values, validity, res, role)?
        } else {
            drop_vec(bool_values, res);
            f64_column_from_vec(f64_values, validity, res, role)?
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
        mut marks_out: HeldVec<(usize, IndicatorState)>,
        res: &mut MemoryReservation,
    ) -> Result<IndicatorCapture> {
        let role = "indicator column bytes";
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
            Some(initial) => initial.fork_in(res)?,
            None => self.assemble(
                IndicatorCursor::new(row_start),
                Body::MavpCovered(mavp::covered::Covered::new(row_start)),
            ),
        };
        if out_len == 0 {
            let values = f64_column_from_vec(
                Vec::new(),
                volas_core::Validity::dense(),
                res,
                role,
            )?;
            return Ok(IndicatorCapture { values, end: state, marks: marks_out });
        }
        let mut f64_values = try_alloc_exact_vec::<f64>(out_len, res, role)?;
        let mut validity = LazyValidity::new(out_len);
        let loop_result = (|| -> Result<()> {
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
                    activity.advance(specs, state.cursor, &source, self.options, res)?;
                state.cursor = next_cursor;
                for observe in observers.iter_mut().flatten() {
                    observe(local_row);
                }
                f64_values.push(value.unwrap_or_default());
                validity.push(value.is_some(), res)?;
                let abs_end = row + 1;
                if marks_iter.next_if_eq(&abs_end).is_some() {
                    let forked = state.fork_in(res)?;
                    marks_out.try_push((abs_end, forked), res, "indicator capture marks")?;
                }
            }
            Ok(())
        })();
        if let Err(err) = loop_result {
            drop_vec(f64_values, res);
            let _ = validity.finish(res);
            return Err(err);
        }
        let validity = match validity.finish(res) {
            Ok(v) => v,
            Err(err) => {
                drop_vec(f64_values, res);
                return Err(err);
            }
        };
        let values = f64_column_from_vec(f64_values, validity, res, role)?;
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

    #[allow(clippy::too_many_arguments)]
    fn capture_ttm_squeeze(
        &self,
        request: CaptureRequest<'_>,
        period: usize,
        bb_mult: f64,
        kc_mult: f64,
        on: bool,
        mut marks_out: HeldVec<(usize, IndicatorState)>,
        res: &mut MemoryReservation,
    ) -> Result<IndicatorCapture> {
        let role = "indicator column bytes";
        let origin = request.input.origin.0;
        let row_start = request.rows.start.0;
        let row_end = request.rows.end.0;
        let out_len = row_end - row_start;
        let local_start = row_start - origin;
        let local_end = row_end - origin;
        let history_start = request.initial.map_or(row_start, |initial| initial.cursor.history_start);
        if history_start < origin || history_start > row_start {
            return Err(invalid_state());
        }
        let slice_start = history_start - origin;
        let make_state = |end_row: usize| {
            let mut cursor = IndicatorCursor::new(history_start);
            cursor.next_row = end_row;
            self.assemble(cursor, Body::TtmSqueeze)
        };
        if out_len == 0 {
            let end = match request.initial {
                Some(initial) => initial.fork_in(res)?,
                None => make_state(row_start),
            };
            let values = f64_column_from_vec(
                Vec::new(), volas_core::Validity::dense(), res, role,
            )?;
            return Ok(IndicatorCapture { values, end, marks: marks_out });
        }
        let [high, low, close] = [request.input.columns[0], request.input.columns[1], request.input.columns[2]];
        let full_len = high.len();
        let (h_col, l_col, c_col) = if slice_start == 0 && local_end == full_len {
            (high.clone(), low.clone(), close.clone())
        } else {
            (
                high.slice_funded(slice_start, local_end, 0, res)?,
                low.slice_funded(slice_start, local_end, 0, res)?,
                close.slice_funded(slice_start, local_end, 0, res)?,
            )
        };
        let full_out = self.eval_ttm_squeeze_column(
            &h_col, &l_col, &c_col, history_start, period, bb_mult, kc_mult, on, res,
        )?;
        let out_offset = local_start - slice_start;
        let mut f64_values = try_alloc_exact_vec::<f64>(out_len, res, role)?;
        let mut validity = LazyValidity::new(out_len);
        let fill_result = (|| -> Result<()> {
            for rel_row in out_offset..out_offset + out_len {
                let valid = full_out.is_valid(rel_row);
                f64_values.push(if valid { full_out.get_f64(rel_row) } else { 0.0 });
                validity.push(valid, res)?;
            }
            for mark in request.marks {
                marks_out.try_push((mark.0, make_state(mark.0)), res, "indicator capture marks")?;
            }
            Ok(())
        })();
        if let Err(err) = fill_result {
            drop_vec(f64_values, res);
            let _ = validity.finish(res);
            return Err(err);
        }
        let validity = match validity.finish(res) {
            Ok(v) => v,
            Err(err) => {
                drop_vec(f64_values, res);
                return Err(err);
            }
        };
        let values = f64_column_from_vec(f64_values, validity, res, role)?;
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

    fn contiguous_column(
        &self, inputs: &[&Column], origin: usize, budget: &MemoryBudget,
    ) -> Result<Option<Column>> {
        use crate::missing::{column_seed_ordinary, is_dense_float, is_dense_within_band};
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

fn dense_seed_admitted(data: &[f64], period: usize) -> bool {
    if period == 1 || period > data.len() { return true; }
    if !crate::missing::dense_seed_ordinary(data, period) { return false; }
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
    fn step(&mut self, inputs: &[&Column], origin: usize, row: usize, res: &mut MemoryReservation) -> Result<Option<f64>> {
        match self {
            Self::Owned(state) => state.step_columns(inputs, origin, row, res),
            Self::DenseMavp(state) => Ok(state.step()),
        }
    }

    fn fork_owned(&self, codec: &IndicatorCodec, res: &mut MemoryReservation) -> Result<IndicatorState> {
        match self {
            Self::Owned(state) => state.fork_in(res),
            Self::DenseMavp(state) => {
                let width = state.word_len();
                let mut words = alloc_filled(res, width, 0.0, "indicator state")?;
                state.write(&codec.binding, codec.options, words.as_mut_slice());
                let restored = codec.restore(words.as_slice(), res);
                drop_vec(words, res);
                restored
            }
        }
    }

    fn into_owned(self, codec: &IndicatorCodec, res: &mut MemoryReservation) -> Result<IndicatorState> {
        match self {
            Self::Owned(state) => Ok(state),
            Self::DenseMavp(state) => {
                let cursor = state.cursor();
                Ok(codec.assemble(cursor, state.into_bank(res)?))
            }
        }
    }
}
