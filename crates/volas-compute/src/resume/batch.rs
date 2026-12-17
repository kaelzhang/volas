//! Batch output and checkpoint capture from column ranges.

use std::ops::Range;

use super::ring::Rolling;
use super::{
    activity::RowInput, capacity_error, invalid_state, mavp,
    pipeline::{Pipeline, PipelineSpec, Projection},
    Activity, Body, IndicatorCodec, IndicatorCursor, IndicatorKernel, IndicatorState, StageSpecs,
    BINDING, HEADER,
};
use crate::column_kernel::directional::DirectionalStage;
use crate::missing::{validate_inputs_at, KernelClock};
use crate::pass::{KernelPass, KernelPoints};
use crate::raw::indicators::MaStage;
use volas_core::materialization::{AdmittedVec, AdmittedWorkspace};
use volas_core::{Column, DType, MemoryBudget, NanPolicy, Reduction, Result, VolasError};
use crate::Clock;

/// Bound column operands anchored at an absolute `origin` row.
#[derive(Clone, Copy)]
pub struct IndicatorInput<'a> {
    pub columns: &'a [&'a Column],
    pub origin: usize,
}

/// Request to evaluate and capture checkpoints over an absolute row range.
pub struct CaptureRequest<'a> {
    pub input: IndicatorInput<'a>,
    pub rows: Range<usize>,
    pub marks: &'a [usize],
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
        let out_len = request.rows.len();
        let local_start = request.rows.start - request.input.origin;
        let local_end = request.rows.end - request.input.origin;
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
        let mut validity = crate::column_kernel::AdmittedValidity::new(out_len, workspace)?;

        let scalar_tail = PipelineSpec::of(&self.codec.kernel).filter(|spec| spec.can_finish_from_scalar_tail());
        let mut state = if let Some(initial) = request.initial {
            CaptureState::Owned(initial.fork(workspace)?)
        } else if let Some(dense) = self.codec.dense_mavp(
            request.input.columns, request.input.origin, local_rows.clone(), workspace,
        )? {
            CaptureState::DenseMavp(dense)
        } else if let Some(spec) = scalar_tail {
            let pipeline = Pipeline::start_scalar_capture(spec, out_len, workspace)?;
            CaptureState::Owned(self.codec.assemble(
                IndicatorCursor::new(request.rows.start),
                Body::Pipeline(Box::new(pipeline)),
            ))
        } else {
            CaptureState::Owned(self.codec.start_prefix(request.rows.start, out_len, workspace)?)
        };

        let mut marks_iter = request.marks.iter().copied().peekable();
        let mut observers: [_; 8] = std::array::from_fn(|slot| {
            request.input.columns.get(slot).and_then(|column| column.capture_nan_fact(local_rows.clone()))
        });

        for local_row in local_rows {
            let value = state.step(request.input.columns, request.input.origin, local_row, workspace)?;
            for observe in observers.iter_mut().flatten() {
                observe(local_row);
            }
            if out_dtype == DType::Bool {
                bool_values.try_push(value.is_some_and(super::decode_bool_word), workspace)?;
            } else {
                f64_values.try_push(value.unwrap_or_default(), workspace)?;
            }
            validity.push(value.is_some());
            let abs_end = request.input.origin + local_row + 1;
            if marks_iter.next_if_eq(&abs_end).is_some() {
                let mark_state = state.fork_owned(&self.codec, workspace)?;
                marks_out.try_push((abs_end, mark_state), workspace)?;
            }
        }

        let end = state.into_owned(&self.codec, workspace)?;
        let validity = validity.finish(workspace)?;
        let values = if out_dtype == DType::Bool {
            crate::column_kernel::bool_column_from_admitted(bool_values, validity, workspace)?
        } else {
            crate::column_kernel::f64_column_from_admitted(f64_values, validity, workspace)?
        };
        Ok(IndicatorCapture { values, end, marks: marks_out })
    }
}

impl IndicatorCodec {
    /// Validate `request` and produce a [`CapturePlan`] bound to this codec.
    pub fn prepare_capture<'a>(&self, request: CaptureRequest<'a>) -> Result<CapturePlan<'a>> {
        if request.input.columns.len() != self.kernel.inputs() {
            return Err(VolasError::Shape("incorrect number of indicator operands".into()));
        }
        let len = request.input.columns.first().map_or(0, |column| column.len());
        if request.input.columns.iter().any(|column| column.len() != len) {
            return Err(VolasError::Shape("indicator operand lengths differ".into()));
        }
        let input_end = request.input.origin.checked_add(len).ok_or_else(invalid_state)?;
        if request.rows.start > request.rows.end
            || request.rows.start < request.input.origin
            || request.rows.end > input_end
        {
            return Err(VolasError::Shape("invalid indicator capture range".into()));
        }
        if request.marks.windows(2).any(|w| w[0] >= w[1])
            || request.marks.iter().any(|&mark| mark <= request.rows.start || mark > request.rows.end)
        {
            return Err(VolasError::Value("invalid indicator capture marks".into()));
        }
        if let Some(initial) = request.initial {
            self.require_state(initial)?;
            if initial.next_row() != request.rows.start {
                return Err(invalid_state());
            }
        }
        let local_rows = (request.rows.start - request.input.origin)..(request.rows.end - request.input.origin);
        if matches!(self.kernel, IndicatorKernel::TtmSqueeze { .. }) {
            crate::missing::validate_numeric_shapes(request.input.columns, &local_rows, request.input.origin)?;
        } else {
            self.validate_column_inputs(request.input.columns, request.input.origin, &local_rows)?;
        }
        Ok(CapturePlan { codec: self.clone(), request })
    }

    fn capture_mavp_covered(
        &self,
        request: CaptureRequest<'_>,
        mut marks_out: AdmittedVec<(usize, IndicatorState)>,
        workspace: &AdmittedWorkspace,
    ) -> Result<IndicatorCapture> {
        let out_len = request.rows.len();
        let origin = request.input.origin;
        let input_end = origin + request.input.columns[0].len();
        let local_start = request.rows.start - origin;
        let local_end = request.rows.end - origin;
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
                IndicatorCursor::new(request.rows.start),
                Body::MavpCovered(mavp::covered::Covered::new(request.rows.start)),
            ),
        };
        if out_len == 0 {
            let values = crate::column_kernel::f64_column_from_admitted(
                workspace.vec(0)?,
                volas_core::Validity::dense(),
                workspace,
            )?;
            return Ok(IndicatorCapture { values, end: state, marks: marks_out });
        }
        let mut f64_values = workspace.vec::<f64>(out_len)?;
        let mut validity = crate::column_kernel::AdmittedValidity::new(out_len, workspace)?;
        let mut marks_iter = request.marks.iter().copied().peekable();
        let mut observers: [_; 2] = std::array::from_fn(|slot| {
            request.input.columns[slot].capture_nan_fact(local_start..local_end)
        });
        for row in request.rows.clone() {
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
        let values = crate::column_kernel::f64_column_from_admitted(f64_values, validity, workspace)?;
        Ok(IndicatorCapture { values, end: state, marks: marks_out })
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
        let out_len = request.rows.len();
        let local_start = request.rows.start - request.input.origin;
        let local_end = request.rows.end - request.input.origin;
        let make_state = |end_row: usize| {
            let mut cursor = IndicatorCursor::new(request.rows.start);
            cursor.next_row = end_row;
            self.assemble(cursor, Body::TtmSqueeze)
        };
        if out_len == 0 {
            let end = match request.initial {
                Some(initial) => initial.fork(workspace)?,
                None => make_state(request.rows.start),
            };
            let values = crate::column_kernel::f64_column_from_admitted(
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
        let full_out = if on {
            let hl = [(0, period - 1)];
            let cl = [(0, period)];
            let omit = self.options.nan_policy == NanPolicy::Omit;
            crate::column_kernel::batch::evaluate_projected_in_workspace(
                [&h_col, &l_col, &c_col], period, Some([hl.as_slice(), hl.as_slice(), cl.as_slice()]),
                request.input.origin, self.options, workspace, !omit,
                |value| (!omit || !value.is_nan()).then_some(value),
                |bars, ws, layout| {
                    crate::raw::indicators::group_b::ttm_squeeze_on_projected(
                        bars, period, [bb_mult, kc_mult], &ws,
                        omit && self.options.window_clock == Clock::Observations,
                        |row, range| {
                            let position = layout.position(row);
                            let prior = layout.position(row - 1);
                            if h_col.is_valid(position) && l_col.is_valid(position) && c_col.is_valid(prior) {
                                crate::missing::admit_value(Some(range), self.options.nan_policy)
                                    .map_err(|error| crate::missing::input_error_at_row(error, request.input.origin + position))?;
                            }
                            Ok(range)
                        },
                    )
                },
            )?
        } else {
            crate::raw::indicators::group_b::validate_momentum_period(period)?;
            crate::column_kernel::batch::evaluate_projected_in_workspace(
                [&h_col, &l_col, &c_col], period.saturating_sub(1).saturating_mul(2), None,
                request.input.origin, self.options, workspace, true, Some,
                |bars, ws, _| crate::raw::indicators::group_b::ttm_squeeze_momentum_with_workspace(bars, period, &ws),
            )?
        };
        let mut f64_values = workspace.vec::<f64>(out_len)?;
        let mut validity = crate::column_kernel::AdmittedValidity::new(out_len, workspace)?;
        for local_row in local_start..local_end {
            let valid = full_out.is_valid(local_row);
            f64_values.try_push(if valid { full_out.get_f64(local_row) } else { 0.0 }, workspace)?;
            validity.push(valid);
        }
        for &mark in request.marks {
            marks_out.try_push((mark, make_state(mark)), workspace)?;
        }
        let validity = validity.finish(workspace)?;
        let values = crate::column_kernel::f64_column_from_admitted(f64_values, validity, workspace)?;
        Ok(IndicatorCapture { values, end: make_state(request.rows.end), marks: marks_out })
    }
    /// Output column dtype produced by this codec.
    pub fn output_dtype(&self) -> volas_core::DType {
        self.kernel.output_dtype()
    }

    /// Whether periodic checkpoints wait until the kernel's first seeded output.
    pub fn periodic_marks_wait_for_seed(&self) -> bool {
        matches!(self.kernel, IndicatorKernel::MovingAverage(stage) if stage.kind().is_ema())
    }

    /// Relative 1-based mark offset of the earliest row where an observation-seeded
    /// kernel can produce a seeded checkpoint, honoring the codec's participation rules.
    pub fn earliest_seeded_mark(&self, inputs: &[&Column], rows: Range<usize>) -> Option<usize> {
        let IndicatorKernel::MovingAverage(stage) = self.kernel else { return None; };
        let (period, _) = stage.parameters();
        if !stage.kind().is_ema() || self.clock() != Clock::Observations {
            return None;
        }
        let input = inputs.first()?;
        if !input.validity().has_nulls() && self.options.nan_policy != NanPolicy::Omit {
            return Some(period.min(rows.len() + 1));
        }
        let end = rows.end.min(input.len());
        let earliest = (rows.start..end)
            .filter(|&row| {
                crate::missing::classify_row(&[*input], row, self.options.nan_policy) != crate::missing::KernelRow::Gap
            })
            .nth(period - 1)
            .map_or(rows.len() + 1, |row| row + 1 - rows.start);
        Some(earliest)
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

    pub fn capture_pass(&self, inputs: &[&Column], origin: usize, rows: Range<usize>,
        marks: &[usize], workspace: &AdmittedWorkspace) -> Result<KernelPass> {
        self.validate_inputs(inputs, origin, &rows)?;
        if marks.windows(2).any(|w| w[0] >= w[1])
            || marks.iter().any(|&mark| mark <= rows.start || mark > rows.end)
        {
            return Err(VolasError::Value("invalid indicator capture marks".into()));
        }
        let width = self.state_words_for_prefix(rows.len())?;
        let state_bytes = self.peak_state_bytes_for_prefix(rows.len())?;
        let variable = self.kernel.is_variable_width();
        let point_words = if variable {
            marks.iter().try_fold(0usize, |sum, mark| {
                sum.checked_add(self.state_words_for_prefix(mark - rows.start)?).ok_or_else(capacity_error)
            })?
        } else {
            marks.len().checked_mul(width).ok_or_else(capacity_error)?
        };
        let out_dtype = self.kernel.output_dtype();
        let mut f64_values = if out_dtype == DType::F64 {
            workspace.vec(rows.len())?
        } else {
            workspace.vec(0)?
        };
        let mut bool_values = if out_dtype == DType::Bool {
            workspace.vec(rows.len())?
        } else {
            workspace.vec(0)?
        };
        let mut validity = crate::column_kernel::AdmittedValidity::new(rows.len(), workspace)?;
        let scalar_tail = PipelineSpec::of(&self.kernel).filter(|spec| spec.can_finish_from_scalar_tail());
        let mut state = match self.dense_mavp(inputs, origin, rows.clone(), workspace)? {
            Some(dense) => CaptureState::DenseMavp(dense),
            None => {
                let start = origin + rows.start;
                let owned = if let Some(spec) = scalar_tail {
                    let pipeline = Pipeline::start_scalar_capture(spec, rows.len(), workspace)?;
                    self.assemble(IndicatorCursor::new(start), Body::Pipeline(Box::new(pipeline)))
                } else {
                    self.start_prefix(start, rows.len(), workspace)?
                };
                CaptureState::Owned(owned)
            }
        };
        let mut points = if variable {
            KernelPoints::try_with_workspace(marks.len(), point_words, workspace.clone())?
        } else {
            KernelPoints::try_with_uniform_workspace(marks.len(), width, workspace.clone())?
        };
        let mut marks = marks.iter().copied().peekable();
        let mut observers: [_; 8] = std::array::from_fn(|slot| {
            inputs.get(slot).and_then(|column| column.capture_nan_fact(rows.clone()))
        });
        let mut rows = rows;
        let last = rows.next_back();
        for row in rows {
            let value = state.step(inputs, origin, row, workspace)?;
            for observe in observers.iter_mut().flatten() { observe(row); }
            if out_dtype == DType::Bool {
                bool_values.try_push(value.is_some_and(super::decode_bool_word), workspace)?;
            } else {
                f64_values.try_push(value.unwrap_or_default(), workspace)?;
            }
            validity.push(value.is_some());
            if marks.next_if_eq(&(row + 1)).is_some() {
                let width = state.word_len();
                points.try_capture(origin + row + 1, width, |words| {
                    state.write(self, words);
                })?;
            }
        }
        let (before, after) = if let (Some(row), Some(spec)) = (last, scalar_tail) {
            let CaptureState::Owned(state) = state
                else { unreachable!("scalar extrema pipeline") };
            let cursor = state.cursor;
            let Body::Pipeline(pipeline) = state.body
                else { unreachable!("scalar extrema pipeline") };
            let mut before = pipeline.capture_scalar_tail(spec, cursor, width, workspace)?;
            before[..BINDING].copy_from_slice(&self.binding);
            cursor.write(&mut before[BINDING..HEADER]);
            let mut after = workspace.alloc_vec(width, before.capacity() as u128 * 8)?;
            after.resize(width, 0.0);
            let absolute = origin + row;
            let input = RowInput::Columns { inputs, row };
            let mut options = self.options;
            options.recursive_clock = self.clock();
            let (observed, value) = spec.finish_from_scalar_tail(
                cursor, absolute, input, options, (&before[HEADER..], &mut after[HEADER..]), workspace,
            )
                .map_err(|error| crate::missing::input_error_at_row(error, absolute))?;
            after[..BINDING].copy_from_slice(&self.binding);
            cursor.candidate(absolute, observed)?.write(&mut after[BINDING..HEADER]);
            for observe in observers.iter_mut().flatten() { observe(row); }
            if out_dtype == DType::Bool {
                bool_values.try_push(value.is_some_and(super::decode_bool_word), workspace)?;
            } else {
                f64_values.try_push(value.unwrap_or_default(), workspace)?;
            }
            validity.push(value.is_some());
            (before, after)
        } else {
            let mut before = workspace.alloc_vec(state.word_len(), state_bytes)?;
            before.resize(state.word_len(), 0.0);
            state.write(self, &mut before);
            if let Some(row) = last {
                let value = state.step(inputs, origin, row, workspace)?;
                for observe in observers.iter_mut().flatten() { observe(row); }
                if out_dtype == DType::Bool {
                    bool_values.try_push(value.is_some_and(super::decode_bool_word), workspace)?;
                } else {
                    f64_values.try_push(value.unwrap_or_default(), workspace)?;
                }
                validity.push(value.is_some());
            }
            let mut after = workspace.alloc_vec(state.word_len(), state_bytes + before.capacity() as u128 * 8)?;
            after.resize(state.word_len(), 0.0);
            state.write(self, &mut after);
            drop(state);
            (before, after)
        };
        if let Some(row) = last {
            if marks.next_if_eq(&(row + 1)).is_some() {
                points.try_capture(origin + row + 1, after.len(), |words| {
                    words.copy_from_slice(&after)
                })?;
            }
        }
        let validity = validity.finish(workspace)?;
        let values = if out_dtype == DType::Bool {
            crate::column_kernel::bool_column_from_admitted(bool_values, validity, workspace)?
        } else {
            crate::column_kernel::f64_column_from_admitted(f64_values, validity, workspace)?
        };
        Ok(KernelPass { values, after, before, points })
    }

    /// A borrowed SUM batch needs a continuation codec only for the staged path.
    #[doc(hidden)]
    pub fn rolling_sum_column(input: &Column, period: usize, origin: usize, options: crate::IndicatorOptions,
        budget: &mut MemoryBudget) -> Result<Column> {
        let codec = || {
            Self::new(IndicatorKernel::WindowReduction { period, reduction: Reduction::Sum }, options)
        };
        let dense = input.as_f64().filter(|_| {
            period != 0 && origin.checked_add(input.len()).is_some()
            && !input.validity().has_nulls() && input.input_fact().is_bounded()
        });
        if let Some(values) = dense {
            if values.is_empty() { return Ok(Column::f64(Vec::new())); }
            if let Some(column) = dense_sum(values, period, budget)? { return Ok(column); }
            return codec()?.staged_column(&[input], origin, input.len(), budget);
        }
        codec()?.column(&[input], origin, budget)
    }

    pub fn column(&self, inputs: &[&Column], origin: usize, budget: &mut MemoryBudget) -> Result<Column> {
        if let IndicatorKernel::TtmSqueeze { period, bb_mult, kc_mult, on } = self.kernel {
            if inputs.len() != 3 {
                return Err(VolasError::Shape("incorrect number of indicator operands".into()));
            }
            return if on {
                crate::indicators::ttm_squeeze_on(
                    inputs[0], inputs[1], inputs[2], period, bb_mult, kc_mult, origin, self.options, budget,
                )
            } else {
                crate::indicators::ttm_squeeze_momentum(
                    inputs[0], inputs[1], inputs[2], period, origin, self.options, budget,
                )
            };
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
                    return crate::column_kernel::dense_batch_output(len, period - 1, budget, |workspace| {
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
        let result = crate::column_kernel::admit(budget, |workspace| {
            let mut state = self.start_prefix(origin, len, workspace)?;
            let mut validity = crate::column_kernel::AdmittedValidity::new(len, workspace)?;
            match out_dtype {
                DType::Bool => {
                    let mut values = workspace.vec(len)?;
                    admitted_output = true;
                    for row in 0..len {
                        let value = state.step_columns(inputs, origin, row, workspace)?;
                        values.try_push(value.is_some_and(super::decode_bool_word), workspace)?;
                        validity.push(value.is_some());
                    }
                    let validity = validity.finish(workspace)?;
                    crate::column_kernel::bool_column_from_admitted(values, validity, workspace)
                }
                _ => {
                    let mut values = workspace.vec(len)?;
                    admitted_output = true;
                    for row in 0..len {
                        let value = state.step_columns(inputs, origin, row, workspace)?;
                        values.try_push(value.unwrap_or_default(), workspace)?;
                        validity.push(value.is_some());
                    }
                    let validity = validity.finish(workspace)?;
                    crate::column_kernel::f64_column_from_admitted(values, validity, workspace)
                }
            }
        });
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
        use crate::column_kernel::{
            contiguous_input, contiguous_input_bytes, contiguous_inputs_bytes, dense_output,
            stage_contiguous_inputs, stage_contiguous_slice,
        };
        use crate::missing::{is_dense_float, is_dense_within_band};
        use crate::raw::indicators as raw;
        let source = inputs[0];
        let len = source.len();
        let line_bytes = len as u128 * size_of::<f64>() as u128;
        let source_bytes = contiguous_input_bytes(source);
        match &self.kernel {
            IndicatorKernel::WindowReduction { period, reduction: Reduction::Sum } if source.as_f64().is_some() && source.input_fact().is_bounded() => {
                dense_sum(source.as_f64().expect("dense F64 input"), *period, budget)
            }
            IndicatorKernel::MovingAverage(stage) => {
                if !dense_ma_admitted(stage.kind(), source) {
                    return Ok(None);
                }
                let (period, _) = stage.parameters();
                if let Some(data) = source.as_f64().filter(|_| stage.kind().is_sma() && is_dense_within_band(source)) {
                    return dense_output(len, stage.lookback(), line_bytes, budget, |workspace| {
                        crate::raw::kernels::sma_in_band(data, period, workspace)
                    }).map(Some);
                }
                if stage.kind().is_trima() {
                    let peak = raw::trima_workset(len, period, source.as_f64()).peak_bytes;
                    return dense_output(len, stage.lookback(), source_bytes + peak, budget, |workspace| {
                        let data = contiguous_input(source, workspace, 0)?;
                        admitted_generic_ma(&data, *stage, workspace, source_bytes)
                    }).map(Some);
                }
                dense_output(len, stage.lookback(), source_bytes + stage.contiguous_bytes(len), budget, |workspace| {
                    let data = contiguous_input(source, workspace, 0)?;
                    admitted_generic_ma(&data, *stage, workspace, source_bytes)
                }).map(Some)
            }
            IndicatorKernel::Macd { fast, slow, signal, histogram }
                if is_dense_within_band(source) =>
            {
                let lookback = (slow - 1).saturating_add(signal.map_or(0, |period| period - 1));
                let scratch = line_bytes * if signal.is_some() && *histogram { 2 } else { 1 };
                dense_output(len, lookback, source_bytes + scratch, budget, |workspace| {
                    let data = contiguous_input(source, workspace, 0)?;
                    match signal {
                        Some(period) if *histogram => raw::macd_histogram_pass(&data, *fast, *slow, *period, workspace),
                        Some(period) => raw::macd_signal_pass(&data, *fast, *slow, *period, workspace),
                        None => raw::macd_pass(&data, *fast, *slow, workspace),
                    }
                }).map(Some)
            }
            IndicatorKernel::Bollinger { period, times, line } if is_dense_float(source) => dense_output(len, period - 1, source_bytes + line_bytes, budget, |workspace| {
                    let data = contiguous_input(source, workspace, 0)?;
                    raw::boll_band_pass(&data, *period, *times, *line, workspace)
                }).map(Some),
            IndicatorKernel::CommodityChannel { period } if inputs.iter().all(|input| is_dense_within_band(input)) => {
                let cols = <[&Column; 3]>::try_from(inputs).expect("admitted HLC operands");
                let staged = contiguous_inputs_bytes(&cols);
                dense_output(len, period - 1, staged + line_bytes, budget, |workspace| {
                    let ([high, low, close], _live) = stage_contiguous_inputs(cols, workspace)?;
                    raw::cci_pass(&high, &low, &close, *period, workspace)
                }).map(Some)
            }
            IndicatorKernel::LinearRegression { period, line } if is_dense_float(source) => {
                let bounded = source.input_fact().is_bounded();
                dense_output(len, period - 1, source_bytes + line_bytes, budget, |workspace| {
                    let data = contiguous_input(source, workspace, 0)?;
                    raw::linreg_pass_with(&data, *period, *line, bounded, workspace)
                }).map(Some)
            }
            IndicatorKernel::UltimateOscillator { periods } if inputs.iter().all(|input| is_dense_float(input)) => {
                let cols = <[&Column; 3]>::try_from(inputs).expect("admitted HLC operands");
                let staged = contiguous_inputs_bytes(&cols);
                let peak = raw::ultosc_workset(len, *periods).peak_bytes;
                let lookback = periods[0].max(periods[1]).max(periods[2]);
                dense_output(len, lookback, staged + peak, budget, |workspace| {
                    let ([high, low, close], _live) = stage_contiguous_inputs(cols, workspace)?;
                    raw::ultosc_pass_with([&high, &low, &close], *periods, origin, false, workspace)
                }).map(Some)
            }
            IndicatorKernel::MoneyFlowIndex { period } if inputs.iter().all(|input| is_dense_float(input)) => {
                let cols = <[&Column; 4]>::try_from(inputs).expect("admitted HLCV operands");
                let staged = contiguous_inputs_bytes(&cols);
                let peak = crate::raw::KernelWorkset::with_scratch::<[f64; 2]>(len, (*period).min(len)).peak_bytes;
                dense_output(len, *period, staged + peak, budget, |workspace| {
                    let ([high, low, close, volume], _live) = stage_contiguous_inputs(cols, workspace)?;
                    raw::mfi_pass(&high, &low, &close, &volume, *period, origin, workspace)
                }).map(Some)
            }
            IndicatorKernel::EaseOfMovement { period } if inputs.iter().all(|input| is_dense_float(input)) => {
                let cols = <[&Column; 3]>::try_from(inputs).expect("admitted HLV operands");
                let staged = contiguous_inputs_bytes(&cols);
                let peak = raw::emv_workset(len).peak_bytes;
                dense_output(len, *period, staged + peak, budget, |workspace| {
                    let ([high, low, volume], _live) = stage_contiguous_inputs(cols, workspace)?;
                    raw::emv_pass(&high, &low, &volume, *period, workspace)
                }).map(Some)
            }
            IndicatorKernel::VolumeRatio { period } if inputs.iter().all(|input| is_dense_float(input)) => {
                let cols = <[&Column; 2]>::try_from(inputs).expect("admitted CV operands");
                let staged = contiguous_inputs_bytes(&cols);
                let peak = crate::raw::KernelWorkset::values(len).peak_bytes;
                dense_output(len, *period, staged + peak, budget, |workspace| {
                    let ([close, volume], _live) = stage_contiguous_inputs(cols, workspace)?;
                    raw::vr_pass_with(&close, &volume, *period, origin, true, workspace)
                }).map(Some)
            }
            IndicatorKernel::FiniteComposition(composition) => {
                if inputs.iter().any(|input| !is_dense_float(input)) { return Ok(None); }
                let staging = contiguous_inputs_bytes(inputs);
                dense_output(len, composition.lookback(), staging + line_bytes, budget, |workspace| {
                    let (operands, _live) = stage_contiguous_slice(inputs, workspace)?;
                    composition.series(len, |slot, row| Some(operands[slot][row]), workspace)
                }).map(Some)
            }
            IndicatorKernel::MovingAverageDifference { fast, slow, signal, .. } => {
                if !is_dense_within_band(source) { return Ok(None); }
                if signal.is_some() {
                    // The typed stages retain the line's remainder and classify
                    // arithmetic NaNs before feeding the signal.
                    return Ok(None);
                }
                let (fp, _) = fast.parameters();
                let (sp, _) = slow.parameters();
                if fast.kind().is_ema() && slow.kind().is_ema() && fp <= sp && origin == 0 {
                    return dense_output(len, fp.max(sp) - 1, source_bytes + line_bytes, budget, |workspace| {
                        let data = contiguous_input(source, workspace, 0)?;
                        raw::macd_pass(&data, fp, sp, workspace)
                    }).map(Some);
                }
                let lookback = fast.lookback().max(slow.lookback());
                let scratch = fast.contiguous_bytes(len).max(line_bytes + slow.contiguous_bytes(len));
                dense_output(len, lookback, source_bytes + scratch, budget, |workspace| {
                    let data = contiguous_input(source, workspace, 0)?;
                    Self::contiguous_difference(&data, *fast, *slow, workspace, source_bytes)
                }).map(Some)
            }

            IndicatorKernel::RecursivePpo(ppo) => {
                crate::column_kernel::technical::ppo_dense_column(*ppo, inputs[0], origin, budget)
            }
            IndicatorKernel::Mavp { min_period, max_period, matype } => {
                if !is_dense_float(inputs[1])
                    || !dense_ma_admitted(*matype, source)
                {
                    return Ok(None);
                }
                let stages = (*min_period..=*max_period).map(|period| {
                    MaStage::from_kind(period, *matype).expect("validated moving average period bank")
                });
                let specs = self.kernel.stage_specs().expect("MAVP stages");
                let lookback = stages.clone().next_back().expect("nonempty MAVP bank").lookback();
                let scratch = if len <= lookback { 0 } else {
                    line_bytes + stages.clone().map(|stage| stage.contiguous_bytes(len)).max().unwrap_or(0)
                };
                let staged = contiguous_inputs_bytes(&[source, inputs[1]]);
                dense_output(len, lookback, staged + scratch, budget, |workspace| {
                    let ([data, selectors], live) = stage_contiguous_inputs([source, inputs[1]], workspace)?;
                    let mut out = workspace.alloc_vec(len, live)?;
                    out.resize(len, f64::NAN);
                    let resident = live + line_bytes;
                    for stage in stages {
                        let (period, _) = stage.parameters();
                        let selected = |row: usize| {
                                super::params::mavp_period(selectors[row], *min_period, *max_period) == Some(period)
                            };
                        if !(lookback..len).any(selected) { continue; }
                        let start = mavp::covered::alignment(specs, period - min_period);
                        let values = admitted_generic_ma(&data[start..], stage, workspace, resident)?;
                        for row in (lookback..len).filter(|&row| selected(row)) { out[row] = values[row - start]; }
                    }
                    Ok(out)
                }).map(Some)
            }
            IndicatorKernel::Tillson { period, vfactor } if is_dense_within_band(source) => dense_output(len, (period - 1).saturating_mul(6), source_bytes + line_bytes, budget, |workspace| {
                    let data = contiguous_input(source, workspace, 0)?;
                    raw::t3_admitted_pass(&data, *period, *vfactor, source.input_fact().is_bounded(), workspace)
                }).map(Some),
            _ => Ok(None),
        }
    }

    fn contiguous_difference(
        data: &[f64], fast: MaStage, slow: MaStage,
        workspace: &AdmittedWorkspace, resident: u128,
    ) -> Result<Vec<f64>> {
        use crate::raw::exact_average::RollingNumerator;
        let (fp, _) = fast.parameters();
        let (sp, _) = slow.parameters();
        let mut main = admitted_generic_ma(data, fast, workspace, resident)?;
        let slower = admitted_generic_ma(
            data, slow, workspace,
            resident + main.capacity() as u128 * size_of::<f64>() as u128,
        )?;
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

fn admitted_generic_ma(
    data: &[f64], stage: MaStage,
    workspace: &AdmittedWorkspace, _resident: u128,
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
    crate::column_kernel::try_dense_batch_output(data.len(), period - 1, budget, |workspace| {
        let reserved = workspace.alloc_vec(data.len(), 0)?;
        let Some(values) = crate::raw::indicators::sum_without_recovery(data, period, reserved) else {
            return Ok(None);
        };
        let out = workspace.adopt_vec(values)?;
        Ok(Some(out))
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

    fn word_len(&self) -> usize {
        match self {
            Self::Owned(state) => state.word_len(),
            Self::DenseMavp(state) => state.word_len(),
        }
    }

    fn write(&self, codec: &IndicatorCodec, words: &mut [f64]) {
        match self {
            Self::Owned(state) => state.write(words),
            Self::DenseMavp(state) => state.write(&codec.binding, codec.options, words),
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
