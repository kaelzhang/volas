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
use crate::missing::{validate_inputs, KernelClock};
use crate::pass::{KernelPass, KernelPoints};
use crate::raw::indicators::MaStage;
use volas_core::materialization::{AdmittedWorkspace, MaterializationPlan};
use volas_core::{Clock, Column, MemoryBudget, NanPolicy, Reduction, Result, VolasError};

impl IndicatorCodec {
    /// Whether periodic checkpoints wait until the kernel's first seeded output.
    pub fn periodic_marks_wait_for_seed(&self) -> bool {
        matches!(self.kernel, IndicatorKernel::MovingAverage(stage) if stage.parameters().1 == 1)
    }

    /// Relative 1-based mark offset of the earliest row where an observation-seeded
    /// kernel can produce a seeded checkpoint, honoring the codec's participation rules.
    pub fn earliest_seeded_mark(&self, inputs: &[&Column], rows: Range<usize>) -> Option<usize> {
        let IndicatorKernel::MovingAverage(stage) = self.kernel else { return None; };
        let (period, kind) = stage.parameters();
        if kind != 1 || self.clock() != Clock::Observations {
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
        let points_bytes = KernelPoints::uniform_capture_bytes(marks.len(), 0).1 + point_words as u128 * 8;
        let before_width = self.state_words_for_prefix(rows.len().saturating_sub(1))?;
        let terminals = (width as u128 + before_width as u128) * size_of::<f64>() as u128;
        let column = volas_core::BufferKind::FixedColumn {
            dtype: volas_core::DType::F64, rows: rows.len(), spare: 0,
            validity: volas_core::ValiditySpec::Bitmap { rows: rows.len() },
        };
        let publish = column.bytes() + column.vec_column_owner_bytes().expect("fixed F64 output");
        let resident = points_bytes + terminals;
        workspace.check(rows.len(), resident + publish + state_bytes)?;
        let mut output_budget = MemoryBudget::with_cap(Some(publish as u64));
        let mut output_scope = output_budget.scope();
        let (plan, slot) = MaterializationPlan::single("indicator capture output", rows.len(), column);
        let mut output = plan.admit(&mut output_scope)?;
        let mut values = output.alloc_vec(slot, rows.len())?;
        let mut validity = output.alloc_validity_builder(slot, rows.len())?;
        let scalar_tail = PipelineSpec::of(&self.kernel).filter(|spec| spec.can_finish_from_scalar_tail());
        let mut state = match self.dense_mavp(inputs, origin, rows.clone(), workspace)? {
            Some(dense) => CaptureState::DenseMavp(dense),
            None => {
                let start = origin + rows.start;
                let owned = if let Some(spec) = scalar_tail {
                    let pipeline = Pipeline::start_scalar_capture(spec, rows.len(), workspace)?;
                    self.assemble(IndicatorCursor::new(start), Body::Pipeline(pipeline))
                } else {
                    self.start_prefix(start, rows.len(), workspace)?
                };
                CaptureState::Owned(owned)
            }
        };
        let point_workspace = Some(workspace.with_resident(state_bytes + publish + terminals));
        let mut points = if variable {
            KernelPoints::try_with_reserved_workspace(marks.len(), point_words, point_workspace)?
        } else {
            KernelPoints::try_with_uniform_workspace(marks.len(), width, point_workspace)?
        };
        let mut marks = marks.iter().copied().peekable();
        let mut observers: [_; 8] = std::array::from_fn(|slot| {
            inputs.get(slot).and_then(|column| column.capture_nan_fact(rows.clone()))
        });
        let mut track = |row, value: Option<f64>| {
            for observe in observers.iter_mut().flatten() { observe(row); }
            values.push(value.unwrap_or_default());
            validity.extend([value.is_some()]);
        };
        let row_workspace = workspace.with_resident(resident + publish);
        let mut rows = rows;
        let last = rows.next_back();
        for row in rows {
            let value = state.step(inputs, origin, row, &row_workspace)?;
            track(row, value);
            if marks.next_if_eq(&(row + 1)).is_some() {
                let width = state.word_len();
                points.try_capture(origin + row + 1, width, |words| {
                    let start = words.len();
                    words.resize(start + width, 0.0);
                    state.write(self, &mut words[start..]);
                })?;
            }
        }
        let checkpoint_workspace = workspace.with_resident(points_bytes + publish);
        let (before, after) = if let (Some(row), Some(spec)) = (last, scalar_tail) {
            let CaptureState::Owned(IndicatorState { body: Body::Pipeline(pipeline), cursor, .. }) = state
                else { unreachable!("scalar extrema pipeline") };
            let mut before = pipeline.capture_scalar_tail(spec, cursor, before_width, &checkpoint_workspace)?;
            before[..BINDING].copy_from_slice(&self.binding);
            cursor.write(&mut before[BINDING..HEADER]);
            let mut after = checkpoint_workspace.alloc_vec(width, before.capacity() as u128 * 8)?;
            after.resize(width, 0.0);
            let absolute = origin + row;
            let input = RowInput::Columns { inputs, row };
            let mut options = self.options;
            options.recursive_clock = self.clock();
            let (observed, value) = spec.finish_from_scalar_tail(cursor, absolute, input, options, &before[HEADER..], &mut after[HEADER..])
                .map_err(|error| crate::missing::input_error_at_row(error, absolute))?;
            after[..BINDING].copy_from_slice(&self.binding);
            cursor.candidate(absolute, observed)?.write(&mut after[BINDING..HEADER]);
            track(row, value);
            (before, after)
        } else {
            let mut before = checkpoint_workspace.alloc_vec(state.word_len(), state_bytes)?;
            before.resize(state.word_len(), 0.0);
            state.write(self, &mut before);
            if let Some(row) = last {
                track(row, state.step(inputs, origin, row, &row_workspace)?);
            }
            let mut after = checkpoint_workspace.alloc_vec(state.word_len(), state_bytes + before.capacity() as u128 * 8)?;
            after.resize(state.word_len(), 0.0);
            state.write(self, &mut after);
            drop(state);
            (before, after)
        };
        if let Some(row) = last {
            if marks.next_if_eq(&(row + 1)).is_some() {
                points.try_capture(origin + row + 1, after.len(), |words| {
                    words.extend_from_slice(&after)
                })?;
            }
        }
        let values = Column::f64_with(values, validity.finish())?;
        output.finish();
        output_scope.commit();
        Ok(KernelPass { values, after, before, points })
    }

    /// A borrowed SUM batch needs a continuation codec only for the staged path.
    #[doc(hidden)]
    pub fn rolling_sum_column(input: &Column, period: usize, origin: usize, options: volas_core::IndicatorOptions,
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
        let len = inputs.first().map_or(0, |input| input.len());
        self.validate_inputs(inputs, origin, &(0..len))?;
        if len == 0 { return Ok(Column::f64(vec![])); }
        if let Some(codec) = self.kernel.dense_smoothing() {
            let column = inputs[0];
            if let Some(data) = column.as_f64() {
                let period = codec.parameters().1;
                if crate::missing::is_dense_within_band(column)
                    && dense_seed_admitted(data, period) {
                    return crate::column_kernel::dense_batch_output(len, period - 1, budget, |admitted, slot| {
                        let mut values = admitted.alloc_repeat(slot, 0.0, len)?;
                        codec.dense_values(data, &mut values);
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
        let result = crate::column_kernel::admit(len, 1, self.peak_state_bytes_for_prefix(len)?, budget, |workspace, admitted, slot| {
            admitted_output = true;
            let mut state = self.start_prefix(origin, len, workspace)?;
            let mut values = admitted.alloc_vec(slot, len)?;
            let mut validity = admitted.alloc_validity_builder(slot, len)?;
            for row in 0..len {
                let value = state.step_columns(inputs, origin, row, workspace)?;
                values.push(value.unwrap_or_default());
                validity.extend([value.is_some()]);
            }
            Column::f64_with(values, validity.finish())
        });
        if !admitted_output && self.options.nan_policy == NanPolicy::Raise && matches!(&result, Err(VolasError::Memory(_))) {
            // A failed reservation has no value pass. Check stage-local input
            // errors before returning the budget error.
            self.validate_unadmitted_activity(inputs, origin, 0..len)?;
        }
        result
    }

    fn validate_unadmitted_activity(&self, inputs: &[&Column], origin: usize, rows: Range<usize>) -> Result<()> {
        if matches!(self.kernel, IndicatorKernel::UltimateOscillator { .. }) { return Ok(()); }
        if let Some(rolling) = self.kernel.rolling() {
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
            return Ok(());
        }
        if let IndicatorKernel::Directional { line, period } = self.kernel {
            let mut stage = DirectionalStage::new(line, period);
            for row in rows {
                stage.advance(origin + row, RowInput::Columns { inputs, row }, self.options)
                    .map_err(|error| crate::missing::input_error_at_row(error, origin + row))?;
            }
        } else if matches!(self.kernel, IndicatorKernel::CumulativeVolume(_) | IndicatorKernel::Tillson { .. } | IndicatorKernel::TrueRange | IndicatorKernel::AccumulativeSwing { .. } | IndicatorKernel::ElderForce { .. })
            || matches!(self.kernel, IndicatorKernel::Volatility(codec) if codec.channel())
        {
            let mut activity = Activity::new(&self.kernel).expect("stage-local activity");
            let mut cursor = IndicatorCursor::new(origin + rows.start);
            for row in rows {
                let absolute = origin + row;
                let (observed, _) = activity.advance(&self.kernel, cursor, absolute,
                    RowInput::Columns { inputs, row }, self.options, None)
                    .map_err(|error| crate::missing::input_error_at_row(error, absolute))?;
                cursor = cursor.candidate(absolute, observed)?;
            }
        }
        Ok(())
    }

    fn contiguous_column(
        &self, inputs: &[&Column], origin: usize, budget: &mut MemoryBudget,
    ) -> Result<Option<Column>> {
        use crate::column_kernel::{contiguous_input, contiguous_input_bytes, dense_output};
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
                let (period, kind) = stage.parameters();
                if let Some(data) = source.as_f64().filter(|_| kind == 0 && is_dense_within_band(source)) {
                    return crate::column_kernel::dense_batch_output(len, stage.lookback(), budget, |admitted, slot| {
                        let values = crate::raw::kernels::sma_in_band(data, period, origin);
                        admitted.claim_external(slot, line_bytes);
                        Ok(values)
                    }).map(Some);
                }
                if kind == 5 {
                    let peak = raw::trima_workset(len, period, source.as_f64()).peak_bytes;
                    return dense_output(len, stage.lookback(), source_bytes + peak, budget, |workspace| {
                        let data = contiguous_input(source, workspace, 0)?;
                        admitted_generic_ma(&data, period, kind, origin, workspace, source_bytes)
                    }).map(Some);
                }
                dense_output(len, stage.lookback(), source_bytes + stage.contiguous_bytes(len), budget, |workspace| {
                    let data = contiguous_input(source, workspace, 0)?;
                    admitted_generic_ma(&data, period, kind, origin, workspace, source_bytes)
                }).map(Some)
            }
            IndicatorKernel::Macd { fast, slow, signal, histogram }
                if is_dense_within_band(source) =>
            {
                let lookback = (slow - 1).saturating_add(signal.map_or(0, |period| period - 1));
                let scratch = line_bytes * if signal.is_some() && *histogram { 2 } else { 1 };
                dense_output(len, lookback, source_bytes + scratch, budget, |workspace| {
                    let data = contiguous_input(source, workspace, 0)?;
                    crate::pass::ValueSink::run(Some(workspace.with_resident(source_bytes)), |sink| {
                        Ok(match signal {
                            Some(period) if *histogram => {
                                raw::macd_histogram_pass(&data, *fast, *slow, *period, sink)
                            }
                            Some(period) => raw::macd_signal_pass(&data, *fast, *slow, *period, sink),
                            None => raw::macd_pass(&data, *fast, *slow, sink),
                        })
                    })
                }).map(Some)
            }
            IndicatorKernel::Bollinger { period, times, line } if is_dense_float(source) => dense_output(len, period - 1, source_bytes + line_bytes, budget, |workspace| {
                    let data = contiguous_input(source, workspace, 0)?;
                    crate::pass::ValueSink::run(Some(workspace.with_resident(source_bytes)), |sink| {
                        Ok(raw::boll_band_pass(&data, *period, *times, *line, origin, sink))
                    })
                }).map(Some),
            IndicatorKernel::CommodityChannel { period } if inputs.iter().all(|input| is_dense_float(input)) => {
                let [high, low, close] = <[&Column; 3]>::try_from(inputs).expect("admitted HLC operands");
                let [hb, lb, cb] = [high, low, close].map(contiguous_input_bytes);
                let staged = hb + lb + cb;
                dense_output(len, period - 1, staged + line_bytes, budget, |workspace| {
                    let high = contiguous_input(high, workspace, 0)?;
                    let low = contiguous_input(low, workspace, hb)?;
                    let close = contiguous_input(close, workspace, hb + lb)?;
                    crate::pass::ValueSink::run(Some(workspace.with_resident(staged)), |sink| {
                        Ok(raw::cci_pass(&high, &low, &close, *period, origin, sink))
                    })
                }).map(Some)
            }
            IndicatorKernel::LinearRegression { period, line } if is_dense_float(source) => {
                let bounded = source.input_fact().is_bounded();
                dense_output(len, period - 1, source_bytes + line_bytes, budget, |workspace| {
                    let data = contiguous_input(source, workspace, 0)?;
                    crate::pass::ValueSink::run(Some(workspace.with_resident(source_bytes)), |sink| {
                        Ok(raw::linreg_pass_with(&data, *period, *line, origin, bounded, sink))
                    })
                }).map(Some)
            }
            IndicatorKernel::UltimateOscillator { periods } if inputs.iter().all(|input| is_dense_float(input)) => {
                let [high, low, close] = <[&Column; 3]>::try_from(inputs).expect("admitted HLC operands");
                let [high_bytes, low_bytes, close_bytes] = [high, low, close].map(contiguous_input_bytes);
                let staged = high_bytes + low_bytes + close_bytes;
                let peak = raw::ultosc_workset(len, *periods).peak_bytes;
                let lookback = periods[0].max(periods[1]).max(periods[2]);
                dense_output(len, lookback, staged + peak, budget, |workspace| {
                    let high = contiguous_input(high, workspace, 0)?;
                    let low = contiguous_input(low, workspace, high_bytes)?;
                    let close = contiguous_input(close, workspace, high_bytes + low_bytes)?;
                    crate::pass::ValueSink::run(Some(workspace.with_resident(staged)), |sink| {
                        Ok(raw::ultosc_pass_with([&high, &low, &close], *periods, origin, false, sink))
                    })
                }).map(Some)
            }
            IndicatorKernel::MoneyFlowIndex { period } if inputs.iter().all(|input| is_dense_float(input)) => {
                let [high, low, close, volume] = <[&Column; 4]>::try_from(inputs).expect("admitted HLCV operands");
                let [hb, lb, cb, vb] = [high, low, close, volume].map(contiguous_input_bytes);
                let staged = hb + lb + cb + vb;
                let peak = crate::raw::KernelWorkset::with_scratch::<[f64; 2]>(len, (*period).min(len)).peak_bytes;
                dense_output(len, *period, staged + peak, budget, |workspace| {
                    let high = contiguous_input(high, workspace, 0)?;
                    let low = contiguous_input(low, workspace, hb)?;
                    let close = contiguous_input(close, workspace, hb + lb)?;
                    let volume = contiguous_input(volume, workspace, hb + lb + cb)?;
                    crate::pass::ValueSink::run(Some(workspace.with_resident(staged)), |sink| {
                        Ok(raw::mfi_pass(&high, &low, &close, &volume, *period, origin, sink))
                    })
                }).map(Some)
            }
            IndicatorKernel::EaseOfMovement { period } if inputs.iter().all(|input| is_dense_float(input)) => {
                let [high, low, volume] = <[&Column; 3]>::try_from(inputs).expect("admitted HLV operands");
                let [hb, lb, vb] = [high, low, volume].map(contiguous_input_bytes);
                let staged = hb + lb + vb;
                let peak = raw::emv_workset(len).peak_bytes;
                dense_output(len, *period, staged + peak, budget, |workspace| {
                    let high = contiguous_input(high, workspace, 0)?;
                    let low = contiguous_input(low, workspace, hb)?;
                    let volume = contiguous_input(volume, workspace, hb + lb)?;
                    crate::pass::ValueSink::run(Some(workspace.with_resident(staged)), |sink| {
                        Ok(raw::emv_pass(&high, &low, &volume, *period, origin, sink))
                    })
                }).map(Some)
            }
            IndicatorKernel::VolumeRatio { period } if inputs.iter().all(|input| is_dense_float(input)) => {
                let [close, volume] = <[&Column; 2]>::try_from(inputs).expect("admitted CV operands");
                let [cb, vb] = [close, volume].map(contiguous_input_bytes);
                let staged = cb + vb;
                let peak = crate::raw::KernelWorkset::values(len).peak_bytes;
                dense_output(len, *period, staged + peak, budget, |workspace| {
                    let close = contiguous_input(close, workspace, 0)?;
                    let volume = contiguous_input(volume, workspace, cb)?;
                    crate::pass::ValueSink::run(Some(workspace.with_resident(staged)), |sink| {
                        Ok(raw::vr_pass_with(&close, &volume, *period, origin, true, sink))
                    })
                }).map(Some)
            }
            IndicatorKernel::FiniteComposition(composition) => {
                use std::borrow::Cow;
                if inputs.iter().any(|input| !is_dense_float(input)) { return Ok(None); }
                let staging: u128 = inputs.iter().map(|input| contiguous_input_bytes(input)).sum();
                dense_output(len, composition.lookback(), staging + line_bytes, budget, |workspace| {
                    let mut operands: [Cow<'_, [f64]>; 8] = std::array::from_fn(|_| Cow::Borrowed(&[] as &[f64]));
                    let mut live = 0;
                    for (destination, input) in operands.iter_mut().zip(inputs) {
                        *destination = contiguous_input(input, workspace, live)?;
                        live += contiguous_input_bytes(input);
                    }
                    crate::pass::ValueSink::run(Some(workspace.with_resident(live)), |sink| {
                        Ok(composition.series(len, |slot, row| Some(operands[slot][row]), sink))
                    })
                }).map(Some)
            }
            IndicatorKernel::MovingAverageDifference { fast, slow, signal, .. } => {
                if !is_dense_within_band(source) { return Ok(None); }
                if signal.is_some() {
                    // The typed stages retain the line's remainder and classify
                    // arithmetic NaNs before feeding the signal.
                    return Ok(None);
                }
                let (fp, fm) = fast.parameters();
                let (sp, sm) = slow.parameters();
                if fm == 1 && sm == 1 && fp <= sp && origin == 0 {
                    return dense_output(len, fp.max(sp) - 1, source_bytes + line_bytes, budget, |workspace| {
                        let data = contiguous_input(source, workspace, 0)?;
                        crate::pass::ValueSink::run(Some(workspace.with_resident(source_bytes)), |sink| {
                            Ok(raw::macd_pass(&data, fp, sp, sink))
                        })
                    }).map(Some);
                }
                let lookback = fast.lookback().max(slow.lookback());
                let scratch = fast.contiguous_bytes(len).max(line_bytes + slow.contiguous_bytes(len));
                dense_output(len, lookback, source_bytes + scratch, budget, |workspace| {
                    let data = contiguous_input(source, workspace, 0)?;
                    Self::contiguous_difference(&data, *fast, *slow, origin, workspace, source_bytes)
                }).map(Some)
            }

            IndicatorKernel::RecursivePpo(ppo) => {
                crate::column_kernel::technical::ppo_dense_column(*ppo, inputs[0], origin, budget)
            }
            IndicatorKernel::Mavp { min_period, max_period, matype } => {
                if !is_dense_float(inputs[1]) { return Ok(None); }
                let selector_bytes = contiguous_input_bytes(inputs[1]);
                let stages = (*min_period..=*max_period).map(|period| {
                    MaStage::new(period, *matype).expect("validated moving average period bank")
                });
                let specs = self.kernel.stage_specs().expect("MAVP stages");
                let lookback = stages.clone().next_back().expect("nonempty MAVP bank").lookback();
                let scratch = if len <= lookback { 0 } else {
                    line_bytes + stages.clone().map(|stage| stage.contiguous_bytes(len)).max().unwrap_or(0)
                };
                dense_output(len, lookback, source_bytes + selector_bytes + scratch, budget, |workspace| {
                    let data = contiguous_input(source, workspace, 0)?;
                    let selectors = contiguous_input(inputs[1], workspace, source_bytes)?;
                    let mut out = workspace.alloc_vec(len, source_bytes + selector_bytes)?;
                    out.resize(len, f64::NAN);
                    let resident = source_bytes + selector_bytes + line_bytes;
                    for stage in stages {
                        let (period, kind) = stage.parameters();
                        let selected = |row: usize| {
                                (selectors[row] as usize).clamp(*min_period, *max_period) == period
                            };
                        if !(lookback..len).any(selected) { continue; }
                        let start = mavp::covered::alignment(specs, period - min_period);
                        let values = admitted_generic_ma(&data[start..], period, kind, origin + start, workspace, resident)?;
                        for row in (lookback..len).filter(|&row| selected(row)) { out[row] = values[row - start]; }
                    }
                    Ok(out)
                }).map(Some)
            }
            IndicatorKernel::Tillson { period, vfactor } => dense_output(len, (period - 1).saturating_mul(6), source_bytes + line_bytes, budget, |workspace| {
                    let data = contiguous_input(source, workspace, 0)?;
                    crate::pass::ValueSink::run(Some(workspace.with_resident(source_bytes)), |sink| {
                        Ok(raw::t3_admitted_pass(&data, *period, *vfactor, source.input_fact().is_bounded(), sink))
                    })
                }).map(Some),
            _ => Ok(None),
        }
    }

    fn contiguous_difference(
        data: &[f64], fast: MaStage, slow: MaStage, origin: usize,
        workspace: &AdmittedWorkspace, resident: u128,
    ) -> Result<Vec<f64>> {
        use crate::raw::exact_average::RollingNumerator;
        let (fp, fm) = fast.parameters();
        let (sp, sm) = slow.parameters();
        let mut main = admitted_generic_ma(data, fp, fm, origin, workspace, resident)?;
        let slower = admitted_generic_ma(
            data, sp, sm, origin, workspace,
            resident + main.capacity() as u128 * size_of::<f64>() as u128,
        )?;
        let mut fast_exact = RollingNumerator::new(data, fp, fm);
        let mut slow_exact = RollingNumerator::new(data, sp, sm);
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
        if let Some(spec) = PipelineSpec::of(&self.kernel) {
            return spec.validate_inputs(inputs, origin, rows, self.options);
        }
        if self.kernel.validates_operands_per_row() {
            // Stage-local reads validate the actual operands during the one pass.
            // Only the unpublished output and state are changed before success.
            validate_inputs(inputs, &(0..0), KernelClock::Pointwise, NanPolicy::Propagate)?;
            if rows.start > rows.end || rows.end > inputs[0].len() {
                return Err(VolasError::Shape("invalid indicator observation range".into()));
            }
            if matches!(self.kernel, IndicatorKernel::UltimateOscillator { .. })
                && (self.options.nan_policy == NanPolicy::Raise || inputs.iter().any(|input| input.as_i64().is_some()))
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
        crate::missing::validate_inputs_at(inputs, rows, origin, KernelClock::Recursive, self.options.nan_policy)
    }
}

fn admitted_generic_ma(
    data: &[f64], period: usize, kind: usize, origin: usize,
    workspace: &AdmittedWorkspace, resident: u128,
) -> Result<Vec<f64>> {
    use crate::pass::StateSink;
    use crate::raw::indicators as raw;
    let output_bytes = data.len() as u128 * size_of::<f64>() as u128;
    let kind = raw::generic_ma_type(period, kind);
    match kind {
        0 => crate::pass::ValueSink::run(Some(workspace.with_resident(resident)), |sink| {
            Ok(crate::raw::kernels::sma_value_kernel(data, period, origin, sink))
        }),
        1 => crate::pass::ValueSink::run(Some(workspace.with_resident(resident)), |sink| {
            Ok(raw::ema_pass(data, period, sink))
        }),
        2 => {
            let spill = crate::admission::sum_recovery_budget(
                data, period, Some(workspace), resident + output_bytes,
            )?;
            raw::wma_finite_in(data, period, &spill).map_err(|_| {
                VolasError::Memory("weighted moving average recovery exceeds request capacity".into())
            })
        }
        3 => crate::pass::ValueSink::run(Some(workspace.with_resident(resident)), |sink| {
            Ok(raw::dema_pass(data, period, sink))
        }),
        4 => crate::pass::ValueSink::run(Some(workspace.with_resident(resident)), |sink| {
            Ok(raw::tema_pass(data, period, sink))
        }),
        5 => crate::pass::ValueSink::run(Some(workspace.with_resident(resident)), |sink| {
            Ok(raw::trima_pass(data, period, origin, sink))
        }),
        6 => crate::pass::ValueSink::run(Some(workspace.with_resident(resident)), |sink| {
            Ok(raw::kama_pass(data, period, origin, sink))
        }),
        7 => crate::pass::ValueSink::run(Some(workspace.with_resident(resident)), |sink| {
            Ok(raw::mama_pass(data, 0.5, 0.05, false, sink))
        }),
        8 => crate::pass::ValueSink::run(Some(workspace.with_resident(resident)), |sink| {
            Ok(raw::t3_pass(data, period, 0.7, sink))
        }),
        _ => crate::pass::ValueSink::run(Some(workspace.with_resident(resident)), |sink| {
            Ok(sink.output(data.len(), f64::NAN).unwrap_or_default())
        }),
    }
}

fn dense_sum(data: &[f64], period: usize, budget: &mut MemoryBudget) -> Result<Option<Column>> {
    crate::column_kernel::try_dense_batch_output(data.len(), period - 1, budget, |admitted, slot| {
        let reserved = admitted.alloc_vec(slot, data.len())?;
        Ok(crate::raw::indicators::sum_without_recovery(data, period, reserved))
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
}
