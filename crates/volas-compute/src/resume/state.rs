use volas_core::materialization::AdmittedWorkspace;
use volas_core::{Clock, Column, IndicatorOptions, NanPolicy, Result};

use crate::raw::indicators::MaStage;

use super::activity::RowInput;
use super::pipeline::{self, PipelineSpec};
use super::ring::WindowKind;
use super::{
    borrowed, invalid_state, smoothing, wire, Body, IndicatorCursor, IndicatorKernel,
    IndicatorState, StageSpec, StageState, StepError, StepResult, HEADER,
};

impl IndicatorState {
    pub fn cursor(&self) -> IndicatorCursor { self.cursor }

    pub fn word_len(&self) -> usize {
        match &self.body {
            Body::MavpWarmup(warmup) => warmup.word_len(self.cursor),
            Body::MavpCovered(activity) => activity.word_len(self.kernel.stage_specs().expect("MAVP stages"), self.cursor),
            _ if self.kernel.smoothing().is_some() => smoothing::WORDS,
            _ => HEADER + self.body.word_len(&self.kernel, self.cursor),
        }
    }

    pub fn advance(&mut self, absolute: usize, value: Option<f64>, clock: Clock) -> Result<Option<f64>> {
        self.step(absolute, &[value], clock, None).map_err(StepError::into_volas_error)
    }

    pub(super) fn step_columns(&mut self, inputs: &[&Column], origin: usize, row: usize, workspace: &AdmittedWorkspace) -> Result<Option<f64>> {
        let absolute = origin + row;
        self.step_input(absolute, RowInput::Columns { inputs, row }, self.kernel.clock(self.options), Some(workspace))
            .map_err(|error| crate::missing::input_error_at_row(error.into_volas_error(), absolute))
    }

    pub(super) fn step(&mut self, absolute: usize, values: &[Option<f64>], clock: Clock, workspace: Option<&AdmittedWorkspace>) -> StepResult<Option<f64>> {
        self.step_input(absolute, RowInput::Values(values), clock, workspace)
    }

    pub(super) fn step_input(
        &mut self, absolute: usize, input: RowInput<'_>, clock: Clock, workspace: Option<&AdmittedWorkspace>,
    ) -> StepResult<Option<f64>> {
        let slots = self.kernel.inputs();
        input.check_width(slots)?;
        if matches!(self.body, Body::MavpCovered(_)) { return Err(invalid_state().into()); }
        if matches!(self.body, Body::Activity(_) | Body::Pipeline(_) | Body::Direction(_)) {
            let mut options = self.options;
            options.recursive_clock = clock;
            return self.step_activity(absolute, input, options, workspace);
        }
        if let (IndicatorKernel::UltimateOscillator { .. }, Body::Window(window)) = (&self.kernel, &mut self.body) {
            let spec = self.kernel.window().expect("ultimate oscillator window");
            let options = IndicatorOptions { window_clock: clock, ..self.options };
            let (cursor, result) = window.advance_ultimate(spec, self.cursor, absolute, input, options, workspace)?;
            self.cursor = cursor;
            return Ok(result);
        }
        let values = if let (Some(rolling), Body::Window(window)) = (self.kernel.rolling(), &self.body) {
            let has_price = window.has_price(rolling.prior_prices());
            rolling.input(input, has_price, clock, self.options.nan_policy)?
        } else {
            input.joint(slots, self.options.nan_policy)?
        };
        let values = &values[..slots];
        let observed = values.iter().all(Option::is_some);
        let cursor = self.cursor.candidate(absolute, observed)?;
        let result = if let Body::MavpWarmup(warmup) = &mut self.body {
            let specs = self.kernel.stage_specs().expect("MAVP stage specification");
            let (bank, value) = warmup.advance(specs, self.cursor, cursor, values, observed,
                clock, self.options, workspace.expect("multi-input indicator has workspace"))?;
            if let Some(bank) = bank { self.body = bank; }
            value
        } else {
            self.body.advance(&self.kernel, values, observed, absolute, clock, self.options, self.cursor, workspace)?
        };
        self.cursor = cursor;
        Ok(result)
    }

    fn step_activity(&mut self, absolute: usize, row: RowInput<'_>, options: IndicatorOptions, workspace: Option<&AdmittedWorkspace>) -> StepResult<Option<f64>> {
        self.cursor.candidate(absolute, false)?;
        let (observed, result) = match &mut self.body {
            Body::Activity(activity) => activity.advance(&self.kernel, self.cursor, absolute, row, options, workspace)?,
            Body::Direction(direction) => direction.advance(absolute, row, options, workspace.expect("directional workspace"))?,
            Body::Pipeline(pipeline) => {
                let spec = PipelineSpec::of(&self.kernel).expect("pipeline specification");
                pipeline.advance(spec, self.cursor, absolute, row, options, workspace)?
            }
            _ => unreachable!("stage-local operand state"),
        };
        self.cursor = self.cursor.candidate(absolute, observed)?;
        Ok(result)
    }

    pub(super) fn write(&self, words: &mut [f64]) {
        if let Body::MavpCovered(activity) = &self.body {
            activity.write(self.kernel.stage_specs().expect("MAVP stages"), &self.binding, self.cursor, words);
            return;
        }
        if let Body::MavpWarmup(warmup) = &self.body {
            warmup.write(self.kernel.stage_specs().expect("MAVP stage specification"), self.options, self.cursor, words);
            return;
        }
        if let Some(codec) = self.kernel.smoothing() {
            let Body::Stage(StageState::Smooth(stages)) = &self.body else { unreachable!("smoothing stage") };
            smoothing::write(codec, self.options, self.cursor, &stages[0], words);
            return;
        }
        wire::write_standard_header(&self.binding, self.cursor, words);
        self.body.write(&self.kernel, &mut words[HEADER..], self.cursor);
    }
}

#[derive(Clone, Copy)]
pub(super) enum StageSpecs {
    One(StageSpec),
    Ppo([MaStage; 2]),
    Mavp { min_period: usize, max_period: usize, matype: usize },
}

impl Body {
    pub(super) fn word_len(&self, kernel: &IndicatorKernel, cursor: IndicatorCursor) -> usize {
        if let Self::Direction(direction) = self { return direction.word_len(); }
        kernel.prefix_body_sizes(cursor.range().len()).expect("admitted indicator layout").0
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn advance_bank(&mut self, specs: StageSpecs, values: &[Option<f64>], observed: bool,
        absolute: usize, clock: Clock, options: IndicatorOptions, cursor: IndicatorCursor,
        workspace: Option<&AdmittedWorkspace>,
    ) -> StepResult<Option<f64>> {
        let Self::Bank { stages, candidates } = self else { unreachable!("stage bank") };
        let options = IndicatorOptions { recursive_clock: clock, ..options };
        if matches!(specs, StageSpecs::Ppo(_)) && options.nan_policy != NanPolicy::Raise {
            if let [StageState::Smooth(fast), StageState::Smooth(slow)] = stages.as_mut_slice() {
                let Some(value) = values[0].filter(|_| observed) else { return Ok(None); };
                // Once the price is admitted, neither cascade can reject a
                // generated NaN under these policies.
                let input = volas_numeric::wide::Wide::of(value);
                let a = borrowed::advance_smooth(fast, specs.at(0), absolute, input, clock, options.nan_policy)?;
                let b = borrowed::advance_smooth(slow, specs.at(1), absolute, input, clock, options.nan_policy)?;
                return Ok(a.zip(b).map(|(a, b)| a.percentage(b)));
            }
        }
        candidates.clear();
        let prefix = absolute + 1 - cursor.history_start;
        let mut resident = stages.capacity() as u128 * size_of::<StageState>() as u128
            + candidates.capacity() as u128 * size_of::<pipeline::Update>() as u128
            + stages.iter().map(|stage| match stage {
                StageState::Window(window) => window.allocated_bytes(),
                _ => 0,
            }).sum::<u128>();
        let result = specs.advance(values, observed, |i, spec, value| {
            let (candidate, output) = pipeline::preview(&stages[i], spec, cursor, absolute, &[value], options)?;
            if let pipeline::Update::Window(spec, _) = &candidate {
                let StageState::Window(window) = &mut stages[i] else { unreachable!("stage window") };
                let needed = spec.for_prefix(prefix);
                if window.needs_extent(needed) {
                    resident -= window.allocated_bytes();
                    let storage = workspace.map(|workspace| workspace.with_resident(resident));
                    window.reserve_extent(needed, storage.as_ref())?;
                    resident += window.allocated_bytes();
                }
            }
            candidates.push(candidate);
            Ok(output)
        })?;
        for (stage, candidate) in stages.iter_mut().zip(candidates.drain(..)) {
            candidate.commit(stage);
        }
        Ok(result)
    }

    #[allow(clippy::too_many_arguments)]
    fn advance(&mut self, kernel: &IndicatorKernel, values: &[Option<f64>], observed: bool,
        absolute: usize, clock: Clock, options: IndicatorOptions, cursor: IndicatorCursor,
        workspace: Option<&AdmittedWorkspace>,
    ) -> StepResult<Option<f64>> {
        match self {
            Self::Activity(_) | Self::Pipeline(_) | Self::Direction(_) | Self::MavpWarmup(_) | Self::MavpCovered(_) =>
                unreachable!("activity is advanced through its own operand path"),
            Self::Window(window) => {
                let spec = kernel.window().expect("window state has a window specification");
                let gaps = [None; 8];
                Ok(window.advance(spec, kernel.composition(), cursor, absolute, if observed || matches!(spec.kind, WindowKind::Rolling(_)) { values } else { &gaps[..values.len()] }, clock, clock, workspace)?)
            }
            Self::Stage(stage) => {
                let StageSpecs::One(spec) = kernel.stage_specs().expect("single stage specification") else { unreachable!() };
                let value = if observed { values[0] } else { None };
                Ok(stage.advance(spec, cursor, absolute, value, clock, options)?.map(|projection| projection.value))
            }
            Self::Volatility(activity) => {
                let codec = kernel.volatility().expect("volatility kernel");
                if !observed { return Ok(None); }
                let values = std::array::from_fn(|i| values[i].expect("joint observation"));
                let elapsed = crate::raw::kernels::clock::elapsed(clock, absolute, cursor.last_observation, 1);
                Ok(activity.advance(codec, values, elapsed, workspace.expect("volatility workspace"))?)
            }
            Self::Bank { .. } => {
                let specs = kernel.stage_specs().expect("stage bank specification");
                self.advance_bank(specs, values, observed, absolute, clock, options, cursor, workspace)
            }
        }
    }

    pub(super) fn write(&self, kernel: &IndicatorKernel, mut words: &mut [f64], cursor: IndicatorCursor) {
        match self {
            Self::MavpWarmup(_) | Self::MavpCovered(_) => unreachable!("MAVP writes its own record"),
            Self::Activity(activity) => activity.write(words, cursor),
            Self::Direction(direction) => direction.write(words),
            Self::Pipeline(pipeline) => pipeline.write(PipelineSpec::of(kernel).expect("pipeline specification"), cursor, words),
            Self::Window(window) => window.write(kernel.window().expect("window specification").for_prefix(cursor.range().len()), words),
            Self::Volatility(activity) => {
                activity.write(kernel.volatility().expect("volatility kernel"), words);
            }
            Self::Stage(stage) => stage.write(kernel.stage_specs().expect("stage specification").at(0), words),
            Self::Bank { stages, .. } => {
                let specs = kernel.stage_specs().expect("stage bank specification");
                for (i, stage) in stages.iter().enumerate() {
                    let spec = specs.at_prefix(i, cursor.range().len());
                    let (stage_words, rest) = words.split_at_mut(spec.word_len().expect("admitted stage width"));
                    stage.write(spec, stage_words);
                    words = rest;
                }
            }
        }
    }
}
