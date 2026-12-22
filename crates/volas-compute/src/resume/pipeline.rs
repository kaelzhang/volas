//! Typed stage graphs and transactional owned advancement.

use volas_core::budget::{MemoryHold, MemoryReservation, OwnerDescriptor, OwnerId};
use crate::buf::HeldVec;
use super::activity::{Deferred, RowInput};
use super::ring::{WindowGrowth, WindowSpec, WindowUpdate};
#[cfg(test)]
use super::IndicatorKernel;
use super::{
    read_optional_row, write_optional_row, GainLossActivity, HilbertActivity,
    IndicatorCursor, IndicatorOptions, KdjLine, MaStage, Momentum, Result, Stage, StageSpec,
    StageState, Streak, Words,
};
use crate::raw::exact_average::Numerator;
use crate::raw::indicators::Momentum as Rate;
use crate::Clock;
#[cfg(test)]
use volas_core::Column;
use volas_numeric::wide::{FixedWide, Wide};

mod spec;

pub(super) const LOCAL: usize = 3;
const MAX_STAGES: usize = 4;

#[derive(Clone, Copy)]
pub(super) struct Projection {
    pub(super) value: f64,
    pub(super) low: f64,
    exact: Option<(Numerator, [usize; 2])>,
    wide: Option<Wide>,
    pub(super) residual: Wide,
    deferred: Option<[Deferred; 2]>,
}

impl Projection {
    pub(super) fn average(value: f64, exact: Option<(Numerator, [usize; 2])>) -> Self {
        Self {
            value,
            low: 0.0,
            exact,
            wide: None,
            residual: Wide::default(),
            deferred: None,
        }
    }

    pub(super) fn value(value: f64) -> Self {
        Self::average(value, None)
    }

    pub(super) fn with_residual(mut self, residual: Wide) -> Self {
        self.residual = residual;
        self
    }

    pub(super) fn lagged(current: Deferred, previous: Deferred) -> Self {
        Self {
            deferred: Some([current, previous]),
            ..Self::value(0.0)
        }
    }

    pub(super) fn extremes(high: f64, low: f64) -> Self {
        Self {
            low,
            ..Self::value(high)
        }
    }

    pub(super) fn wide(value: f64, wide: Wide) -> Self {
        let (plain, plain_power) = Wide::of(value).parts();
        let (scaled, scaled_power) = wide.parts();
        Self {
            value,
            wide: (scaled.to_bits() != plain.to_bits() || scaled_power != plain_power)
                .then_some(wide),
            low: 0.0,
            exact: None,
            residual: Wide::default(),
            deferred: None,
        }
    }

    pub(super) fn difference(self, other: Self) -> Self {
        if self.is_extended() || other.is_extended() {
            let difference = FixedWide::<4>::from_terms([
                self.wide_value(),
                -other.wide_value(),
                self.exact_residual(),
                -other.exact_residual(),
            ]);
            let value = difference.clone().divided_by(Wide::of(1.0));
            if !value.is_finite() {
                let wide = difference.rounded_wide();
                if !wide.is_finite() {
                    return Self::wide(value, wide);
                }
                let residual = difference.add::<1, 5>([-wide]).rounded_wide();
                return Self::wide(value, wide).with_residual(residual);
            }
            let residual = difference.add_f64::<1, 5>([-value]).rounded_wide();
            return Self {
                residual,
                ..Self::value(value)
            };
        }
        let (value, residual, wide) = if self.exact.is_some() || other.exact.is_some() {
            crate::raw::indicators::mixed_average_difference(
                (self.value, self.exact),
                (other.value, other.exact),
            )
        } else if self.residual.is_zero() && other.residual.is_zero() {
            let (value, error) = volas_numeric::ieee::two_diff(self.value, other.value);
            if value.is_infinite() && self.value.is_finite() && other.value.is_finite() {
                return Self::wide(value, self.wide_value() - other.wide_value());
            }
            return Self::value(value).with_residual(if value.is_finite() {
                Wide::of(error)
            } else {
                Wide::default()
            });
        } else {
            let difference = FixedWide::<4>::from_terms([
                Wide::of(self.value),
                Wide::of(-other.value),
                self.residual,
                -other.residual,
            ]);
            return Self::value(difference.divided_by(Wide::of(1.0)));
        };
        if value.is_finite() && (!self.residual.is_zero() || !other.residual.is_zero()) {
            let difference = FixedWide::<4>::from_terms([
                Wide::of(value),
                residual,
                self.residual,
                -other.residual,
            ]);
            return Self::value(difference.divided_by(Wide::of(1.0)));
        }
        Self::wide(value, wide).with_residual(residual)
    }

    fn rounded_difference(self, other: Self) -> Self {
        let value = self.value - other.value;
        if self.value.is_finite() && other.value.is_finite() && value.is_finite() {
            return Self::value(value);
        }
        let left = if self.value.is_finite() {
            Wide::of(self.value)
        } else {
            self.wide_value()
        };
        let right = if other.value.is_finite() {
            Wide::of(other.value)
        } else {
            other.wide_value()
        };
        let wide = left.combine(right, |a, b| a - b);
        Self::wide(wide.value(), wide)
    }

    fn exact_residual(self) -> Wide {
        if self.exact.is_none() {
            return self.residual;
        }
        let (_, remainder, _) =
            crate::raw::indicators::mixed_average_difference((self.value, self.exact), (0.0, None));
        remainder
    }

    pub(super) fn signal_value(self) -> Wide {
        let wide = self.wide_value();
        if self.residual.is_zero() {
            return wide;
        }
        wide + self.residual
    }

    fn signal_terms(self) -> [f64; 6] {
        let [head, head_lo, head_hi] = self.wide_value().state_words();
        let [tail, tail_lo, tail_hi] = self.residual.state_words();
        [head, head_lo, head_hi, tail, tail_lo, tail_hi]
    }

    pub(super) fn is_extended(self) -> bool {
        self.wide
            .is_some_and(|wide| wide.is_finite() && wide != Wide::of(self.value))
    }

    fn wide_value(self) -> Wide {
        self.wide.unwrap_or_else(|| Wide::of(self.value))
    }

    pub(super) fn percentage(self, slow: Self) -> f64 {
        if self.wide.map_or(self.value.is_finite(), Wide::is_finite)
            && slow.wide.map_or(slow.value.is_finite(), Wide::is_finite)
            && (self.is_extended()
                || slow.is_extended()
                || volas_numeric::ieee::near_decay(self.value)
                || volas_numeric::ieee::near_decay(slow.value))
        {
            let fast = self.wide_value();
            let base = slow.wide_value();
            if base.is_zero() {
                return 0.0;
            }
            ((fast.combine(base, |f, s| f - s) / base) * 100.0).value()
        } else {
            crate::raw::indicators::percent_oscillator::<false>(self.value, slow.value)
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum PipelineSpec {
    Difference {
        fast: MaStage,
        slow: MaStage,
        signal: Option<MaStage>,
        histogram: bool,
    },
    Stochastic {
        period: usize,
        stages: [Option<MaStage>; 2],
        rsi_period: Option<usize>,
        rsv: bool,
    },
    Kdj {
        period_rsv: usize,
        period_k: usize,
        period_d: usize,
        init: f64,
        line: KdjLine,
    },
    ConnorsRsi {
        rsi_len: usize,
        streak_len: usize,
        rank_len: usize,
    },
    LaggedMomentum {
        period: usize,
        metric: Rate,
    },
    WilliamsR {
        period: usize,
    },
    MassIndex {
        period: usize,
    },
    HistoricalVolatility {
        period: usize,
        annualization: f64,
    },
    DetrendedPrice {
        period: usize,
    },
    StochasticMomentum {
        period: usize,
        smoothing: usize,
        signal: Option<usize>,
    },
}

pub(super) fn local_cursor(
    cursor: IndicatorCursor,
    words: &[f64; LOCAL],
) -> Option<IndicatorCursor> {
    let last_observation = read_optional_row(words)?;
    if last_observation.is_some_and(|row| !cursor.range().contains(&row)) {
        return None;
    }
    Some(IndicatorCursor {
        last_observation,
        ..cursor
    })
}

pub(super) struct Pipeline {
    stages: Vec<PipelineStage>,
    // Drop backing Vec above before refunding its MemoryHold (AR7 §5.2).
    _hold: MemoryHold,
    owner_id: OwnerId,
}

impl Pipeline {
    pub(super) fn collect_owners(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        crate::buf::collect_hold_owner(
            self.owner_id,
            &self._hold,
            crate::buf::exact_array_bytes::<PipelineStage>(self.stages.capacity()),
            out,
        )?;
        for stage in &self.stages {
            stage.state.collect_owners(out)?;
        }
        Ok(())
    }

    pub(super) fn copy_from(&mut self, src: &Self) -> bool {
        if self.stages.len() != src.stages.len()
            || !self
                .stages
                .iter()
                .zip(&src.stages)
                .all(|(dst, s)| dst.state.can_copy_from(&s.state))
        {
            return false;
        }
        for (dst, s) in self.stages.iter_mut().zip(&src.stages) {
            let copied = dst.state.copy_from(&s.state);
            debug_assert!(copied);
            dst.last = s.last;
        }
        true
    }
}

struct PipelineStage {
    state: StageState,
    last: Option<usize>,
}

#[allow(
    clippy::large_enum_variant,
    reason = "retain inline storage without an additional heap allocation"
)]
pub(super) enum Update {
    Hold,
    Smooth(Box<[Stage; 6]>),
    Mama(Box<HilbertActivity>),
    Initialized(Stage),
    Streak(Streak),
    GainLoss(GainLossActivity),
    Momentum(Momentum),
    Window(WindowSpec, WindowUpdate, Option<WindowGrowth>),
}

impl Update {
    pub(super) fn allocated_bytes(&self) -> u128 {
        match self {
            Self::Window(_, _, Some(growth)) => growth.allocated_bytes(),
            _ => 0,
        }
    }

    pub(super) fn commit(&mut self, state: &mut StageState) {
        match (self, state) {
            (Self::Hold, _) => {}
            (Self::Smooth(next), StageState::Smooth(state)) => **state = **next,
            (Self::Mama(next), StageState::Mama(state)) => state.clone_from(next),
            (Self::Initialized(next), StageState::Initialized(state)) => *state = *next,
            (Self::Streak(next), StageState::Streak(state)) => *state = *next,
            (Self::GainLoss(next), StageState::GainLoss(state)) => state.clone_from(next),
            (Self::Momentum(next), StageState::Momentum(state)) => *state = *next,
            (Self::Window(spec, update, growth), StageState::Window(window)) => {
                window.install_extent(growth.take());
                window.commit_pending(*spec, *update);
            }
            _ => unreachable!("a staged update matches the state it was prepared from"),
        }
    }
}

struct Pending {
    update: Update,
    last: Option<Option<usize>>,
}

impl Pipeline {
    pub(super) fn start(
        spec: PipelineSpec,
        rows: usize,
        res: &mut MemoryReservation,
    ) -> Result<Self> {
        Self::allocate(spec, rows, res, false)
    }

    pub(super) fn start_scalar_capture(
        spec: PipelineSpec,
        rows: usize,
        res: &mut MemoryReservation,
    ) -> Result<Self> {
        debug_assert!(spec.can_finish_from_scalar_tail());
        Self::allocate(spec, rows, res, true)
    }

    fn allocate(
        spec: PipelineSpec,
        rows: usize,
        res: &mut MemoryReservation,
        packed: bool,
    ) -> Result<Self> {
        let mut stages = HeldVec::try_alloc(spec.len(), res, "indicator pipeline")?;
        for i in 0..spec.len() {
            let stage = spec.at(i).for_prefix(rows);
            let state = match stage {
                StageSpec::Window(window) if packed => {
                    StageState::Window(Box::new(super::Window::scalar_capture(window, res)?))
                }
                _ => stage.start(res)?,
            };
            stages.try_push(PipelineStage { state, last: None }, res, "indicator pipeline")?;
        }
        let (stages, _hold) = stages.into_parts();
        Ok(Self { stages, _hold, owner_id: OwnerId::next() })
    }

    pub(super) fn allocated_bytes(&self) -> u128 {
        self.stages.capacity() as u128 * size_of::<PipelineStage>() as u128
            + self
                .stages
                .iter()
                .map(|stage| stage_allocated_bytes(&stage.state))
                .sum::<u128>()
    }

    pub(super) fn advance(
        &mut self,
        spec: PipelineSpec,
        cursor: IndicatorCursor,
        absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
        res: &mut MemoryReservation,
    ) -> super::StepResult<(bool, Option<f64>)> {
        let mut resident = self.allocated_bytes();
        let stochastic_tail = match spec {
            PipelineSpec::Stochastic {
                rsi_period: None,
                stages: [Some(_), None],
                ..
            } => matches!(spec.at(1), StageSpec::Smooth { .. }),
            PipelineSpec::StochasticMomentum { signal: None, .. } => true,
            _ => false,
        };
        if stochastic_tail && options.nan_policy != volas_core::NanPolicy::Raise {
            return self.advance_stochastic_pair(
                spec, cursor, absolute, input, options, res, resident,
            );
        }
        if let PipelineSpec::Difference { signal: None, .. } = spec {
            if options.nan_policy != volas_core::NanPolicy::Raise {
                let [fast, slow] = self.stages.as_mut_slice() else {
                    unreachable!("two average legs")
                };
                if let (StageState::Smooth(fast_state), StageState::Smooth(slow_state)) =
                    (&mut fast.state, &mut slow.state)
                {
                    let Some([value]) = input.read([0], options.nan_policy)? else {
                        return Ok((false, None));
                    };
                    // Both cascades are infallible once their shared input is
                    // admitted and generated NaNs cannot raise.
                    let value = Wide::of(value);
                    let a = advance_smooth(
                        fast_state,
                        spec.at(0),
                        absolute,
                        value,
                        options.recursive_clock,
                        options.nan_policy,
                    )?;
                    let b = advance_smooth(
                        slow_state,
                        spec.at(1),
                        absolute,
                        value,
                        options.recursive_clock,
                        options.nan_policy,
                    )?;
                    fast.last = Some(absolute);
                    slow.last = Some(absolute);
                    return Ok((true, a.zip(b).map(|(a, b)| a.difference(b).value)));
                }
            }
        }
        let mut pending = [const { Pending { update: Update::Hold, last: None } }; MAX_STAGES];
        let result = spec.advance(input, options, |index, stage, values| {
            let pending = &mut pending[index];
            let local = IndicatorCursor {
                last_observation: self.stages[index].last,
                ..cursor
            };
            if spec.can_finish_from_scalar_tail() {
                if let (StageState::Window(window), StageSpec::Window(window_spec)) =
                    (&mut self.stages[index].state, stage)
                {
                    // The last stage of this pipeline has no following
                    // conversion or fallible publication.
                    if let Some(output) = window.advance_flat_scalar(
                        window_spec,
                        cursor.history_start,
                        absolute,
                        values[0],
                        options.window_clock,
                    ) {
                        pending.update = Update::Hold;
                        pending.last = Some(Some(absolute));
                        return Ok(output);
                    }
                }
            }
            let output = preview(
                &mut pending.update,
                &self.stages[index].state,
                stage,
                local,
                absolute,
                values,
                options,
                res,
                resident,
            )?;
            resident += pending.update.allocated_bytes();
            pending.last = Some(if stage.observes(values) { Some(absolute) } else { local.last_observation });
            Ok(output)
        })?;
        for (stage, pending) in self.stages.iter_mut().zip(&mut pending) {
            pending.update.commit(&mut stage.state);
            stage.last = pending.last.expect("all stages are evaluated");
        }
        Ok(result)
    }

    #[allow(clippy::too_many_arguments)]
    fn advance_stochastic_pair(
        &mut self,
        spec: PipelineSpec,
        cursor: IndicatorCursor,
        absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
        res: &mut MemoryReservation,
        resident: u128,
    ) -> super::StepResult<(bool, Option<f64>)> {
        let [extrema, average] = self.stages.as_mut_slice() else {
            unreachable!("extrema and one average")
        };
        let StageState::Window(window) = &mut extrema.state else {
            unreachable!("stochastic window")
        };
        let StageSpec::Window(window_spec) = spec.at(0) else {
            unreachable!("stochastic window spec")
        };
        let needed = window_spec.for_prefix(absolute + 1 - cursor.history_start);
        let mut flat = None;
        let mut pending = None;
        let result = spec.advance(input, options, |index, stage, values| {
            if index != 0 {
                let Some(value) = values[0] else {
                    return Ok(None);
                };
                // The price reads precede this final stage. Under these
                // policies the projection cannot reject an IEEE NaN.
                let output = match &mut average.state {
                    StageState::Smooth(stages) => advance_smooth(
                        stages,
                        stage,
                        absolute,
                        Wide::of(value),
                        options.recursive_clock,
                        options.nan_policy,
                    )?,
                    StageState::Momentum(momentum) => momentum
                        .advance(absolute, values, options)?
                        .map(Projection::value),
                    _ => unreachable!("stochastic tail stage"),
                };
                average.last = Some(absolute);
                return Ok(output);
            }
            if let [Some(high), Some(low)] = values {
                let prices = [*high, *low];
                if !window.needs_extent(needed)
                    && window.is_full_flat_pair(window_spec, absolute, prices, options.window_clock)
                {
                    flat = Some(prices);
                }
            }
            if let Some([high, low]) = flat {
                let zero = crate::raw::kernels::canonical_zero;
                return Ok(Some(Projection::extremes(zero(high), zero(low))));
            }
            let local = IndicatorCursor {
                last_observation: extrema.last,
                ..cursor
            };
            let spill = crate::buf::dynamic_spill(res, "window recovery")?;
            let Some(update) = window.preview(
                window_spec,
                local,
                absolute,
                values,
                options.window_clock,
                options.recursive_clock,
                &spill,
                res,
            )?
            else {
                return Ok(None);
            };
            let output = window.project_pending(
                window.storage_spec(window_spec),
                &update,
                options.window_clock,
                cursor.history_start,
                &spill,
                res,
            )?;
            let growth = window.stage_extent(needed, res, resident)?;
            pending = Some((update, growth));
            Ok(output)
        })?;
        if let Some(prices) = flat {
            window.advance_full_flat_pair(absolute, prices);
        } else if let Some((update, growth)) = pending {
            window.install_extent(growth);
            window.commit_pending(window_spec, update);
        }
        if result.0 {
            extrema.last = Some(absolute);
        }
        Ok(result)
    }

    pub(super) fn write(&self, spec: PipelineSpec, cursor: IndicatorCursor, mut words: &mut [f64]) {
        for (i, stage) in self.stages.iter().enumerate() {
            let math = spec.at(i).for_prefix(cursor.range().len());
            let width = math.word_len().expect("admitted stage width");
            write_optional_row(stage.last, &mut words[..LOCAL]);
            stage.state.write(math, &mut words[LOCAL..LOCAL + width]);
            words = &mut words[LOCAL + width..];
        }
    }

    pub(super) fn decode(
        spec: PipelineSpec,
        words: Words<'_>,
        cursor: IndicatorCursor,
        res: &mut MemoryReservation,
    ) -> Result<Self> {
        let mut stages = HeldVec::try_alloc(spec.len(), res, "indicator pipeline")?;
        spec.walk(words, cursor, |math, stage_words, local| {
            let state = math.decode(stage_words, local, res)?;
            stages.try_push(
                PipelineStage {
                    state,
                    last: local.last_observation,
                },
                res,
                "indicator pipeline",
            )?;
            Ok(())
        })?;
        let (stages, _hold) = stages.into_parts();
        Ok(Self { stages, _hold, owner_id: OwnerId::next() })
    }
}

fn stage_allocated_bytes(state: &StageState) -> u128 {
    if let StageState::Window(window) = state {
        window.allocated_bytes()
    } else {
        0
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn preview(
    candidate: &mut Update,
    state: &StageState,
    spec: StageSpec,
    cursor: IndicatorCursor,
    row: usize,
    values: &[Option<f64>],
    options: IndicatorOptions,
    res: &mut MemoryReservation,
    resident: u128,
) -> super::StepResult<Option<Projection>> {
    *candidate = Update::Hold;
    if let (StageState::Window(window), StageSpec::Window(spec)) = (state, spec) {
        let eval_with = |spill: &volas_numeric::SpillBudget, res: &mut MemoryReservation| -> super::StepResult<Option<(WindowUpdate, Option<Projection>)>> {
            let Some(update) = window.preview(
                spec,
                cursor,
                row,
                values,
                options.window_clock,
                options.recursive_clock,
                spill,
                res,
            )?
            else {
                return Ok(None);
            };
            let output = window.project_pending(
                window.storage_spec(spec),
                &update,
                options.window_clock,
                cursor.history_start,
                spill,
                res,
            )?;
            Ok(Some((update, output)))
        };
        let evaluated = match eval_with(&crate::buf::INLINE_SPILL, res) {
            Ok(res) => res,
            Err(super::StepError::Error(volas_core::VolasError::Memory(_))) => {
                let spill = crate::buf::dynamic_spill(res, "window recovery")?;
                eval_with(&spill, res)?
            }
            Err(err) => return Err(err),
        };
        let Some((update, output)) = evaluated else {
            return Ok(None);
        };
        let needed = spec.for_prefix(row + 1 - cursor.history_start);
        let growth = window.stage_extent(needed, res, resident)?;
        *candidate = Update::Window(spec, update, growth);
        return Ok(output);
    }
    let Some(value) = values[0] else {
        return Ok(None);
    };
    let value = match (state, spec) {
        (StageState::Smooth(stages), StageSpec::Smooth { .. }) => {
            let mut stages = stages.clone();
            let result = advance_smooth(
                &mut stages,
                spec,
                row,
                smooth_input(value, values),
                options.recursive_clock,
                options.nan_policy,
            )?;
            *candidate = Update::Smooth(stages);
            result
        }
        (StageState::Smooth(stages), StageSpec::MassCascade) => {
            let mut stages = stages.clone();
            let value = mass_ratio(
                &mut stages[..2],
                row,
                smooth_input(value, values),
                options.recursive_clock,
                options.nan_policy,
            )?;
            *candidate = Update::Smooth(stages);
            value
        }
        (StageState::Streak(state), StageSpec::Streak) => {
            let mut next = *state;
            let output = next.advance(value);
            *candidate = Update::Streak(next);
            Some(Projection::value(output))
        }
        (StageState::Initialized(state), StageSpec::Initialized { .. }) => {
            let mut next = *state;
            let output =
                next.advance_from(row, value, options.recursive_clock, cursor.history_start);
            *candidate = Update::Initialized(next);
            output.map(Projection::value)
        }
        (StageState::Mama(activity), StageSpec::Mama) => {
            let mut activity = activity.clone();
            let result =
                match activity.advance_mama_wide(smooth_input(value, values)) {
                    Ok(value) => value.map(|wide| Projection::wide(wide.value(), wide)),
                    Err(_) => return Err(super::StepError::RescaleDeclined),
                };
            *candidate = Update::Mama(activity);
            result
        }
        (StageState::Momentum(activity), StageSpec::Momentum(_)) => {
            let mut activity = *activity;
            let result = activity.advance(row, values, options)?;
            *candidate = Update::Momentum(activity);
            result.map(Projection::value)
        }
        (StageState::GainLoss(activity), StageSpec::GainLoss(codec)) => {
            let mut activity = activity.clone();
            let result =
                activity.advance(codec, value, elapsed(cursor, row, options.recursive_clock));
            *candidate = Update::GainLoss(activity);
            result.map(Projection::value)
        }
        _ => unreachable!("typed pipeline stage matches its specification"),
    };
    Ok(value)
}

pub(super) fn classify(values: &[Option<f64>], policy: volas_core::NanPolicy) -> Result<bool> {
    use crate::missing::{KernelRow, admit_participation};
    use volas_core::missing::CellFact;
    Ok(admit_participation(values.iter().copied().map(CellFact::of_f64), policy)? != KernelRow::Gap)
}

pub(super) fn smooth_input(value: f64, words: &[Option<f64>]) -> Wide {
    match words {
        [Some(significand), Some(low), Some(high)] => Wide::from_state_words([*significand, *low, *high])
            .expect("pipeline supplies a canonical wide signal"),
        _ => Wide::of(value),
    }
}

pub(super) struct CascadeValues {
    pub(super) rounded: [f64; 6],
    pub(super) scaled: [Option<Wide>; 6],
}

pub(super) fn advance_cascade(
    stages: &mut [Stage],
    absolute: usize,
    input: Wide,
    clock: Clock,
    policy: volas_core::NanPolicy,
    wide_cascade: bool,
) -> Result<Option<CascadeValues>> {
    let mut outputs = [0.0; 6];
    let mut scaled = [None; 6];
    let mut value = input.value();
    let mut incoming = (wide_cascade && input.is_finite() && input != Wide::of(value)).then_some(input);
    for (i, stage) in stages.iter_mut().enumerate() {
        if i != 0 && value.is_nan() && !classify(&[Some(value)], policy)? {
            return Ok(None);
        }
        let next = if wide_cascade {
            stage.advance_cascade_input(absolute, value, clock, incoming)
        } else {
            stage.advance_rounded_ema(absolute, value, clock)
        };
        let Some(next) = next else {
            return Ok(None);
        };
        value = next;
        outputs[i] = next;
        incoming = None;
        if wide_cascade {
            let live = stage.seeded().expect("the stage projected").scaled();
            if !live.scale().is_plain() {
                let wide = live.wide_values()[0];
                scaled[i] = Some(wide);
                incoming = (wide.is_finite() && wide != Wide::of(next)).then_some(wide);
            }
        }
    }
    Ok(Some(CascadeValues { rounded: outputs, scaled }))
}

pub(super) fn advance_smooth(
    stages: &mut [Stage; 6],
    spec: StageSpec,
    absolute: usize,
    value: Wide,
    clock: Clock,
    policy: volas_core::NanPolicy,
) -> Result<Option<Projection>> {
    let StageSpec::Smooth { codec, kind, stages: count, rounded, .. } = spec else {
        unreachable!()
    };
    let period = codec.parameters().1;
    Ok(advance_cascade(&mut stages[..count], absolute, value, clock, policy, !rounded)?.map(|output| {
        let CascadeValues { rounded: value, scaled: wide } = output;
        let rounded = super::MaStage::project_cascade(period, kind, value);
        let needs_wide = wide.iter().any(Option::is_some)
            || !rounded.is_finite()
            || (value.iter().all(|value| value.abs() < f64::from_bits((1023 - 1000) << 52))
                && value.iter().any(|&value| value != 0.0));
        if needs_wide {
            let wide = std::array::from_fn(|i| wide[i].unwrap_or_else(|| Wide::of(value[i])));
            Projection::wide(rounded, super::MaStage::project_cascade_wide(period, kind, value, wide, rounded))
        } else {
            Projection::value(rounded)
        }
    }))
}

pub(super) fn mass_ratio(
    stages: &mut [Stage],
    row: usize,
    range: Wide,
    clock: Clock,
    policy: volas_core::NanPolicy,
) -> Result<Option<Projection>> {
    Ok(
        advance_cascade(stages, row, range, clock, policy, true)?.map(|values| {
            let first = values.scaled[0].unwrap_or_else(|| Wide::of(values.rounded[0]));
            let second = values.scaled[1].unwrap_or_else(|| Wide::of(values.rounded[1]));
            Projection::value((first / second).value())
        }),
    )
}

pub(super) fn elapsed(cursor: IndicatorCursor, absolute: usize, clock: crate::Clock) -> usize {
    crate::raw::kernels::clock::elapsed(clock, absolute, cursor.last_observation, 1)
}

#[cfg(test)]
mod tests;
