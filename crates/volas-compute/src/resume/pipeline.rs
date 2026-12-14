//! Typed stage graphs and transactional owned advancement.

use super::activity::{Deferred, RowInput};
use super::ring::{WindowSpec, WindowUpdate};
#[cfg(test)]
use super::IndicatorKernel;
use super::{
    read_optional_row, write_optional_row, AdmittedWorkspace, GainLossActivity, HilbertActivity,
    IndicatorCursor, IndicatorOptions, KdjLine, MaStage, Momentum, Result, Stage, StageSpec,
    StageState, Streak, Words,
};
use crate::raw::exact_average::Numerator;
use crate::raw::indicators::Momentum as Rate;
use crate::Clock;
#[cfg(test)]
use volas_core::Column;
use volas_numeric::wide::{Wide, WideSum};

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
            let mut difference = WideSum::from_wide(self.wide_value());
            difference.add(-other.wide_value());
            difference.add(self.exact_residual());
            difference.add(-other.exact_residual());
            let value = difference.clone().divided_by(Wide::of(1.0));
            if !value.is_finite() {
                let wide = difference.rounded_wide();
                if !wide.is_finite() {
                    return Self::wide(value, wide);
                }
                difference.add(-wide);
                return Self::wide(value, wide).with_residual(difference.rounded_wide());
            }
            difference.add_f64(-value);
            return Self {
                residual: difference.rounded_wide(),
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
            let mut difference = WideSum::of(self.value);
            difference.add_f64(-other.value);
            difference.add(self.residual);
            difference.add(-other.residual);
            return Self::value(difference.divided_by(Wide::of(1.0)));
        };
        if value.is_finite() && (!self.residual.is_zero() || !other.residual.is_zero()) {
            let mut difference = WideSum::of(value);
            difference.add(residual);
            difference.add(self.residual);
            difference.add(-other.residual);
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
    Smooth([Stage; 6]),
    Mama(HilbertActivity),
    Initialized(Stage),
    Streak(Streak),
    GainLoss(GainLossActivity),
    Momentum(Momentum),
    Window(WindowSpec, WindowUpdate),
}

impl Update {
    pub(super) fn commit(self, state: &mut StageState) {
        match self {
            Self::Hold => {}
            Self::Smooth(stages) => *state = StageState::Smooth(stages),
            Self::Mama(activity) => *state = StageState::Mama(activity),
            Self::Initialized(stage) => *state = StageState::Initialized(stage),
            Self::Streak(streak) => *state = StageState::Streak(streak),
            Self::GainLoss(activity) => *state = StageState::GainLoss(activity),
            Self::Momentum(activity) => *state = StageState::Momentum(activity),
            Self::Window(spec, update) => {
                let StageState::Window(window) = state else {
                    unreachable!()
                };
                window.commit_pending(spec, update);
            }
        }
    }
}

struct Pending {
    update: Update,
    last: Option<usize>,
}

impl Pipeline {
    pub(super) fn start(
        spec: PipelineSpec,
        rows: usize,
        workspace: &AdmittedWorkspace,
    ) -> Result<Self> {
        Self::allocate(spec, rows, workspace, false)
    }

    pub(super) fn start_scalar_capture(
        spec: PipelineSpec,
        rows: usize,
        workspace: &AdmittedWorkspace,
    ) -> Result<Self> {
        debug_assert!(spec.can_finish_from_scalar_tail());
        Self::allocate(spec, rows, workspace, true)
    }

    fn allocate(
        spec: PipelineSpec,
        rows: usize,
        workspace: &AdmittedWorkspace,
        packed: bool,
    ) -> Result<Self> {
        workspace.check(rows, spec.sizes(rows)?.1)?;
        let mut stages = workspace.alloc_vec(spec.len(), 0)?;
        let mut resident = stages.capacity() as u128 * size_of::<PipelineStage>() as u128;
        for i in 0..spec.len() {
            let stage = spec.at(i).for_prefix(rows);
            let stage_ws = workspace.with_resident(resident);
            let state = match stage {
                StageSpec::Window(window) if packed => {
                    StageState::Window(super::Window::scalar_capture(window, &stage_ws)?)
                }
                _ => stage.start(&stage_ws)?,
            };
            resident = resident.saturating_add(stage_allocated_bytes(&state));
            stages.push(PipelineStage { state, last: None });
        }
        Ok(Self { stages })
    }

    pub(super) fn capture_scalar_tail(
        mut self,
        spec: PipelineSpec,
        cursor: IndicatorCursor,
        width: usize,
        workspace: &AdmittedWorkspace,
    ) -> Result<Vec<f64>> {
        let final_stage = self.stages.pop().expect("scalar extrema stage");
        let StageState::Window(mut window) = final_stage.state else {
            unreachable!("scalar extrema stage")
        };
        window.discard_derived_queues();
        let prior_stages = self.stages.len();
        let mut prefix = [0.0; 2 * LOCAL + GainLossActivity::WORDS];
        let start = if let Some(stage) = self.stages.first() {
            write_optional_row(stage.last, &mut prefix[..LOCAL]);
            let end = LOCAL + GainLossActivity::WORDS;
            stage.state.write(spec.at(0), &mut prefix[LOCAL..end]);
            end
        } else {
            0
        };
        write_optional_row(final_stage.last, &mut prefix[start..start + LOCAL]);
        drop(self);
        let mut words = workspace.alloc_vec(width, window.allocated_bytes())?;
        words.resize(width, 0.0);
        let offset = super::HEADER + start + LOCAL;
        words[super::HEADER..offset].copy_from_slice(&prefix[..start + LOCAL]);
        let StageSpec::Window(window_spec) = spec.at(prior_stages) else {
            unreachable!("scalar extrema specification")
        };
        window.write(
            window_spec.for_prefix(cursor.range().len()),
            &mut words[offset..],
        );
        Ok(words)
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
        workspace: &AdmittedWorkspace,
    ) -> super::StepResult<(bool, Option<f64>)> {
        let mut resident = self.allocated_bytes();
        workspace.check(1, resident)?;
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
                spec, cursor, absolute, input, options, workspace, resident,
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
                    let a = super::borrowed::advance_smooth(
                        fast_state,
                        spec.at(0),
                        absolute,
                        value,
                        options.recursive_clock,
                        options.nan_policy,
                    )?;
                    let b = super::borrowed::advance_smooth(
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
        let mut pending: [Option<Pending>; MAX_STAGES] = std::array::from_fn(|_| None);
        let result = spec.advance(input, options, |index, stage, values| {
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
                        pending[index] = Some(Pending {
                            update: Update::Hold,
                            last: Some(absolute),
                        });
                        return Ok(output);
                    }
                }
            }
            let (update, output) = preview(
                &self.stages[index].state,
                stage,
                local,
                absolute,
                values,
                options,
                workspace,
                resident,
            )?;
            if let Update::Window(window_spec, _) = update {
                let StageState::Window(window) = &mut self.stages[index].state else {
                    unreachable!()
                };
                let needed = window_spec.for_prefix(absolute + 1 - cursor.history_start);
                if window.needs_extent(needed) {
                    resident -= window.allocated_bytes();
                    let storage = workspace.with_resident(resident);
                    window.reserve_extent(needed, &storage)?;
                    resident += window.allocated_bytes();
                }
            }
            pending[index] = Some(Pending {
                update,
                last: if stage.observes(values) {
                    Some(absolute)
                } else {
                    local.last_observation
                },
            });
            Ok(output)
        })?;
        for (stage, pending) in self.stages.iter_mut().zip(pending) {
            let Pending { update, last } = pending.expect("all stages are evaluated");
            update.commit(&mut stage.state);
            stage.last = last;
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
        workspace: &AdmittedWorkspace,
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
                    StageState::Smooth(stages) => super::borrowed::advance_smooth(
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
            let spill = crate::admission::admit_wide_spill(
                window_spec.period, workspace, resident,
            )?;
            let Some(update) = window.preview(
                window_spec,
                local,
                absolute,
                values,
                options.window_clock,
                options.recursive_clock,
                &spill,
                workspace,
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
                workspace,
            )?;
            if window.needs_extent(needed) {
                let storage = workspace.with_resident(resident - window.allocated_bytes());
                window.reserve_extent(needed, &storage)?;
            }
            pending = Some(update);
            Ok(output)
        })?;
        if let Some(prices) = flat {
            window.advance_full_flat_pair(absolute, prices);
        } else if let Some(update) = pending {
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
        workspace: &AdmittedWorkspace,
    ) -> Result<Self> {
        let rows = cursor.range().len();
        workspace.check(rows, spec.sizes(rows)?.1)?;
        let mut stages = workspace.alloc_vec(spec.len(), 0)?;
        let mut resident = stages.capacity() as u128 * size_of::<PipelineStage>() as u128;
        spec.walk(words, cursor, |math, stage_words, local| {
            let stage_ws = workspace.with_resident(resident);
            let state = math.decode(stage_words, local, &stage_ws)?;
            resident = resident.saturating_add(stage_allocated_bytes(&state));
            stages.push(PipelineStage {
                state,
                last: local.last_observation,
            });
            Ok(())
        })?;
        Ok(Self { stages })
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
    state: &StageState,
    spec: StageSpec,
    cursor: IndicatorCursor,
    row: usize,
    values: &[Option<f64>],
    options: IndicatorOptions,
    workspace: &AdmittedWorkspace,
    resident: u128,
) -> super::StepResult<(Update, Option<Projection>)> {
    if let (StageState::Window(window), StageSpec::Window(spec)) = (state, spec) {
        let spill = crate::admission::admit_wide_spill(spec.period, workspace, resident)?;
        let Some(update) = window.preview(
            spec,
            cursor,
            row,
            values,
            options.window_clock,
            options.recursive_clock,
            &spill,
            workspace,
        )?
        else {
            return Ok((Update::Hold, None));
        };
        let output = window.project_pending(
            window.storage_spec(spec),
            &update,
            options.window_clock,
            cursor.history_start,
            &spill,
            workspace,
        )?;
        return Ok((Update::Window(spec, update), output));
    }
    let Some(value) = values[0] else {
        return Ok((Update::Hold, None));
    };
    let (update, value) = match (state, spec) {
        (StageState::Smooth(stages), StageSpec::Smooth { .. }) => {
            let mut stages = *stages;
            let result = super::borrowed::advance_smooth(
                &mut stages,
                spec,
                row,
                super::borrowed::smooth_input(value, values),
                options.recursive_clock,
                options.nan_policy,
            )?;
            (Update::Smooth(stages), result)
        }
        (StageState::Smooth(stages), StageSpec::MassCascade) => {
            let mut stages = *stages;
            let value = mass_ratio(
                &mut stages[..2],
                row,
                super::borrowed::smooth_input(value, values),
                options.recursive_clock,
                options.nan_policy,
            )?;
            (Update::Smooth(stages), value)
        }
        (StageState::Streak(state), StageSpec::Streak) => {
            let mut next = *state;
            let output = next.advance(value);
            (Update::Streak(next), Some(Projection::value(output)))
        }
        (StageState::Initialized(state), StageSpec::Initialized { .. }) => {
            let mut next = *state;
            let output =
                next.advance_from(row, value, options.recursive_clock, cursor.history_start);
            (Update::Initialized(next), output.map(Projection::value))
        }
        (StageState::Mama(activity), StageSpec::Mama) => {
            let mut activity = activity.clone();
            let result =
                match activity.advance_mama_wide(super::borrowed::smooth_input(value, values)) {
                    Ok(value) => value.map(|wide| Projection::wide(wide.value(), wide)),
                    Err(_) => return Err(super::StepError::RescaleDeclined),
                };
            (Update::Mama(activity), result)
        }
        (StageState::Momentum(activity), StageSpec::Momentum(_)) => {
            let mut activity = *activity;
            let result = activity.advance(row, values, options)?;
            (Update::Momentum(activity), result.map(Projection::value))
        }
        (StageState::GainLoss(activity), StageSpec::GainLoss(codec)) => {
            let mut activity = activity.clone();
            let result =
                activity.advance(codec, value, elapsed(cursor, row, options.recursive_clock));
            (Update::GainLoss(activity), result.map(Projection::value))
        }
        _ => unreachable!("typed pipeline stage matches its specification"),
    };
    Ok((update, value))
}

pub(super) fn mass_ratio(
    stages: &mut [Stage],
    row: usize,
    range: Wide,
    clock: Clock,
    policy: volas_core::NanPolicy,
) -> Result<Option<Projection>> {
    Ok(
        super::borrowed::advance_cascade(stages, row, range, clock, policy, true)?.map(|values| {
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
mod tests {
    use super::*;
    use volas_core::{MaterializationPlan, MemoryBudget, NanPolicy, Validity};

    #[test]
    fn packed_scalar_capture_matches_owned_history_across_wrap_and_missing_values() {
        let rows = 145;
        let mut values: Vec<_> = (0..rows).map(|row| (row % 13) as f64).collect();
        values[80] = f64::NAN;
        let validity =
            Validity::from_valid_iter(rows, (0..rows).map(|row| !matches!(row, 10 | 81))).unwrap();
        let input = Column::f64_with(values, validity).unwrap();
        let inputs = [&input];
        let mut plan = MaterializationPlan::new("packed scalar checkpoint", rows);
        let slot = plan.push_workspace(0, 1 << 20);
        let mut _b = MemoryBudget::host_default(); let mut _s = _b.scope();
        let mut admitted = plan.admit(&mut _s).unwrap();
        let workspace = admitted.workspace(slot).unwrap();
        admitted.finish(); _s.commit();
        let origin = 200;
        let marks = [64, 65, 66, 126];
        for rsi_period in [1, 2] {
            for clock in [Clock::Observations, Clock::Positions] {
                for nan_policy in [NanPolicy::Propagate, NanPolicy::Omit] {
                    let options = IndicatorOptions {
                        nan_policy,
                        window_clock: clock,
                        recursive_clock: clock,
                    };
                    let kernel = IndicatorKernel::Stochastic {
                        period: 65,
                        stages: [None; 2],
                        rsi_period: Some(rsi_period),
                    };
                    let codec = super::super::IndicatorCodec::new(kernel, options).unwrap();
                    let pass = codec
                        .capture_pass(&inputs, origin, 0..rows, &marks, &workspace)
                        .unwrap();
                    for (end, actual) in pass.points.iter().chain([
                        (origin + rows - 1, pass.before.as_slice()),
                        (origin + rows, pass.after.as_slice()),
                    ]) {
                        let fresh = codec
                            .capture(&inputs, origin, 0..end - origin, &workspace)
                            .unwrap();
                        let mut expected = vec![0.0; fresh.word_len()];
                        codec.write_words(&fresh, &mut expected).unwrap();
                        assert_eq!(actual.len(), expected.len());
                        assert!(
                            actual
                                .iter()
                                .zip(expected)
                                .all(|(a, b)| a.to_bits() == b.to_bits()),
                            "rsi={rsi_period} {clock:?} {nan_policy:?}, endpoint {end}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn pipeline_decode_rejects_non_causal_stage_observations_matching_inspect() {
        let rows = 30;
        let values: Vec<_> = (0..rows).map(|row| 100.0 + (row as f64) * 0.5).collect();
        let input = Column::f64(values);
        let inputs = [&input];
        let options = IndicatorOptions::default();

        let mut plan = MaterializationPlan::new("pipeline causal decode", rows);
        let slot = plan.push_workspace(0, 1 << 20);
        let mut _b = MemoryBudget::host_default(); let mut _s = _b.scope();
        let mut admitted = plan.admit(&mut _s).unwrap();
        let workspace = admitted.workspace(slot).unwrap();
        admitted.finish(); _s.commit();
        let budget = MemoryBudget::host_default();

        // Case 1: Difference pipeline (MovingAverageDifference with signal: stages 0 and 1 are sources)
        let diff_kernel = IndicatorKernel::MovingAverageDifference {
            fast: MaStage::ema(3),
            slow: MaStage::ema(6),
            signal: Some(MaStage::ema(3)),
            histogram: false,
        };
        let diff = super::super::IndicatorCodec::new(diff_kernel.clone(), options).unwrap();
        let state_full = diff.capture(&inputs, 0, 0..rows, &workspace).unwrap();
        let state_prev = diff.capture(&inputs, 0, 0..rows - 1, &workspace).unwrap();
        let mut words = vec![0.0; state_full.word_len()];
        let mut prev_words = vec![0.0; state_prev.word_len()];
        diff.write_words(&state_full, &mut words).unwrap();
        diff.write_words(&state_prev, &mut prev_words).unwrap();
        assert!(diff.inspect_words(words.len(), |i| words[i]).is_ok());

        let spec = PipelineSpec::of(&diff_kernel).unwrap();
        let header = super::super::HEADER;
        let s0_offset = header;
        let s0_len = LOCAL + spec.at(0).for_prefix(rows).word_len().unwrap();
        let s1_offset = s0_offset + s0_len;
        let s1_len = LOCAL + spec.at(1).for_prefix(rows).word_len().unwrap();

        // 1a. Source stage 0 spliced from rows - 1: internally valid, but local.last_observation != cursor.last_observation
        let mut bad_s0 = words.clone();
        bad_s0[s0_offset..s0_offset + s0_len]
            .copy_from_slice(&prev_words[s0_offset..s0_offset + s0_len]);
        assert!(
            diff.inspect_words(bad_s0.len(), |i| bad_s0[i]).is_err(),
            "inspect_words must reject stage 0 mismatch"
        );
        assert!(
            diff.restore(&bad_s0, &budget.workspace("indicator checkpoint")).is_err(),
            "restore must reject stage 0 mismatch"
        );

        // 1b. Source stage 1 (in Difference pipeline) spliced from rows - 1
        let mut bad_s1 = words.clone();
        bad_s1[s1_offset..s1_offset + s1_len]
            .copy_from_slice(&prev_words[s1_offset..s1_offset + s1_len]);
        assert!(
            diff.inspect_words(bad_s1.len(), |i| bad_s1[i]).is_err(),
            "inspect_words must reject stage 1 mismatch"
        );
        assert!(
            diff.restore(&bad_s1, &budget.workspace("indicator checkpoint")).is_err(),
            "restore must reject stage 1 mismatch"
        );

        // Case 2: Non-Difference multi-stage pipeline (Stochastic with two EMA stages):
        //         splice stage 1 from rows - 1 while keeping stage 2 at rows (downstream > upstream).
        let stoch_kernel = IndicatorKernel::Stochastic {
            period: 5,
            stages: [Some(MaStage::ema(3)), Some(MaStage::ema(3))],
            rsi_period: Some(2),
        };
        let stoch = super::super::IndicatorCodec::new(stoch_kernel.clone(), options).unwrap();
        let s_full = stoch.capture(&inputs, 0, 0..rows, &workspace).unwrap();
        let s_prev = stoch.capture(&inputs, 0, 0..rows - 1, &workspace).unwrap();
        let mut s_words = vec![0.0; s_full.word_len()];
        let mut s_prev_words = vec![0.0; s_prev.word_len()];
        stoch.write_words(&s_full, &mut s_words).unwrap();
        stoch.write_words(&s_prev, &mut s_prev_words).unwrap();
        assert!(stoch.inspect_words(s_words.len(), |i| s_words[i]).is_ok());

        let s_spec = PipelineSpec::of(&stoch_kernel).unwrap();
        let t0_len = LOCAL + s_spec.at(0).for_prefix(rows).word_len().unwrap();
        let t1_off = header + t0_len;
        let t1_len = LOCAL + s_spec.at(1).for_prefix(rows).word_len().unwrap();
        let mut bad_monotone = s_words.clone();
        bad_monotone[t1_off..t1_off + t1_len]
            .copy_from_slice(&s_prev_words[t1_off..t1_off + t1_len]);
        assert!(
            stoch
                .inspect_words(bad_monotone.len(), |i| bad_monotone[i])
                .is_err(),
            "inspect_words must reject downstream > upstream"
        );
        assert!(
            stoch.restore(&bad_monotone, &budget.workspace("indicator checkpoint")).is_err(),
            "restore must reject downstream > upstream"
        );
    }
}
