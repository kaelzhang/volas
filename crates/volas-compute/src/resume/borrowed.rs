//! Input admission and the math shared by owned and borrowed stage activity.

use super::{
    Clock, HilbertActivity, IndicatorCursor, MAMA_STAGE, MaStage, NanPolicy, Result, Stage, StageSpec,
    Words,
};
use super::pipeline::Projection;
use volas_numeric::wide::Wide;

pub(super) fn classify(values: &[Option<f64>], policy: NanPolicy) -> Result<bool> {
    use crate::missing::{KernelRow, admit_participation};
    use volas_core::missing::CellFact;
    Ok(admit_participation(values.iter().copied().map(CellFact::of_f64), policy)? != KernelRow::Gap)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn advance_stage(spec: StageSpec, cursor: IndicatorCursor, absolute: usize,
    values: &[Option<f64>], clock: Clock, policy: NanPolicy, current: &[f64], candidate: &mut [f64]) -> super::StepResult<Option<Projection>> {
    let Some(value) = values[0] else {
        candidate.copy_from_slice(current);
        return Ok(None);
    };
    Ok(match spec {
        StageSpec::Smooth { codec, kind, .. } => {
            let mut stages = [Stage::cascade(codec, kind.is_t3()); 6];
            for (stage, words) in stages.iter_mut().zip(current.chunks_exact(Stage::WORDS)) {
                *stage = spec.read_smooth(words, &cursor.range())
                    .ok_or_else(super::invalid_state)?;
            }
            let result = advance_smooth(&mut stages, spec, absolute, smooth_input(value, values), clock, policy)?;
            for (stage, words) in stages.iter().zip(candidate.chunks_exact_mut(Stage::WORDS)) {
                stage.write(words);
            }
            result
        }
        StageSpec::MassCascade => {
            let mut stages = [Stage::periodic(super::mass_cascade()); 2];
            for (i, stage) in stages.iter_mut().enumerate() {
                let start = i * Stage::WORDS;
                *stage = StageSpec::MassCascade
                    .read_smooth(&current[start..start + Stage::WORDS], &cursor.range())
                    .ok_or_else(super::invalid_state)?;
            }
            let value = super::pipeline::mass_ratio(&mut stages, absolute, smooth_input(value, values), clock, policy)?;
            for (stage, words) in stages.iter().zip(candidate.chunks_exact_mut(Stage::WORDS)) {
                stage.write(words);
            }
            value
        }
        StageSpec::Initialized { period, init } => {
            let mut stage = Stage::read_initialized(period, init, current, cursor.last_observation)
                .ok_or_else(super::invalid_state)?;
            let result = stage.advance_from(absolute, value, clock, cursor.history_start);
            stage.write(candidate);
            result.map(Projection::value)
        }
        StageSpec::Streak => {
            let slice: [f64; super::Streak::WORDS] = current.try_into().map_err(|_| super::invalid_state())?;
            let mut state = super::Streak::read(slice, cursor)
                .ok_or_else(super::invalid_state)?;
            let result = state.advance(value);
            state.write(candidate);
            Some(Projection::value(result))
        }
        StageSpec::Mama => {
            let at = |i| current[i];
            let words = Words { at: &at, start: 0, len: current.len() };
            let maximum = cursor.last_observation.map_or(0, |row| row - cursor.history_start + 1);
            let mut activity = HilbertActivity::read(MAMA_STAGE, words, maximum)
                .ok_or_else(super::invalid_state)?;
            let result = match activity.advance_mama_wide(smooth_input(value, values)) {
                Ok(value) => value.map(|wide| Projection::wide(wide.value(), wide)),
                Err(_) => return Err(super::StepError::RescaleDeclined),
            };
            activity.write(candidate);
            result
        }
        StageSpec::GainLoss(codec) => {
            let at = |i| current[i];
            let words = Words { at: &at, start: 0, len: current.len() };
            let mut state = super::GainLossActivity::read(codec, words, cursor).ok_or_else(super::invalid_state)?;
            let output = state.advance(codec, value, super::pipeline::elapsed(cursor, absolute, clock));
            state.write(candidate);
            output.map(Projection::value)
        }
        StageSpec::Momentum(_) | StageSpec::Window(_) => unreachable!("finite stages use their operand rings"),
    })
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
    stages: &mut [Stage], absolute: usize, input: Wide, clock: Clock, policy: NanPolicy, wide_cascade: bool,
) -> Result<Option<CascadeValues>> {
    let mut outputs = [0.0; 6];
    let mut scaled = [None; 6];
    let mut value = input.value();
    let mut incoming = (wide_cascade && input.is_finite() && input != Wide::of(value)).then_some(input);
    for (i, stage) in stages.iter_mut().enumerate() {
        if i != 0 && value.is_nan() && !classify(&[Some(value)], policy)? { return Ok(None); }
        let next = if wide_cascade { stage.advance_cascade_input(absolute, value, clock, incoming) }
            else { stage.advance_rounded_ema(absolute, value, clock) };
        let Some(next) = next else { return Ok(None); };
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

pub(super) fn advance_smooth(stages: &mut [Stage; 6], spec: StageSpec,
    absolute: usize, value: Wide, clock: Clock, policy: NanPolicy,
) -> Result<Option<Projection>> {
    let StageSpec::Smooth { codec, kind, stages: count, rounded, .. } = spec else { unreachable!() };
    let period = codec.parameters().1;
    Ok(advance_cascade(&mut stages[..count], absolute, value, clock, policy, !rounded)?.map(|output| {
        let CascadeValues { rounded: value, scaled: wide } = output;
        let rounded = MaStage::project_cascade(period, kind, value);
        let needs_wide = wide.iter().any(Option::is_some)
            || !rounded.is_finite()
            || (value.iter().all(|value| value.abs() < f64::from_bits((1023 - 1000) << 52))
                && value.iter().any(|&value| value != 0.0));
        if needs_wide {
            let wide = std::array::from_fn(|i| wide[i].unwrap_or_else(|| Wide::of(value[i])));
            Projection::wide(rounded, MaStage::project_cascade_wide(period, kind, value, wide, rounded))
        } else {
            Projection::value(rounded)
        }
    }))
}
