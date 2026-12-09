//! Input admission and the math shared by owned and borrowed stage activity.

use super::{
    Clock, HilbertActivity, IndicatorCursor, MAMA_STAGE, MaStage, NanPolicy, Result, Stage, StageSpec,
    Words,
};
use super::pipeline::Projection;
use volas_numeric::wide::Wide;

pub(super) fn classify(values: &[Option<f64>], policy: NanPolicy) -> Result<bool> {
    use crate::missing::{KernelRow, WindowClass};
    let classes = values.iter().copied().map(WindowClass::value);
    match crate::raw::kernels::clock::participation(classes, policy) {
        KernelRow::Gap => Ok(false),
        KernelRow::NaN if policy == NanPolicy::Raise => {
            Err(volas_core::VolasError::Value("NaN in an indicator operand".into()))
        }
        _ => Ok(true),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn advance_stage(spec: StageSpec, cursor: IndicatorCursor, absolute: usize,
    values: &[Option<f64>], clock: Clock, policy: NanPolicy, current: &[f64], candidate: &mut [f64]) -> Result<Option<Projection>> {
    let Some(value) = values[0] else {
        candidate.copy_from_slice(current);
        return Ok(None);
    };
    Ok(match spec {
        StageSpec::Smooth { codec, kind, .. } => {
            let mut stages = [Stage::cascade(codec, kind == 8); 6];
            for (stage, words) in stages.iter_mut().zip(current.chunks_exact(Stage::WORDS)) {
                *stage = spec.read_smooth(words, &cursor.range())
                    .expect("validated smoothing activity");
            }
            let result = advance_smooth(&mut stages, spec, absolute, smooth_input(value, values), clock, policy)?;
            for (stage, words) in stages.iter().zip(candidate.chunks_exact_mut(Stage::WORDS)) {
                stage.write(words);
            }
            result
        }
        StageSpec::MassCascade => {
            let mut stages = std::array::from_fn::<_, 2, _>(|i| {
                let start = i * Stage::WORDS;
                Stage::read_extended(super::mass_cascade(), &current[start..start + Stage::WORDS], &cursor.range(), false)
                    .expect("validated Mass Index cascade")
            });
            let value = super::pipeline::mass_ratio(&mut stages, absolute, smooth_input(value, values), clock, policy)?;
            for (stage, words) in stages.iter().zip(candidate.chunks_exact_mut(Stage::WORDS)) {
                stage.write(words);
            }
            value
        }
        StageSpec::Initialized { period, init } => {
            let mut stage = Stage::read_initialized(period, init, current, cursor)
                .expect("validated initialized smoothing activity");
            let result = stage.advance_from(absolute, value, clock, cursor.history_start);
            stage.write(candidate);
            result.map(Projection::value)
        }
        StageSpec::Streak => {
            let mut state = super::Streak::read(current.try_into().expect("streak width"), cursor)
                .expect("validated streak");
            let result = state.advance(value);
            state.write(candidate);
            Some(Projection::value(result))
        }
        StageSpec::Mama => {
            let at = |i| current[i];
            let words = Words { at: &at, start: 0, len: current.len() };
            let maximum = cursor.last_observation.map_or(0, |row| row - cursor.history_start + 1);
            let mut activity = HilbertActivity::read(MAMA_STAGE, words, maximum)
                .expect("validated MAMA activity");
            let result = activity.advance_mama_wide(smooth_input(value, values)).map_err(volas_core::VolasError::from)?
                .map(|wide| Projection::wide(wide.value(), wide));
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
    stages: &mut [Stage], absolute: usize, input: Wide, clock: Clock, policy: NanPolicy, extended: bool,
) -> Result<Option<CascadeValues>> {
    let mut outputs = [0.0; 6];
    let mut scaled = [None; 6];
    let mut value = input.value();
    let mut incoming = (extended && input.is_finite() && input != Wide::of(value)).then_some(input);
    for (i, stage) in stages.iter_mut().enumerate() {
        if i != 0 && value.is_nan() && !classify(&[Some(value)], policy)? { return Ok(None); }
        let next = if extended { stage.advance_cascade_input(absolute, value, clock, incoming) }
            else { stage.advance_rounded_ema(absolute, value, clock) };
        let Some(next) = next else { return Ok(None); };
        value = next;
        outputs[i] = next;
        incoming = None;
        if extended {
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
    let StageSpec::Smooth { codec, kind, stages: count, extended } = spec else { unreachable!() };
    let period = codec.parameters().1;
    Ok(advance_cascade(&mut stages[..count], absolute, value, clock, policy, extended)?.map(|output| {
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
