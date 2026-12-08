//! Input admission and the math shared by owned and borrowed stage activity.

use super::{
    Clock, HilbertActivity, IndicatorCursor, MAMA_STAGE, MaStage, NanPolicy, Result, SmoothingCodec, Stage, StageSpec,
    Words,
};
use super::pipeline::Projection;
use volas_numeric::wide::Wide;

pub(super) fn classify(values: &[Option<f64>], policy: NanPolicy) -> Result<bool> {
    use crate::missing::{KernelRow, WindowClass};
    let class = WindowClass::joint(values.iter().copied().map(WindowClass::value));
    match class.row(policy) {
        KernelRow::Gap => Ok(false),
        KernelRow::NaN if policy == NanPolicy::Raise => {
            Err(volas_core::VolasError::Value("NaN in an indicator operand".into()))
        }
        _ => Ok(true),
    }
}

pub(super) fn advance_stage(spec: StageSpec, cursor: IndicatorCursor, absolute: usize,
    value: Option<f64>, clock: Clock, policy: NanPolicy, current: &[f64], candidate: &mut [f64]) -> Result<Option<Projection>> {
    let Some(value) = value else {
        candidate.copy_from_slice(current);
        return Ok(None);
    };
    Ok(match spec {
        StageSpec::Smooth { codec, kind, stages: count } => {
            let mut stages = [Stage::cascade(codec, kind == 8); 6];
            for (stage, words) in stages.iter_mut().zip(current.chunks_exact(Stage::WORDS)) {
                *stage = Stage::read(codec, words, &cursor.range(), kind == 8)
                    .expect("validated smoothing activity");
            }
            let result = advance_smooth(&mut stages, codec, kind, count, absolute, value, clock, policy)?;
            for (stage, words) in stages.iter().zip(candidate.chunks_exact_mut(Stage::WORDS)) {
                stage.write(words);
            }
            result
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
            let result = activity.advance(value).map(|values| Projection::wide(values[0], activity.mama_wide()));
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

pub(super) fn advance_cascade(
    stages: &mut [Stage], absolute: usize, mut value: f64, clock: Clock, policy: NanPolicy,
) -> Result<Option<([f64; 6], [Wide; 6])>> {
    let mut outputs = [0.0; 6];
    let mut scaled = [Wide::of(0.0); 6];
    let mut input = Wide::of(value);
    for (i, stage) in stages.iter_mut().enumerate() {
        if i != 0 && !classify(&[Some(value)], policy)? { return Ok(None); }
        let Some(next) = stage.advance_wide(absolute, input, clock) else { return Ok(None); };
        value = next;
        outputs[i] = next;
        input = stage.seeded().expect("the stage projected").scaled().wide_values()[0];
        scaled[i] = input;
    }
    Ok(Some((outputs, scaled)))
}

pub(super) fn advance_smooth(stages: &mut [Stage; 6], codec: SmoothingCodec, kind: usize,
    count: usize, absolute: usize, value: f64, clock: Clock, policy: NanPolicy,
) -> Result<Option<Projection>> {
    let period = codec.parameters().1;
    Ok(advance_cascade(&mut stages[..count], absolute, value, clock, policy)?.map(|(value, wide)| {
        let rounded = MaStage::project_cascade(period, kind, value);
        Projection::wide(rounded, MaStage::project_cascade_wide(period, kind, value, wide, rounded))
    }))
}
