//! Single-line recursive oscillators publish the pair directly to the final
//! continuation arena, after the two intermediate value buffers are combined.

use std::borrow::Cow;

use volas_compute::{missing::CompleteRows, raw::indicators as ind};
use volas_core::dataframe::StateWordWriter;
use volas_core::{Result, StateWords};

use crate::{complete::BoundCommand, operands::{Frame, Operands}};
use super::super::{anchor_plan::{self, AnchorPlan}, state::{FrameEncoder, FramedPoints}, window};

pub(in crate::exec_resume) fn apo_capture_plan(
    df: Frame<'_>, cmd: &BoundCommand<'_>, rows: usize, marks: usize,
) -> Option<AnchorPlan> {
    let pair = window::averages(cmd.name, cmd.sub, cmd.args)?;
    let fast = pair.fast.t3_capture_layout(rows, marks)?;
    let slow = pair.slow.t3_capture_layout(rows, marks)?;
    if !anchor_plan::direct_inputs(df, cmd, |column| column.input_fact().is_bounded()) { return None; }
    let kernel = fast.kernel_words.saturating_add(slow.kernel_words);
    let width = anchor_plan::seeded_width(cmd, kernel)?;
    let (open, seal) = anchor_plan::checkpoint_storage(marks, width);
    let output = (rows as u128).saturating_mul(size_of::<f64>() as u128);
    let endpoints = (width as u128).saturating_mul(2 * size_of::<f64>() as u128);
    let framing = fast.retained_bytes.saturating_add(slow.retained_bytes.saturating_sub(output))
        .saturating_add(open.max(seal)).saturating_add(endpoints);
    let peak = fast.peak_bytes.max(fast.retained_bytes.saturating_add(slow.peak_bytes)).max(framing);
    // Both the frame's marks and the complete-row counts outlive the two passes.
    let mark_bytes = anchor_plan::mark_bytes(marks).saturating_mul(2);
    Some(AnchorPlan::uniform(marks, kernel, width, peak.saturating_add(mark_bytes)))
}

pub(super) struct AveragePair<'a> {
    values: Vec<f64>,
    states: [ind::MaSnapshots<'a>; 2],
    width: usize,
    scale_words: usize,
}

pub(super) fn deferred_average_pair<'a>(
    ops: &'a Operands<'_>, cmd: &BoundCommand, marks: &[usize],
) -> Result<Option<AveragePair<'a>>> {
    if cmd.sub.is_some() || !matches!(cmd.name, "apo" | "ppo" | "macdext") { return Ok(None); }
    let Cow::Borrowed(data) = ops.f64(0, "close")? else { unreachable!("prepared complete input") };
    let ppo = window::recursive_ppo(cmd.name, cmd.args);
    let Some(averages) = window::averages(cmd.name, cmd.sub, cmd.args) else { return Ok(None); };
    let ([fast, slow], scale_words) = ppo.map_or(([averages.fast, averages.slow], 0), ind::RecursivePpo::stages);
    let width = fast.state_len().saturating_add(slow.state_len()).saturating_add(scale_words);
    let df = ops.frame().with_resident(size_of_val(marks) as u128);
    let Some((mut fast_values, fast_states)) = fast.capture_pass(data, ops.origin(), marks, df.storage())? else {
        return Ok(None);
    };
    let slow_space = df.with_resident(fast_values.capacity() as u128 * 8 + fast_states.allocated_bytes()).storage();
    let Some((slow_values, slow_states)) = slow.capture_pass(data, ops.origin(), marks, slow_space)? else {
        return Ok(None);
    };
    if let Some(ppo) = ppo {
        if ppo.needs_wide(data, &fast_values, &slow_values) { return Ok(None); }
        ind::percent_oscillator_in_place(&mut fast_values, &slow_values, ops.all_bounded())?;
    } else {
        if !ops.all_bounded() && fast_values.iter().chain(&slow_values).any(|x| x.is_infinite()) {
            return Ok(None);
        }
        for (row, (value, slow_value)) in fast_values.iter_mut().zip(slow_values).enumerate() {
            *value = fast.finite_difference(slow, None, false, data, row).unwrap_or(*value - slow_value);
        }
    }
    Ok(Some(AveragePair { values: fast_values, states: [fast_states, slow_states], width, scale_words }))
}

type FramedAverage = (Vec<f64>, Option<Vec<f64>>, Option<Vec<f64>>, Vec<(usize, StateWords)>);

pub(super) fn frame_average_pair(
    ops: &Operands<'_>, rows: &CompleteRows, cmd: &BoundCommand, marks: &[usize], plan: AnchorPlan,
    pass: AveragePair<'_>,
) -> Result<Option<FramedAverage>> {
    let encoder = FrameEncoder::new(ops, cmd, true, Some(rows))?.with_kernel_width(pass.width);
    let live = pass.values.capacity() as u128 * 8 + rows.allocated_bytes() + size_of_val(marks) as u128
        + pass.states.iter().map(ind::MaSnapshots::allocated_bytes).sum::<u128>();
    let workspace = ops.frame().with_resident(live).storage();
    let mut points = FramedPoints::try_with_layout(marks.len(), plan.framed_reserve(), plan.uniform_width, workspace)?;
    let width_at = |end| {
        let count = encoder.count_at(end);
        if pass.states.iter().all(|stage| stage.has(count)) {
            Some(pass.width)
        } else {
            encoder.unseeded_kernel(end).map(<[f64]>::len)
        }
    };
    let write = |end, words: &mut StateWordWriter<'_>| {
        for stage in &pass.states { stage.write(encoder.count_at(end), words)?; }
        words.resize(words.len() + pass.scale_words, 0.0)
    };
    for &end in marks {
        let Some(width) = width_at(end) else { return Ok(None); };
        points.capture_with(&encoder, end, width, |words| write(end, words))?;
    }
    let last = ops.len();
    let (Some(after_width), Some(before_width)) = (width_at(last), width_at(last - 1)) else { return Ok(None); };
    let resident = live + points.allocated_bytes();
    let after = encoder.try_capture_with(last, after_width, resident, |words| write(last, words))?;
    let resident = resident + after.as_ref().map_or(0, Vec::capacity) as u128 * 8;
    let before = encoder.try_capture_with(last - 1, before_width, resident, |words| write(last - 1, words))?;
    let (Some(after), Some(before)) = (after, before) else { return Ok(None); };
    Ok(Some((pass.values, Some(after), Some(before), points.finish()?)))
}
