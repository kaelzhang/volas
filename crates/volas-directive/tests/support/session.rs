//! Test-only convenience wrappers around budgeted directive runtime entries.
use volas_core::{MemoryBudget, Result};
use volas_directive::{
    live::{CarriedStates, Checkpoint, LiveFrame},
    types::Ast,
};

#[allow(dead_code)]
pub fn advance_cached_session(
    df: &mut LiveFrame, input: Option<&LiveFrame>, name: &str, node: &Ast, position: (usize, usize),
) -> Result<Option<f64>> {
    volas_directive::advance_cached_in_budget(df, name, node, position, input, &mut MemoryBudget::host_default()).map(|value| value.map(|value| {
        match value {
            volas_core::Scalar::F64(value) => value,
            volas_core::Scalar::Bool(value) => f64::from(value),
            volas_core::Scalar::I64(value) => value as f64,
            volas_core::Scalar::I32(value) => f64::from(value),
            volas_core::Scalar::F32(value) => f64::from(value),
            volas_core::Scalar::NA(_) => f64::NAN,
        }
    }))
}

#[allow(dead_code)]
pub fn checkpoint_at(frame: &LiveFrame, name: &str, at: usize) -> Result<Option<Checkpoint>> {
    volas_directive::checkpoint_at_in(frame, name, at, &mut MemoryBudget::host_default())
}

#[allow(dead_code)]
pub fn states_at(frame: &LiveFrame, name: &str, end: usize) -> Result<Option<CarriedStates>> {
    volas_directive::states_at_in(frame, name, end, &mut MemoryBudget::host_default())
}

#[allow(dead_code)]
pub fn stage_checkpoint_at(
    frame: &LiveFrame,
    name: &str,
    at: usize,
) -> Result<Option<(Checkpoint, Vec<Checkpoint>)>> {
    volas_directive::stage_checkpoint_at_in_budget(frame, name, at, &mut MemoryBudget::host_default())
}

/// Capture a standalone record through the budgeted execution and checkpoint paths.
#[allow(dead_code)]
pub fn capture(
    frame: &volas_core::DataFrame, node: &Ast, end: usize, options: volas_compute::IndicatorOptions,
) -> Result<Option<Checkpoint>> {
    use volas_directive::{Continuation, exec::execute_with_states_and_anchors_in};
    let node = volas_directive::bind_frame(node, &|name| frame.has_column(name))?;
    if end == 0 || end > frame.height() || matches!(node.continuation(), Continuation::None) {
        return Ok(None);
    }
    let mut budget = MemoryBudget::host_default();
    let prefix = frame.slice_data(0, end)?;
    let (_, after, _, _) = execute_with_states_and_anchors_in(&prefix, &node, options, &mut budget)?;
    match after {
        Some(state) => {
            let binding = standalone_binding(frame, &node, end, options)?;
            let checkpoint = Checkpoint::with_state_in(binding, state, &mut budget)?;
            if !matches!(node.node(), volas_directive::types::Node::Command(cmd) if cmd.name == "mavp") {
                return Ok(Some(checkpoint));
            }
            // A standalone checkpoint must cover the source rows that can disappear.
            // An empty replay seals the captured endpoint without advancing the kernel.
            volas_directive::exec::replay_in_budget(frame, &node, &checkpoint, end, 0, &mut budget)
                .map(|result| result.map(|(_, point)| point))
        }
        None => raw_prefix(frame, &node, end, options),
    }
}

#[allow(dead_code)]
pub fn raw_prefix(
    frame: &volas_core::DataFrame, node: &Ast, end: usize, options: volas_compute::IndicatorOptions,
) -> Result<Option<Checkpoint>> {
    let node = volas_directive::bind_frame(node, &|name| frame.has_column(name))?;
    let Some(names) = volas_directive::exec::checkpoint_raw_columns(&node, options) else {
        return Ok(None);
    };
    let mut raw = names.into_iter().map(|name| {
        let column = frame.column(&name)?.slice(0, end)?;
        Ok((name, column))
    }).collect::<Result<Vec<_>>>()?;
    raw.sort_unstable_by(|(a, _), (b, _)| a.cmp(b));
    Checkpoint::with_raw_in(
        standalone_binding(frame, &node, end, options)?,
        raw,
        &mut MemoryBudget::host_default(),
    ).map(Some)
}

fn standalone_binding(
    frame: &volas_core::DataFrame, node: &Ast, end: usize, options: volas_compute::IndicatorOptions,
) -> Result<volas_directive::live::CheckpointBinding> {
    use volas_directive::live::{CheckpointBinding, CheckpointPhase, SourceGeneration};
    Ok(CheckpointBinding {
        key: volas_directive::exec::checkpoint_key(node, |name| frame.column(name).ok().map(volas_core::Column::dtype))?,
        options,
        source: SourceGeneration::from_words([0, 0, 1])?,
        history_start: 0,
        covered: 0..end,
        phase: if end == frame.height() { CheckpointPhase::Forming } else { CheckpointPhase::Closed },
    })
}

#[allow(dead_code)]
pub fn execute_for_cache(
    frame: &volas_core::DataFrame, node: &Ast, options: volas_compute::IndicatorOptions,
) -> Result<volas_directive::exec::WithCheckpoints> {
    let (values, after, before, anchors) = execute_for_live_cache(frame, node, options)?;
    let mut budget = MemoryBudget::host_default();
    let mut freeze = |state: volas_directive::live::StateBuffer| {
        let words = state.copy_snapshot(0, &mut budget)?.into_owned();
        volas_compute::StateWords::from_vec_in(words, &mut budget)
    };
    let after = after.map(&mut freeze).transpose()?;
    let before = before.map(freeze).transpose()?;
    Ok((values, after, before, anchors))
}

#[allow(dead_code)]
pub fn execute_for_live_cache(
    frame: &volas_core::DataFrame, node: &Ast, options: volas_compute::IndicatorOptions,
) -> Result<volas_directive::exec::WithCheckpoints<volas_directive::live::StateBuffer>> {
    let mut live = LiveFrame::new(frame.clone())?;
    let mut budget = MemoryBudget::host_default();
    let name = "_cached";
    live.install_computed(name, node.clone(), options, &mut budget)?;
    let (values, [after, before]) = live.computed_tail_in(name, 0, &mut volas_core::MemoryBudget::host_default())?;
    let mut anchors_at = live.height().checked_sub(1);
    let store = live.computed_anchors_ref(name).expect("installed directive");
    let node = live.computed_directive(name).expect("installed directive");
    let mut anchors = Vec::new();
    while let Some(point) = anchors_at.and_then(|at| store.nearest(at)) {
        let end = point.at + 1;
        let state = point.state.as_ref().expect("periodic checkpoints are stateful");
        anchors.push(Checkpoint::with_state_in(standalone_binding(frame, node, end, options)?, state.clone(), &mut budget)?);
        anchors_at = point.at.checked_sub(1);
    }
    anchors.reverse();
    Ok((values, after, before, anchors))
}

#[allow(dead_code)]
pub fn refresh_frame(frame: &LiveFrame) -> std::borrow::Cow<'_, volas_core::DataFrame> {
    let data = frame.frame();
    let excluded = |name: &str| frame.is_computed(name) || volas_directive::is_bare_command(name);
    if data.names().iter().any(|name| excluded(name)) {
        let names: Vec<_> = data.names().iter().filter(|name| !excluded(name)).cloned().collect();
        std::borrow::Cow::Owned(data.select(&names).expect("existing data columns"))
    } else {
        std::borrow::Cow::Borrowed(data)
    }
}

#[allow(dead_code)]
pub fn checkpoint(
    frame: &volas_core::DataFrame, node: &Ast, state: Option<Vec<f64>>, end: usize, whole: bool,
    options: volas_compute::IndicatorOptions,
) -> Result<Option<Checkpoint>> {
    use volas_directive::Continuation;
    let node = volas_directive::bind_frame(node, &|name| frame.has_column(name))?;
    if end == 0 || end > frame.height() {
        return Ok(None);
    }
    match state {
        Some(words) if !matches!(node.continuation(), Continuation::None) => {
            let binding = standalone_binding(frame, &node, end, options)?;
            volas_directive::exec::validate_state_record_by(
                &node, &binding.key, options, 0, &binding, words.len(), |i| words[i],
            )?;
            let mut budget = MemoryBudget::host_default();
            let words = volas_compute::StateWords::from_vec_in(words, &mut budget)?;
            Checkpoint::with_state_in(binding, words, &mut budget).map(Some)
        }
        None if whole => raw_prefix(frame, &node, end, options),
        _ => Ok(None),
    }
}

#[allow(dead_code)]
pub trait TestFrameExecution {
    fn execute_from(
        &self, input: &volas_core::DataFrame, offset: usize, node: &Ast,
        options: volas_compute::IndicatorOptions, resident: u128,
    ) -> Result<volas_core::Column>;
}

impl TestFrameExecution for LiveFrame {
    fn execute_from(
        &self, input: &volas_core::DataFrame, offset: usize, node: &Ast,
        options: volas_compute::IndicatorOptions, resident: u128,
    ) -> Result<volas_core::Column> {
        volas_directive::execute_at_in(self, input, offset, node, options, resident, &mut MemoryBudget::host_default())
    }
}
