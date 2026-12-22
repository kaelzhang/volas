//! Unified directive capture, step, and history queries over Compute's `IndicatorCodec`.

use std::ops::Range;

use volas_compute::resume::{HistoryNeed, IndicatorStep};
use volas_compute::IndicatorOptions;
use volas_core::budget::MemoryBudget;
use volas_core::{Column, VolasError};

use crate::exec::operands::Operands;
use crate::exec::ExecResult;
use crate::live::state_buffer::CarriedState;
use crate::operands::Frame;
use crate::types::{Ast, Continuation};

/// Output of capturing a directive over a row range: values, terminal state,
/// penultimate state (when `rows.len() >= 2`), and periodic anchor states.
pub(crate) struct CapturedDirective {
    pub(crate) values: Column,
    pub(crate) state: Option<CarriedState>,
    pub(crate) state_before_last: Option<CarriedState>,
    pub(crate) marks: Vec<(usize, CarriedState)>,
}

fn all_commands_have_codec(node: &crate::types::BoundNode, options: IndicatorOptions) -> bool {
    use crate::types::Node;
    match node {
        Node::Data(_) | Node::Scalar(_) => true,
        Node::Name(_) => crate::bind::as_command(node).is_none_or(|cmd| {
            super::recurrence::typed_codec(&super::bound(&cmd), options)
                .is_ok_and(|codec| codec.is_some())
        }),
        Node::Command(cmd) => {
            (cmd.args.slot.is_some()
                || super::recurrence::typed_codec(&super::bound(cmd), options)
                    .is_ok_and(|codec| codec.is_some()))
                && cmd.series.iter().all(|s| all_commands_have_codec(s, options))
        }
        Node::Unary { operand, .. } => all_commands_have_codec(operand, options),
        Node::Binary { left, right, .. } => {
            all_commands_have_codec(left, options) && all_commands_have_codec(right, options)
        }
    }
}

fn node_has_dormant_mavp(node: &crate::types::BoundNode, slots: &[bool]) -> bool {
    use crate::types::Node;
    match node {
        Node::Command(cmd) => {
            if let Some(k) = cmd.args.slot {
                return slots.get(k).copied().unwrap_or(false);
            }
            super::history::is_dormant_recursive_mavp_cmd(cmd)
                || cmd.series.iter().any(|s| node_has_dormant_mavp(s, slots))
        }
        Node::Unary { operand, .. } => node_has_dormant_mavp(operand, slots),
        Node::Binary { left, right, .. } => {
            node_has_dormant_mavp(left, slots) || node_has_dormant_mavp(right, slots)
        }
        _ => false,
    }
}

fn top_window_consumes_dormant_mavp(node: &crate::types::BoundNode, slots: &[bool]) -> bool {
    use crate::types::Node;
    match node {
        Node::Command(cmd) => {
            if cmd.args.slot.is_some() {
                return false;
            }
            (cmd.args.spec.lookback_of(&cmd.args) > 0
                && cmd.series.iter().any(|s| node_has_dormant_mavp(s, slots)))
                || cmd
                    .series
                    .iter()
                    .any(|s| top_window_consumes_dormant_mavp(s, slots))
        }
        Node::Unary { operand, .. } => top_window_consumes_dormant_mavp(operand, slots),
        Node::Binary { left, op, right } => {
            (op.lookback() > 0
                && (node_has_dormant_mavp(left, slots) || node_has_dormant_mavp(right, slots)))
                || top_window_consumes_dormant_mavp(left, slots)
                || top_window_consumes_dormant_mavp(right, slots)
        }
        _ => false,
    }
}

/// Whether `node` can carry a Compute-backed `CarriedState` under `options`.
pub(crate) fn can_carry(node: &Ast, options: IndicatorOptions) -> bool {
    if !crate::lookback::history(node).recursive()
        && !all_commands_have_codec(node.node(), options)
    {
        return false;
    }
    match node.continuation() {
        Continuation::None => false,
        Continuation::Own(cmd) => super::recurrence::typed_codec(&super::bound(cmd), options)
            .is_ok_and(|codec| codec.is_some()),
        Continuation::Chain(plan) => {
            if !plan.nodes.iter().all(|stage| can_carry(stage, options)) {
                return false;
            }
            let mut slots = Vec::with_capacity(plan.nodes.len());
            for stage in &plan.nodes {
                slots.push(node_has_dormant_mavp(stage.node(), &slots));
            }
            !top_window_consumes_dormant_mavp(&plan.top, &slots)
        }
    }
}

/// Select valid terminal endpoints for `valid_rows`.
pub(crate) fn publication_endpoints<T>(
    [after, before]: [Option<T>; 2],
    valid_rows: usize,
) -> [Option<T>; 2] {
    if valid_rows == 0 {
        return [None, None];
    }
    let before = before.filter(|_| valid_rows >= 2 && after.is_some());
    [after, before]
}

/// Capture values, terminal/penultimate states, and requested periodic `marks`
/// over absolute `rows` in one pass.
pub(crate) fn capture_directive(
    frame: Frame<'_>,
    node: &Ast,
    rows: Range<usize>,
    marks: &[usize],
    initial: Option<&CarriedState>,
    budget: &MemoryBudget,
) -> ExecResult<CapturedDirective> {
    frame.check_computed_positions()?;
    crate::exec::validate_clocks(frame.data(), frame.options(), node.node())?;

    if !can_carry(node, frame.options()) {
        let rel_start = rows
            .start
            .checked_sub(frame.origin())
            .ok_or_else(|| VolasError::Index("capture range precedes frame origin".into()))?;
        let rel_end = rows
            .end
            .checked_sub(frame.origin())
            .ok_or_else(|| VolasError::Index("capture range precedes frame origin".into()))?;
        let values = if rel_start == 0 && rel_end == frame.height() {
            crate::exec::execute_frame_in(frame, node, budget)?
        } else {
            let sliced = frame.data().slice_rows_funded(
                rel_start,
                rel_end,
                volas_core::SliceMode::ReadOnly,
                budget,
            )?;
            crate::exec::execute_frame_in(frame.sliced(&sliced, rel_start), node, budget)?
        };
        return Ok(CapturedDirective {
            values,
            state: None,
            state_before_last: None,
            marks: Vec::new(),
        });
    }

    // Build sorted unique marks that also include `rows.end - 1` (for `state_before_last`)
    // when `rows.len() >= 2`.
    let before_end = (rows.len() >= 2).then_some(rows.end - 1);
    let mut all_marks = Vec::with_capacity(marks.len() + 1);
    for &mark in marks {
        if mark > rows.start && mark <= rows.end && all_marks.last() != Some(&mark) {
            all_marks.push(mark);
        }
    }
    if let Some(before) = before_end {
        if before > rows.start {
            match all_marks.binary_search(&before) {
                Ok(_) => {}
                Err(idx) => all_marks.insert(idx, before),
            }
        }
    }

    let before_was_periodic = before_end.is_some_and(|b| marks.contains(&b));

    match node.continuation() {
        Continuation::Own(cmd) => {
            let init = match initial {
                None => None,
                Some(CarriedState::Single(s)) => Some(s),
                Some(CarriedState::Chain(_)) => {
                    return Err(VolasError::Value("initial state kind mismatch".into()).into());
                }
            };
            let ops = Operands::new(frame, &cmd.series);
            let capture = super::recurrence::capture_command(
                &ops,
                &super::bound(cmd),
                rows.clone(),
                &all_marks,
                init,
                budget,
            )?
            .ok_or_else(|| VolasError::Value("indicator lacks codec".into()))?;

            let mut res = budget.try_reserve(0, "capture marks")?;
            let mut state_before_last = None;
            let mut out_marks = Vec::with_capacity(marks.len());
            {
                let parts = capture.marks.into_parts();
                let _marks_hold = parts.1;
                let raw_marks = parts.0;
                for (mark_end, st) in raw_marks {
                    if before_end == Some(mark_end) {
                        if before_was_periodic {
                            let forked = st.fork(&mut res)?;
                            out_marks.push((mark_end, CarriedState::Single(forked)));
                        }
                        state_before_last = Some(CarriedState::Single(st));
                    } else {
                        out_marks.push((mark_end, CarriedState::Single(st)));
                    }
                }
            }
            let [state, state_before_last] = publication_endpoints(
                [Some(CarriedState::Single(capture.end)), state_before_last],
                rows.len(),
            );
            Ok(CapturedDirective {
                values: capture.values,
                state,
                state_before_last,
                marks: out_marks,
            })
        }
        Continuation::Chain(_) => {
            let init = match initial {
                None => None,
                Some(CarriedState::Chain(c)) => Some(c),
                Some(CarriedState::Single(_)) => {
                    return Err(VolasError::Value("initial state kind mismatch".into()).into());
                }
            };
            let (values, end_chain, raw_marks) =
                super::chain::capture_chain(frame, node, rows.clone(), &all_marks, init, budget)?;
            let mut res = budget.try_reserve(0, "chain marks")?;
            let mut state_before_last = None;
            let mut out_marks = Vec::with_capacity(marks.len());
            for (mark_end, st) in raw_marks {
                let carried = CarriedState::Chain(st);
                if before_end == Some(mark_end) {
                    if before_was_periodic {
                        let forked = carried.fork(&mut res)?;
                        out_marks.push((mark_end, forked));
                    }
                    state_before_last = Some(carried);
                } else {
                    out_marks.push((mark_end, carried));
                }
            }
            let [state, state_before_last] = publication_endpoints(
                [Some(CarriedState::Chain(end_chain)), state_before_last],
                rows.len(),
            );
            Ok(CapturedDirective {
                values,
                state,
                state_before_last,
                marks: out_marks,
            })
        }
        Continuation::None => unreachable!("checked can_carry above"),
    }
}

/// Step a carried state by one absolute `row`. On `ReplayRequired` or error,
/// `state` is left unchanged.
pub(crate) fn step_directive(
    frame: Frame<'_>,
    node: &Ast,
    state: &mut CarriedState,
    row: usize,
    budget: &MemoryBudget,
) -> ExecResult<IndicatorStep> {
    match (node.continuation(), state) {
        (Continuation::Own(cmd), CarriedState::Single(inner)) => {
            let ops = Operands::new(frame, &cmd.series);
            Ok(super::recurrence::step_command(&ops, &super::bound(cmd), inner, row, budget)?
                .ok_or_else(|| VolasError::Value("indicator lacks codec".into()))?)
        }
        (Continuation::Chain(_), CarriedState::Chain(inner)) => {
            super::chain::step_chain(frame, node, inner, row, budget)
        }
        _ => Err(VolasError::Value("carried state kind does not match directive".into()).into()),
    }
}

/// Query Compute's required history for `node` at absolute `row` with optional `state`.
/// Both single-command and chained directives delegate to [`IndicatorCodec::required_history`].
pub(crate) fn required_history(
    frame: Frame<'_>,
    node: &Ast,
    row: usize,
    state: Option<&CarriedState>,
    budget: &MemoryBudget,
) -> ExecResult<Option<HistoryNeed>> {
    match (node.continuation(), state) {
        (Continuation::Own(cmd), None) => {
            let ops = Operands::new(frame, &cmd.series);
            super::recurrence::required_history_command(&ops, &super::bound(cmd), row, None, budget)
        }
        (Continuation::Own(cmd), Some(CarriedState::Single(inner))) => {
            let ops = Operands::new(frame, &cmd.series);
            super::recurrence::required_history_command(
                &ops,
                &super::bound(cmd),
                row,
                Some(inner),
                budget,
            )
        }
        (Continuation::Chain(_), None) => {
            super::chain::required_history_chain(frame, node, row, None, budget)
        }
        (Continuation::Chain(_), Some(CarriedState::Chain(inner))) => {
            super::chain::required_history_chain(frame, node, row, Some(inner), budget)
        }
        _ => Ok(None),
    }
}

/// Retain covered MAVP raw prices up to `keep_from` on any MAVP stage before eviction.
pub(crate) fn retain_mavp_prefix(
    frame: Frame<'_>,
    node: &Ast,
    state: &mut CarriedState,
    keep_from: usize,
    budget: &MemoryBudget,
) -> ExecResult<()> {
    if !state.has_mavp_covered() {
        return Ok(());
    }
    match (node.continuation(), state) {
        (Continuation::Own(cmd), CarriedState::Single(inner)) => {
            let ops = Operands::new(frame, &cmd.series);
            super::recurrence::retain_mavp_command(&ops, &super::bound(cmd), inner, keep_from, budget)
        }
        (Continuation::Chain(plan), CarriedState::Chain(chain)) => {
            let last_mavp = chain
                .stages
                .as_slice()
                .iter()
                .rposition(|s| s.state.is_mavp_covered() && !s.state.is_mavp_packed());
            let Some(last_mavp) = last_mavp else {
                return Ok(());
            };
            let mut slot_cols: Vec<Column> = Vec::with_capacity(last_mavp);
            for (idx, (stage_node, stage_state)) in
                plan.nodes.iter().zip(chain.stages.as_mut_slice()).enumerate()
            {
                let stage_frame = Frame::with_slots(frame.data(), &slot_cols)
                    .with_origin(frame.origin())
                    .with_source(frame.source())
                    .with_options(frame.options());
                if stage_state.state.is_mavp_covered() && !stage_state.state.is_mavp_packed() {
                    if let Continuation::Own(cmd) = stage_node.continuation() {
                        let ops = Operands::new(stage_frame, &cmd.series);
                        super::recurrence::retain_mavp_command(
                            &ops,
                            &super::bound(cmd),
                            &mut stage_state.state,
                            keep_from,
                            budget,
                        )?;
                    }
                }
                if idx < last_mavp {
                    let col = crate::exec::execute_frame_in(stage_frame, stage_node, budget)?;
                    slot_cols.push(col);
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}
