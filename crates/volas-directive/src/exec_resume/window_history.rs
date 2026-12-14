//! Capture and replay the input frontier of each finite window in a raw checkpoint.
//!
//! Each stage owns its last participating inputs (or its physical suffix for a
//! position clock). Only the new rows of a stage go to its consumer. In particular,
//! omitted outputs of one stage cannot reset or advance another stage's window.

use std::borrow::Cow;

use volas_compute::IndicatorOptions;
use volas_core::{Column, DataFrame, Lifetime, MaterializationPlan, Result, SharingMode, VolasError};

use crate::exec::operands::Operands;
use crate::live::{Checkpoint, StageHistory};
use crate::operands::Frame;
use crate::spec::History;
use crate::types::{Ast, Bound, BoundNode, Command, Node};

use super::history::{all_columns, slice_column, source_binding};
use super::window_context::{copy_input_name, kernel_uses_observations, uses_observations};

fn pointwise(node: &BoundNode) -> bool {
    match node {
        Node::Data(_) | Node::Scalar(_) => true,
        Node::Name(_) => super::as_command(node).is_none(),
        Node::Unary { operand, .. } => pointwise(operand),
        Node::Binary { left, op, right } => op.lookback() == 0 && pointwise(left) && pointwise(right),
        Node::Command(_) => false,
    }
}

/// Follow the sole window operand through row-independent operations.
fn window_node(node: &BoundNode) -> Option<&BoundNode> {
    match node {
        Node::Unary { operand, .. } => window_node(operand),
        Node::Binary { left, op, right } if op.lookback() == 0 => {
            if pointwise(right) {
                window_node(left)
            } else if pointwise(left) {
                window_node(right)
            } else {
                None
            }
        }
        _ => super::as_command(node).map(|_| node),
    }
}

fn next_stage(node: &BoundNode) -> Option<&BoundNode> {
    let Node::Command(cmd) = node else { return None; };
    match cmd.series.as_slice() {
        [child] if cmd.args.spec.read_slots_range() == (0..1) => window_node(child),
        _ => None,
    }
}

fn local_window(cmd: &Command<Bound>, options: IndicatorOptions) -> bool {
    let history = cmd.args.spec.history(&cmd.args.values);
    if history != History::Window && !batch_accumulating_window(cmd) {
        // SMA's running sum has an exact trailing-window read, even when a
        // sparse operand emits too few values to seed its typed state.
        return cmd.name == "ma" && cmd.args.values[1].as_usize() == 0;
    }
    if !uses_observations(cmd, options) {
        return true;
    }
    cmd.args.spec.emits_position()
        || crate::exec::special::window_request(&cmd.name, &cmd.args.values, options).is_some()
        // These kernels read a bounded suffix of the jointly selected input
        // stream. Their result does not depend on its discarded leading phase.
        || matches!(cmd.name.as_str(),
            "cdp" | "pivot_points" | "tr" | "hhv" | "llv" | "minmax" | "donchian"
            | "change" | "mom" | "roc" | "rocp" | "rocr" | "rocr100" | "cog" | "willr"
            | "alma" | "swma" | "aroon" | "aroonosc" | "midpoint" | "midprice"
            | "psy" | "rci" | "pivothigh" | "pivotlow" | "chop" | "vortex" | "ttm_squeeze"
            | "brar" | "ichimoku" | "mike" | "rsv" | "stochf" | "style"
        )
}

fn depth(node: &BoundNode, options: IndicatorOptions) -> Option<usize> {
    let cmd = super::as_command(node)?;
    if !local_window(&cmd, options) { return None; }
    if let Some(child) = next_stage(node) {
        return depth(child, options).map(|n| n + 1);
    }
    cmd.series.iter().all(pointwise).then_some(1)
}

fn batch_accumulating_window(cmd: &Command<Bound>) -> bool {
    // The Squeeze passes carry sliding sums only during the batch. Each
    // complete output can be recovered from its declared input window.
    cmd.name == "ttm_squeeze"
}

pub(super) fn can_trim(node: &Ast) -> bool {
    let history = crate::lookback::history(node);
    history == History::Window || history == History::Accumulating
        && window_node(node.node()).and_then(super::as_command).is_some_and(|cmd| batch_accumulating_window(&cmd))
}

pub(super) fn supported(node: &Ast, options: IndicatorOptions) -> bool {
    window_node(node.node()).and_then(|root| depth(root, options))
        .is_some_and(|count| count > 1 || can_trim(node))
}

type Stage<'a> = (&'a BoundNode, Cow<'a, Command<Bound>>);

fn commands<'a>(frame: Frame<'_>, node: &'a Ast) -> Result<Vec<Stage<'a>>> {
    let mut current = window_node(node.node()).expect("a window expression");
    let count = depth(current, frame.options()).expect("a staged finite window");
    let mut commands = frame.alloc(count, "checkpoint stage plan", 0)?;
    loop {
        commands.push((current, super::as_command(current).expect("a window stage")));
        let Some(child) = next_stage(current) else { break; };
        current = child;
    }
    commands.reverse();
    Ok(commands)
}

fn select(
    frame: Frame<'_>, cmd: &Command<Bound>, inputs: &[&Column], end: usize, count: usize,
) -> Result<Vec<usize>> {
    let count = count.min(end);
    let mut rows = frame.alloc(count, "checkpoint stage coordinates", 0)?;
    let kernel = super::recurrence::kernel(&super::bound(cmd))?;
    if !kernel_uses_observations(kernel.as_ref(), cmd, frame.options()) {
        rows.extend(end - count..end);
    } else if count > 0 {
        let policy = crate::exec::special::window_request(&cmd.name, &cmd.args.values, frame.options())
            .map_or(frame.options().nan_policy, volas_compute::window::WindowRequest::effective_nan_policy);
        let mut budget = frame.with_resident(rows.capacity() as u128 * size_of::<usize>() as u128).sub_budget(end)?;
        for row in (0..end).rev() {
            let span = row..row + 1;
            let next = match &kernel {
                Some(kernel) => kernel.earliest_exact_row(inputs, span, 1, frame.options(), &mut budget)?,
                None => volas_compute::resume::observation_end(inputs, span, 1, policy),
            };
            if next != usize::MAX {
                rows.push(row);
                if rows.len() == count { break; }
            }
        }
        rows.reverse();
    }
    Ok(rows)
}

fn gather(frame: Frame<'_>, column: &Column, rows: &[usize]) -> Result<Column> {
    let indices = rows.iter().copied();
    let mut budget = frame.sub_budget(rows.len())?;
    let mut plan = MaterializationPlan::new("checkpoint stage input", rows.len());
    let kind = column.gather_buffer_kind(indices.clone(), 0, 0)?;
    let slot = plan.push(kind, SharingMode::Owned, Lifetime::Persistent);
    let mut scope = budget.scope();
    let mut admitted = plan.admit(&mut scope)?;
    let result = column.gather_admitted(indices, 0, 0, &mut admitted, slot)?;
    admitted.finish();
    Ok(result)
}

fn capture_stage(
    frame: Frame<'_>, cmd: &Command<Bound>, input: &Column, end: usize,
    absolute: impl Fn(usize) -> usize,
) -> Result<StageHistory> {
    let count = cmd.args.spec.lookback_of(&cmd.args.values);
    let mut positions = select(frame, cmd, &[input], end, count)?;
    let input = gather(frame.with_resident(positions.capacity() as u128 * size_of::<usize>() as u128), input, &positions)?;
    for row in &mut positions { *row = absolute(*row); }
    Ok(StageHistory { positions, input })
}

pub(super) fn seal(frame: Frame<'_>, node: &Ast, end: usize) -> Result<Checkpoint> {
    let commands = commands(frame, node)?;
    let frame = frame.with_resident(commands.capacity() as u128 * size_of::<Stage<'_>>() as u128);
    let mut stages = frame.alloc(commands.len() - 1, "checkpoint window stages", 0)?;
    let mut resident = stages.capacity() as u128 * size_of::<StageHistory>() as u128;
    for (_, cmd) in &commands[1..] {
        let active = frame.with_resident(resident);
        let ops = Operands::rows(active, &cmd.series, 0, end);
        let input = ops.column(0, cmd.args.spec.series[0])?;
        let stage = capture_stage(active.with_resident(crate::exec::special::owned_bytes(&input)), cmd, &input, end, |row| frame.origin() + row)?;
        resident += stage.allocated_bytes();
        stages.push(stage);
    }
    seal_leaf(frame, node, &commands[0].1, end, |row| frame.origin() + row, (frame.origin(), stages, resident))
}

fn seal_leaf(
    frame: Frame<'_>, node: &Ast, cmd: &Command<Bound>, end: usize, absolute: impl Fn(usize) -> usize,
    (since, stages, stage_bytes): (usize, Vec<StageHistory>, u128),
) -> Result<Checkpoint> {
    // The source row image keeps the composed warm-up allowance. Each derived
    // input has its own, smaller frontier and never relies on that allowance.
    let count = crate::lookback::lookback(node).max(1);
    let frame = frame.with_resident(stage_bytes);
    let ops = Operands::new(frame, &cmd.series);
    let slots = cmd.args.spec.read_slots_range();
    let mut inputs = [const { None }; crate::operands::SLOTS];
    let mut operand_bytes = 0;
    for (index, slot) in slots.clone().enumerate() {
        let input = ops.column_in(slot, cmd.args.spec.series[slot], operand_bytes)?;
        operand_bytes += crate::exec::special::owned_bytes(&input);
        inputs[index] = Some(input);
    }
    let first = inputs[0].as_deref().expect("observation window reads an input");
    let mut columns = [first; crate::operands::SLOTS];
    for (dst, src) in columns.iter_mut().zip(inputs.iter().flatten()) { *dst = src.as_ref(); }
    let mut selected = select(frame.with_resident(operand_bytes), cmd, &columns[..slots.len()], end, count)?;
    drop(inputs);
    if selected.is_empty() { selected.push(end - 1); }

    let positions_bytes = selected.capacity() as u128 * size_of::<usize>() as u128;
    let mut raw: Vec<(String, Column)> = Vec::new();
    let mut resident = positions_bytes;
    let mut result: Result<()> = Ok(());
    all_columns(node.node(), &mut |name| {
        if raw.iter().any(|(existing, _)| existing == name) { return true; }
        result = (|| {
            frame.reserve(&mut raw, 1, "checkpoint inputs", resident)?;
            let live = resident + raw.capacity() as u128 * size_of::<(String, Column)>() as u128;
            let column = crate::operands::input_column(&frame, name)?;
            let column = gather(frame.with_resident(live), column, &selected)?;
            let name = copy_input_name(frame, name, live + column.allocated_bytes())?;
            resident += column.allocated_bytes() + name.capacity() as u128;
            raw.push((name, column));
            Ok(())
        })();
        result.is_ok()
    });
    result?;
    for row in &mut selected { *row = absolute(*row); }
    let binding_start = if stages.is_empty() { selected[0] } else { since };
    let binding = source_binding(frame, node, binding_start, end)?;
    let resident = resident + raw.capacity() as u128 * size_of::<(String, Column)>() as u128;
    let mut budget = frame.with_resident(resident).sub_budget(selected.len())?;
    if stages.is_empty() && selected[0].checked_add(selected.len()) == Some(binding.covered.end)
        && selected.windows(2).all(|pair| pair[0] + 1 == pair[1])
    {
        Checkpoint::with_raw_in(binding, raw, &mut budget)
    } else {
        Checkpoint::with_window_history_in(binding, raw, selected, stages, &mut budget)
    }
}

pub(super) fn position(point: &Checkpoint, row: usize) -> usize {
    point.observation_positions().and_then(|positions| positions.get(row)).copied()
        .unwrap_or(point.binding().covered.end - point.raw_rows + row)
}

fn tail(
    frame: Frame<'_>, cmd: &Command<Bound>, values: &Column, held: usize,
    absolute: impl Fn(usize) -> usize,
) -> Result<Column> {
    let tail = slice_column(frame, values, held, values.len())?;
    if !cmd.args.spec.emits_position() { return Ok(tail); }
    let mut positions = frame.alloc(tail.len(), "checkpoint output positions", tail.allocated_bytes())?;
    for row in 0..tail.len() {
        let value = tail.get_f64(row);
        positions.push(if tail.is_valid(row) && value.is_finite() {
            let index = (value as usize).checked_sub(frame.origin())
                .filter(|&index| index < values.len())
                .ok_or_else(|| VolasError::Value("checkpoint output position is outside the replay rows".into()))?;
            absolute(index) as f64
        } else { value });
    }
    Column::f64_with(positions, tail.validity().clone())
}

fn project_operand(
    frame: Frame<'_>, expression: &BoundNode, stage: &BoundNode, values: Column, held: usize,
) -> Result<Column> {
    if std::ptr::eq(expression, stage) {
        return Ok(values);
    }
    let source = crate::bind::substitute_slots(expression, &[stage]);
    let live = frame.with_resident(values.allocated_bytes());
    let (data, bytes) = frame.data().slice_data_for_execution(held, frame.height(), &live.storage(), 0)?;
    let slots = [values];
    let input = Frame::with_slots(&data, &slots, frame.storage_ref())
        .with_origin(frame.origin() + held).inherit_storage(live).with_resident(bytes);
    crate::exec::evaluate_node(input, &source)
}

/// `frame` joins the leaf's saved raw inputs with the new physical rows.
pub(super) fn replay(
    frame: Frame<'_>, node: &Ast, point: &Checkpoint, seal_end: Option<usize>,
) -> Result<(Column, Option<Checkpoint>)> {
    let commands = commands(frame, node)?;
    let frame = frame.with_resident(commands.capacity() as u128 * size_of::<Stage<'_>>() as u128);
    if commands.iter().any(|(_, cmd)| cmd.args.spec.emits_position()) {
        frame.check_computed_positions()?;
    }
    let leaf = &commands[0].1;
    let values = crate::exec::execute_inputs(&Operands::new(frame, &leaf.series), &super::bound(leaf))?;
    let held = point.raw_rows;
    let mut values = tail(frame.with_resident(values.allocated_bytes()), leaf, &values, held, |row| position(point, row))?;
    let count = if seal_end.is_some() { commands.len() - 1 } else { 0 };
    let mut stages = frame.alloc(count, "checkpoint window stages", values.allocated_bytes())?;
    let mut resident = stages.capacity() as u128 * size_of::<StageHistory>() as u128;
    let mut previous = commands[0].0;
    for ((current, cmd), stage) in commands[1..].iter().zip(point.stage_history()) {
        values = project_operand(frame.with_resident(resident), &cmd.series[0], previous, values, held)?;
        previous = current;
        let active = frame.with_resident(resident + values.allocated_bytes());
        let prefix = stage.positions.len();
        let input = stage.input.clone().join_lossless_in(&values, &active.storage(), 0)?;
        let input_bytes = input.allocated_bytes();
        let active = active.with_resident(input_bytes);
        let next = point.binding().covered.end;
        let absolute = |row: usize| stage.positions.get(row).copied().unwrap_or_else(|| next + (row - prefix));
        let mut added = 0;
        if let Some(end) = seal_end {
            let kept = capture_stage(active, cmd, &input, prefix + (end - held), absolute)?;
            added = kept.allocated_bytes();
            resident += added;
            stages.push(kept);
        }
        let origin = next - prefix;
        let name = "input";
        let schema = volas_core::materialization::hashmap_table_bytes::<String, usize>(1)
            + name.len() as u128 + size_of::<(String, Column)>() as u128;
        active.storage().check(input.len(), schema)?;
        let len = input.len();
        let data = DataFrame::from_columns(vec![name.into()], vec![input], len)?;
        let active = active.with_resident(schema + added);
        let storage = active.storage();
        let stage_frame = Frame::new(&data, &storage).with_origin(origin).with_options(frame.options());
        let source = [Node::Data(name.into())];
        let result = crate::exec::execute_inputs(&Operands::new(stage_frame, &source), &super::bound(cmd))?;
        values = tail(stage_frame.with_resident(result.allocated_bytes()), cmd, &result, prefix, absolute)?;
    }
    let values = project_operand(frame.with_resident(resident), node.node(), previous, values, held)?;
    let point = seal_end.map(|end| {
        seal_leaf(frame.with_resident(values.allocated_bytes()), node, leaf, end, |row| position(point, row),
            (point.binding().history_start, stages, resident))
    }).transpose()?;
    Ok((values, point))
}

pub(super) fn validate(node: &Ast, options: IndicatorOptions, point: &Checkpoint) -> bool {
    let Some(mut current) = window_node(node.node()) else { return false; };
    let Some(count) = depth(current, options) else { return false; };
    if count != point.stage_history().len() + 1
        || point.raw_rows > crate::lookback::lookback(node).max(1)
    {
        return false;
    }
    for stage in point.stage_history().iter().rev() {
        let cmd = super::as_command(current).expect("validated window stage plan");
        if stage.positions.len() > cmd.args.spec.lookback_of(&cmd.args.values)
            || crate::operands::require_numeric(&stage.input).is_err()
            || !uses_observations(&cmd, options) && !contiguous(&stage.positions, point.at + 1)
        {
            return false;
        }
        current = next_stage(current).expect("validated nested window stage");
    }
    let leaf = super::as_command(current).expect("validated leaf window");
    uses_observations(&leaf, options) || point.observation_positions()
        .is_none_or(|rows| contiguous(rows, point.at + 1))
}

fn contiguous(rows: &[usize], end: usize) -> bool {
    rows.iter().copied().eq(end - rows.len()..end)
}

/// Bounds for derived checkpoint inputs, from the consuming stage to its source.
#[doc(hidden)]
pub fn checkpoint_stage_lookbacks(
    node: &Ast, options: IndicatorOptions,
) -> impl Iterator<Item = usize> + '_ {
    let root = window_node(node.node());
    let stages = root.and_then(|root| depth(root, options)).unwrap_or(1) - 1;
    std::iter::successors(root, |node| next_stage(node)).take(stages).map(|stage| {
        let cmd = super::as_command(stage).expect("validated window command");
        cmd.args.spec.lookback_of(&cmd.args.values)
    })
}
