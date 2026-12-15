//! Capture and replay the input frontier of each finite window in a raw checkpoint.
//!
//! Each stage owns its last participating inputs (or its physical suffix for a
//! position clock). Only the new rows of a stage go to its consumer. In particular,
//! omitted outputs of one stage cannot reset or advance another stage's window.

use std::borrow::Cow;

use volas_compute::resume::{IndicatorCodec, IndicatorKernel, RetentionPolicy};
use volas_compute::IndicatorOptions;
use volas_core::{Column, DataFrame, Lifetime, MaterializationPlan, Result, SharingMode, VolasError};

use crate::exec::operands::Operands;
use crate::live::{Checkpoint, ObservationGeneration, StageHistory};
use crate::operands::Frame;
use crate::spec::History;
use crate::types::{Ast, Bound, BoundNode, Command, Node};

use super::history::{all_columns, slice_column, source_binding};
use super::window_context::{CommandParticipation, copy_input_name, kernel_uses_observations, squeeze_observation_period, uses_observations};

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, PartialEq, Eq)]
enum StageKind {
    Window,
    Typed,
    Covered,
}

fn stage_kind(cmd: &Command<Bound>, options: IndicatorOptions) -> Option<StageKind> {
    let spec = &cmd.args.spec;
    let args = &cmd.args.values;
    if spec.bounded_window(args)
        || (spec.history(args) == History::Window
            && (!uses_observations(cmd, options)
                || crate::exec::special::window_request(&cmd.name, args, options).is_some()))
    {
        return Some(StageKind::Window);
    }
    typed_codec(cmd, options).map(|codec| match codec.retention_policy() {
        RetentionPolicy::Fixed => StageKind::Typed,
        RetentionPolicy::CoveredPrefix => StageKind::Covered,
    })
}

fn typed_codec(cmd: &Command<Bound>, options: IndicatorOptions) -> Option<IndicatorCodec> {
    super::recurrence::typed_codec(&super::bound(cmd), options).ok().flatten()
        .map(|(codec, _)| codec)
}

/// Walk command occurrences in source order, with every operand before its
/// consumer. A window stores one input per read slot with shared participation
/// coordinates. A typed stage stores a kernel cursor and its bounded activity.
fn visit_windows<'a>(
    node: &'a BoundNode,
    options: IndicatorOptions,
    visit: &mut impl FnMut(&'a BoundNode, Cow<'a, Command<Bound>>, StageKind) -> bool,
) -> bool {
    match node {
        Node::Unary { operand, .. } => visit_windows(operand, options, visit),
        Node::Binary { left, op, right } => {
            op.lookback() == 0
                && visit_windows(left, options, visit)
                && visit_windows(right, options, visit)
        }
        _ => super::as_command(node).is_none_or(|cmd| {
            let Some(kind) = stage_kind(&cmd, options) else { return false; };
            let spec = &cmd.args.spec;
            !spec.read_slots_range().is_empty()
                && spec.read_slots_range().all(|slot| {
                    let input = match node {
                        Node::Command(source) => crate::exec::operand(&source.series, slot),
                        _ => None,
                    };
                    input.is_none_or(|input| visit_windows(input, options, visit))
                })
                && visit(node, cmd, kind)
        }),
    }
}

pub(super) fn can_trim(node: &Ast) -> bool {
    let history = crate::lookback::history(node);
    history == History::Window || (history == History::Accumulating
        && super::as_command(node.node()).is_some_and(|cmd| cmd.args.spec.has_bounded_batch()))
}

fn stage_count(node: &Ast, options: IndicatorOptions) -> Option<usize> {
    let mut count = 0;
    let mut typed = false;
    visit_windows(node.node(), options, &mut |_, _, kind| {
        count += 1;
        typed |= kind != StageKind::Window;
        true
    }).then_some(count).filter(|count| {
        if typed {
            *count > 1 && !super::states::can_carry(node, options)
        } else {
            *count > 1 || *count == 1 && can_trim(node)
        }
    })
}

pub(crate) fn supported(node: &Ast, options: IndicatorOptions) -> bool {
    stage_count(node, options).is_some()
}

/// A dormant recursive MAVP lane may need the entire participating price prefix.
pub(super) fn has_dormant_recursive_mavp(node: &Ast, options: IndicatorOptions) -> bool {
    fn contains(node: &BoundNode) -> bool {
        match node {
            Node::Unary { operand, .. } => contains(operand),
            Node::Binary { left, right, .. } => contains(left) || contains(right),
            _ => super::as_command(node).is_some_and(|cmd| {
                matches!(super::recurrence::kernel(&super::bound(&cmd)),
                    Ok(Some(IndicatorKernel::Mavp { min_period, max_period, matype }))
                        if min_period < max_period && !matype.is_finite())
                    || cmd.series.iter().any(contains)
            }),
        }
    }
    !super::states::can_carry(node, options) && contains(node.node())
}

type Stage<'a> = (&'a BoundNode, Cow<'a, Command<Bound>>, StageKind);

fn commands<'a>(frame: Frame<'_>, node: &'a Ast) -> Result<Vec<Stage<'a>>> {
    let count = stage_count(node, frame.options()).ok_or_else(invalid_history)?;
    let mut commands = frame.alloc(count, "checkpoint stage plan", 0)?;
    visit_windows(node.node(), frame.options(), &mut |stage, cmd, kind| {
        commands.push((stage, cmd, kind));
        true
    });
    Ok(commands)
}

fn invalid_history() -> VolasError {
    VolasError::Value("invalid checkpoint window history".into())
}

fn window_row_limit(cmd: &Command<Bound>, options: IndicatorOptions, closes: usize) -> usize {
    squeeze_observation_period(cmd, options).map_or(closes, |period| {
        volas_compute::resume::SqueezeObservations::frontier_limit(period, closes)
    })
}

pub(super) fn leaf_row_limit(node: &Ast, options: IndicatorOptions) -> usize {
    let closes = crate::lookback::lookback(node).max(1);
    let mut limit = closes;
    visit_windows(node.node(), options, &mut |_, cmd, kind| {
        if kind == StageKind::Window {
            limit = window_row_limit(&cmd, options, closes);
        }
        false
    });
    limit
}

fn select(
    frame: Frame<'_>, cmd: &Command<Bound>, inputs: &[&Column], end: usize, count: usize,
) -> Result<Vec<usize>> {
    let count = count.min(end);
    let limit = window_row_limit(cmd, frame.options(), count).min(end);
    let mut rows = frame.alloc(limit, "checkpoint stage coordinates", 0)?;
    if let (Some(period), &[high, low, close]) = (squeeze_observation_period(cmd, frame.options()), inputs) {
        let observations = volas_compute::resume::SqueezeObservations::new([high, low, close], period);
        observations.frontier(0..end, count, |row| rows.push(row));
        rows.reverse();
        return Ok(rows);
    }
    let kernel = super::recurrence::kernel(&super::bound(cmd))?;
    if !kernel_uses_observations(kernel.as_ref(), cmd, frame.options()) {
        rows.extend(end - count..end);
    } else if count > 0 {
        let participation = CommandParticipation::new(cmd, kernel.as_ref(), frame.options());
        let mut budget = frame.with_resident(rows.capacity() as u128 * size_of::<usize>() as u128).sub_budget(end)?;
        for row in (0..end).rev() {
            let next = participation.earliest(inputs, row..row + 1, 1, &mut budget)?;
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

fn inputs_in<'a>(
    ops: &'a Operands<'_>,
    cmd: &Command<Bound>,
) -> Result<([Option<Cow<'a, Column>>; crate::operands::SLOTS], u128)> {
    let mut inputs = [const { None }; crate::operands::SLOTS];
    let mut bytes = 0;
    for (index, slot) in cmd.args.spec.read_slots_range().enumerate() {
        let input = ops.column_in(slot, cmd.args.spec.series[slot], bytes)?;
        bytes += crate::exec::special::owned_bytes(&input);
        inputs[index] = Some(input);
    }
    Ok((inputs, bytes))
}

fn stage_inputs(
    frame: Frame<'_>,
    cmd: &Command<Bound>,
    inputs: &[&Column],
    end: usize,
    absolute: impl Fn(usize) -> usize,
    stages: &mut Vec<StageHistory>,
) -> Result<u128> {
    let count = cmd.args.spec.lookback_of(&cmd.args.values);
    let positions = select(frame, cmd, inputs, end, count)?;
    let mut resident = positions.capacity() as u128 * size_of::<usize>() as u128;
    let scratch = resident;
    for input in inputs {
        let active = frame.with_resident(resident);
        let mut absolute_rows = active.alloc(positions.len(), "checkpoint stage positions", 0)?;
        absolute_rows.extend(positions.iter().copied().map(&absolute));
        let input = gather(
            active.with_resident(absolute_rows.capacity() as u128 * size_of::<usize>() as u128),
            input, &positions,
        )?;
        let stage = StageHistory::Input { positions: absolute_rows, column: input };
        resident += stage.allocated_bytes();
        stages.push(stage);
    }
    Ok(resident - scratch)
}

fn typed_history(frame: Frame<'_>, words: Vec<f64>) -> Result<StageHistory> {
    let layout = volas_core::BufferKind::FixedColumn {
        dtype: volas_core::DType::F64,
        rows: words.len(),
        spare: words.capacity() - words.len(),
        validity: volas_core::ValiditySpec::None,
    };
    frame.storage().check(words.len(), layout.bytes() + layout.vec_column_owner_bytes().expect("typed words"))?;
    Ok(StageHistory::State(Column::f64(words)))
}

fn record_width(kind: StageKind, first: bool, cmd: &Command<Bound>) -> usize {
    match kind {
        StageKind::Typed | StageKind::Covered => 1,
        StageKind::Window if first => 0,
        StageKind::Window => cmd.args.spec.read_slots_range().len(),
    }
}

pub(super) fn seal(frame: Frame<'_>, node: &Ast, end: usize) -> Result<Checkpoint> {
    let commands = commands(frame, node)?;
    let frame = frame.with_resident(commands.capacity() as u128 * size_of::<Stage<'_>>() as u128);
    let count = commands.iter().enumerate().map(|(i, (_, cmd, kind))| record_width(*kind, i == 0, cmd)).sum();
    let mut stages = frame.alloc(count, "checkpoint window stages", 0)?;
    let mut resident = stages.capacity() as u128 * size_of::<StageHistory>() as u128;
    for (index, (_, cmd, kind)) in commands.iter().enumerate() {
        let active = frame.with_resident(resident);
        let ops = Operands::rows(active, &cmd.series, 0, end);
        if *kind != StageKind::Window {
            let bound = super::bound(cmd);
            let words = if *kind == StageKind::Covered {
                let codec = typed_codec(cmd, frame.options()).ok_or_else(invalid_history)?;
                super::mavp::capture_record(&ops, &bound, &codec, Some(node))?
            } else {
                super::recurrence::typed_capture(&ops, &bound)?.ok_or_else(invalid_history)?
            };
            let history = typed_history(active, words)?;
            resident += history.allocated_bytes();
            stages.push(history);
            continue;
        }
        if index == 0 { continue; }
        let (inputs, bytes) = inputs_in(&ops, cmd)?;
        let mut stored = [inputs[0].as_deref().expect("window input"); crate::operands::SLOTS];
        for (dst, source) in stored.iter_mut().zip(inputs.iter().flatten()) {
            *dst = source.as_ref();
        }
        resident += stage_inputs(
            active.with_resident(bytes), cmd, &stored[..cmd.args.spec.read_slots_range().len()],
            end, |row| frame.origin() + row, &mut stages,
        )?;
    }
    seal_leaf(frame, node, &commands[0], end, |row| frame.origin() + row, (frame.origin(), stages, resident))
}

fn seal_leaf(
    frame: Frame<'_>, node: &Ast, (_, cmd, kind): &Stage<'_>, end: usize, absolute: impl Fn(usize) -> usize,
    (since, stages, stage_bytes): (usize, Vec<StageHistory>, u128),
) -> Result<Checkpoint> {
    // The source row image keeps the composed warm-up allowance. Each derived
    // input has its own, smaller frontier and never relies on that allowance.
    let count = crate::lookback::lookback(node).max(1);
    let frame = frame.with_resident(stage_bytes);
    let mut selected = if *kind != StageKind::Window {
        // The leaf's cursor contains its actual history. The raw row image
        // supplies the schema and the absolute endpoint for the record.
        frame.repeat(end - 1, 1, "checkpoint endpoint", 0)?
    } else {
        let ops = Operands::rows(frame, &cmd.series, 0, end);
        let slots = cmd.args.spec.read_slots_range();
        let (inputs, operand_bytes) = inputs_in(&ops, cmd)?;
        let first = inputs[0].as_deref().expect("observation window reads an input");
        let mut columns = [first; crate::operands::SLOTS];
        for (dst, src) in columns.iter_mut().zip(inputs.iter().flatten()) { *dst = src.as_ref(); }
        select(frame.with_resident(operand_bytes), cmd, &columns[..slots.len()], end, count)?
    };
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
    let packed = !stages.is_empty()
        || !contiguous(&selected, binding.covered.end)
        || !super::history::raw_checkpoint_extent_is_valid(node, frame.options(), selected.len(), false);
    if !super::history::raw_checkpoint_extent_is_valid(node, frame.options(), selected.len(), packed) {
        return Err(invalid_history());
    }
    if packed {
        let mut generations = Vec::<ObservationGeneration>::new();
        for (slot, row) in Checkpoint::observation_coordinates(&selected, stages.iter().map(StageHistory::positions)).enumerate() {
            let token = match frame.proof() {
                Some(proof) => proof.source_generation_at(row).ok_or_else(invalid_history)?,
                None => binding.source,
            };
            if let Some(run) = generations.last_mut().filter(|run| run.token == token) {
                run.end = slot + 1;
            } else {
                frame.reserve(&mut generations, 1, "checkpoint source generations", resident)?;
                generations.push(ObservationGeneration { end: slot + 1, token });
            }
        }
        let mut budget = frame.with_resident(resident + generations.capacity() as u128
            * size_of::<ObservationGeneration>() as u128).sub_budget(selected.len())?;
        Checkpoint::with_window_history_in(binding, raw, selected, stages, generations, &mut budget)
    } else {
        Checkpoint::with_raw_in(binding, raw, &mut budget)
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

fn substitution_bytes(node: &BoundNode, cached: &[&BoundNode]) -> u128 {
    let slot = cached.iter().any(|&stage| std::ptr::eq(stage, node));
    let command = |cmd: &Command<Bound>| {
        let series = if slot { &[] } else { cmd.series.as_slice() };
        cmd.name.len() as u128
            + cmd.sub.as_ref().map_or(0, |sub| sub.len() as u128)
            + cmd.args.bare.as_ref().map_or(0, |name| name.len() as u128)
            + size_of_val(cmd.args.values.as_ref()) as u128
            + if matches!(&cmd.args.spec.args, Cow::Owned(_)) {
                size_of_val(cmd.args.spec.args.as_ref()) as u128
            } else {
                0
            }
            + size_of_val(series) as u128
            + series.iter().map(|node| substitution_bytes(node, cached)).sum::<u128>()
    };
    match node {
        Node::Data(name) | Node::Name(name) if !slot => name.len() as u128,
        Node::Name(_) => super::as_command(node).map_or(0, |cmd| command(&cmd)),
        Node::Command(cmd) => command(cmd),
        Node::Binary { left, right, .. } => 2 * size_of::<BoundNode>() as u128
            + substitution_bytes(left, cached) + substitution_bytes(right, cached),
        Node::Unary { operand, .. } => size_of::<BoundNode>() as u128 + substitution_bytes(operand, cached),
        Node::Scalar(_) | Node::Data(_) => 0,
    }
}

/// `frame` joins the first stage's raw inputs and the new physical rows.
pub(super) fn replay(
    frame: Frame<'_>, node: &Ast, point: &Checkpoint, seal_end: Option<usize>,
) -> Result<(Column, Option<Checkpoint>)> {
    let commands = commands(frame, node)?;
    let frame = frame.with_resident(commands.capacity() as u128 * size_of::<Stage<'_>>() as u128);
    if commands.iter().any(|(_, cmd, _)| cmd.args.spec.emits_position()) {
        frame.check_computed_positions()?;
    }
    let held = point.raw_rows;
    let mut values = frame.alloc(commands.len(), "checkpoint output slots", 0)?;
    let mut done = frame.alloc(
        commands.len(), "checkpoint stage identities",
        values.capacity() as u128 * size_of::<Column>() as u128,
    )?;
    let next = point.binding().covered.end;
    let held_values = values.capacity() as u128 * size_of::<Column>() as u128
        + done.capacity() as u128 * size_of::<&BoundNode>() as u128;
    let checkpoint_frame = frame;
    let frame = frame.with_resident(held_values);
    let (data, data_bytes) = frame.slice_data_for_execution(held, frame.height(), &frame.storage(), 0)?;
    let frame = frame.with_resident(data_bytes);
    let mut stages = frame.alloc(
        if seal_end.is_some() { point.stage_history().len() } else { 0 },
        "checkpoint window stages", 0,
    )?;
    let mut resident = stages.capacity() as u128 * size_of::<StageHistory>() as u128;
    let mut prior = point.stage_history();
    for (index, (stage, cmd, kind)) in commands.iter().enumerate() {
        let slots = cmd.args.spec.read_slots_range();
        let (saved, remaining) = prior.split_at(record_width(*kind, index == 0, cmd));
        prior = remaining;
        let active = frame.with_resident(resident);
        if *kind == StageKind::Window && index == 0 {
            let batch = crate::exec::execute_inputs(&Operands::new(active, &cmd.series), &super::bound(cmd))?;
            let first = tail(active.with_resident(batch.allocated_bytes()), cmd, &batch, held, |row| position(point, row))?;
            resident += first.allocated_bytes();
            values.push(first);
            done.push(*stage);
            continue;
        }
        let clones = cmd.series.iter().map(|input| substitution_bytes(input, &done)).sum::<u128>();
        let mut series = active.alloc(cmd.series.len(), "checkpoint operand plan", clones)?;
        series.extend(cmd.series.iter().map(|input| crate::bind::substitute_slots(input, &done)));
        let active = active.with_resident(clones + series.capacity() as u128 * size_of::<BoundNode>() as u128);
        let input_frame = Frame::with_slots(&data, &values, active.storage_ref())
            .inherit_storage(active).with_origin(next);
        let ops = Operands::new(input_frame, &series);
        if *kind != StageKind::Window {
            let codec = typed_codec(cmd, frame.options()).ok_or_else(invalid_history)?;
            let StageHistory::State(words) = &saved[0] else { return Err(invalid_history()); };
            let words = words.as_f64().ok_or_else(invalid_history)?;
            let mut bound = super::bound(cmd);
            bound.series = &series;
            let mark = seal_end.map(|end| end - held);
            let (output, words) = if *kind == StageKind::Covered {
                let words = super::state::typed_words(words).ok_or_else(invalid_history)?;
                let mut stage = super::mavp::Continuation::restore(
                    input_frame, &bound, &codec, words, &ops, next + ops.len(),
                )?.ok_or_else(invalid_history)?;
                stage.replay_packed_stage(node, ops.len(), mark)?
            } else {
                super::recurrence::replay_window_stage(&ops, &bound, &codec, words, mark)?
            };
            if let Some(words) = words {
                let stage = typed_history(active.with_resident(output.allocated_bytes()), words)?;
                resident += stage.allocated_bytes();
                stages.push(stage);
            }
            resident += output.allocated_bytes();
            values.push(output);
            done.push(*stage);
            continue;
        }
        let prefix = saved[0].positions().len();
        let (inputs, operand_bytes) = inputs_in(&ops, cmd)?;
        let active = active.with_resident(operand_bytes);
        let names = ["a", "b", "c", "d", "e", "f", "g", "h"];
        let mut cols = active.alloc(saved.len(), "checkpoint input columns", 0)?;
        let arity = cmd.args.spec.series.len();
        let schema_bytes = saved.len() as u128 * (size_of::<String>() + 1) as u128
            + arity as u128 * (size_of::<BoundNode>() + 1) as u128
            + cols.capacity() as u128 * size_of::<Column>() as u128
            + volas_core::materialization::hashmap_table_bytes::<String, usize>(saved.len());
        active.storage().check(prefix + data.height(), schema_bytes)?;
        let mut input_bytes = schema_bytes;
        for (history, new) in saved.iter().zip(inputs.iter().flatten()) {
            let col = history.input().clone().join_lossless_in(new, &active.with_resident(input_bytes).storage(), 0)?;
            input_bytes += col.allocated_bytes();
            cols.push(col);
        }
        let active = active.with_resident(input_bytes);
        let absolute = |row: usize| saved[0].positions().get(row).copied().unwrap_or_else(|| next + (row - prefix));
        let mut added = 0;
        if let Some(end) = seal_end {
            let mut refs = [&cols[0]; crate::operands::SLOTS];
            for (dst, source) in refs.iter_mut().zip(&cols) {
                *dst = source;
            }
            added = stage_inputs(active, cmd, &refs[..cols.len()], prefix + end - held, absolute, &mut stages)?;
        }
        let joined = DataFrame::from_columns(
            names[..saved.len()].iter().map(|name| (*name).into()).collect(),
            cols,
            prefix + data.height(),
        )?;
        // Dispatch still takes the full declaration. Unread slots borrow an
        // existing input of the correct length and numeric type.
        let mut source = volas_core::reserve_rows(arity, "checkpoint dispatch operands")?;
        for slot in 0..arity {
            let column = if slots.contains(&slot) { slot - slots.start } else { 0 };
            source.push(Node::Data(names[column].into()));
        }
        let stage_frame = Frame::new(&joined, active.storage_ref())
            .inherit_storage(active).with_resident(added).with_origin(next - prefix);
        let result = crate::exec::execute_inputs(&Operands::new(stage_frame, &source), &super::bound(cmd))?;
        let output = tail(stage_frame.with_resident(result.allocated_bytes()), cmd, &result, prefix, absolute)?;
        resident += added + output.allocated_bytes();
        values.push(output);
        done.push(*stage);
    }
    let clones = substitution_bytes(node.node(), &done);
    frame.storage().check(data.height(), resident + clones)?;
    let source = crate::bind::substitute_slots(node.node(), &done);
    let input = Frame::with_slots(&data, &values, frame.storage_ref())
        .inherit_storage(frame).with_resident(resident + clones).with_origin(next);
    let output = crate::exec::evaluate_node(input, &source)?;
    drop((source, values, done, data));
    let stage_bytes = stages.capacity() as u128 * size_of::<StageHistory>() as u128
        + stages.iter().map(StageHistory::allocated_bytes).sum::<u128>();
    let point = seal_end.map(|end| {
        seal_leaf(
            checkpoint_frame.with_resident(output.allocated_bytes()), node, &commands[0], end,
            |row| position(point, row), (point.binding().history_start, stages, stage_bytes),
        )
    }).transpose()?;
    Ok((output, point))
}

pub(super) fn validate(node: &Ast, options: IndicatorOptions, point: &Checkpoint) -> bool {
    let mut first = true;
    let mut stages = point.stage_history();
    let end = point.binding().covered.end;
    visit_windows(node.node(), options, &mut |_, cmd, kind| {
        let first = std::mem::replace(&mut first, false);
        if kind != StageKind::Window {
            let Some((saved, rest)) = stages.split_first() else { return false; };
            stages = rest;
            let StageHistory::State(column) = saved else { return false; };
            if column.null_count() != 0 {
                return false;
            }
            if first && point.observation_positions() != Some(&[end - 1][..]) {
                return false;
            }
            let Some(words) = column.as_f64() else { return false; };
            if kind == StageKind::Covered {
                return covered_stage(node, &cmd, options).is_some_and(|layout| {
                    layout.accepts(point.binding().covered.clone(), words.len(), |i| words[i])
                });
            }
            let Some(words) = super::state::typed_words(words) else { return false; };
            return typed_codec(&cmd, options).is_some_and(|codec| {
                codec.inspect_words(words.len(), |i| words[i]).is_ok_and(|cursor| {
                    cursor.history_start == point.binding().history_start && cursor.next_row == end
                })
            });
        }
        let observes = uses_observations(&cmd, options);
        if first {
            let limit = crate::lookback::lookback(node).max(1).min(point.binding().covered.len());
            return observes || point.observation_positions()
                .is_some_and(|rows| rows.len() == limit && contiguous(rows, end));
        }
        let width = cmd.args.spec.read_slots_range().len();
        if stages.len() < width {
            return false;
        }
        let (inputs, rest) = stages.split_at(width);
        stages = rest;
        let rows = inputs[0].positions();
        let limit = window_row_limit(&cmd, options, cmd.args.spec.lookback_of(&cmd.args.values))
            .min(point.binding().covered.len());
        let valid_positions = if observes {
            rows.len() <= limit
        } else {
            rows.len() == limit && contiguous(rows, end)
        };
        valid_positions && inputs.iter().all(|stage| {
            matches!(stage, StageHistory::Input { positions, column }
                if positions.as_slice() == rows && column.len() == rows.len()
                    && crate::operands::require_numeric(column).is_ok())
        })
    }) && stages.is_empty()
}

fn contiguous(rows: &[usize], end: usize) -> bool {
    end.checked_sub(rows.len()).is_some_and(|start| rows.iter().copied().eq(start..end))
}

/// Storage required by one entry of the checkpoint's stage directory.
#[doc(hidden)]
pub enum CheckpointStageLayout {
    Window(usize),
    State(usize),
    Covered(CoveredCheckpointStage),
}

/// Binding and price limit of a self-contained covered MAVP stage.
pub struct CoveredCheckpointStage {
    min_period: usize,
    max_period: usize,
    matype: volas_compute::resume::MaKind,
    options: IndicatorOptions,
    max_prices: usize,
}

impl CoveredCheckpointStage {
    /// Inspect the exact variable-width record without allocating its activity.
    pub fn accepts(&self, covered: std::ops::Range<usize>, len: usize, word_at: impl Fn(usize) -> f64) -> bool {
        if len == 0 || word_at(0) != super::state::TYPED_NODE {
            return false;
        }
        let kernel = IndicatorKernel::Mavp {
            min_period: self.min_period, max_period: self.max_period, matype: self.matype,
        };
        IndicatorCodec::new(kernel, self.options).is_ok_and(|codec| {
            codec.inspect_packed_mavp(len - 1, |i| word_at(i + 1), self.max_prices)
                .is_ok_and(|cursor| cursor.history_start == covered.start && cursor.next_row == covered.end)
        })
    }
}

fn covered_stage(node: &Ast, cmd: &Command<Bound>, options: IndicatorOptions) -> Option<CoveredCheckpointStage> {
    let IndicatorKernel::Mavp { min_period, max_period, matype } =
        super::recurrence::kernel(&super::bound(cmd)).ok().flatten()?
    else { return None; };
    Some(CoveredCheckpointStage {
        min_period, max_period, matype,
        options,
        max_prices: super::mavp::packed_price_limit(node),
    })
}

/// Bounds for stage records in the same order used by capture and replay.
#[doc(hidden)]
pub fn checkpoint_stage_lookbacks<E>(
    node: &Ast, options: IndicatorOptions, covered: usize,
    mut entry: impl FnMut(CheckpointStageLayout) -> std::result::Result<(), E>,
) -> std::result::Result<(), E> {
    let mut first = true;
    let mut result = Ok(());
    if supported(node, options) {
        visit_windows(node.node(), options, &mut |_, cmd, kind| {
            let count = record_width(kind, std::mem::take(&mut first), &cmd);
            result = match kind {
                StageKind::Window => {
                    let limit = window_row_limit(&cmd, options, cmd.args.spec.lookback_of(&cmd.args.values)).min(covered);
                    (0..count).try_for_each(|_| entry(CheckpointStageLayout::Window(limit)))
                }
                StageKind::Typed => {
                    let width = typed_codec(&cmd, options)
                        .and_then(|codec| codec.state_words_for_prefix(covered).ok())
                        .and_then(|width| width.checked_add(1)).unwrap_or(0);
                    entry(CheckpointStageLayout::State(width))
                }
                StageKind::Covered => entry(CheckpointStageLayout::Covered(
                    covered_stage(node, &cmd, options).expect("classified covered stage"),
                )),
            };
            result.is_ok()
        });
    }
    result
}
