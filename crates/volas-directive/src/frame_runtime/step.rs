//! Zero-allocation in-place single-row scalar stepping for carried directives.

use volas_compute::resume::StepOutcome;
use volas_core::budget::{MemoryBudget, MemoryReservation};
use volas_core::{Column, DType, Scalar};

use crate::element::{binary, unary, Value};
use crate::exec::ExecResult;
use crate::live::coords::AbsRow;
use crate::live::state_buffer::CarriedState;
use crate::operands::Frame;
use crate::types::{Ast, Bound, BoundNode, Command, Continuation, Node, Number};

/// Evaluate a single-row scalar step in place without allocating intermediate columns
/// for single commands or zero-lookback chains.
pub(crate) fn step_scalar_in_place(
    frame: Frame<'_>,
    node: &Ast,
    cached_codec: Option<&crate::live::CachedCodec>,
    state: &mut CarriedState,
    row: AbsRow,
    budget: &MemoryBudget,
) -> ExecResult<Option<Scalar>> {
    let row = row.as_usize();
    let Some(rel_row) = row.checked_sub(frame.origin()).filter(|&r| r < frame.height()) else {
        return Ok(None);
    };

    let mut res = budget.try_reserve(0, "in-place scalar step")?;
    let result = match (node.continuation(), state) {
        (Continuation::Own(cmd), CarriedState::Single(inner)) => {
            step_cmd_scalar(frame, cmd, cached_codec, inner, row, rel_row, &[], &mut res)?
        }
        (Continuation::Chain(plan), CarriedState::Chain(chain)) => {
            if crate::lookback::lookback_node(&plan.top) != 0
                || plan.nodes.len() > crate::operands::SLOTS
                || chain.stages.len() != plan.nodes.len()
            {
                None
            } else {
                let mut stage_scalars = [Scalar::NA(DType::F64); crate::operands::SLOTS];
                let mut stepped_all = true;
                for (idx, (stage_node, stage_state)) in plan
                    .nodes
                    .iter()
                    .zip(chain.stages.as_mut_slice().iter_mut())
                    .enumerate()
                {
                    let Continuation::Own(cmd) = stage_node.continuation() else {
                        stepped_all = false;
                        break;
                    };
                    let Some(s) = step_cmd_scalar(
                        frame,
                        cmd,
                        None,
                        &mut stage_state.state,
                        row,
                        rel_row,
                        &stage_scalars[..idx],
                        &mut res,
                    )?
                    else {
                        stepped_all = false;
                        break;
                    };
                    stage_scalars[idx] = s;
                }
                if stepped_all {
                    if let Some(top_val) = eval_node_scalar(
                        frame,
                        &plan.top,
                        rel_row,
                        &stage_scalars[..plan.nodes.len()],
                    )? {
                        // In-place stepping only runs when neither `plan.top` nor any stage input reads
                        // prior stage values (`lookback == 0`), so drop any stale tail without allocating.
                        for stage_state in chain.stages.as_mut_slice() {
                            if !stage_state.tail.is_empty() {
                                stage_state.tail = empty_tail_column(stage_state.tail.dtype());
                            }
                        }
                        chain.next_row = row + 1;
                        Some(top_val.scalar())
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
        }
        _ => None,
    };
    Ok(result)
}

fn eval_node_scalar(
    frame: Frame<'_>,
    node: &BoundNode,
    rel_row: usize,
    slots: &[Scalar],
) -> ExecResult<Option<Value>> {
    match node {
        Node::Scalar(Number::Int(v)) => Ok(Some(Value::Int(*v))),
        Node::Scalar(Number::Float(v)) => Ok(Some(Value::Float(*v))),
        Node::Data(name) => {
            let col = frame.data().column(name)?;
            Ok(Some(Value::from_scalar(col.numeric_scalar_at(rel_row)?)))
        }
        Node::Name(name) if frame.data().has_column(name) => {
            let col = frame.data().column(name)?;
            Ok(Some(Value::from_scalar(col.numeric_scalar_at(rel_row)?)))
        }
        Node::Command(cmd) => match cmd.args.slot {
            Some(slot) => Ok(slots.get(slot).copied().map(Value::from_scalar)),
            None => Ok(None),
        },
        Node::Unary { op, operand } => {
            let Some(v) = eval_node_scalar(frame, operand, rel_row, slots)? else {
                return Ok(None);
            };
            Ok(Some(unary(*op, v)?))
        }
        Node::Binary { left, op, right } => {
            if op.lookback() != 0 {
                return Ok(None);
            }
            let Some(l) = eval_node_scalar(frame, left, rel_row, slots)? else {
                return Ok(None);
            };
            let Some(r) = eval_node_scalar(frame, right, rel_row, slots)? else {
                return Ok(None);
            };
            Ok(Some(binary(*op, l, r, None)?))
        }
        _ => Ok(None),
    }
}

#[allow(clippy::too_many_arguments)]
fn step_cmd_scalar(
    frame: Frame<'_>,
    cmd: &Command<Bound>,
    cached_codec: Option<&crate::live::CachedCodec>,
    state: &mut volas_compute::resume::IndicatorState,
    row: usize,
    rel_row: usize,
    slots: &[Scalar],
    res: &mut MemoryReservation,
) -> ExecResult<Option<Scalar>> {
    let owned_codec;
    let (codec, clock) = match cached_codec {
        Some(cached) => (&cached.codec, cached.clock),
        None => {
            let Some((codec, clock)) = crate::exec_resume::recurrence::typed_codec(
                &crate::exec_resume::bound(cmd),
                frame.options(),
            )?
            else {
                return Ok(None);
            };
            owned_codec = codec;
            (&owned_codec, clock)
        }
    };
    let n_inputs = cmd.args.spec.series.len();
    if n_inputs > crate::operands::SLOTS {
        return Ok(None);
    }
    let mut scalars = [Scalar::NA(DType::F64); crate::operands::SLOTS];
    for (slot, scalar_slot) in scalars.iter_mut().enumerate().take(n_inputs) {
        let default = cmd.args.spec.series.get(slot).copied().unwrap_or("");
        let val = match crate::operands::operand(&cmd.series, slot) {
            Some(op_node) => match eval_node_scalar(frame, op_node, rel_row, slots)? {
                Some(v) => v.scalar(),
                None => return Ok(None),
            },
            None if !default.is_empty() => {
                let col = frame.data().column(default)?;
                col.numeric_scalar_at(rel_row)?
            }
            None => return Ok(None),
        };
        *scalar_slot = val;
    }
    let outcome = codec.advance_scalar_row(state, row, &scalars[..n_inputs], clock, res)?;
    match outcome {
        StepOutcome::Value(opt) => {
            let s = match codec.output_dtype() {
                DType::Bool => opt.map_or(Scalar::NA(DType::Bool), |w| Scalar::Bool(w != 0.0)),
                _ => opt.map_or(Scalar::NA(DType::F64), Scalar::F64),
            };
            Ok(Some(s))
        }
        _ => Ok(None),
    }
}

fn empty_tail_column(dtype: DType) -> Column {
    use std::sync::OnceLock;
    static EMPTY_F64: OnceLock<Column> = OnceLock::new();
    static EMPTY_F32: OnceLock<Column> = OnceLock::new();
    static EMPTY_I64: OnceLock<Column> = OnceLock::new();
    static EMPTY_I32: OnceLock<Column> = OnceLock::new();
    static EMPTY_BOOL: OnceLock<Column> = OnceLock::new();
    match dtype {
        DType::F64 => EMPTY_F64.get_or_init(|| Column::f64(Vec::new())).clone(),
        DType::F32 => EMPTY_F32.get_or_init(|| Column::f32(Vec::new())).clone(),
        DType::I64 => EMPTY_I64.get_or_init(|| Column::i64(Vec::new())).clone(),
        DType::I32 => EMPTY_I32.get_or_init(|| Column::i32(Vec::new())).clone(),
        DType::Bool => EMPTY_BOOL.get_or_init(|| Column::bool(Vec::new())).clone(),
        _ => Column::f64(Vec::new()),
    }
}
