//! Scalar evaluation of a plan's stateless remainder. Slot references read the freshly
//! stepped node rings; numeric comparisons preserve integer precision.
use volas_core::{DataFrame, Result, Scalar};
use crate::element::{self, Value};
use crate::types::{BoundNode, Node, Number, Op};

fn column(df: &DataFrame, name: &str, row: usize) -> Option<Scalar> {
    df.column(name).ok()?.numeric_scalar_at(row).ok()
}

pub(super) fn evaluate(
    df: &DataFrame, origin: usize, node: &BoundNode, row: usize,
    slots: &impl Fn(usize, usize) -> Option<Option<f64>>,
) -> Result<Option<Value>> {
    let eval = |n, r| evaluate(df, origin, n, r, slots);
    let at_row = |error| super::recurrence::row_error(error, origin + row);
    Ok(Some(match node {
        Node::Scalar(Number::Int(i)) => Value::Int(*i),
        Node::Scalar(Number::Float(f)) => Value::Float(*f),
        Node::Data(n) | Node::Name(n) => Value::from_scalar(continued!(column(df, n, row))),
        Node::Unary { op, operand } => {
            let v = continued!(eval(operand, row)?);
            element::unary(*op, v).map_err(at_row)?
        }
        Node::Binary { left, op, right } => {
            let a = continued!(eval(left, row)?);
            let b = continued!(eval(right, row)?);
            let previous = if matches!(op, Op::Cross | Op::CrossUp | Op::CrossDown) && row > 0 {
                Some((continued!(eval(left, row - 1)?), continued!(eval(right, row - 1)?)))
            } else { None };
            element::binary(*op, a, b, previous).map_err(at_row)?
        }
        // Pure window commands without a continuation still use their published full
        // evaluator on a bounded window. Their stateful operands are handled by the plan.
        Node::Command(cmd) => {
            let slot = continued!(cmd.args.slot);
            let value = continued!(slots(slot, row));
            if cmd.args.spec.output_dtype() == volas_core::DType::Bool {
                Value::Bool(value.map(volas_compute::resume::decode_bool_word))
            } else {
                value.map_or(Value::NA, Value::Float)
            }
        }
    }))
}

/// The shared allocation-free operand reader for Own and Chain plans.
pub(super) fn operand(
    df: &DataFrame, origin: usize, cmd: &crate::types::Command<crate::types::Bound>,
    slot: usize, default: &str, row: usize, slots: &impl Fn(usize, usize) -> Option<Option<f64>>,
) -> Result<Option<Scalar>> {
    match crate::exec::operand(&cmd.series, slot) {
        Some(Node::Data(name) | Node::Name(name)) if df.has_column(name) => Ok(column(df, name, row)),
        Some(n) => evaluate(df, origin, n, row, slots).map(|value| value.map(Value::scalar)),
        None => Ok(column(df, default, row)),
    }
}
