//! Incremental directive resume support for cached computed columns.

use volas_core::budget::{try_alloc_exact_vec, MemoryBudget};
use volas_core::{Buffer, Column, DType, Result, Scalar, Validity};

use crate::spec::CommandSpec;
use crate::types::{ArgValue, Bound, BoundNode, Command};

/// A bound command: canonical name / sub, typed arguments, `@` series, its line's spec.
#[derive(Clone, Copy)]
pub(crate) struct BoundCommand<'a> {
    pub(crate) name: &'a str,
    pub(crate) sub: Option<&'a str>,
    pub(crate) args: &'a [ArgValue],
    pub(crate) series: &'a [BoundNode],
    pub(crate) spec: &'a CommandSpec,
}

mod chain;
pub(crate) mod history;
pub(crate) mod plan;
pub(crate) mod recurrence;
pub(crate) mod states;

pub(crate) use recurrence::typed_values;

/// The bound command `cmd` as the execution and recurrence arms read it.
pub(crate) fn bound(cmd: &Command<Bound>) -> BoundCommand<'_> {
    BoundCommand {
        name: &cmd.name,
        sub: cmd.sub.as_deref(),
        args: &cmd.args.values,
        series: &cmd.series,
        spec: &cmd.args.spec,
    }
}

fn unit_column_from_value<T: volas_core::Element>(
    value: T,
    valid: bool,
    budget: &MemoryBudget,
    column: impl FnOnce(Buffer<T>, Validity) -> Result<Column>,
) -> Result<Column> {
    let mut res = budget.try_reserve(0, "unit scalar column")?;
    let mut vec = try_alloc_exact_vec::<T>(1, &mut res, "unit scalar column")?;
    vec.push(value);
    let bytes = (vec.capacity() as u128)
        .saturating_mul(std::mem::size_of::<T>() as u128)
        .min(u64::MAX as u128) as u64;
    let carved = res.carve_retained(bytes, "unit scalar column")?;
    let buf = Buffer::try_from_vec_with_reservation(vec, carved)?;
    let validity = if valid {
        Validity::dense()
    } else {
        Validity::missing_prefix(1, 1)
    };
    column(buf, validity)
}

/// Build a single-row [`Column`] preserving the exact [`DType`] of `scalar`
/// (including `F32` and `I32`, without silent widening to `F64`).
pub(crate) fn scalar_to_unit_column(scalar: Scalar, budget: &MemoryBudget) -> Result<Column> {
    match scalar {
        Scalar::F64(v) => unit_column_from_value(v, true, budget, Column::from_f64_buffer),
        Scalar::F32(v) => unit_column_from_value(v, true, budget, Column::from_f32_buffer),
        Scalar::I64(v) => unit_column_from_value(v, true, budget, Column::from_i64_buffer),
        Scalar::I32(v) => unit_column_from_value(v, true, budget, Column::from_i32_buffer),
        Scalar::Bool(v) => unit_column_from_value(v, true, budget, Column::from_bool_buffer),
        Scalar::NA(DType::Bool) => {
            unit_column_from_value(false, false, budget, Column::from_bool_buffer)
        }
        Scalar::NA(DType::I64) => {
            unit_column_from_value(0i64, false, budget, Column::from_i64_buffer)
        }
        Scalar::NA(DType::I32) => {
            unit_column_from_value(0i32, false, budget, Column::from_i32_buffer)
        }
        Scalar::NA(DType::F32) => {
            unit_column_from_value(0.0f32, false, budget, Column::from_f32_buffer)
        }
        Scalar::NA(_) => unit_column_from_value(0.0f64, false, budget, Column::from_f64_buffer),
    }
}
