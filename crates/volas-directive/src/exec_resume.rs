//! Incremental directive resume support for cached computed columns.

use volas_core::{Buffer, Column, DType, MemoryBudget, Result, Scalar, Validity};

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

/// Build a single-row [`Column`] preserving the exact [`DType`] of `scalar`
/// (including `F32` and `I32`, without silent widening to `F64`).
pub(crate) fn scalar_to_unit_column(scalar: Scalar, budget: &mut MemoryBudget) -> Result<Column> {
    let mut scope = budget.scope();
    let mut sink = scope.sink("unit scalar column");
    let col = match scalar {
        Scalar::F64(v) => {
            let mut vec = sink.vec(1)?;
            vec.try_push(v, &mut sink)?;
            Column::from_f64_buffer(Buffer::from_admitted(vec, &mut sink)?, Validity::dense())?
        }
        Scalar::F32(v) => {
            let mut vec = sink.vec(1)?;
            vec.try_push(v, &mut sink)?;
            Column::from_f32_buffer(Buffer::from_admitted(vec, &mut sink)?, Validity::dense())?
        }
        Scalar::I64(v) => {
            let mut vec = sink.vec(1)?;
            vec.try_push(v, &mut sink)?;
            Column::from_i64_buffer(Buffer::from_admitted(vec, &mut sink)?, Validity::dense())?
        }
        Scalar::I32(v) => {
            let mut vec = sink.vec(1)?;
            vec.try_push(v, &mut sink)?;
            Column::from_i32_buffer(Buffer::from_admitted(vec, &mut sink)?, Validity::dense())?
        }
        Scalar::Bool(v) => {
            let mut vec = sink.vec(1)?;
            vec.try_push(v, &mut sink)?;
            Column::from_bool_buffer(Buffer::from_admitted(vec, &mut sink)?, Validity::dense())?
        }
        Scalar::NA(DType::Bool) => {
            let mut vec = sink.vec(1)?;
            vec.try_push(false, &mut sink)?;
            let mut words = sink.vec(1)?;
            words.try_push(0u64, &mut sink)?;
            Column::from_bool_buffer(
                Buffer::from_admitted(vec, &mut sink)?,
                Validity::from_admitted_words(words, 1, &mut sink)?,
            )?
        }
        Scalar::NA(DType::I64) => {
            let mut vec = sink.vec(1)?;
            vec.try_push(0i64, &mut sink)?;
            let mut words = sink.vec(1)?;
            words.try_push(0u64, &mut sink)?;
            Column::from_i64_buffer(
                Buffer::from_admitted(vec, &mut sink)?,
                Validity::from_admitted_words(words, 1, &mut sink)?,
            )?
        }
        Scalar::NA(DType::I32) => {
            let mut vec = sink.vec(1)?;
            vec.try_push(0i32, &mut sink)?;
            let mut words = sink.vec(1)?;
            words.try_push(0u64, &mut sink)?;
            Column::from_i32_buffer(
                Buffer::from_admitted(vec, &mut sink)?,
                Validity::from_admitted_words(words, 1, &mut sink)?,
            )?
        }
        Scalar::NA(DType::F32) => {
            let mut vec = sink.vec(1)?;
            vec.try_push(0.0f32, &mut sink)?;
            let mut words = sink.vec(1)?;
            words.try_push(0u64, &mut sink)?;
            Column::from_f32_buffer(
                Buffer::from_admitted(vec, &mut sink)?,
                Validity::from_admitted_words(words, 1, &mut sink)?,
            )?
        }
        Scalar::NA(_) => {
            let mut vec = sink.vec(1)?;
            vec.try_push(0.0f64, &mut sink)?;
            let mut words = sink.vec(1)?;
            words.try_push(0u64, &mut sink)?;
            Column::from_f64_buffer(
                Buffer::from_admitted(vec, &mut sink)?,
                Validity::from_admitted_words(words, 1, &mut sink)?,
            )?
        }
    };
    drop(sink);
    scope.commit();
    Ok(col)
}
