//! Current and prior immutable fold branches for the open period.

use volas_core::column::fold::{same_fold_value, ColumnFold, FoldCellValue, FoldValue};
use volas_core::column::join::ColumnSegment;
use volas_core::materialization::{
    buffer_bytes, utf8_buffer_bytes, vec_bytes, AdmittedArc, AllocationOwner, BudgetScope,
};
use volas_core::{Buffer, Column, DataFrame, Element, MemoryBudget, Result, Scalar, StrBuffer, Validity};

use crate::agg::AggSpec;
use crate::fold_plan::CheckI64;

#[derive(Clone)]
struct FoldText(AdmittedArc<OwnedText>);

struct OwnedText {
    text: String,
    owner: AllocationOwner,
}

impl AsRef<str> for FoldText {
    fn as_ref(&self) -> &str {
        &self.0.text
    }
}

struct Entry {
    fold: ColumnFold<FoldText>,
    text: Option<FoldText>,
    payload: AllocationOwner,
}

#[derive(Clone)]
struct Branch(AdmittedArc<(Vec<Entry>, AllocationOwner)>);

impl Branch {
    fn admit_in(&self, scope: &mut BudgetScope<'_>) -> Result<()> {
        self.0.owner().admit_in(scope)?;
        let (entries, directory) = &*self.0;
        directory.admit_in(scope)?;
        for entry in entries {
            entry.payload.admit_in(scope)?;
            if let Some(text) = &entry.text {
                text.0.owner().admit_in(scope)?;
                text.0.owner.admit_in(scope)?;
            }
        }
        Ok(())
    }

    fn entries(&self) -> &[Entry] {
        &self.0.0
    }
}

#[derive(Clone)]
pub(crate) struct CheckpointFold {
    current: Branch,
    previous: Option<Branch>,
}

impl CheckpointFold {
    /// Lower-bound byte footprint of string payloads retained by `seed`.
    pub(crate) fn seed_bytes(rows: &DataFrame, positions: &[usize], spec: &AggSpec) -> u128 {
        let Some((&last, prefix)) = positions.split_last() else {
            return 0;
        };
        let mut total = 0u128;
        for (name, column) in rows.names().iter().zip(rows.columns()) {
            if column.dtype() != volas_core::DType::Utf8 {
                continue;
            }
            let op = spec.op_for(name);
            if !matches!(op, volas_core::CombineOp::Keep | volas_core::CombineOp::Replace) {
                continue;
            }
            let mut prefix_has_valid = false;
            if !prefix.is_empty() {
                let selected = if op == volas_core::CombineOp::Keep {
                    prefix.iter().copied().find(|&pos| column.is_valid(pos))
                } else {
                    prefix.iter().copied().rev().find(|&pos| column.is_valid(pos))
                };
                if let Some(pos) = selected {
                    prefix_has_valid = true;
                    if let FoldValue::Text(s) = column.fold_value_at(pos) {
                        total = total.saturating_add(s.len() as u128);
                    }
                }
            }
            if column.is_valid(last)
                && (op == volas_core::CombineOp::Replace || !prefix_has_valid)
            {
                if let FoldValue::Text(s) = column.fold_value_at(last) {
                    total = total.saturating_add(s.len() as u128);
                }
            }
        }
        total
    }

    pub(crate) fn seed(
        rows: &DataFrame,
        positions: &[usize],
        spec: &AggSpec,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        let (&last, prefix) = positions.split_last().expect("an open period has a fine row");
        let mut scope = budget.scope();
        let previous = if prefix.is_empty() {
            None
        } else {
            Some(build_branch(rows, spec, None, prefix, &mut scope)?)
        };
        let current = build_branch(rows, spec, previous.as_ref(), &[last], &mut scope)?;
        scope.commit();
        Ok(Self { current, previous })
    }

    pub(crate) fn admit_in(&self, scope: &mut BudgetScope<'_>) -> Result<()> {
        self.current.admit_in(scope)?;
        if let Some(previous) = &self.previous {
            previous.admit_in(scope)?;
        }
        Ok(())
    }

    pub(crate) fn advance(
        &self,
        current: &DataFrame,
        input: &DataFrame,
        spec: &AggSpec,
        replace: bool,
        check: &mut CheckI64<'_>,
        budget: &mut MemoryBudget,
    ) -> Result<(Self, DataFrame)> {
        let base = if replace { self.previous.as_ref() } else { Some(&self.current) };
        let mut scope = budget.scope();
        let advance_text_bytes: u128 = input
            .names()
            .iter()
            .zip(input.columns())
            .enumerate()
            .fold(0u128, |acc, (i, (name, col))| {
                if col.dtype() != volas_core::DType::Utf8 || !col.is_valid(0) {
                    return acc;
                }
                let op = spec.op_for(name);
                let retains = match op {
                    volas_core::CombineOp::Replace => true,
                    volas_core::CombineOp::Keep => base.is_none_or(|b| b.entries()[i].text.is_none()),
                    _ => false,
                };
                if !retains {
                    return acc;
                }
                let len = match col.fold_value_at(0) {
                    FoldValue::Text(s) => s.len() as u128,
                    _ => 0,
                };
                acc.saturating_add(len)
            });
        let prefund = scope
            .workspace("fold checkpoint text")
            .admit_batch(input.width(), advance_text_bytes)?;
        drop(prefund);
        let branch = build_branch(input, spec, base, &[0], &mut scope)?;
        let ws = scope.workspace("fold result cells");
        let batch_bytes = vec_bytes::<FoldCellValue<FoldText>>(input.width())
            .saturating_add(vec_bytes::<Column>(current.width()));
        let mut batch = ws.admit_batch(input.width(), batch_bytes)?;
        let mut values = batch.take_vec::<FoldCellValue<FoldText>>(input.width(), "fold result cells")?;
        let mut columns = batch.take_vec::<Column>(current.width(), "fold output columns")?;
        drop(batch);
        for (name, entry) in input.names().iter().zip(branch.entries()) {
            let value = entry.fold.finish_in_budget(&scope)?;
            if let FoldValue::Number(Scalar::I64(value)) = value.as_fold_value() {
                check(name, value)?;
            }
            values.try_push(value, &ws)?;
        }
        for (col, cell) in current.columns().iter().zip(values.as_slice()) {
            let value = cell.as_fold_value();
            let next = if same_fold_value(col.fold_value_at(0), value) {
                col.admit_storage_in(&mut scope)?;
                col.clone()
            } else {
                single_fold_column(col, value, &mut scope)?
            };
            columns.try_push(next, &ws)?;
        }
        drop(values);
        let (columns, directory) = columns.into_parts();
        let row = current.same_schema(columns, current.index().clone())?;
        drop(directory);
        row.admit_storage_in(&mut scope)?;
        scope.commit();
        Ok((Self {
            current: branch,
            previous: if replace { self.previous.clone() } else { Some(self.current.clone()) },
        }, row))
    }
}

fn build_branch(
    rows: &DataFrame,
    spec: &AggSpec,
    base: Option<&Branch>,
    positions: &[usize],
    scope: &mut BudgetScope<'_>,
) -> Result<Branch> {
    const ROLE: &str = "fold checkpoint";
    let workspace = scope.workspace(ROLE);
    let mut entries = workspace.vec(rows.width())?;
    for (i, (name, column)) in rows.names().iter().zip(rows.columns()).enumerate() {
        let op = spec.op_for(name);
        let dtype = column.dtype();
        let bytes = ColumnFold::<FoldText>::heap_bytes(dtype, op);
        let reservation = workspace.reserve(1, bytes)?;
        // Core's fold constructor accounts its payload to a budget. The
        // enclosing reservation already backs this fixed-size payload.
        let cap = u64::try_from(bytes)
            .map_err(|_| volas_core::materialization::capacity_overflow(ROLE))?;
        let mut payload_budget = MemoryBudget::with_cap(Some(cap));
        let (mut fold, mut text) = match base {
            Some(base) => {
                let entry = &base.entries()[i];
                (entry.fold.try_clone_in(&mut payload_budget)?, entry.text.clone())
            }
            None => (ColumnFold::new(dtype, op, spec.reduction_options(), &mut payload_budget)?, None),
        };
        let payload = reservation.publish_from_scope(scope, bytes)?;
        for &pos in positions {
            fold.push(column.fold_value_at(pos), scope, |value, budget| {
                let owned = retain_text(value, budget)?;
                text = Some(owned.clone());
                Ok(owned)
            })?;
        }
        entries.try_push(Entry { fold, text, payload }, &workspace)?;
    }
    let (entries, directory) = entries.into_parts();
    Ok(Branch(workspace.arc((entries, directory))?))
}

fn retain_text(value: &str, budget: &mut MemoryBudget) -> Result<FoldText> {
    const ROLE: &str = "fold checkpoint text";
    let workspace = budget.workspace(ROLE);
    let mut owned = workspace.string(value.len())?;
    owned.try_push_str(value, &workspace)?;
    let (text, owner) = owned.into_parts();
    Ok(FoldText(workspace.arc(OwnedText { text, owner })?))
}

fn single_fixed<T: Element>(
    value: T,
    scope: &BudgetScope<'_>,
    build: impl FnOnce(Buffer<T>, Validity) -> Result<Column>,
) -> Result<Column> {
    let ws = scope.workspace("fold output cell");
    let mut batch = ws.admit_batch(1, buffer_bytes::<T>(1))?;
    let mut values = batch.take_vec::<T>(1, "fold output cell")?;
    values.try_push(value, &ws)?;
    let buf = batch.take_buffer(values)?;
    build(buf, Validity::dense())
}

fn single_fold_column(
    template: &Column,
    value: FoldValue<'_>,
    scope: &mut BudgetScope<'_>,
) -> Result<Column> {
    match value {
        FoldValue::Missing | FoldValue::Number(Scalar::NA(_)) => {
            let segs = [ColumnSegment::Slice(template, 0..0), ColumnSegment::Missing(1)];
            Column::join_segments_in(&segs, scope)
        }
        FoldValue::Number(Scalar::F64(v)) => single_fixed(v, scope, Column::from_f64_buffer),
        FoldValue::Number(Scalar::F32(v)) => single_fixed(v, scope, Column::from_f32_buffer),
        FoldValue::Number(Scalar::I64(v)) => single_fixed(v, scope, Column::from_i64_buffer),
        FoldValue::Number(Scalar::I32(v)) => single_fixed(v, scope, Column::from_i32_buffer),
        FoldValue::Number(Scalar::Bool(v)) => single_fixed(v, scope, Column::from_bool_buffer),
        FoldValue::Datetime(v) => single_fixed(v, scope, Column::from_datetime_buffer),
        FoldValue::Text(text) => {
            let end = i64::try_from(text.len())
                .map_err(|_| volas_core::materialization::capacity_overflow("fold text offsets"))?;
            let ws = scope.workspace("fold text bytes");
            let mut batch = ws.admit_batch(1, utf8_buffer_bytes(1, text.len()))?;
            let mut offsets = batch.take_vec::<i64>(2, "fold text offsets")?;
            offsets.try_push(0i64, &ws)?;
            offsets.try_push(end, &ws)?;
            let mut data = batch.take_vec::<u8>(text.len(), "fold text bytes")?;
            data.try_extend_from_slice(text.as_bytes(), &ws)?;
            let offsets = batch.take_buffer(offsets)?;
            let data = batch.take_buffer(data)?;
            let validity = Validity::dense();
            let str_buf = StrBuffer::try_from_buffers(offsets, data, &validity)?;
            Column::from_str_buffer(str_buf, validity)
        }
    }
}
