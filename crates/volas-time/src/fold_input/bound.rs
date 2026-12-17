//! Current and prior immutable fold branches for the open period.

use volas_core::column::fold::{ColumnFold, FoldValue};
use volas_core::column::join::ColumnSegment;
use volas_core::materialization::{
    AllocationOwner, BudgetScope, reservation_error,
    state::{share_bytes, StateShare},
};
use volas_core::{Buffer, Column, DataFrame, Element, MemoryBudget, Result, Scalar, StrBuffer, Validity};

use crate::agg::AggSpec;
use crate::fold_plan::CheckI64;

#[derive(Clone)]
struct FoldText(StateShare<OwnedText>);

struct OwnedText {
    text: String,
    owner: AllocationOwner,
}

impl AsRef<str> for FoldText {
    fn as_ref(&self) -> &str {
        &self.0.get().text
    }
}

struct Entry {
    fold: ColumnFold<FoldText>,
    text: Option<FoldText>,
    payload: AllocationOwner,
}

#[derive(Clone)]
struct Branch(StateShare<(Vec<Entry>, AllocationOwner, AllocationOwner)>);

impl Branch {
    fn admit_in(&self, scope: &mut BudgetScope<'_>) -> Result<()> {
        let (entries, directory, header) = self.0.get();
        header.admit_in(scope)?;
        directory.admit_in(scope)?;
        for entry in entries {
            entry.payload.admit_in(scope)?;
            if let Some(text) = &entry.text {
                text.0.get().owner.admit_in(scope)?;
            }
        }
        Ok(())
    }

    fn entries(&self) -> &[Entry] {
        &self.0.get().0
    }
}

#[derive(Clone)]
pub(crate) struct CheckpointFold {
    current: Branch,
    previous: Option<Branch>,
}

impl CheckpointFold {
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
        let branch = build_branch(input, spec, base, &[0], &mut scope)?;
        let workspace = scope.workspace("fold result cells");
        let mut values = workspace.vec(input.width())?;
        for (name, entry) in input.names().iter().zip(branch.entries()) {
            let value = entry.fold.finish_in_budget(&scope)?;
            if let FoldValue::Number(Scalar::I64(value)) = value.as_fold_value() {
                check(name, value)?;
            }
            values.try_push(value, &workspace)?;
        }
        let col_workspace = scope.workspace("fold output columns");
        let mut columns = col_workspace.vec(current.width())?;
        for (col, cell) in current.columns().iter().zip(values.as_slice()) {
            let value = cell.as_fold_value();
            let next = if same_fold_value(col.fold_value_at(0), value) {
                col.admit_storage_in(&mut scope)?;
                col.clone()
            } else {
                single_fold_column(col, value, &mut scope)?
            };
            columns.try_push(next, &col_workspace)?;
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
    let bytes = share_bytes::<(Vec<Entry>, AllocationOwner, AllocationOwner)>() as u128;
    let header = workspace.reserve(1, bytes)?.publish_from_scope(scope, bytes)?;
    Ok(Branch(StateShare::try_new((entries, directory, header), None, ROLE)?))
}

fn retain_text(value: &str, budget: &mut MemoryBudget) -> Result<FoldText> {
    const ROLE: &str = "fold checkpoint text";
    let mut scope = budget.scope();
    let bytes = value.len() as u128 + share_bytes::<OwnedText>() as u128;
    let reservation = scope.workspace(ROLE).reserve(1, bytes)?;
    let mut text = String::new();
    text.try_reserve_exact(value.len()).map_err(|_| reservation_error(value.len(), ROLE))?;
    text.push_str(value);
    let actual = text.capacity() as u128 + share_bytes::<OwnedText>() as u128;
    let owner = reservation.publish_from_scope(&mut scope, actual)?;
    let value = FoldText(StateShare::try_new(OwnedText { text, owner }, None, ROLE)?);
    scope.commit();
    Ok(value)
}

fn same_fold_value(left: FoldValue<'_>, right: FoldValue<'_>) -> bool {
    match (left, right) {
        (FoldValue::Missing, FoldValue::Missing) => true,
        (FoldValue::Number(Scalar::F32(a)), FoldValue::Number(Scalar::F32(b))) => a.to_bits() == b.to_bits(),
        (FoldValue::Number(Scalar::F64(a)), FoldValue::Number(Scalar::F64(b))) => a.to_bits() == b.to_bits(),
        (FoldValue::Number(a), FoldValue::Number(b)) => a == b,
        (FoldValue::Datetime(a), FoldValue::Datetime(b)) => a == b,
        (FoldValue::Text(a), FoldValue::Text(b)) => a == b,
        _ => false,
    }
}

fn single_fixed<T: Element>(
    value: T,
    scope: &BudgetScope<'_>,
    build: impl FnOnce(Buffer<T>, Validity) -> Result<Column>,
) -> Result<Column> {
    let workspace = scope.workspace("fold output cell");
    let mut values = workspace.vec(1)?;
    values.try_push(value, &workspace)?;
    build(Buffer::from_admitted(values, &workspace)?, Validity::dense())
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
            let offset_ws = scope.workspace("fold text offsets");
            let mut offsets = offset_ws.vec(2)?;
            offsets.try_push(0i64, &offset_ws)?;
            let end = i64::try_from(text.len())
                .map_err(|_| volas_core::materialization::capacity_overflow("fold text offsets"))?;
            offsets.try_push(end, &offset_ws)?;
            let data_ws = scope.workspace("fold text bytes");
            let mut data = data_ws.vec(text.len())?;
            data.try_extend_from_slice(text.as_bytes(), &data_ws)?;
            let offsets = Buffer::from_admitted(offsets, &offset_ws)?;
            let data = Buffer::from_admitted(data, &data_ws)?;
            let validity = Validity::dense();
            let str_buf = StrBuffer::try_from_buffers(offsets, data, &validity)?;
            Column::from_str_buffer(str_buf, validity)
        }
    }
}
