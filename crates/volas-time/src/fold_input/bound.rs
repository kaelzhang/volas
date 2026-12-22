//! Current and prior immutable fold branches for the open period.

use std::mem::size_of;

use volas_core::budget::{
    capacity_overflow, try_alloc_exact_string, try_alloc_exact_vec, FundedStrBuilder, LeaseBag,
    MemoryBudget, MemoryReservation, OwnerDescriptor, TrackedHandle,
};
use volas_core::column::fold::{same_fold_value, ColumnFold, FoldCellValue, FoldValue};
use volas_core::{Buffer, Column, CombineOp, DType, DataFrame, Element, Result, Scalar, Validity};

use crate::agg::AggSpec;
use crate::fold_plan::{checked_add_bytes, checked_array_bytes, CheckI64};

#[derive(Clone)]
struct FoldText(TrackedHandle<String>);

impl AsRef<str> for FoldText {
    fn as_ref(&self) -> &str {
        self.0.as_str()
    }
}

struct Entry {
    fold: ColumnFold<FoldText>,
    text: Option<FoldText>,
}

#[derive(Clone)]
struct Branch(TrackedHandle<Vec<Entry>>);

impl Branch {
    fn collect_owners(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        out.try_reserve(1)
            .map_err(|_| volas_core::VolasError::allocator_failure(1, "fold checkpoint"))?;
        out.push(self.0.descriptor());
        for entry in self.entries() {
            if let Some(text) = &entry.text {
                out.try_reserve(1)
                    .map_err(|_| volas_core::VolasError::allocator_failure(1, "fold checkpoint"))?;
                out.push(text.0.descriptor());
            }
        }
        Ok(())
    }

    fn entries(&self) -> &[Entry] {
        self.0.as_slice()
    }
}

#[derive(Clone)]
pub(crate) struct CheckpointFold {
    current: Branch,
    previous: Option<Branch>,
}

fn branch_metadata_bytes(rows: &DataFrame, spec: &AggSpec, role: &'static str) -> Result<u128> {
    let mut total = checked_array_bytes::<Entry>(rows.width(), role)?;
    for (name, column) in rows.names().iter().zip(rows.columns()) {
        let heap = ColumnFold::<FoldText>::heap_bytes(column.dtype(), spec.op_for(name));
        total = checked_add_bytes(total, heap, role)?;
    }
    Ok(total)
}

fn seed_text_bytes(rows: &DataFrame, positions: &[usize], spec: &AggSpec) -> Result<u128> {
    let Some((&last, prefix)) = positions.split_last() else {
        return Ok(0);
    };
    let mut total = 0u128;
    for (name, column) in rows.names().iter().zip(rows.columns()) {
        if column.dtype() != DType::Utf8 {
            continue;
        }
        let op = spec.op_for(name);
        if !matches!(op, CombineOp::Keep | CombineOp::Replace) {
            continue;
        }
        let selected = if op == CombineOp::Keep {
            prefix.iter().copied().find(|&pos| column.is_valid(pos))
        } else {
            prefix
                .iter()
                .copied()
                .rev()
                .find(|&pos| column.is_valid(pos))
        };
        let prefix_has_valid = if let Some(pos) = selected {
            if let FoldValue::Text(s) = column.fold_value_at(pos) {
                total = checked_add_bytes(total, s.len() as u128, "fold checkpoint text")?;
            }
            true
        } else {
            false
        };
        if column.is_valid(last) && (op == CombineOp::Replace || !prefix_has_valid) {
            if let FoldValue::Text(s) = column.fold_value_at(last) {
                total = checked_add_bytes(total, s.len() as u128, "fold checkpoint text")?;
            }
        }
    }
    Ok(total)
}

pub(crate) fn checkpoint_seed_bytes(
    rows: &DataFrame,
    positions: &[usize],
    spec: &AggSpec,
) -> Result<u128> {
    let Some((_, prefix)) = positions.split_last() else {
        return Ok(0);
    };
    let branches: u128 = if prefix.is_empty() { 1 } else { 2 };
    let meta = branch_metadata_bytes(rows, spec, "fold checkpoint")?
        .checked_mul(branches)
        .ok_or_else(|| capacity_overflow("fold checkpoint"))?;
    let text = seed_text_bytes(rows, positions, spec)?;
    checked_add_bytes(meta, text, "fold checkpoint")
}

fn size_advance_utf8(
    input: &DataFrame,
    current: &DataFrame,
    spec: &AggSpec,
    base: Option<&Branch>,
) -> Result<(u128, u128)> {
    let mut retained_text_bytes = 0u128;
    let mut utf8_cells_bytes = 0u128;
    let cell_offsets = checked_array_bytes::<i64>(2, "fold text bytes")?;
    for (i, (name, col)) in input.names().iter().zip(input.columns()).enumerate() {
        if col.dtype() != DType::Utf8 {
            continue;
        }
        let op = spec.op_for(name);
        if !matches!(op, CombineOp::Replace | CombineOp::Keep) {
            continue;
        }
        if col.is_valid(0) {
            let retains =
                op == CombineOp::Replace || base.is_none_or(|b| b.entries()[i].text.is_none());
            if retains {
                if let FoldValue::Text(s) = col.fold_value_at(0) {
                    retained_text_bytes = checked_add_bytes(
                        retained_text_bytes,
                        s.len() as u128,
                        "fold checkpoint text",
                    )?;
                    if !same_fold_value(current.columns()[i].fold_value_at(0), FoldValue::Text(s)) {
                        let cell_bytes =
                            checked_add_bytes(cell_offsets, s.len() as u128, "fold text bytes")?;
                        utf8_cells_bytes =
                            checked_add_bytes(utf8_cells_bytes, cell_bytes, "fold text bytes")?;
                    }
                }
                continue;
            }
        }
        if let Some(prev_text) = base.and_then(|b| b.entries()[i].text.as_ref()) {
            let s = prev_text.as_ref();
            if !same_fold_value(current.columns()[i].fold_value_at(0), FoldValue::Text(s)) {
                let cell_bytes =
                    checked_add_bytes(cell_offsets, s.len() as u128, "fold text bytes")?;
                utf8_cells_bytes =
                    checked_add_bytes(utf8_cells_bytes, cell_bytes, "fold text bytes")?;
            }
        }
    }
    Ok((retained_text_bytes, utf8_cells_bytes))
}

impl CheckpointFold {
    pub(crate) fn seed(
        rows: &DataFrame,
        positions: &[usize],
        spec: &AggSpec,
        budget: &MemoryBudget,
    ) -> Result<Self> {
        let (&last, prefix) = positions
            .split_last()
            .expect("an open period has a fine row");
        // M16(b): reserve & allocate metadata floor for all branches BEFORE scanning any UTF-8 rows.
        let mut prev_res = if prefix.is_empty() {
            None
        } else {
            Some(budget.try_reserve(0, "fold checkpoint")?)
        };
        let prev_entries = match prev_res.as_mut() {
            Some(res) => Some(try_alloc_exact_vec::<Entry>(
                rows.width(),
                res,
                "fold checkpoint",
            )?),
            None => None,
        };
        let mut cur_res = budget.try_reserve(0, "fold checkpoint")?;
        let cur_entries = try_alloc_exact_vec::<Entry>(rows.width(), &mut cur_res, "fold checkpoint")?;

        // Pre-admit total UTF-8 retained text in one check before copying any string cells.
        let text_bytes = seed_text_bytes(rows, positions, spec)?;
        let mut text_preflight = if text_bytes > 0 {
            Some(budget.try_reserve(text_bytes, "fold checkpoint text")?)
        } else {
            None
        };

        let previous = match (prev_entries, prev_res) {
            (Some(entries), Some(res)) => Some(build_branch_funded(
                rows,
                spec,
                None,
                prefix,
                res,
                entries,
                text_preflight.as_mut(),
                budget,
            )?),
            _ => None,
        };
        let current = build_branch_funded(
            rows,
            spec,
            previous.as_ref(),
            &[last],
            cur_res,
            cur_entries,
            text_preflight.as_mut(),
            budget,
        )?;
        drop(text_preflight);
        Ok(Self { current, previous })
    }

    pub(crate) fn collect_owners(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        self.current.collect_owners(out)?;
        if let Some(previous) = &self.previous {
            previous.collect_owners(out)?;
        }
        Ok(())
    }

    pub(crate) fn admit_on(&self, serving: &MemoryBudget) -> Result<LeaseBag> {
        let mut owners = Vec::new();
        self.collect_owners(&mut owners)?;
        LeaseBag::admit_owners(owners, serving, "fold checkpoint")
    }

    pub(crate) fn advance(
        &self,
        current: &DataFrame,
        input: &DataFrame,
        spec: &AggSpec,
        replace: bool,
        check: &mut CheckI64<'_>,
        budget: &MemoryBudget,
    ) -> Result<(Self, DataFrame, LeaseBag)> {
        let base = if replace {
            self.previous.as_ref()
        } else {
            Some(&self.current)
        };
        // M16(b): allocate metadata floor (branch entries, scratch values, output column vec)
        // BEFORE reading/sizing any UTF-8 cells.
        let mut branch_res = budget.try_reserve(0, "fold checkpoint text")?;
        let branch_entries =
            try_alloc_exact_vec::<Entry>(input.width(), &mut branch_res, "fold checkpoint text")?;
        let mut values_res = budget.try_reserve(0, "fold checkpoint text")?;
        let mut values = try_alloc_exact_vec::<FoldCellValue<FoldText>>(
            input.width(),
            &mut values_res,
            "fold checkpoint text",
        )?;
        let mut col_res = budget.try_reserve(0, "fold checkpoint text")?;
        let mut columns =
            try_alloc_exact_vec::<Column>(current.width(), &mut col_res, "fold checkpoint text")?;

        // Size retained checkpoint text + changed UTF-8 output cells in one pass, and hold
        // both continuously on `utf8_preflight` across `check_i64`.
        let (retained_text_bytes, utf8_cells_bytes) = size_advance_utf8(input, current, spec, base)?;
        let total_utf8 =
            checked_add_bytes(retained_text_bytes, utf8_cells_bytes, "fold checkpoint text")?;
        let mut utf8_preflight = if total_utf8 > 0 {
            Some(budget.try_reserve(total_utf8, "fold checkpoint text")?)
        } else {
            None
        };

        let branch = build_branch_funded(
            input,
            spec,
            base,
            &[0],
            branch_res,
            branch_entries,
            utf8_preflight.as_mut(),
            budget,
        )?;

        for (name, entry) in input.names().iter().zip(branch.entries()) {
            let value = entry.fold.finish_funded(budget)?;
            if let FoldValue::Number(Scalar::I64(v)) = value.as_fold_value() {
                check(name, v)?;
            }
            values.push(value);
        }

        let mut cell_res = budget.try_reserve(0, "fold result cells")?;
        let cell_offsets = checked_array_bytes::<i64>(2, "fold text bytes")? as u64;
        for (col, cell) in current.columns().iter().zip(&values) {
            let value = cell.as_fold_value();
            let next = if same_fold_value(col.fold_value_at(0), value) {
                col.clone()
            } else {
                if let FoldValue::Text(text) = value {
                    if let Some(pf) = utf8_preflight.as_mut() {
                        pf.shrink(cell_offsets.saturating_add(text.len() as u64));
                    }
                }
                single_fold_column_funded(col, value, &mut cell_res)?
            };
            columns.push(next);
        }
        drop(cell_res);
        drop(utf8_preflight);
        drop(values);
        drop(values_res);

        let col_bytes = (columns.capacity() as u128)
            .saturating_mul(size_of::<Column>() as u128)
            .min(u64::MAX as u128) as u64;
        let cols_hold = col_res.carve_retained(col_bytes, "fold checkpoint text")?.into_hold()?;
        drop(col_res);

        let row = current.same_schema_funded(columns, cols_hold, current.index().clone(), budget)?;
        let next_checkpoint = Self {
            current: branch,
            previous: if replace {
                self.previous.clone()
            } else {
                Some(self.current.clone())
            },
        };
        let leases = next_checkpoint.admit_on(budget)?;
        Ok((next_checkpoint, row, leases))
    }
}

#[allow(clippy::too_many_arguments)]
fn build_branch_funded(
    rows: &DataFrame,
    spec: &AggSpec,
    base: Option<&Branch>,
    positions: &[usize],
    // Declared BEFORE `entries` so on early error `entries` drops strictly before `branch_res` refunds.
    branch_res: MemoryReservation,
    mut entries: Vec<Entry>,
    mut text_preflight: Option<&mut MemoryReservation>,
    budget: &MemoryBudget,
) -> Result<Branch> {
    let mut chargeable = (entries.capacity() as u128)
        .saturating_mul(size_of::<Entry>() as u128)
        .min(u64::MAX as u128) as u64;
    for (i, (name, column)) in rows.names().iter().zip(rows.columns()).enumerate() {
        let op = spec.op_for(name);
        let dtype = column.dtype();
        chargeable = chargeable.saturating_add(
            ColumnFold::<FoldText>::heap_bytes(dtype, op).min(u64::MAX as u128) as u64,
        );
        let (fold, text) = if base.is_none() && dtype == DType::Utf8 {
            let mut borrowed =
                ColumnFold::<&str>::new_funded(dtype, op, spec.reduction_options(), budget)?;
            for &pos in positions {
                borrowed.push_funded(column.fold_value_at(pos), budget, |value, _| Ok(value))?;
            }
            let mut text = None;
            let fold = borrowed.try_map_text(|value| {
                if let Some(pf) = text_preflight.as_deref_mut() {
                    pf.shrink(value.len() as u64);
                }
                let owned = retain_text_funded(value, budget)?;
                text = Some(owned.clone());
                Ok(owned)
            })?;
            (fold, text)
        } else {
            let (mut fold, mut text) = match base {
                Some(base) => {
                    let entry = &base.entries()[i];
                    (entry.fold.try_clone_funded(budget)?, entry.text.clone())
                }
                None => (
                    ColumnFold::new_funded(dtype, op, spec.reduction_options(), budget)?,
                    None,
                ),
            };
            for &pos in positions {
                fold.push_funded(column.fold_value_at(pos), budget, |value, budget| {
                    if let Some(pf) = text_preflight.as_deref_mut() {
                        pf.shrink(value.len() as u64);
                    }
                    let owned = retain_text_funded(value, budget)?;
                    text = Some(owned.clone());
                    Ok(owned)
                })?;
            }
            (fold, text)
        };
        entries.push(Entry { fold, text });
    }
    let handle = TrackedHandle::try_new(entries, branch_res, chargeable, "fold checkpoint")?;
    Ok(Branch(handle))
}

fn retain_text_funded(value: &str, budget: &MemoryBudget) -> Result<FoldText> {
    let mut res = budget.try_reserve(0, "fold checkpoint text")?;
    let mut owned = try_alloc_exact_string(value.len(), &mut res, "fold checkpoint text")?;
    owned.push_str(value);
    let chargeable = owned.capacity() as u64;
    let handle = TrackedHandle::try_new(owned, res, chargeable, "fold checkpoint text")?;
    Ok(FoldText(handle))
}

fn single_fixed_funded<T: Element>(
    value: T,
    res: &mut MemoryReservation,
    build: impl FnOnce(Buffer<T>, Validity) -> Result<Column>,
) -> Result<Column> {
    let mut vec = try_alloc_exact_vec::<T>(1, res, "fold output cell")?;
    vec.push(value);
    let bytes = (vec.capacity() as u128)
        .saturating_mul(size_of::<T>() as u128)
        .min(u64::MAX as u128) as u64;
    let carved = res.carve_retained(bytes, "fold output cell")?;
    build(
        Buffer::try_from_vec_with_reservation(vec, carved)?,
        Validity::dense(),
    )
}

fn single_fold_column_funded(
    template: &Column,
    value: FoldValue<'_>,
    res: &mut MemoryReservation,
) -> Result<Column> {
    match value {
        FoldValue::Missing | FoldValue::Number(Scalar::NA(_)) => {
            Column::na_of_funded(template.dtype(), 1, res)
        }
        FoldValue::Number(Scalar::F64(v)) => single_fixed_funded(v, res, Column::from_f64_buffer),
        FoldValue::Number(Scalar::F32(v)) => single_fixed_funded(v, res, Column::from_f32_buffer),
        FoldValue::Number(Scalar::I64(v)) => single_fixed_funded(v, res, Column::from_i64_buffer),
        FoldValue::Number(Scalar::I32(v)) => single_fixed_funded(v, res, Column::from_i32_buffer),
        FoldValue::Number(Scalar::Bool(v)) => single_fixed_funded(v, res, Column::from_bool_buffer),
        FoldValue::Datetime(v) => single_fixed_funded(v, res, Column::from_datetime_buffer),
        FoldValue::Text(text) => {
            let mut builder = FundedStrBuilder::try_with_capacity(1, text.len(), res)?;
            builder.try_push(text)?;
            Column::from_str_buffer(builder.finish()?, Validity::dense())
        }
    }
}
