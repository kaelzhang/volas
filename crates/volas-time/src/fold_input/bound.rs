//! Current and prior immutable fold branches for the open period.

use volas_core::column::fold::{same_fold_value, ColumnFold, FoldCellValue, FoldValue};
use volas_core::column::join::ColumnSegment;
use volas_core::materialization::{
    arc_bytes, buffer_bytes, utf8_buffer_bytes, validity_bytes, vec_bytes, AdmittedArc, AllocSink,
    AllocationOwner, BudgetScope,
};
use volas_core::{
    Buffer, Column, DType, DataFrame, Element, MemoryBudget, Result, Scalar, ServingLeases,
    StrBuffer, Validity,
};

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
}

#[derive(Clone)]
struct Branch(AdmittedArc<(Vec<Entry>, AllocationOwner)>);

impl Branch {
    fn admit_in(&self, scope: &mut BudgetScope<'_>) -> Result<()> {
        self.0.owner().admit_in(scope)?;
        let (entries, directory) = &*self.0;
        directory.admit_in(scope)?;
        for entry in entries {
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
    /// Exact byte footprint of `seed`.
    pub(crate) fn seed_bytes(rows: &DataFrame, positions: &[usize], spec: &AggSpec) -> u128 {
        Self::seed_bytes_iter(rows, positions.iter().copied(), spec)
    }

    fn branch_overhead_bytes(rows: &DataFrame, spec: &AggSpec) -> u128 {
        let mut total = vec_bytes::<Entry>(rows.width())
            .saturating_add(arc_bytes::<(Vec<Entry>, AllocationOwner)>());
        for (name, column) in rows.names().iter().zip(rows.columns()) {
            let op = spec.op_for(name);
            total = total.saturating_add(ColumnFold::<FoldText>::heap_bytes(column.dtype(), op));
        }
        total
    }

    fn seed_bytes_iter(
        rows: &DataFrame,
        mut positions: impl DoubleEndedIterator<Item = usize> + Clone,
        spec: &AggSpec,
    ) -> u128 {
        let Some(last) = positions.next_back() else {
            return 0;
        };
        let prefix = positions;
        let has_prefix = prefix.clone().next().is_some();
        let branches: u128 = if has_prefix { 2 } else { 1 };
        let mut total = Self::branch_overhead_bytes(rows, spec).saturating_mul(branches);
        for (name, column) in rows.names().iter().zip(rows.columns()) {
            if column.dtype() != DType::Utf8 {
                continue;
            }
            let op = spec.op_for(name);
            if !matches!(op, volas_core::CombineOp::Keep | volas_core::CombineOp::Replace) {
                continue;
            }
            let selected = if op == volas_core::CombineOp::Keep {
                prefix.clone().find(|&pos| column.is_valid(pos))
            } else {
                prefix.clone().rev().find(|&pos| column.is_valid(pos))
            };
            let prefix_has_valid = if let Some(pos) = selected {
                if let FoldValue::Text(s) = column.fold_value_at(pos) {
                    total = total
                        .saturating_add(s.len() as u128)
                        .saturating_add(arc_bytes::<OwnedText>());
                }
                true
            } else {
                false
            };
            if column.is_valid(last)
                && (op == volas_core::CombineOp::Replace || !prefix_has_valid)
            {
                if let FoldValue::Text(s) = column.fold_value_at(last) {
                    total = total
                        .saturating_add(s.len() as u128)
                        .saturating_add(arc_bytes::<OwnedText>());
                }
            }
        }
        total
    }

    pub(crate) fn seed_in(
        rows: &DataFrame,
        positions: &[usize],
        spec: &AggSpec,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<Self> {
        let (&last, prefix) = positions.split_last().expect("an open period has a fine row");
        let previous = if prefix.is_empty() {
            None
        } else {
            Some(build_branch_in(rows, spec, None, prefix, sink)?)
        };
        let current = build_branch_in(rows, spec, previous.as_ref(), &[last], sink)?;
        Ok(Self { current, previous })
    }

    pub(crate) fn seed(
        rows: &DataFrame,
        positions: &[usize],
        spec: &AggSpec,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        let total_bytes = Self::seed_bytes(rows, positions, spec);
        let mut scope = budget.scope();
        let checkpoint = {
            let mut sink = scope.pre_reserve("fold checkpoint", rows.width(), total_bytes)?;
            Self::seed_in(rows, positions, spec, &mut sink)?
        };
        scope.commit();
        Ok(checkpoint)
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
    ) -> Result<(Self, DataFrame, ServingLeases)> {
        let base = if replace { self.previous.as_ref() } else { Some(&self.current) };
        let mut total_bytes = Self::branch_overhead_bytes(input, spec)
            .saturating_add(vec_bytes::<FoldCellValue<FoldText>>(input.width()))
            .saturating_add(vec_bytes::<Column>(current.width()));
        for (i, (name, col)) in input.names().iter().zip(input.columns()).enumerate() {
            let op = spec.op_for(name);
            let out_dtype = op.result_dtype(col.dtype());
            let mut retained_text_len = 0usize;
            if col.dtype() == DType::Utf8 && col.is_valid(0) {
                let retains = match op {
                    volas_core::CombineOp::Replace => true,
                    volas_core::CombineOp::Keep => {
                        base.is_none_or(|b| b.entries()[i].text.is_none())
                    }
                    _ => false,
                };
                if retains {
                    if let FoldValue::Text(s) = col.fold_value_at(0) {
                        retained_text_len = s.len();
                        total_bytes = total_bytes
                            .saturating_add(s.len() as u128)
                            .saturating_add(arc_bytes::<OwnedText>());
                    }
                }
            }
            let cell_bytes = match out_dtype {
                DType::Utf8 => {
                    let base_len = base
                        .and_then(|b| b.entries()[i].text.as_ref())
                        .map_or(0, |t| t.as_ref().len());
                    let max_len = base_len.max(retained_text_len);
                    utf8_buffer_bytes(1, max_len).saturating_add(validity_bytes(1))
                }
                DType::F64 => buffer_bytes::<f64>(1).saturating_add(validity_bytes(1)),
                DType::F32 => buffer_bytes::<f32>(1).saturating_add(validity_bytes(1)),
                DType::I64 | DType::Datetime => {
                    buffer_bytes::<i64>(1).saturating_add(validity_bytes(1))
                }
                DType::I32 => buffer_bytes::<i32>(1).saturating_add(validity_bytes(1)),
                DType::Bool => buffer_bytes::<bool>(1).saturating_add(validity_bytes(1)),
            };
            total_bytes = total_bytes.saturating_add(cell_bytes);
        }

        let mut scope = budget.scope();
        let (branch, columns) = {
            let mut sink = scope.pre_reserve("fold checkpoint text", input.width(), total_bytes)?;
            let branch = build_branch_in(input, spec, base, &[0], &mut sink)?;
            let mut cell_sink = sink.with_role("fold result cells");
            let mut values = cell_sink.vec::<FoldCellValue<FoldText>>(input.width())?;
            let mut columns = cell_sink.vec::<Column>(current.width())?;
            for (name, entry) in input.names().iter().zip(branch.entries()) {
                let value = entry.fold.finish_in(&mut cell_sink)?;
                if let FoldValue::Number(Scalar::I64(value)) = value.as_fold_value() {
                    check(name, value)?;
                }
                values.try_push(value, &mut cell_sink)?;
            }
            for (col, cell) in current.columns().iter().zip(values.as_slice()) {
                let value = cell.as_fold_value();
                let next = if same_fold_value(col.fold_value_at(0), value) {
                    col.clone()
                } else {
                    single_fold_column(col, value, &mut cell_sink)?
                };
                columns.try_push(next, &mut cell_sink)?;
            }
            drop(values);
            (branch, columns)
        };
        let row = current.same_schema_admitted(columns, current.index().clone())?;
        let leases = {
            let mut lease_scope = scope.nested_scope();
            row.admit_storage_in(&mut lease_scope)?;
            lease_scope.commit_leased()
        };
        scope.commit();
        Ok((
            Self {
                current: branch,
                previous: if replace { self.previous.clone() } else { Some(self.current.clone()) },
            },
            row,
            leases,
        ))
    }
}

fn build_branch_in(
    rows: &DataFrame,
    spec: &AggSpec,
    base: Option<&Branch>,
    positions: &[usize],
    sink: &mut AllocSink<'_, '_>,
) -> Result<Branch> {
    let mut branch_sink = sink.with_role("fold checkpoint");
    let mut entries = branch_sink.vec(rows.width())?;
    for (i, (name, column)) in rows.names().iter().zip(rows.columns()).enumerate() {
        let op = spec.op_for(name);
        let dtype = column.dtype();
        let (fold, text) = if base.is_none() && dtype == DType::Utf8 {
            let mut borrowed =
                ColumnFold::<&str>::new_in(dtype, op, spec.reduction_options(), &mut branch_sink)?;
            for &pos in positions {
                borrowed.push_in(column.fold_value_at(pos), &mut branch_sink, |value, _| Ok(value))?;
            }
            let mut text = None;
            let fold = borrowed.try_map_text(|value| {
                let owned = retain_text_in(value, &mut branch_sink)?;
                text = Some(owned.clone());
                Ok(owned)
            })?;
            (fold, text)
        } else {
            let (mut fold, mut text) = match base {
                Some(base) => {
                    let entry = &base.entries()[i];
                    (entry.fold.try_clone_in_sink(&mut branch_sink)?, entry.text.clone())
                }
                None => (
                    ColumnFold::new_in(dtype, op, spec.reduction_options(), &mut branch_sink)?,
                    None,
                ),
            };
            for &pos in positions {
                fold.push_in(column.fold_value_at(pos), &mut branch_sink, |value, sink| {
                    let owned = retain_text_in(value, sink)?;
                    text = Some(owned.clone());
                    Ok(owned)
                })?;
            }
            (fold, text)
        };
        entries.try_push(Entry { fold, text }, &mut branch_sink)?;
    }
    let (entries, directory) = entries.into_parts();
    let branch = Branch(branch_sink.arc((entries, directory))?);
    Ok(branch)
}

fn retain_text_in(value: &str, sink: &mut AllocSink<'_, '_>) -> Result<FoldText> {
    let mut text_sink = sink.with_role("fold checkpoint text");
    let mut owned = text_sink.string(value.len())?;
    owned.try_push_str(value, &mut text_sink)?;
    let (text, owner) = owned.into_parts();
    let arc = text_sink.arc(OwnedText { text, owner })?;
    Ok(FoldText(arc))
}

fn single_fixed<T: Element>(
    value: T,
    sink: &mut AllocSink<'_, '_>,
    build: impl FnOnce(Buffer<T>, Validity) -> Result<Column>,
) -> Result<Column> {
    let mut cell = sink.with_role("fold output cell");
    let mut values = cell.vec::<T>(1)?;
    values.try_push(value, &mut cell)?;
    let buf = cell.buffer(values)?;
    build(buf, Validity::dense())
}

fn single_fold_column(
    template: &Column,
    value: FoldValue<'_>,
    sink: &mut AllocSink<'_, '_>,
) -> Result<Column> {
    match value {
        FoldValue::Missing | FoldValue::Number(Scalar::NA(_)) => {
            let segs = [ColumnSegment::Slice(template, 0..0), ColumnSegment::Missing(1)];
            volas_core::column::join::join_segments_in(&segs, sink)
        }
        FoldValue::Number(Scalar::F64(v)) => single_fixed(v, sink, Column::from_f64_buffer),
        FoldValue::Number(Scalar::F32(v)) => single_fixed(v, sink, Column::from_f32_buffer),
        FoldValue::Number(Scalar::I64(v)) => single_fixed(v, sink, Column::from_i64_buffer),
        FoldValue::Number(Scalar::I32(v)) => single_fixed(v, sink, Column::from_i32_buffer),
        FoldValue::Number(Scalar::Bool(v)) => single_fixed(v, sink, Column::from_bool_buffer),
        FoldValue::Datetime(v) => single_fixed(v, sink, Column::from_datetime_buffer),
        FoldValue::Text(text) => {
            let end = i64::try_from(text.len())
                .map_err(|_| volas_core::materialization::capacity_overflow("fold text offsets"))?;
            let mut text_sink = sink.with_role("fold text bytes");
            let mut offsets = text_sink.vec::<i64>(2)?;
            offsets.try_push(0i64, &mut text_sink)?;
            offsets.try_push(end, &mut text_sink)?;
            let mut data = text_sink.vec::<u8>(text.len())?;
            data.try_extend_from_slice(text.as_bytes(), &mut text_sink)?;
            let offsets = text_sink.buffer(offsets)?;
            let data = text_sink.buffer(data)?;
            let validity = Validity::dense();
            let str_buf = StrBuffer::try_from_buffers(offsets, data, &validity)?;
            Column::from_str_buffer(str_buf, validity)
        }
    }
}
