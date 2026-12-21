//! Current and prior immutable fold branches for the open period.

use volas_core::column::fold::{same_fold_value, ColumnFold, FoldCellValue, FoldValue};
use volas_core::column::join::ColumnSegment;
use volas_core::materialization::{
    AdmittedArc, AdmittedVec, AllocLayout, AllocPlan, AllocSink, AllocationOwner, ArcLayout,
    ArcSlot, BudgetScope, BufferLayout, ExternalLayout, StringLayout, Utf8BufferLayout,
    ValidityLayout, VecLayout,
};
use volas_core::{
    Buffer, Column, DType, DataFrame, Element, MemoryBudget, Result, Scalar, ServingLeases,
    Validity,
};

use crate::agg::AggSpec;
use crate::fold_plan::{checked_add_bytes, CheckI64};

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

struct BranchSlots {
    entries: AdmittedVec<Entry>,
    arc: ArcSlot<(Vec<Entry>, AllocationOwner)>,
}

fn branch_metadata_bytes(rows: &DataFrame, spec: &AggSpec, role: &'static str) -> Result<u128> {
    let mut total = checked_add_bytes(
        VecLayout::<Entry>::new(rows.width()).exact_bytes()?,
        ArcLayout::<(Vec<Entry>, AllocationOwner)>::new().exact_bytes()?,
        role,
    )?;
    for (name, column) in rows.names().iter().zip(rows.columns()) {
        let heap = ColumnFold::<FoldText>::heap_bytes(column.dtype(), spec.op_for(name));
        total = checked_add_bytes(total, heap, role)?;
    }
    Ok(total)
}

fn alloc_branch_slots_in(width: usize, sink: &mut AllocSink<'_, '_>) -> Result<BranchSlots> {
    let mut branch_sink = sink.with_role("fold checkpoint");
    let entries = VecLayout::<Entry>::new(width).allocate(&mut branch_sink)?;
    let arc = ArcLayout::<(Vec<Entry>, AllocationOwner)>::new().allocate(&mut branch_sink)?;
    Ok(BranchSlots { entries, arc })
}

/// Composable layout for seeding a [`CheckpointFold`] from `positions` of `rows`.
pub(crate) struct CheckpointSeedLayout<'a> {
    rows: &'a DataFrame,
    positions: &'a [usize],
    spec: &'a AggSpec,
}

impl<'a> CheckpointSeedLayout<'a> {
    pub(crate) fn new(rows: &'a DataFrame, positions: &'a [usize], spec: &'a AggSpec) -> Self {
        Self { rows, positions, spec }
    }

    fn metadata_bytes(&self) -> Result<u128> {
        let Some((_, prefix)) = self.positions.split_last() else {
            return Ok(0);
        };
        let branches: u128 = if prefix.is_empty() { 1 } else { 2 };
        branch_metadata_bytes(self.rows, self.spec, "fold checkpoint")?
            .checked_mul(branches)
            .ok_or_else(|| volas_core::materialization::capacity_overflow("fold checkpoint"))
    }

    fn text_bytes(&self) -> Result<u128> {
        let Some((&last, prefix)) = self.positions.split_last() else {
            return Ok(0);
        };
        let owned_arc_bytes = ArcLayout::<OwnedText>::new().exact_bytes()?;
        let mut total = 0u128;
        for (name, column) in self.rows.names().iter().zip(self.rows.columns()) {
            if column.dtype() != DType::Utf8 {
                continue;
            }
            let op = self.spec.op_for(name);
            if !matches!(op, volas_core::CombineOp::Keep | volas_core::CombineOp::Replace) {
                continue;
            }
            let selected = if op == volas_core::CombineOp::Keep {
                prefix.iter().copied().find(|&pos| column.is_valid(pos))
            } else {
                prefix.iter().copied().rev().find(|&pos| column.is_valid(pos))
            };
            let prefix_has_valid = if let Some(pos) = selected {
                if let FoldValue::Text(s) = column.fold_value_at(pos) {
                    let text_bytes = StringLayout::new(s.len()).exact_bytes()?;
                    total = checked_add_bytes(total, text_bytes, "fold checkpoint text")?;
                    total = checked_add_bytes(total, owned_arc_bytes, "fold checkpoint text")?;
                }
                true
            } else {
                false
            };
            if column.is_valid(last)
                && (op == volas_core::CombineOp::Replace || !prefix_has_valid)
            {
                if let FoldValue::Text(s) = column.fold_value_at(last) {
                    let text_bytes = StringLayout::new(s.len()).exact_bytes()?;
                    total = checked_add_bytes(total, text_bytes, "fold checkpoint text")?;
                    total = checked_add_bytes(total, owned_arc_bytes, "fold checkpoint text")?;
                }
            }
        }
        Ok(total)
    }
}

impl AllocLayout for CheckpointSeedLayout<'_> {
    type Output = CheckpointFold;

    fn exact_bytes(&self) -> Result<u128> {
        checked_add_bytes(self.metadata_bytes()?, self.text_bytes()?, "fold checkpoint")
    }

    fn allocate(self, sink: &mut AllocSink<'_, '_>) -> Result<Self::Output> {
        CheckpointFold::seed_in(self.rows, self.positions, self.spec, sink)
    }
}

struct AdvanceBranchLayout<'a> {
    input: &'a DataFrame,
    spec: &'a AggSpec,
    base: Option<&'a Branch>,
    metadata_bytes: u128,
    retained_text_bytes: u128,
}

fn size_advance_utf8(
    input: &DataFrame,
    current: &DataFrame,
    spec: &AggSpec,
    base: Option<&Branch>,
) -> Result<(u128, u128)> {
    let owned_arc_bytes = ArcLayout::<OwnedText>::new().exact_bytes()?;
    let mut retained_text_bytes = 0u128;
    let mut utf8_cells_bytes = 0u128;
    for (i, (name, col)) in input.names().iter().zip(input.columns()).enumerate() {
        if col.dtype() != DType::Utf8 {
            continue;
        }
        let op = spec.op_for(name);
        if !matches!(op, volas_core::CombineOp::Replace | volas_core::CombineOp::Keep) {
            continue;
        }
        if col.is_valid(0) {
            let retains = op == volas_core::CombineOp::Replace
                || base.is_none_or(|b| b.entries()[i].text.is_none());
            if retains {
                if let FoldValue::Text(s) = col.fold_value_at(0) {
                    let retained = checked_add_bytes(
                        StringLayout::new(s.len()).exact_bytes()?,
                        owned_arc_bytes,
                        "fold checkpoint text",
                    )?;
                    retained_text_bytes =
                        checked_add_bytes(retained_text_bytes, retained, "fold checkpoint text")?;
                    if !same_fold_value(current.columns()[i].fold_value_at(0), FoldValue::Text(s)) {
                        let cell_bytes = Utf8BufferLayout::new(1, s.len()).exact_bytes()?;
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
                let cell_bytes = Utf8BufferLayout::new(1, s.len()).exact_bytes()?;
                utf8_cells_bytes =
                    checked_add_bytes(utf8_cells_bytes, cell_bytes, "fold text bytes")?;
            }
        }
    }
    Ok((retained_text_bytes, utf8_cells_bytes))
}

impl AllocLayout for AdvanceBranchLayout<'_> {
    type Output = Branch;

    fn exact_bytes(&self) -> Result<u128> {
        checked_add_bytes(
            self.metadata_bytes,
            self.retained_text_bytes,
            "fold checkpoint text",
        )
    }

    fn allocate(self, sink: &mut AllocSink<'_, '_>) -> Result<Self::Output> {
        let slots = alloc_branch_slots_in(self.input.width(), sink)?;
        build_branch_in(self.input, self.spec, self.base, &[0], slots, sink)
    }
}

struct ChangedCellsLayout<'a> {
    current: &'a DataFrame,
    values: &'a [FoldCellValue<FoldText>],
    columns: AdmittedVec<Column>,
}

fn single_fold_column_bytes(template: &Column, value: FoldValue<'_>) -> Result<u128> {
    match value {
        FoldValue::Missing | FoldValue::Number(Scalar::NA(_)) => {
            let payload = match template.dtype() {
                DType::Utf8 => Utf8BufferLayout::new(1, 0).exact_bytes()?,
                DType::F64 => BufferLayout::<f64>::new(1).exact_bytes()?,
                DType::F32 => BufferLayout::<f32>::new(1).exact_bytes()?,
                DType::I64 | DType::Datetime => BufferLayout::<i64>::new(1).exact_bytes()?,
                DType::I32 => BufferLayout::<i32>::new(1).exact_bytes()?,
                DType::Bool => BufferLayout::<bool>::new(1).exact_bytes()?,
            };
            checked_add_bytes(
                payload,
                ValidityLayout::new(1).exact_bytes()?,
                "fold result cells",
            )
        }
        FoldValue::Number(Scalar::F64(_)) => BufferLayout::<f64>::new(1).exact_bytes(),
        FoldValue::Number(Scalar::F32(_)) => BufferLayout::<f32>::new(1).exact_bytes(),
        FoldValue::Number(Scalar::I64(_)) => BufferLayout::<i64>::new(1).exact_bytes(),
        FoldValue::Number(Scalar::I32(_)) => BufferLayout::<i32>::new(1).exact_bytes(),
        FoldValue::Number(Scalar::Bool(_)) => BufferLayout::<bool>::new(1).exact_bytes(),
        FoldValue::Datetime(_) => BufferLayout::<i64>::new(1).exact_bytes(),
        FoldValue::Text(text) => Utf8BufferLayout::new(1, text.len()).exact_bytes(),
    }
}

impl AllocLayout for ChangedCellsLayout<'_> {
    type Output = AdmittedVec<Column>;

    fn exact_bytes(&self) -> Result<u128> {
        let mut total = 0u128;
        for (col, cell) in self.current.columns().iter().zip(self.values) {
            let value = cell.as_fold_value();
            if !same_fold_value(col.fold_value_at(0), value) {
                let bytes = single_fold_column_bytes(col, value)?;
                total = checked_add_bytes(total, bytes, "fold result cells")?;
            }
        }
        Ok(total)
    }

    fn allocate(mut self, sink: &mut AllocSink<'_, '_>) -> Result<Self::Output> {
        let mut cell_sink = sink.with_role("fold result cells");
        for (col, cell) in self.current.columns().iter().zip(self.values) {
            let value = cell.as_fold_value();
            let next = if same_fold_value(col.fold_value_at(0), value) {
                col.clone()
            } else {
                single_fold_column(col, value, &mut cell_sink)?
            };
            self.columns.push_reserved(next);
        }
        Ok(self.columns)
    }
}

impl CheckpointFold {
    pub(crate) fn seed_in(
        rows: &DataFrame,
        positions: &[usize],
        spec: &AggSpec,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<Self> {
        let (&last, prefix) = positions.split_last().expect("an open period has a fine row");
        // M16(b): allocate metadata floor for all branches before scanning any UTF-8 rows (`V-15`).
        let prev_slots = if prefix.is_empty() {
            None
        } else {
            Some(alloc_branch_slots_in(rows.width(), sink)?)
        };
        let cur_slots = alloc_branch_slots_in(rows.width(), sink)?;
        let previous = match prev_slots {
            Some(slots) => Some(build_branch_in(rows, spec, None, prefix, slots, sink)?),
            None => None,
        };
        let current = build_branch_in(rows, spec, previous.as_ref(), &[last], cur_slots, sink)?;
        Ok(Self { current, previous })
    }

    pub(crate) fn seed(
        rows: &DataFrame,
        positions: &[usize],
        spec: &AggSpec,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        debug_assert!(!positions.is_empty(), "an open period has a fine row");
        let layout = CheckpointSeedLayout::new(rows, positions, spec);
        let floor_bytes = layout.metadata_bytes()?;
        let mut scope = budget.scope();
        // M16(b): hold metadata floor before scanning any UTF-8 rows (`V-15`), then hand
        // the hold over to `AllocPlan::fund_with_holds` without dropping it (`V-05`).
        let floor_hold = scope
            .sink("fold checkpoint")
            .reserve(rows.width(), floor_bytes)?;
        let checkpoint = {
            let mut plan = AllocPlan::empty();
            let seed_tok = plan.output(layout)?;
            let funded =
                plan.fund_with_holds(&mut scope, "fold checkpoint", rows.width(), [floor_hold])?;
            funded.alloc(seed_tok)?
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
        let branch_meta = branch_metadata_bytes(input, spec, "fold checkpoint text")?;
        let values_layout = VecLayout::<FoldCellValue<FoldText>>::new(input.width());
        let columns_layout = VecLayout::<Column>::new(current.width());
        let floor_bytes = checked_add_bytes(
            checked_add_bytes(
                branch_meta,
                values_layout.exact_bytes()?,
                "fold checkpoint text",
            )?,
            columns_layout.exact_bytes()?,
            "fold checkpoint text",
        )?;

        let mut scope = budget.scope();
        // M16(b): hold metadata floor before reading any UTF-8 data (`V-15`), then size
        // retained checkpoint text and changed UTF-8 result cells in one pass and transfer
        // the floor hold directly into `AllocPlan::fund_with_holds` (`V-05`).
        let floor_hold = scope
            .sink("fold checkpoint text")
            .reserve(input.width(), floor_bytes)?;

        let (retained_text_bytes, utf8_cells_bytes) =
            size_advance_utf8(input, current, spec, base)?;
        let branch_layout = AdvanceBranchLayout {
            input,
            spec,
            base,
            metadata_bytes: branch_meta,
            retained_text_bytes,
        };

        let (branch, values, columns, utf8_cells_hold) = {
            let mut plan = AllocPlan::empty();
            let branch_tok = plan.output(branch_layout)?;
            let values_tok = plan.output(values_layout)?;
            let columns_tok = plan.output(columns_layout)?;
            let utf8_cells_tok = if utf8_cells_bytes > 0 {
                Some(plan.output(ExternalLayout::new(input.width(), utf8_cells_bytes))?)
            } else {
                None
            };
            let funded = plan.fund_with_holds(
                &mut scope,
                "fold checkpoint text",
                input.width(),
                [floor_hold],
            )?;
            let branch = funded.alloc(branch_tok)?;
            let mut values = funded.alloc(values_tok)?;
            let columns = funded.alloc(columns_tok)?;
            let utf8_cells_hold = utf8_cells_tok
                .map(|tok| funded.alloc(tok))
                .transpose()?;
            let mut finish_sink = funded.growth_sink();
            for (name, entry) in input.names().iter().zip(branch.entries()) {
                let value = entry.fold.finish_in(&mut finish_sink)?;
                if let FoldValue::Number(Scalar::I64(value)) = value.as_fold_value() {
                    check(name, value)?;
                }
                values.push_reserved(value);
            }
            (branch, values, columns, utf8_cells_hold)
        };

        let columns = {
            let mut cells_plan = AllocPlan::empty();
            let cells_tok = cells_plan.output(ChangedCellsLayout {
                current,
                values: values.as_slice(),
                columns,
            })?;
            let cells_funded = cells_plan.fund_with_holds(
                &mut scope,
                "fold result cells",
                current.width(),
                utf8_cells_hold,
            )?;
            cells_funded.alloc(cells_tok)?
        };
        drop(values);

        let row = current.same_schema_admitted(columns, current.index().clone(), &mut scope)?;
        row.admit_storage_in(&mut scope)?;
        let leases = scope.commit_leased()?;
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
    slots: BranchSlots,
    sink: &mut AllocSink<'_, '_>,
) -> Result<Branch> {
    let mut branch_sink = sink.with_role("fold checkpoint");
    let mut entries = slots.entries;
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
        entries.push_reserved(Entry { fold, text });
    }
    let (entries, directory) = entries.into_parts();
    let branch = Branch(slots.arc.init((entries, directory)));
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
    let mut builder = BufferLayout::<T>::new(1).allocate(&mut cell)?;
    builder.push(value);
    build(builder.finish()?, Validity::dense())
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
            let mut text_sink = sink.with_role("fold text bytes");
            let mut builder = Utf8BufferLayout::new(1, text.len()).allocate(&mut text_sink)?;
            builder.push(text)?;
            let str_buf = builder.finish()?;
            Column::from_str_buffer(str_buf, Validity::dense())
        }
    }
}
