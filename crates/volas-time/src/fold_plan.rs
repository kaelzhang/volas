//! A frame layer over the core column folds. Each column's immutable groups,
//! operation and storage slot are established before the first output allocation.

use std::mem::size_of;
use std::ops::Range;

use volas_core::budget::{
    capacity_overflow, try_alloc_exact_string, try_alloc_exact_vec, HeldString, MemoryBudget,
    MemoryHold, MemoryReservation,
};
use volas_core::column::fold::ColumnFold;
use volas_core::index::SharedIndex;
use volas_core::{
    Buffer, Column, ColumnView, CombineOp, DType, DataFrame, FoldPlan, Index, IndexKind,
    ReductionOptions, Result, RowGroups, SliceMode, Tz, VolasError,
};

use crate::AggSpec;

pub(crate) const ROLE: &str = "cumulated frame bytes";

pub(crate) struct FrameParts {
    pub(crate) names: Vec<String>,
    pub(crate) columns: Vec<Column>,
    pub(crate) cols_hold: MemoryHold,
    _name_res: MemoryReservation,
}

impl FrameParts {
    pub(crate) fn into_frame(self, index: Index, budget: &MemoryBudget) -> Result<DataFrame> {
        let Self {
            names,
            columns,
            cols_hold,
            _name_res,
        } = self;
        let height = index.len();
        let shared = SharedIndex::try_new_funded(index)?;
        let mut schema_res = budget.try_reserve(0, ROLE)?;
        let frame = DataFrame::try_from_funded_parts(
            names,
            columns,
            cols_hold,
            shared,
            Some(height),
            &mut schema_res,
            budget,
        )?;
        drop(schema_res);
        drop(_name_res);
        Ok(frame)
    }
}

pub(crate) type FoldPartsOutcome = std::result::Result<FrameParts, FrameFoldError>;

pub(crate) struct FrameFold<'g, 's> {
    source: &'s DataFrame,
    groups: RowGroups<'g>,
    options: ReductionOptions,
    // Declared BEFORE `_res` so `folds` frees strictly before `_res` refunds.
    folds: Vec<std::result::Result<FoldColumn<'g, 's>, (usize, VolasError)>>,
    _res: MemoryReservation,
}

enum FoldColumn<'g, 's> {
    Share,
    Reduce {
        plan: FoldPlan<'g, 's>,
        op: CombineOp,
        acc_bytes: u128,
    },
}

/// Closed output headroom and the open-period row range during cumulation.
pub(crate) struct OpenSpare {
    pub(crate) closed_groups: usize,
    pub(crate) rows: usize,
    pub(crate) open: Range<usize>,
}

impl OpenSpare {
    fn check_overflow(&self) -> Result<()> {
        let total_rows = self
            .closed_groups
            .checked_add(self.rows)
            .ok_or_else(|| capacity_overflow(ROLE))?;
        let offset_count = total_rows
            .checked_add(1)
            .ok_or_else(|| capacity_overflow(ROLE))?;
        let _ = (offset_count as u128)
            .checked_mul(size_of::<i64>() as u128)
            .ok_or_else(|| capacity_overflow(ROLE))?;
        Ok(())
    }
}

pub(crate) fn checked_add_bytes(a: u128, b: u128, role: &'static str) -> Result<u128> {
    a.checked_add(b).ok_or_else(|| capacity_overflow(role))
}

pub(crate) fn checked_array_bytes<T>(cap: usize, role: &'static str) -> Result<u128> {
    (cap as u128)
        .checked_mul(size_of::<T>() as u128)
        .ok_or_else(|| capacity_overflow(role))
}

pub(crate) fn held_name_funded(
    name: Option<&str>,
    res: &mut MemoryReservation,
    role: &'static str,
) -> Result<Option<HeldString>> {
    let Some(name) = name else {
        return Ok(None);
    };
    let mut owned = try_alloc_exact_string(name.len(), res, role)?;
    owned.push_str(name);
    let bytes = owned.capacity() as u64;
    let carved = res.carve_retained(bytes, role)?;
    Ok(Some(HeldString::try_from_reservation(owned, carved)?))
}

fn col_slice_payload_floor(
    col: &Column,
    start: usize,
    end: usize,
    spare: usize,
    role: &'static str,
) -> Result<u128> {
    let count = end - start;
    match col.view() {
        ColumnView::Str(sb, _) => Ok(sb.slice_bytes(start, end)),
        ColumnView::F64(_, _) => {
            let rows = count.checked_add(spare).ok_or_else(|| capacity_overflow(role))?;
            checked_array_bytes::<f64>(rows, role)
        }
        ColumnView::F32(_, _) => {
            let rows = count.checked_add(spare).ok_or_else(|| capacity_overflow(role))?;
            checked_array_bytes::<f32>(rows, role)
        }
        ColumnView::I64(_, _) | ColumnView::Datetime(_, _) => checked_array_bytes::<i64>(count, role),
        ColumnView::I32(_, _) => checked_array_bytes::<i32>(count, role),
        ColumnView::Bool(_, _) => checked_array_bytes::<bool>(count, role),
    }
}

/// Slice rows `[start, end)` after pre-reserving the O(1) aggregate payload floor
/// across all columns and index upfront, shrinking the preflight monotonically as
/// each column allocates so peak reservations never double-charge.
pub(crate) fn slice_rows_admitted_funded(
    frame: &DataFrame,
    start: usize,
    end: usize,
    mode: SliceMode,
    budget: &MemoryBudget,
    role: &'static str,
) -> Result<DataFrame> {
    if start > end {
        return Err(VolasError::Index(format!(
            "frame row range start {start} exceeds end {end}"
        )));
    }
    if end > frame.height() {
        return Err(VolasError::Index(format!(
            "frame row range end {end} exceeds length {}",
            frame.height()
        )));
    }
    let kept = end - start;
    if mode == SliceMode::ReadOnly && start == 0 && end == frame.height() {
        return frame.try_clone_funded(budget);
    }
    let spare = if mode == SliceMode::LiveAppend { kept } else { 0 };
    let use_slab = mode == SliceMode::ReadOnly
        && kept > 0
        && frame.width() > 1
        && frame
            .columns()
            .iter()
            .all(|c| c.dtype() == DType::F64 && !c.has_missing());
    let col_vec_bytes = checked_array_bytes::<Column>(frame.width(), role)?;
    let idx_bytes = frame.index().slice_bytes(start, end);
    if use_slab {
        let slab_elems = kept
            .checked_mul(frame.width())
            .ok_or_else(|| capacity_overflow("float slab values"))?;
        let slab_bytes = checked_array_bytes::<f64>(slab_elems, "float slab values")?;
        let total = checked_add_bytes(checked_add_bytes(col_vec_bytes, slab_bytes, role)?, idx_bytes, role)?;
        let pf = budget.try_reserve(total, role)?;
        drop(pf);
        return frame.slice_rows_funded(start, end, mode, budget);
    }
    let mut total = checked_add_bytes(col_vec_bytes, idx_bytes, role)?;
    for col in frame.columns() {
        total = checked_add_bytes(
            total,
            col_slice_payload_floor(col, start, end, spare, role)?,
            role,
        )?;
    }
    let mut preflight = budget.try_reserve(total, role)?;
    preflight.shrink(col_vec_bytes.min(u64::MAX as u128) as u64);
    let mut res = budget.try_reserve(0, role)?;
    let mut columns = try_alloc_exact_vec::<Column>(frame.width(), &mut res, role)?;
    for col in frame.columns() {
        let col_floor = col_slice_payload_floor(col, start, end, spare, role)?;
        preflight.shrink(col_floor.min(u64::MAX as u128) as u64);
        columns.push(col.slice_funded(start, end, spare, &mut res)?);
    }
    preflight.shrink(idx_bytes.min(u64::MAX as u128) as u64);
    let shared_index = SharedIndex::try_new_funded(frame.index().slice_funded(start, end, budget)?)?;
    drop(preflight);
    let col_bytes = (columns.capacity() as u128)
        .saturating_mul(size_of::<Column>() as u128)
        .min(u64::MAX as u128) as u64;
    let cols_hold = res.carve_retained(col_bytes, role)?.into_hold()?;
    drop(res);
    frame.same_schema_funded(columns, cols_hold, shared_index, budget)
}

fn own_slice_col_bytes(col: &Column, range: Range<usize>) -> Result<u128> {
    let len = range.len();
    let payload = match col.view() {
        ColumnView::Str(sb, valid) if !valid.has_nulls() => sb.slice_bytes(range.start, range.end),
        ColumnView::Str(_, _) => {
            let off_len = len.checked_add(1).ok_or_else(|| capacity_overflow(ROLE))?;
            let off = checked_array_bytes::<i64>(off_len, ROLE)?;
            let mut data = 0u128;
            for row in range {
                if let Some(s) = col.str_at(row) {
                    data = checked_add_bytes(data, s.len() as u128, ROLE)?;
                }
            }
            checked_add_bytes(off, data, ROLE)?
        }
        ColumnView::F64(_, _) => checked_array_bytes::<f64>(len, ROLE)?,
        ColumnView::F32(_, _) => checked_array_bytes::<f32>(len, ROLE)?,
        ColumnView::I64(_, _) | ColumnView::Datetime(_, _) => checked_array_bytes::<i64>(len, ROLE)?,
        ColumnView::I32(_, _) => checked_array_bytes::<i32>(len, ROLE)?,
        ColumnView::Bool(_, _) => checked_array_bytes::<bool>(len, ROLE)?,
    };
    if len > 0 && col.has_missing() {
        let words = len.div_ceil(64);
        checked_add_bytes(payload, checked_array_bytes::<u64>(words, ROLE)?, ROLE)
    } else {
        Ok(payload)
    }
}

/// Estimate byte footprint of materializing an owned row slice of `source` with `timestamps`.
pub(crate) fn own_slice_bytes(
    source: &DataFrame,
    range: Range<usize>,
    timestamps: &[i64],
) -> Result<u128> {
    let width = source.width();
    let mut total = checked_array_bytes::<i64>(timestamps.len(), ROLE)?;
    total = checked_add_bytes(total, checked_array_bytes::<Column>(width, ROLE)?, ROLE)?;
    total = checked_add_bytes(total, checked_array_bytes::<String>(width, ROLE)?, ROLE)?;
    for col in source.columns() {
        total = checked_add_bytes(total, own_slice_col_bytes(col, range.clone())?, ROLE)?;
    }
    Ok(total)
}

/// Materialize an owned row slice of `source` with datetime `timestamps` funded on `budget`.
pub(crate) fn own_slice(
    source: &DataFrame,
    range: Range<usize>,
    timestamps: &[i64],
    name: Option<&str>,
    tz: &Tz,
    budget: &MemoryBudget,
) -> Result<DataFrame> {
    own_slice_funded(source, range, timestamps, name, tz, None, budget)
}

/// Materialize an owned row slice, consuming an existing frame-level `preflight`
/// reservation monotonically column-by-column when supplied.
pub(crate) fn own_slice_funded(
    source: &DataFrame,
    range: Range<usize>,
    timestamps: &[i64],
    name: Option<&str>,
    tz: &Tz,
    preflight: Option<&mut MemoryReservation>,
    budget: &MemoryBudget,
) -> Result<DataFrame> {
    let mut owned_preflight = if preflight.is_none() {
        Some(budget.try_reserve(own_slice_bytes(source, range.clone(), timestamps)?, ROLE)?)
    } else {
        None
    };
    let mut pf = preflight.or(owned_preflight.as_mut());

    let width = source.width();
    let ts_est = checked_array_bytes::<i64>(timestamps.len(), ROLE)?;
    let col_vec_est = checked_array_bytes::<Column>(width, ROLE)?;
    let name_vec_est = checked_array_bytes::<String>(width, ROLE)?;
    if let Some(p) = pf.as_mut() {
        p.shrink(ts_est.min(u64::MAX as u128) as u64);
    }
    let mut res = budget.try_reserve(0, ROLE)?;
    let mut ts = try_alloc_exact_vec::<i64>(timestamps.len(), &mut res, ROLE)?;
    ts.extend_from_slice(timestamps);
    let ts_bytes = (ts.capacity() as u128)
        .saturating_mul(size_of::<i64>() as u128)
        .min(u64::MAX as u128) as u64;
    let ts_res = res.carve_retained(ts_bytes, ROLE)?;
    let ts_buf = Buffer::try_from_vec_with_reservation(ts, ts_res)?;
    let held_name = held_name_funded(name, &mut res, ROLE)?;
    let index =
        Index::new_funded(None, IndexKind::Datetime(ts_buf, tz.clone()), budget)?.with_held_name(held_name)?;
    if let Some(p) = pf.as_mut() {
        p.shrink(col_vec_est.min(u64::MAX as u128) as u64);
    }
    let mut columns = try_alloc_exact_vec::<Column>(width, &mut res, ROLE)?;
    for col in source.columns() {
        let col_est = own_slice_col_bytes(col, range.clone())?;
        if let Some(p) = pf.as_mut() {
            p.shrink(col_est.min(u64::MAX as u128) as u64);
        }
        let joined = Column::join_segments_funded(&[(col, range.start, range.end)], 0, &mut res)?;
        columns.push(joined);
    }
    let col_bytes = (columns.capacity() as u128)
        .saturating_mul(size_of::<Column>() as u128)
        .min(u64::MAX as u128) as u64;
    let cols_hold = res.carve_retained(col_bytes, ROLE)?.into_hold()?;
    drop(res);
    if let Some(p) = pf {
        p.shrink(name_vec_est.min(u64::MAX as u128) as u64);
    }
    let mut name_res = budget.try_reserve(0, ROLE)?;
    let mut names = try_alloc_exact_vec::<String>(width, &mut name_res, ROLE)?;
    for col_name in source.names() {
        let mut s = try_alloc_exact_string(col_name.len(), &mut name_res, ROLE)?;
        s.push_str(col_name);
        names.push(s);
    }
    drop(owned_preflight);
    let parts = FrameParts {
        names,
        columns,
        cols_hold,
        _name_res: name_res,
    };
    parts.into_frame(index, budget)
}

pub(crate) type CheckI64<'a> = dyn FnMut(&str, i64) -> Result<()> + 'a;

pub(crate) fn check_column_i64(name: &str, column: &Column, check: &mut CheckI64<'_>) -> Result<()> {
    if let volas_core::column::fold::FoldValue::Number(volas_core::Scalar::I64(value)) =
        column.fold_value_at(0)
    {
        check(name, value)?;
    }
    Ok(())
}

pub(crate) enum FrameFoldError {
    Reduction(VolasError),
    Other(VolasError),
}

impl From<VolasError> for FrameFoldError {
    fn from(error: VolasError) -> Self {
        Self::Other(error)
    }
}

impl From<FrameFoldError> for VolasError {
    fn from(error: FrameFoldError) -> Self {
        match error {
            FrameFoldError::Reduction(error) | FrameFoldError::Other(error) => error,
        }
    }
}

impl<'g, 's> FrameFold<'g, 's> {
    pub(crate) fn new(
        source: &'s DataFrame,
        groups: RowGroups<'g>,
        spec: &AggSpec,
        spare: Option<OpenSpare>,
        budget: &MemoryBudget,
    ) -> Result<Self> {
        let selects_text = |op: CombineOp, dtype| {
            op.supports(dtype) && op.result_dtype(dtype) == DType::Utf8
        };
        if let Some(spare) = &spare {
            if source.names().iter().zip(source.columns()).any(|(name, col)| {
                col.dtype() == DType::Utf8 && selects_text(spec.op_for(name), col.dtype())
            }) {
                spare.check_overflow()?;
            }
        }
        let spare_rows = spare.as_ref().map_or(0, |spare| spare.rows);
        let mut res = budget.try_reserve(0, "column fold plans")?;
        let mut folds =
            try_alloc_exact_vec(source.width(), &mut res, "column fold plans")?;
        // A first-observation fold over one retained row can borrow its text
        // storage. Mixed reductions keep independently writable output.
        let share_singleton = spare.is_none()
            && groups.covers_singleton()
            && spec.reduction_options().min_count <= 1
            && source
                .names()
                .iter()
                .all(|name| spec.op_for(name) == CombineOp::Keep);
        for (name, col) in source.names().iter().zip(source.columns()) {
            let op = spec.op_for(name);
            if share_singleton
                && col.dtype() == DType::Utf8
                && !col.has_missing()
                && selects_text(op, col.dtype())
            {
                folds.push(Ok(FoldColumn::Share));
                continue;
            }
            let bytes = match &spare {
                Some(spare) if selects_text(op, col.dtype()) => {
                    col.selected_string_bytes(op, spare.open.clone(), spec.reduction_options())?
                }
                _ => 0,
            };
            let acc_bytes = if groups.is_empty() {
                0
            } else {
                ColumnFold::<()>::heap_bytes(col.dtype(), op)
            };
            match groups.plan_fold(col, op, spec.reduction_options(), spare_rows, bytes) {
                Err((_, error @ VolasError::Memory(_))) => return Err(error),
                fold => {
                    let entry = fold.map(|plan| FoldColumn::Reduce { plan, op, acc_bytes });
                    folds.push(entry);
                }
            }
        }
        Ok(Self {
            source,
            groups,
            options: spec.reduction_options(),
            folds,
            _res: res,
        })
    }

    pub(crate) fn check(&self) -> Result<()> {
        // Iteration order breaks ties between columns in the same period.
        if let Some((_, error)) = self
            .folds
            .iter()
            .filter_map(|fold| fold.as_ref().err())
            .min_by_key(|(period, _)| *period)
        {
            return Err(error.clone());
        }
        Ok(())
    }

    pub(crate) fn output_bytes(&self) -> Result<u128> {
        let mut total = checked_array_bytes::<Column>(self.folds.len(), ROLE)?;
        total = checked_add_bytes(
            total,
            checked_array_bytes::<String>(self.source.width(), ROLE)?,
            ROLE,
        )?;
        for fold in &self.folds {
            if let Ok(FoldColumn::Reduce { plan, acc_bytes, .. }) = fold {
                total = checked_add_bytes(total, plan.output_bytes(), ROLE)?;
                total = checked_add_bytes(total, *acc_bytes, ROLE)?;
            }
        }
        Ok(total)
    }

    pub(crate) fn execute_parts_funded(
        self,
        budget: &MemoryBudget,
        preflight: Option<&mut MemoryReservation>,
        mut check_i64: Option<&mut CheckI64<'_>>,
        share_from: Option<&[Column]>,
    ) -> Result<FoldPartsOutcome> {
        let mut owned_preflight = if preflight.is_none() {
            Some(budget.try_reserve(self.output_bytes()?, ROLE)?)
        } else {
            None
        };
        let mut preflight_ref = preflight.or(owned_preflight.as_mut());

        let width = self.source.width();
        let col_vec_bytes = checked_array_bytes::<Column>(self.folds.len(), ROLE)?;
        let name_vec_bytes = checked_array_bytes::<String>(width, ROLE)?;
        if let Some(pf) = preflight_ref.as_mut() {
            pf.shrink(col_vec_bytes.min(u64::MAX as u128) as u64);
        }
        let mut col_res = budget.try_reserve(0, ROLE)?;
        let mut columns = try_alloc_exact_vec::<Column>(self.folds.len(), &mut col_res, ROLE)?;

        let Self {
            source,
            groups,
            options,
            folds,
            _res: folds_res,
        } = self;

        let mut first_error: Option<(usize, VolasError)> = None;
        let source_cols = share_from.unwrap_or_else(|| source.columns());
        let inputs = source.names().iter().zip(source_cols);
        for ((name, original), fold) in inputs.zip(folds) {
            match fold {
                Ok(FoldColumn::Share) => {
                    let mut shared = original.clone();
                    shared.admit_on(budget, ROLE)?;
                    if let Some(check) = check_i64.as_deref_mut() {
                        if let Err(err) = check_column_i64(name, &shared, check) {
                            return Ok(Err(err.into()));
                        }
                    }
                    columns.push(shared);
                }
                Ok(FoldColumn::Reduce {
                    plan,
                    op,
                    acc_bytes,
                }) => {
                    let col_bytes = plan.output_bytes().saturating_add(acc_bytes);
                    if let Some(pf) = preflight_ref.as_mut() {
                        pf.shrink(col_bytes.min(u64::MAX as u128) as u64);
                    }
                    match plan.execute_funded_in(&mut col_res, budget) {
                        Ok(column) => {
                            if let Some(check) = check_i64.as_deref_mut() {
                                if let Err(err) = check_column_i64(name, &column, check) {
                                    return Ok(Err(err.into()));
                                }
                            }
                            columns.push(column);
                        }
                        Err(error @ VolasError::Memory(_)) => return Err(error),
                        Err(error) => {
                            if groups.len() <= 1 {
                                return Ok(Err(FrameFoldError::Reduction(error)));
                            }
                            let (period, err) =
                                earliest_failing_group(groups, original, op, options, error, budget)?;
                            if period == 0 {
                                return Ok(Err(FrameFoldError::Reduction(err)));
                            }
                            if first_error
                                .as_ref()
                                .is_none_or(|(earliest, _)| period < *earliest)
                            {
                                first_error = Some((period, err));
                            }
                        }
                    }
                }
                Err((_, error @ VolasError::Memory(_))) => return Err(error),
                Err((0, error)) => return Ok(Err(FrameFoldError::Reduction(error))),
                Err((period, error)) => {
                    if first_error
                        .as_ref()
                        .is_none_or(|(earliest, _)| period < *earliest)
                    {
                        first_error = Some((period, error));
                    }
                }
            }
        }
        drop(folds_res);
        if let Some((_, error)) = first_error {
            return Ok(Err(FrameFoldError::Reduction(error)));
        }
        if let Some(pf) = preflight_ref {
            pf.shrink(name_vec_bytes.min(u64::MAX as u128) as u64);
        }
        let mut name_res = budget.try_reserve(0, ROLE)?;
        let mut names = try_alloc_exact_vec::<String>(width, &mut name_res, ROLE)?;
        for name in source.names() {
            let mut s = try_alloc_exact_string(name.len(), &mut name_res, ROLE)?;
            s.push_str(name);
            names.push(s);
        }
        let col_bytes = (columns.capacity() as u128)
            .saturating_mul(size_of::<Column>() as u128)
            .min(u64::MAX as u128) as u64;
        let cols_hold = col_res.carve_retained(col_bytes, ROLE)?.into_hold()?;
        drop(col_res);
        drop(owned_preflight);
        Ok(Ok(FrameParts {
            names,
            columns,
            cols_hold,
            _name_res: name_res,
        }))
    }

    pub(crate) fn execute(
        self,
        index: Index,
        budget: &MemoryBudget,
        check_i64: Option<&mut CheckI64<'_>>,
    ) -> std::result::Result<DataFrame, FrameFoldError> {
        if check_i64.is_none() {
            self.check()?;
        }
        let parts = self.execute_parts_funded(budget, None, check_i64, None)??;
        parts.into_frame(index, budget).map_err(Into::into)
    }
}

fn earliest_failing_group(
    groups: RowGroups<'_>,
    col: &Column,
    op: CombineOp,
    options: ReductionOptions,
    full_error: VolasError,
    budget: &MemoryBudget,
) -> Result<(usize, VolasError)> {
    let mut lo = 1usize;
    let mut hi = groups.len();
    let mut best: Option<VolasError> = None;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        match groups.prefix(mid).plan_fold(col, op, options, 0, 0) {
            Err((_, err @ VolasError::Memory(_))) => return Err(err),
            Err((_, err)) => {
                best = Some(err);
                hi = mid;
            }
            Ok(plan) => match plan.execute_funded(budget) {
                Ok(_) => lo = mid + 1,
                Err(err @ VolasError::Memory(_)) => return Err(err),
                Err(err) => {
                    best = Some(err);
                    hi = mid;
                }
            },
        }
    }
    Ok((lo - 1, best.unwrap_or(full_error)))
}

pub(crate) struct GridLabels<'a> {
    keys: &'a [i64],
    capacity: usize,
}

impl<'a> GridLabels<'a> {
    pub(crate) fn new(keys: &'a [i64], capacity: usize) -> Self {
        Self { keys, capacity }
    }

    pub(crate) fn bytes(&self) -> Result<u128> {
        checked_array_bytes::<i64>(self.capacity, ROLE)
    }

    pub(crate) fn execute(
        self,
        name: Option<&str>,
        tz: &Tz,
        budget: &MemoryBudget,
    ) -> Result<Index> {
        let mut res = budget.try_reserve(0, ROLE)?;
        let mut keys = try_alloc_exact_vec::<i64>(self.capacity, &mut res, ROLE)?;
        keys.extend_from_slice(self.keys);
        let key_bytes = (keys.capacity() as u128)
            .saturating_mul(size_of::<i64>() as u128)
            .min(u64::MAX as u128) as u64;
        let key_res = res.carve_retained(key_bytes, ROLE)?;
        let buf = Buffer::try_from_vec_with_reservation(keys, key_res)?;
        let held_name = held_name_funded(name, &mut res, ROLE)?;
        Index::new_funded(None, IndexKind::Datetime(buf, tz.clone()), budget)?
            .with_held_name(held_name)
    }
}

pub(crate) struct RowPositions {
    // Field order is load-bearing: `values` drops strictly before `_res` refunds.
    values: Vec<usize>,
    _res: MemoryReservation,
}

impl RowPositions {
    pub(crate) fn as_slice(&self) -> &[usize] {
        &self.values
    }
}

pub(crate) fn row_positions(rows: usize, budget: &MemoryBudget) -> Result<RowPositions> {
    let mut res = budget.try_reserve(0, "period row positions")?;
    let mut values = try_alloc_exact_vec::<usize>(rows, &mut res, "period row positions")?;
    for row in 0..rows {
        values.push(row);
    }
    Ok(RowPositions { values, _res: res })
}

/// An open period may hold an unrepresentable sum until it is requested or
/// closes. Failures building the result frame must reach the caller immediately.
pub(crate) fn defer_overflow<T>(
    value: std::result::Result<T, FrameFoldError>,
) -> Result<Option<T>> {
    match value {
        Ok(value) => Ok(Some(value)),
        Err(FrameFoldError::Reduction(VolasError::Overflow(_) | VolasError::PrecisionLoss(_))) => {
            Ok(None)
        }
        Err(error) => Err(error.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CombineOp;

    #[test]
    fn source_generation_exhaustion_is_reported_immediately() {
        let error = VolasError::Overflow("source generation sequence exhausted".into());
        assert!(matches!(
            defer_overflow::<()>(Err(error.into())),
            Err(VolasError::Overflow(message)) if message == "source generation sequence exhausted"
        ));
    }

    #[test]
    fn open_reduction_overflow_can_be_deferred() {
        let source = DataFrame::new(
            vec!["volume".into()],
            vec![Column::i64(vec![i64::MAX, 1])],
            None,
        )
        .unwrap();
        let groups = RowGroups::single(&[0, 1], 2).unwrap();
        let budget = MemoryBudget::tracked();
        let fold = FrameFold::new(
            &source,
            groups,
            &AggSpec::new(CombineOp::Sum, []),
            None,
            &budget,
        )
        .unwrap();
        let index = Index::positional(1).unwrap();

        assert!(matches!(
            defer_overflow(fold.execute(index, &budget, None)),
            Ok(None)
        ));
        assert_eq!(budget.report().reserved_bytes, 0);
    }

    #[test]
    fn frame_fold_refuses_an_unrepresentable_string_reservation() {
        let source = DataFrame::new(
            vec!["s".into()],
            vec![Column::str(vec!["x".into()])],
            None,
        )
        .unwrap();
        let groups = RowGroups::single(&[0], 1).unwrap();
        let budget = MemoryBudget::tracked();
        let spare = OpenSpare {
            closed_groups: 1,
            rows: usize::MAX,
            open: 0..1,
        };
        assert!(matches!(
            FrameFold::new(
                &source,
                groups,
                &AggSpec::new(CombineOp::Replace, []),
                Some(spare),
                &budget
            ),
            Err(VolasError::Overflow(_))
        ));
    }

    #[test]
    fn frame_fold_rejects_impossible_offsets_before_reading_the_open_bucket() {
        let source = DataFrame::new(
            vec!["s".into()],
            vec![Column::str(vec!["x".into()])],
            None,
        )
        .unwrap();
        let groups = RowGroups::single(&[0], 1).unwrap();
        // The endpoint reader reports Shape for this range. A capacity
        // refusal must arrive before the planner even inspects the endpoint.
        let budget = MemoryBudget::with_cap(1);
        for rows in [usize::MAX, 1] {
            let spare = OpenSpare {
                closed_groups: 1,
                rows,
                open: 1..2,
            };
            let result = FrameFold::new(
                &source,
                groups,
                &AggSpec::new(CombineOp::Replace, []),
                Some(spare),
                &budget,
            );
            assert!(
                match rows {
                    usize::MAX => matches!(&result, Err(VolasError::Overflow(_))),
                    _ => matches!(&result, Err(VolasError::Memory(_))),
                },
                "expected capacity refusal before endpoint access, got {:?}",
                result.err(),
            );
        }
        assert_eq!(budget.report().reserved_bytes, 0);
    }

    #[test]
    fn a_wide_fold_respects_the_working_set_cap() {
        let width = 32;
        let frame = DataFrame::new(
            (0..width).map(|i| format!("column{i}")).collect(),
            (0..width).map(|i| Column::i64(vec![i as i64])).collect(),
            None,
        )
        .unwrap();
        let groups = RowGroups::single(&[0], 1).unwrap();
        let budget = MemoryBudget::with_cap(256);
        assert!(matches!(
            FrameFold::new(
                &frame,
                groups,
                &AggSpec::new(CombineOp::Replace, []),
                None,
                &budget
            ),
            Err(VolasError::Memory(_)),
        ));
        assert_eq!(budget.report().reserved_bytes, 0);
        assert_eq!(frame.columns()[31].as_i64().unwrap(), [31]);
    }
}
