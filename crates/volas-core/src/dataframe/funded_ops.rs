//! AR7 quantized-reservation `DataFrame` operators: derivations, projections,
//! slicing, compaction, index transformations, reductions, and membership.

use std::collections::HashMap;

use crate::budget::{
    capacity_overflow, try_alloc_exact_string, try_alloc_exact_vec, try_push_exact_vec,
    FundedStrBuilder, FundedValidityBuilder, MemoryBudget as Ar7Budget, MemoryReservation,
    ReservationHashMap, ReservationHashSet,
};
use crate::buffer::Buffer;
use crate::column::reduce::{reduction_special, BoolReduction, Reduction, ReductionOptions};
use crate::column::{Column, ColumnIdentity, ColumnView, DuplicateKeep, MembershipInput, Scalar};
use crate::dtype::DType;
use crate::error::{Result, VolasError};
use crate::index::{Index, IndexKind, RowStride, SharedIndex};
use crate::missing::{joint_cell_fact, CellFact, JointCellFact, NanPolicy};
use crate::numeric::{
    binary_supertype, cmp_i64_f64, exact_into, i64_to_f64_exact, in_f64_domain, outside_f64_domain,
    ExactTarget, ExactValue,
};
use crate::series::Series;
use crate::strbuf::StrBuffer;
use crate::validity::Validity;

use super::funded::{
    carve_buffer, carve_vec_cols_hold, clone_columns_funded, clone_names_funded,
    held_string_funded, validate_schema_names_funded,
};
use super::reduce::DESCRIBE_LABELS;
use super::{admit_layout, CellWrite, DataFrame, SliceMode};

fn str_index_funded<'a>(
    names: impl ExactSizeIterator<Item = &'a str> + Clone, budget: &Ar7Budget,
) -> Result<Index> {
    let payload: u128 = names.clone().map(|s| s.len() as u128).sum();
    let data_len = usize::try_from(payload).map_err(|_| capacity_overflow("index string bytes"))?;
    let mut res = budget.try_reserve(0, "index string bytes")?;
    let mut builder = FundedStrBuilder::try_with_capacity(names.len(), data_len, &mut res)?;
    for name in names { builder.try_push(name)?; }
    let strbuf = builder.finish()?;
    drop(res);
    Index::new_funded(None, IndexKind::Str(strbuf), budget)
}

fn validate_take_funded(index: &Index, rows: &[usize], budget: &Ar7Budget) -> Result<()> {
    crate::bounds::check_positions(rows.iter().copied(), index.len(), "index selection position")?;
    let dup_err = |kind: &str| VolasError::Value(format!(
        "cannot use a {kind} column with duplicate labels as an index (label access assumes unique labels)"
    ));
    let has_dups = |budget: &Ar7Budget| -> Result<bool> {
        if rows.len() <= 1 { return Ok(false); }
        if rows.len() > index.len() { return Ok(true); }
        if rows.windows(2).all(|w| w[0] < w[1]) || rows.windows(2).all(|w| w[0] > w[1]) {
            return Ok(false);
        }
        let mut seen = ReservationHashSet::<usize>::try_with_capacity(0, budget, "index selection positions")?;
        for &pos in rows { if !seen.try_insert(pos)? { return Ok(true); } }
        Ok(false)
    };
    match index.kind() {
        IndexKind::Datetime(_, _) if !rows.windows(2).all(|w| w[0] < w[1]) => {
            if has_dups(budget)? { return Err(dup_err("datetime")); }
            Err(VolasError::Value("a DatetimeIndex must be strictly increasing (monotonic, time-sorted); sort the rows by time first".into()))
        }
        IndexKind::Datetime(_, _) => Ok(()),
        IndexKind::Str(_) => if has_dups(budget)? { Err(dup_err("str")) } else { Ok(()) },
        IndexKind::Range { .. } | IndexKind::IntRange(_) | IndexKind::Int64(_) => {
            if has_dups(budget)? { Err(dup_err("int64")) } else { Ok(()) }
        }
    }
}

fn copy_membership_input<'a>(input: &MembershipInput<'a>) -> MembershipInput<'a> {
    match *input {
        MembershipInput::Column(col) => MembershipInput::Column(col),
        MembershipInput::Values(vals) => MembershipInput::Values(vals),
        MembershipInput::U64s { values, has_na } => MembershipInput::U64s { values, has_na },
    }
}

fn scalar_as_f64(value: Scalar) -> Result<f64> {
    Ok(match value {
        Scalar::F64(x) => x,
        Scalar::F32(x) => f64::from(x),
        Scalar::I32(x) => f64::from(x),
        Scalar::Bool(x) => f64::from(u8::from(x)),
        Scalar::I64(x) if in_f64_domain(x) => x as f64,
        Scalar::I64(x) => return Err(outside_f64_domain(x, "reduction")),
        Scalar::NA(_) => unreachable!("participating numeric value"),
    })
}

fn column_from_scalars_funded(parts: &[(DType, Scalar)], budget: &Ar7Budget) -> Result<Column> {
    if let Some((dtype, _)) = parts.iter().find(|(d, v)| {
        matches!(d, DType::Utf8 | DType::Datetime) || matches!(v.dtype(), DType::Utf8 | DType::Datetime)
    }) {
        return Err(VolasError::DType(format!("cannot materialize {dtype} as a numeric or bool reduction result")));
    }
    let target = if !parts.is_empty() && parts.iter().all(|p| p.0 == DType::Bool) {
        DType::Bool
    } else {
        parts.iter().map(|p| p.0).reduce(binary_supertype).unwrap_or(DType::F64)
    };
    column_from_scalars_with_target_funded(target, parts, budget)
}

fn column_from_scalars_with_target_funded(
    target: DType, parts: &[(DType, Scalar)], budget: &Ar7Budget,
) -> Result<Column> {
    let n = parts.len();
    let mut res = budget.try_reserve(0, "scalar reduction column")?;
    let validity = if parts.iter().any(|&(_, s)| matches!(s, Scalar::NA(_))) {
        Validity::try_from_flags_funded(parts.iter().map(|&(_, s)| !matches!(s, Scalar::NA(_))), &mut res)?
    } else {
        Validity::dense()
    };
    let to_exact = |s: Scalar| match s {
        Scalar::F64(x) => ExactValue::Float(x),
        Scalar::F32(x) => ExactValue::Float(f64::from(x)),
        Scalar::I64(x) => ExactValue::Int(i128::from(x)),
        Scalar::I32(x) => ExactValue::Int(i128::from(x)),
        Scalar::Bool(b) => ExactValue::Int(i128::from(b)),
        Scalar::NA(_) => unreachable!(),
    };
    macro_rules! build_num {
        ($ty:ty, $ctor:ident, $convert:expr) => {{
            let mut vals = try_alloc_exact_vec::<$ty>(n, &mut res, "scalar reduction column")?;
            for &(_, s) in parts { vals.push($convert(s)?); }
            Column::$ctor(carve_buffer(vals, &mut res, "scalar reduction column")?, validity)
        }};
    }
    match target {
        DType::F64 => build_num!(f64, from_f64_buffer, |s| Ok::<f64, VolasError>(match s {
            Scalar::NA(_) => 0.0, Scalar::F64(x) => x, Scalar::F32(x) => f64::from(x),
            other => exact_into(to_exact(other), ExactTarget::F64)?.as_f64(),
        })),
        DType::F32 => build_num!(f32, from_f32_buffer, |s| Ok::<f32, VolasError>(match s {
            Scalar::NA(_) => 0.0, Scalar::F32(x) => x,
            other => exact_into(to_exact(other), ExactTarget::F32)?.as_f32(),
        })),
        DType::I64 => build_num!(i64, from_i64_buffer, |s| Ok::<i64, VolasError>(match s {
            Scalar::NA(_) => 0, Scalar::I64(x) => x, Scalar::I32(x) => i64::from(x), Scalar::Bool(b) => i64::from(b),
            other => exact_into(to_exact(other), ExactTarget::I64)?.as_i64(),
        })),
        DType::I32 => build_num!(i32, from_i32_buffer, |s| Ok::<i32, VolasError>(match s {
            Scalar::NA(_) => 0, Scalar::I32(x) => x, Scalar::Bool(b) => i32::from(b),
            other => exact_into(to_exact(other), ExactTarget::I32)?.as_i32(),
        })),
        DType::Bool => build_num!(bool, from_bool_buffer, |s| match s {
            Scalar::NA(_) => Ok(false), Scalar::Bool(b) => Ok(b),
            other => Err(VolasError::DType(format!("cannot store {} values in a bool column", other.dtype()))),
        }),
        other => Err(VolasError::DType(format!("cannot materialize {other} as a numeric or bool reduction result"))),
    }
}

fn paired_reduce_funded(
    left: &Column, right: &Column, operation: Reduction, options: ReductionOptions, budget: &Ar7Budget,
) -> Result<Scalar> {
    let classify = |row: usize| joint_cell_fact([left.cell_fact_in_bounds(row), right.cell_fact_in_bounds(row)]);
    let is_val = |f: JointCellFact| matches!(
        f, JointCellFact::Finite | JointCellFact::PositiveInfinity | JointCellFact::NegativeInfinity | JointCellFact::MixedInfinity
    );
    let (mut count, mut has_na, mut has_nan, mut has_inf) = (0usize, false, false, false);
    for row in 0..left.len() {
        match classify(row) {
            JointCellFact::Na => has_na = true,
            JointCellFact::Nan if options.nan_policy == NanPolicy::Omit => {}
            JointCellFact::Nan => { has_nan = true; count += 1; }
            JointCellFact::Finite => count += 1,
            _ => { has_inf = true; count += 1; }
        }
    }
    if let Some(special) = reduction_special(DType::F64, count, has_na, has_nan, options, operation.minimum_observations())? {
        if matches!(special, Scalar::NA(_)) && (left.dtype() == DType::I64 || right.dtype() == DType::I64) {
            for row in 0..left.len() {
                if is_val(classify(row)) {
                    scalar_as_f64(left.numeric_scalar_at(row)?)?;
                    scalar_as_f64(right.numeric_scalar_at(row)?)?;
                }
            }
        }
        return Ok(special);
    }
    let mut scratch = budget.try_reserve(0, "paired reduction values")?;
    let mut l_vals = try_alloc_exact_vec::<f64>(count, &mut scratch, "paired reduction values")?;
    let mut r_vals = try_alloc_exact_vec::<f64>(count, &mut scratch, "paired reduction values")?;
    for row in 0..left.len() {
        if is_val(classify(row)) {
            l_vals.push(scalar_as_f64(left.numeric_scalar_at(row)?)?);
            r_vals.push(scalar_as_f64(right.numeric_scalar_at(row)?)?);
        }
    }
    let spill = budget.try_spill_budget("paired reduction spill")?;
    let spill_err = |_| budget.spill_refusal_error("paired reduction spill");
    let value = if has_inf {
        f64::NAN
    } else {
        match operation {
            Reduction::Corr => volas_numeric::moments::try_corr(&l_vals, &r_vals, &spill).map_err(spill_err)?,
            Reduction::Cov { ddof } => volas_numeric::moments::try_cov(&l_vals, &r_vals, ddof, &spill).map_err(spill_err)?,
            _ => unreachable!("pairwise only supports Corr and Cov"),
        }
    };
    drop(spill); drop(l_vals); drop(r_vals); drop(scratch);
    Ok(Scalar::F64(value))
}

fn reduce_all_minmax_mixed_i64_f64(values: &[Scalar], want_max: bool, options: ReductionOptions) -> Result<Scalar> {
    let (mut count, mut has_na, mut has_nan) = (0usize, false, false);
    let mut best: Option<Scalar> = None;
    let cmp_s = |a: Scalar, b: Scalar| match (a, b) {
        (Scalar::I64(x), Scalar::I64(y)) => x.cmp(&y),
        (Scalar::I64(x), other) => cmp_i64_f64(x, scalar_as_f64(other).expect("non-i64")).expect("non-NaN"),
        (other, Scalar::I64(y)) => cmp_i64_f64(y, scalar_as_f64(other).expect("non-i64")).expect("non-NaN").reverse(),
        (x, y) => scalar_as_f64(x).expect("non-i64").total_cmp(&scalar_as_f64(y).expect("non-i64")),
    };
    for &value in values {
        match joint_cell_fact([CellFact::of_scalar(value)]) {
            JointCellFact::Na => has_na = true,
            JointCellFact::Nan if options.nan_policy == NanPolicy::Omit => {}
            JointCellFact::Nan => { has_nan = true; count += 1; }
            _ => {
                count += 1;
                best = Some(match best {
                    None => value,
                    Some(cur) if (want_max && cmp_s(value, cur).is_gt()) || (!want_max && cmp_s(value, cur).is_lt()) => value,
                    Some(cur) => cur,
                });
            }
        }
    }
    let op = if want_max { Reduction::Max } else { Reduction::Min };
    if let Some(special) = reduction_special(DType::F64, count, has_na, has_nan, options, op.minimum_observations())? {
        return Ok(special);
    }
    match best.expect("non-empty extreme") {
        Scalar::I64(x) => Ok(Scalar::F64(i64_to_f64_exact(x).ok_or_else(|| {
            VolasError::PrecisionLoss(format!("reduction: {x} is not exactly representable as float64"))
        })?)),
        other => Ok(Scalar::F64(scalar_as_f64(other)?)),
    }
}

impl DataFrame {
    /// Apply `apply` to every column on `budget`, returning a same-schema `DataFrame`.
    #[doc(hidden)]
    pub fn map_columns_funded<E>(
        &self, budget: &Ar7Budget,
        mut apply: impl FnMut(usize, &Column, &Ar7Budget) -> std::result::Result<Column, E>,
    ) -> Result<std::result::Result<DataFrame, E>> {
        let mut res = budget.try_reserve(0, "frame columns")?;
        let mut columns = try_alloc_exact_vec::<Column>(self.width(), &mut res, "frame columns")?;
        for (pos, col) in self.columns.iter().enumerate() {
            match apply(pos, col, budget) {
                Ok(out) => columns.push(out),
                Err(err) => return Ok(Err(err)),
            }
        }
        let cols_hold = carve_vec_cols_hold(&columns, &mut res, "frame columns")?;
        Ok(Ok(self.same_schema_funded(columns, cols_hold, self.index.clone(), budget)?))
    }

    /// Materialize rows `[start, end)` with [`SliceMode::ReadOnly`] (contiguous f64 slab
    /// packing) or [`SliceMode::LiveAppend`] (1x trailing spare) on an AR7 `budget`.
    #[doc(hidden)]
    pub fn slice_rows_funded(&self, start: usize, end: usize, mode: SliceMode, budget: &Ar7Budget) -> Result<DataFrame> {
        let kept = crate::bounds::check_range(start, end, self.height, "frame row range")?;
        if mode == SliceMode::ReadOnly && start == 0 && end == self.height {
            return self.try_clone_funded(budget);
        }
        let spare = if mode == SliceMode::LiveAppend { kept } else { 0 };
        let use_slab = mode == SliceMode::ReadOnly && kept > 0 && self.width() > 1
            && self.columns.iter().all(|c| c.dtype() == DType::F64 && !c.has_missing());
        let mut res = budget.try_reserve(0, "frame slice bytes")?;
        let mut columns = try_alloc_exact_vec::<Column>(self.width(), &mut res, "frame columns")?;
        if use_slab {
            let total = kept.checked_mul(self.width()).ok_or_else(|| capacity_overflow("float slab values"))?;
            let mut slab_res = budget.try_reserve(0, "float slab values")?;
            let mut values = try_alloc_exact_vec::<f64>(total, &mut slab_res, "float slab values")?;
            for col in &self.columns { values.extend_from_slice(&col.as_f64().expect("floats")[start..end]); }
            let view = Buffer::try_slab_with_reservation(values, slab_res)?;
            for (i, col) in self.columns.iter().enumerate() {
                let buf = view(i * kept..(i + 1) * kept, col.known_has_nan() == Some(false), col.known_input_fact())
                    .expect("complete slab range");
                columns.push(Column::from_f64_buffer(buf, Validity::dense())?);
            }
        } else {
            for col in &self.columns { columns.push(col.slice_funded(start, end, spare, &mut res)?); }
        }
        let shared_index = SharedIndex::try_new_funded(self.index.slice_funded(start, end, budget)?)?;
        let cols_hold = carve_vec_cols_hold(&columns, &mut res, "frame columns")?;
        self.same_schema_funded(columns, cols_hold, shared_index, budget)
    }

    /// Atomically compact this frame to `[start, end)` with `index` funded on `budget`.
    #[doc(hidden)]
    pub fn compact_tail_funded(&mut self, start: usize, end: usize, mut index: Index, budget: &Ar7Budget) -> Result<()> {
        let kept = crate::bounds::check_range(start, end, self.height, "compact slice")?;
        index.validate()?;
        if index.len() != kept {
            return Err(VolasError::Shape(format!("index length {} != compacted height {kept}", index.len())));
        }
        index.admit_on(budget, "compact slice")?;
        let mut res = budget.try_reserve(0, "compact slice")?;
        let mut replacements: Vec<(usize, Column)> = Vec::new();
        for (pos, col) in self.columns.iter().enumerate() {
            if !col.can_compact_in_place(start, end, 0) {
                let rep = col.slice_funded(start, end, 0, &mut res)?;
                try_push_exact_vec(&mut replacements, (pos, rep), &mut res, "compact slice")?;
            }
        }
        self.index.replace_funded(index)?;
        let mut iter = replacements.into_iter().peekable();
        for (pos, col) in self.columns.iter_mut().enumerate() {
            if let Some((_, rep)) = iter.next_if(|&(idx, _)| idx == pos) { *col = rep; }
            else { col.compact_in_place(start, end); }
        }
        drop(iter); drop(res);
        self.height = kept;
        #[cfg(debug_assertions)]
        self.debug_check();
        Ok(())
    }

    /// Gather rows at `rows` funded on an AR7 `budget`.
    #[doc(hidden)]
    pub fn take_funded(&self, rows: &[usize], budget: &Ar7Budget) -> Result<Self> {
        validate_take_funded(&self.index, rows, budget)?;
        let shared_index = SharedIndex::try_new_funded(self.index.take_funded(rows, budget)?)?;
        let mut res = budget.try_reserve(0, "selected frame columns")?;
        let mut columns = try_alloc_exact_vec::<Column>(self.width(), &mut res, "frame columns")?;
        for col in &self.columns { columns.push(col.gather_funded(rows, &mut res)?); }
        let cols_hold = carve_vec_cols_hold(&columns, &mut res, "frame columns")?;
        self.same_schema_funded(columns, cols_hold, shared_index, budget)
    }

    /// Gather a positional stride funded on an AR7 `budget`.
    #[doc(hidden)]
    pub fn take_data_stride_funded(&self, rows: RowStride, budget: &Ar7Budget) -> Result<Self> {
        rows.check(self.height)?;
        let (first, len, step) = rows.parts();
        if let Some(mut index) = self.strided_index_without_label_storage(rows)? {
            let mut res = budget.try_reserve(0, "selected frame columns")?;
            if let Some(name) = index.name() {
                let held = held_string_funded(name, &mut res, "index name")?;
                index = index.with_held_name(Some(held))?;
            }
            let shared_index = SharedIndex::try_new_funded(index)?;
            let mut columns = try_alloc_exact_vec::<Column>(self.width(), &mut res, "frame columns")?;
            if step == 1 || len <= 1 {
                let end = first.saturating_add(len);
                for col in &self.columns { columns.push(col.slice_funded(first, end, 0, &mut res)?); }
            } else {
                let mut pos_res = budget.try_reserve(0, "gather positions")?;
                let mut positions = try_alloc_exact_vec::<usize>(len, &mut pos_res, "gather positions")?;
                positions.extend(rows.iter());
                for col in &self.columns { columns.push(col.gather_funded(&positions, &mut res)?); }
                drop(positions); drop(pos_res);
            }
            let cols_hold = carve_vec_cols_hold(&columns, &mut res, "frame columns")?;
            return self.same_schema_funded(columns, cols_hold, shared_index, budget);
        }
        let mut pos_res = budget.try_reserve(0, "gather positions")?;
        let mut positions = try_alloc_exact_vec::<usize>(len, &mut pos_res, "gather positions")?;
        positions.extend(rows.iter());
        let out = self.take_funded(&positions, budget)?;
        drop(positions); drop(pos_res);
        Ok(out)
    }

    /// Project columns `names` over rows `[start, end)` funded on an AR7 `budget`.
    #[doc(hidden)]
    pub fn project_funded(&self, names: &[String], start: usize, end: usize, budget: &Ar7Budget) -> Result<Self> {
        let start = start.min(self.height);
        let end = end.max(start).min(self.height);
        let whole = start == 0 && end == self.height;
        if names == self.names() {
            if whole { return self.try_clone_funded(budget); }
            let shared_index = SharedIndex::try_new_funded(self.index.slice_funded(start, end, budget)?)?;
            let mut res = budget.try_reserve(0, "projected frame columns")?;
            let mut columns = try_alloc_exact_vec::<Column>(self.width(), &mut res, "projected frame columns")?;
            for col in &self.columns { columns.push(col.slice_funded(start, end, 0, &mut res)?); }
            let cols_hold = carve_vec_cols_hold(&columns, &mut res, "projected frame columns")?;
            return self.same_schema_funded(columns, cols_hold, shared_index, budget);
        }
        validate_schema_names_funded(names.iter().map(String::as_str), |n| self.require_column_pos(n).map(drop), budget)?;
        let mut res = budget.try_reserve(0, "projected frame columns")?;
        let mut columns = try_alloc_exact_vec::<Column>(names.len(), &mut res, "projected frame columns")?;
        let index = if whole {
            for name in names { columns.push(self.columns[self.name_to_idx[name]].clone()); }
            self.index.clone()
        } else {
            for name in names { columns.push(self.columns[self.name_to_idx[name]].slice_funded(start, end, 0, &mut res)?); }
            SharedIndex::try_new_funded(self.index.slice_funded(start, end, budget)?)?
        };
        let cols_hold = carve_vec_cols_hold(&columns, &mut res, "projected frame columns")?;
        let out_names = clone_names_funded(names.len(), names.iter().map(String::as_str), &mut res)?;
        Self::assemble_schema_funded(out_names, columns, cols_hold, index, end - start, Some(&mut res), budget)
    }

    /// Rename columns according to `mapping` funded on an AR7 `budget`.
    #[doc(hidden)]
    pub fn rename_funded(&self, mapping: &HashMap<String, String>, budget: &Ar7Budget) -> Result<DataFrame> {
        let renamed = self.names.iter().map(|n| mapping.get(n).unwrap_or(n).as_str());
        validate_schema_names_funded(renamed.clone(), |_| Ok(()), budget)?;
        let mut res = budget.try_reserve(0, "renamed frame columns")?;
        let out_names = clone_names_funded(self.width(), renamed, &mut res)?;
        let (columns, cols_hold) = clone_columns_funded(&self.columns, &mut res, "renamed frame columns")?;
        Self::assemble_schema_funded(out_names, columns, cols_hold, self.index.clone(), self.height, Some(&mut res), budget)
    }

    /// Replace an existing column or insert a new column funded on an AR7 `budget`.
    #[doc(hidden)]
    pub fn set_column_funded(&mut self, name: &str, mut col: Column, budget: &Ar7Budget) -> Result<()> {
        admit_layout(name, &col)?;
        let height = if self.columns.is_empty() && self.height == 0 { col.len() } else { self.height };
        if col.len() != height {
            return Err(VolasError::Shape(format!("new column \"{name}\" has length {} but frame height is {height}", col.len())));
        }
        col.admit_on(budget, "frame column")?;
        if let Some(pos) = self.column_pos(name) {
            self.columns[pos] = col;
            #[cfg(debug_assertions)]
            self.debug_check();
            return Ok(());
        }
        let width = self.width().checked_add(1).ok_or_else(|| capacity_overflow("frame columns"))?;
        let mut res = budget.try_reserve(0, "frame columns")?;
        let mut columns = try_alloc_exact_vec::<Column>(width, &mut res, "frame columns")?;
        for existing in &self.columns { columns.push(existing.clone()); }
        columns.push(col);
        let cols_hold = carve_vec_cols_hold(&columns, &mut res, "frame columns")?;
        let index = if height == self.height { self.index.clone() } else { SharedIndex::try_new_funded(Index::positional(height)?)? };
        let out_names = clone_names_funded(width, self.names.iter().map(String::as_str).chain(std::iter::once(name)), &mut res)?;
        *self = Self::assemble_schema_funded(out_names, columns, cols_hold, index, height, Some(&mut res), budget)?;
        #[cfg(debug_assertions)]
        self.debug_check();
        Ok(())
    }

    /// Move column `name` into the row index funded on an AR7 `budget`.
    #[doc(hidden)]
    pub fn set_index_funded(&self, name: &str, budget: &Ar7Budget) -> Result<Self> {
        let pos = self.require_column_pos(name)?;
        let labels = &self.columns[pos];
        labels.dtype().check_label()?;
        let mut res = budget.try_reserve(0, "set_index")?;
        let held_name = held_string_funded(name, &mut res, "index name")?;
        let labels_idx = if labels.dtype() == DType::I32 {
            let widened = labels.convert_lossless_funded(DType::I64, budget)?;
            Index::from_column_tz_funded(&widened, crate::Tz::Naive, budget)?
        } else {
            Index::from_column_tz_funded(labels, crate::Tz::Naive, budget)?
        };
        let index = SharedIndex::try_new_funded(labels_idx.with_held_name(Some(held_name))?)?;
        let width = self.width() - 1;
        let out_names = clone_names_funded(
            width, self.names.iter().enumerate().filter(|&(i, _)| i != pos).map(|(_, n)| n.as_str()), &mut res,
        )?;
        let mut columns = try_alloc_exact_vec::<Column>(width, &mut res, "set_index frame columns")?;
        for (i, col) in self.columns.iter().enumerate() { if i != pos { columns.push(col.clone()); } }
        let cols_hold = carve_vec_cols_hold(&columns, &mut res, "set_index frame columns")?;
        Self::assemble_schema_funded(out_names, columns, cols_hold, index, self.height, Some(&mut res), budget)
    }

    /// Reset the index to positional `0..height`, optionally prepending old labels as `label`.
    #[doc(hidden)]
    pub fn reset_index_funded(&self, label: Option<&str>, budget: &Ar7Budget) -> Result<Self> {
        if let Some(label) = label {
            if self.has_column(label) {
                return Err(VolasError::Value(format!("reset_index: column name {label:?} already exists (would duplicate)")));
            }
        }
        let width = self.width() + usize::from(label.is_some());
        let mut res = budget.try_reserve(0, "reset_index")?;
        let label_col = if label.is_some() {
            Some(match self.index.kind() {
                IndexKind::Range { .. } | IndexKind::IntRange(_) => {
                    let values = self.index.to_i64_labels_funded(&mut res)?;
                    Column::from_dense_i64_buffer(carve_buffer(values, &mut res, "integer index labels")?)
                }
                IndexKind::Int64(v) => Column::from_dense_i64_buffer(v.clone()),
                IndexKind::Datetime(v, _) => Column::from_dense_datetime_buffer(v.clone()),
                IndexKind::Str(v) => Column::from_dense_str_buffer(v.clone()),
            })
        } else { None };
        let out_names = clone_names_funded(width, label.into_iter().chain(self.names.iter().map(String::as_str)), &mut res)?;
        let mut columns = try_alloc_exact_vec::<Column>(width, &mut res, "reset_index frame columns")?;
        if let Some(col) = label_col { columns.push(col); }
        for col in &self.columns { columns.push(col.clone()); }
        let cols_hold = carve_vec_cols_hold(&columns, &mut res, "reset_index frame columns")?;
        let index = SharedIndex::try_new_funded(Index::positional(self.height)?)?;
        Self::assemble_schema_funded(out_names, columns, cols_hold, index, self.height, Some(&mut res), budget)
    }

    // --- Reductions, statistics, deduplication, membership, interpolation, tz --------------

    /// Summarize each numeric column with `DESCRIBE_LABELS` funded on an AR7 `budget`.
    #[doc(hidden)]
    pub fn describe_funded(&self, options: ReductionOptions, budget: &Ar7Budget) -> Result<DataFrame> {
        let numeric_count = self.columns.iter().filter(|c| c.require_numeric().is_ok()).count();
        let mut res = budget.try_reserve(0, "describe columns")?;
        let mut names = try_alloc_exact_vec::<String>(numeric_count, &mut res, "frame column names")?;
        let mut cols = try_alloc_exact_vec::<Column>(numeric_count, &mut res, "describe columns")?;
        let lin = volas_numeric::QuantileMethod::Linear;
        for (name, col) in self.names.iter().zip(&self.columns).filter(|(_, c)| c.require_numeric().is_ok()) {
            let mut owned = try_alloc_exact_string(name.len(), &mut res, "describe column name")?;
            owned.push_str(name);
            names.push(owned);
            let values = [
                Scalar::F64(col.count() as f64),
                col.reduce_funded(Reduction::Mean, options, budget)?,
                col.reduce_funded(Reduction::Std { ddof: 1 }, options, budget)?,
                col.reduce_funded(Reduction::Min, options, budget)?,
                col.reduce_funded(Reduction::Quantile { q: 0.25, interpolation: lin }, options, budget)?,
                col.reduce_funded(Reduction::Median, options, budget)?,
                col.reduce_funded(Reduction::Quantile { q: 0.75, interpolation: lin }, options, budget)?,
                col.reduce_funded(Reduction::Max, options, budget)?,
            ];
            cols.push(column_from_scalars_funded(&values.map(|v| (DType::F64, v)), budget)?);
        }
        let index = if cols.is_empty() {
            Index::new_funded(None, IndexKind::Str(StrBuffer::from_vec(Vec::new())), budget)?
        } else {
            str_index_funded(DESCRIBE_LABELS.iter().copied(), budget)?
        };
        let height = index.len();
        let shared_index = SharedIndex::try_new_funded(index)?;
        let cols_hold = carve_vec_cols_hold(&cols, &mut res, "describe columns")?;
        Self::assemble_schema_funded(names, cols, cols_hold, shared_index, height, Some(&mut res), budget)
    }

    fn reduce_numeric_series_funded(
        &self, role: &'static str, budget: &Ar7Budget, mut eval: impl FnMut(&Column) -> Result<(DType, Scalar)>,
    ) -> Result<Series> {
        let count = self.columns.iter().filter(|c| c.require_numeric().is_ok()).count();
        let mut scratch = budget.try_reserve(0, role)?;
        let mut names = try_alloc_exact_vec::<&str>(count, &mut scratch, role)?;
        let mut values = try_alloc_exact_vec::<(DType, Scalar)>(count, &mut scratch, role)?;
        for (name, col) in self.names.iter().zip(&self.columns).filter(|(_, c)| c.require_numeric().is_ok()) {
            values.push(eval(col)?);
            names.push(name.as_str());
        }
        let data = column_from_scalars_funded(&values, budget)?;
        let index = str_index_funded(names.iter().copied(), budget)?;
        drop(values); drop(names); drop(scratch);
        Series::new(None, data, SharedIndex::try_new_funded(index)?)
    }

    /// Reduce each numeric column to one scalar, returning a `Series` indexed by column names.
    #[doc(hidden)]
    pub fn reduce_columns_funded(
        &self, operation: Reduction, options: ReductionOptions, budget: &Ar7Budget,
    ) -> Result<Series> {
        self.reduce_numeric_series_funded("column reductions", budget, |col| {
            let v = col.reduce_funded(operation, options, budget)?;
            Ok((v.dtype(), v))
        })
    }

    /// Reduce each numeric column with three-valued Kleene `Any` / `All` funded on `budget`.
    #[doc(hidden)]
    pub fn reduce_bool_columns_funded(
        &self, operation: BoolReduction, skipna: bool, budget: &Ar7Budget,
    ) -> Result<Series> {
        self.reduce_numeric_series_funded("bool column reductions", budget, |col| {
            Ok((DType::Bool, col.reduce_bool(operation, skipna)))
        })
    }

    /// Reduce every cell of every numeric column into one scalar funded on `budget`.
    #[doc(hidden)]
    pub fn reduce_all_funded(
        &self, operation: Reduction, options: ReductionOptions, budget: &Ar7Budget,
    ) -> Result<Scalar> {
        if matches!(operation, Reduction::Corr | Reduction::Cov { .. }) {
            return Err(VolasError::Shape("paired reduction requires two operands".into()));
        }
        if let Reduction::Quantile { q, .. } = operation {
            volas_numeric::validate_quantile(q).map_err(|_| VolasError::Value("q must be in [0, 1]".into()))?;
        }
        let numeric_cols = self.columns.iter().filter(|c| c.require_numeric().is_ok());
        let count = numeric_cols.clone().count().checked_mul(self.height)
            .ok_or_else(|| capacity_overflow("whole-frame reduction input"))?;
        let mut scratch = budget.try_reserve(0, "whole-frame reduction input")?;
        let mut values = try_alloc_exact_vec::<Scalar>(count, &mut scratch, "whole-frame reduction input")?;
        let (mut source, mut empty_source, mut has_i64) = (None, None, false);
        let promote = |slot: &mut Option<DType>, d: DType| {
            *slot = Some(slot.map_or(d, |p| if p != d { binary_supertype(p, d) } else { d }));
        };
        for col in numeric_cols {
            for row in 0..col.len() {
                let s = col.numeric_scalar_at(row)?;
                let fact = joint_cell_fact([CellFact::of_scalar(s)]);
                let skipped = matches!(fact, JointCellFact::Na)
                    || (matches!(fact, JointCellFact::Nan) && options.nan_policy == NanPolicy::Omit);
                let dtype = s.dtype();
                if skipped {
                    if dtype.is_numeric() || dtype == DType::Bool { promote(&mut empty_source, dtype); }
                } else {
                    has_i64 |= matches!(s, Scalar::I64(_));
                    promote(&mut source, dtype);
                }
                values.push(s);
            }
        }
        let source = source.or(empty_source).unwrap_or(DType::F64);
        if matches!(operation, Reduction::Min | Reduction::Max) && source == DType::F64 && has_i64 {
            let out = reduce_all_minmax_mixed_i64_f64(&values, operation == Reduction::Max, options);
            drop(values); drop(scratch);
            return out;
        }
        let mut parts = try_alloc_exact_vec::<(DType, Scalar)>(count, &mut scratch, "whole-frame reduction input")?;
        for &s in &values { parts.push((source, s)); }
        drop(values);
        let flat = column_from_scalars_with_target_funded(source, &parts, budget)?;
        drop(parts); drop(scratch);
        flat.reduce_funded(operation, options, budget)
    }

    /// Return a `Series` indexed by column names holding each column's extreme row label.
    #[doc(hidden)]
    pub fn idx_extreme_funded(&self, want_max: bool, options: ReductionOptions, budget: &Ar7Budget) -> Result<Series> {
        let width = self.width();
        let mut scratch = budget.try_reserve(0, "extreme row positions")?;
        let mut positions = try_alloc_exact_vec::<Option<usize>>(width, &mut scratch, "extreme row positions")?;
        for col in &self.columns { positions.push(col.reduce_extreme_funded(want_max, options, budget)?); }
        let mut out_res = budget.try_reserve(0, "extreme labels")?;
        let validity = if positions.iter().any(Option::is_none) {
            Validity::try_from_flags_funded(positions.iter().map(Option::is_some), &mut out_res)?
        } else { Validity::dense() };
        let labels = match self.index.kind() {
            IndexKind::Range { .. } | IndexKind::IntRange(_) | IndexKind::Int64(_) => {
                let mut vals = try_alloc_exact_vec::<i64>(width, &mut out_res, "extreme integer labels")?;
                for &p in &positions { vals.push(p.map_or(0, |row| self.index.label_at(row).as_i64().unwrap())); }
                Column::from_i64_buffer(carve_buffer(vals, &mut out_res, "extreme integer labels")?, validity)?
            }
            IndexKind::Datetime(values, _) => {
                let mut instants = try_alloc_exact_vec::<i64>(width, &mut out_res, "extreme datetime labels")?;
                for &p in &positions { instants.push(p.map_or(0, |row| values[row])); }
                Column::from_datetime_buffer(carve_buffer(instants, &mut out_res, "extreme datetime labels")?, validity)?
            }
            IndexKind::Str(values) => {
                let payload: u128 = positions.iter().map(|p| p.map_or(0, |r| values.get(r).len() as u128)).sum();
                let data_len = usize::try_from(payload).map_err(|_| capacity_overflow("extreme string labels"))?;
                let mut builder = FundedStrBuilder::try_with_capacity(width, data_len, &mut out_res)?;
                for &p in &positions { builder.try_push(p.map_or("", |r| values.get(r)))?; }
                Column::from_str_buffer(builder.finish()?, validity)?
            }
        };
        drop(positions); drop(scratch); drop(out_res);
        let index = str_index_funded(self.names.iter().map(String::as_str), budget)?;
        Series::new(None, labels, SharedIndex::try_new_funded(index)?)
    }

    /// Compute a square pairwise `Corr` / `Cov` matrix across all numeric columns on `budget`.
    #[doc(hidden)]
    pub fn pairwise_funded(&self, operation: Reduction, options: ReductionOptions, budget: &Ar7Budget) -> Result<DataFrame> {
        if !matches!(operation, Reduction::Corr | Reduction::Cov { .. }) {
            return Err(VolasError::Shape("incorrect number of reduction operands".into()));
        }
        let width = self.columns.iter().filter(|c| c.require_numeric().is_ok()).count();
        let mut names_res = budget.try_reserve(0, "pairwise output")?;
        let mut scratch = budget.try_reserve(0, "pairwise output")?;
        let mut names = try_alloc_exact_vec::<String>(width, &mut names_res, "frame column names")?;
        let mut sources = try_alloc_exact_vec::<&Column>(width, &mut scratch, "pairwise output")?;
        for (name, col) in self.names.iter().zip(&self.columns).filter(|(_, c)| c.require_numeric().is_ok()) {
            let mut owned = try_alloc_exact_string(name.len(), &mut names_res, "frame column names")?;
            owned.push_str(name);
            names.push(owned);
            sources.push(col);
        }
        let mut cols_res = budget.try_reserve(0, "pairwise output")?;
        let mut columns = try_alloc_exact_vec::<Column>(width, &mut cols_res, "pairwise output")?;
        for &right in &sources {
            let mut col_res = budget.try_reserve(0, "pairwise output")?;
            let mut values = try_alloc_exact_vec::<f64>(width, &mut col_res, "pairwise output")?;
            let mut val_builder = FundedValidityBuilder::new(width, &mut col_res);
            for &left in &sources {
                match paired_reduce_funded(left, right, operation, options, budget)? {
                    Scalar::NA(_) => { values.push(0.0); val_builder.push(false)?; }
                    Scalar::F64(v) => { values.push(v); val_builder.push(true)?; }
                    other => return Err(VolasError::DType(format!("unexpected pairwise reduction scalar: {other:?}"))),
                }
            }
            let validity = val_builder.finish()?;
            let buf = carve_buffer(values, &mut col_res, "pairwise output")?;
            drop(col_res);
            columns.push(Column::from_f64_buffer(buf, validity)?);
        }
        drop(sources); drop(scratch);
        let index = SharedIndex::try_new_funded(str_index_funded(names.iter().map(String::as_str), budget)?)?;
        let cols_hold = carve_vec_cols_hold(&columns, &mut cols_res, "pairwise output")?;
        drop(cols_res);
        Self::assemble_schema_funded(names, columns, cols_hold, index, width, Some(&mut names_res), budget)
    }

    /// Per-column count of distinct present values (excluding NA), sharing work across aliases.
    #[doc(hidden)]
    pub fn nunique_funded(&self, budget: &Ar7Budget) -> Result<Series> {
        let mut out_res = budget.try_reserve(0, "nunique counts")?;
        let mut counts = try_alloc_exact_vec::<i64>(self.width(), &mut out_res, "nunique counts")?;
        {
            let mut cache = ReservationHashMap::<ColumnIdentity, i64>::try_with_capacity(0, budget, "nunique column cache")?;
            for col in &self.columns {
                let id = col.storage_identity();
                let count = match cache.get(&id) {
                    Some(&cached) => cached,
                    None => {
                        let computed = col.nunique_funded(true, budget)? as i64;
                        cache.try_insert(id, computed)?;
                        computed
                    }
                };
                counts.push(count);
            }
            drop(cache);
        }
        let col = Column::from_i64_buffer(Buffer::try_from_vec_with_reservation(counts, out_res)?, Validity::dense())?;
        let index = str_index_funded(self.names.iter().map(String::as_str), budget)?;
        Series::new(None, col, SharedIndex::try_new_funded(index)?)
    }

    /// Compute the mode of each column as a one-row (or zero-row) `DataFrame` on `budget`.
    #[doc(hidden)]
    pub fn mode_funded(&self, dropna: bool, budget: &Ar7Budget) -> Result<DataFrame> {
        let mut any_present = false;
        let mut winners_res = budget.try_reserve(0, "dataframe mode")?;
        let mut winners = try_alloc_exact_vec::<Option<Column>>(self.width(), &mut winners_res, "dataframe mode")?;
        {
            let mut cache = ReservationHashMap::<ColumnIdentity, Option<Column>>::try_with_capacity(0, budget, "dataframe mode")?;
            for col in &self.columns {
                let id = col.storage_identity();
                let winner = match cache.get(&id) {
                    Some(cached) => cached.clone(),
                    None => {
                        let modes = col.mode_funded(dropna, budget)?;
                        let first = if modes.is_empty() { None } else {
                            let mut slice_res = budget.try_reserve(0, "dataframe mode")?;
                            Some(modes.slice_funded(0, 1, 0, &mut slice_res)?)
                        };
                        drop(modes);
                        cache.try_insert(id, first.clone())?;
                        first
                    }
                };
                any_present |= winner.is_some();
                winners.push(winner);
            }
            drop(cache);
        }
        let mut cols_res = budget.try_reserve(0, "mode columns")?;
        let mut cols = try_alloc_exact_vec::<Column>(self.width(), &mut cols_res, "mode columns")?;
        let height = if !any_present {
            for col in &self.columns { cols.push(col.slice_funded(0, 0, 0, &mut cols_res)?); }
            0
        } else {
            for (col, winner) in self.columns.iter().zip(winners.drain(..)) {
                cols.push(match winner {
                    Some(c) => c,
                    None => Column::na_of_funded(col.dtype(), 1, &mut cols_res)?,
                });
            }
            1
        };
        drop(winners); drop(winners_res);
        let cols_hold = carve_vec_cols_hold(&cols, &mut cols_res, "mode columns")?;
        drop(cols_res);
        self.same_schema_funded(cols, cols_hold, SharedIndex::try_new_funded(Index::positional(height)?)?, budget)
    }

    /// Return a new `DataFrame` with duplicate rows removed across `subset` on `budget`.
    #[doc(hidden)]
    pub fn drop_duplicates_funded(
        &self, subset: Option<&[&str]>, keep: DuplicateKeep, budget: &Ar7Budget,
    ) -> Result<DataFrame> {
        if let Some(names) = subset { for &name in names { self.require_column_pos(name)?; } }
        let n = self.height;
        if n == 0 { return self.take_funded(&[], budget); }
        if subset.map_or(self.columns.is_empty(), <[&str]>::is_empty) {
            let kept: &[usize] = match keep {
                DuplicateKeep::First => &[0],
                DuplicateKeep::Last => &[n - 1],
                DuplicateKeep::None => if n == 1 { &[0] } else { &[] },
            };
            return self.take_funded(kept, budget);
        }
        let dup = self.row_duplicated_funded(subset, keep, budget)?;
        let ColumnView::Bool(flags, _) = dup.view() else { unreachable!("bool mask"); };
        let kept_count = flags.iter().filter(|&&is_dup| !is_dup).count();
        let mut res = budget.try_reserve(0, "drop_duplicates kept rows")?;
        let mut kept = try_alloc_exact_vec::<usize>(kept_count, &mut res, "drop_duplicates kept rows")?;
        for (row, &is_dup) in flags.iter().enumerate() { if !is_dup { kept.push(row); } }
        drop(dup);
        let out = self.take_funded(&kept, budget)?;
        drop(kept); drop(res);
        Ok(out)
    }

    /// Element-wise membership test against `candidates` across every column on `budget`.
    #[doc(hidden)]
    pub fn isin_many_funded(&self, candidates: &[MembershipInput<'_>], budget: &Ar7Budget) -> Result<Self> {
        let mut res = budget.try_reserve(0, "membership result columns")?;
        let mut columns = try_alloc_exact_vec::<Column>(self.width(), &mut res, "membership result columns")?;
        for col in &self.columns {
            let out = match candidates {
                [] => {
                    let mut col_res = budget.try_reserve(0, "isin result")?;
                    let mut vals = try_alloc_exact_vec::<bool>(self.height, &mut col_res, "isin result")?;
                    vals.resize(self.height, false);
                    Column::from_bool_buffer(Buffer::try_from_vec_with_reservation(vals, col_res)?, Validity::dense())?
                }
                [single] => col.isin_many_funded(copy_membership_input(single), budget)?,
                many => {
                    let mut col_res = budget.try_reserve(0, "isin result")?;
                    let mut acc = try_alloc_exact_vec::<bool>(self.height, &mut col_res, "isin result")?;
                    acc.resize(self.height, false);
                    for cand in many {
                        let part = col.isin_many_funded(copy_membership_input(cand), budget)?;
                        if let Some(flags) = part.as_bool() {
                            for (dst, &hit) in acc.iter_mut().zip(flags) { *dst |= hit; }
                        }
                        drop(part);
                    }
                    Column::from_bool_buffer(Buffer::try_from_vec_with_reservation(acc, col_res)?, Validity::dense())?
                }
            };
            columns.push(out);
        }
        let cols_hold = carve_vec_cols_hold(&columns, &mut res, "membership result columns")?;
        self.same_schema_funded(columns, cols_hold, self.index.clone(), budget)
    }

    /// Linearly interpolate every numeric column on an AR7 `budget`.
    #[doc(hidden)]
    pub fn interpolate_funded(&self, budget: &Ar7Budget) -> Result<DataFrame> {
        for col in &self.columns { col.require_numeric()?; }
        let mut res = budget.try_reserve(0, "interpolated frame bytes")?;
        let mut columns = try_alloc_exact_vec::<Column>(self.width(), &mut res, "interpolated frame bytes")?;
        for col in &self.columns { columns.push(col.interpolate_funded_ar7(None, budget)?); }
        let cols_hold = carve_vec_cols_hold(&columns, &mut res, "interpolated frame bytes")?;
        self.same_schema_funded(columns, cols_hold, self.index.clone(), budget)
    }

    /// Reinterpret a naive `DatetimeIndex`'s wall clock as `tz` (or strip tz when `None`) on `budget`.
    #[doc(hidden)]
    pub fn tz_localize_funded(&self, tz: Option<crate::tz::Tz>, budget: &Ar7Budget) -> Result<DataFrame> {
        let index = SharedIndex::try_new_funded(self.index.tz_localize_funded(tz, budget)?)?;
        let mut res = budget.try_reserve(0, "frame columns")?;
        let (columns, cols_hold) = clone_columns_funded(&self.columns, &mut res, "frame columns")?;
        self.same_schema_funded(columns, cols_hold, index, budget)
    }

    /// Stage a batch of checked cell writes funded on `budget`.
    #[doc(hidden)]
    pub fn stage_cell_writes_funded<'a>(
        &'a mut self, writes: &[CellWrite], budget: &Ar7Budget,
    ) -> Result<StagedCellWritesFunded<'a>> {
        for write in writes.iter().filter(|w| !w.rows.is_empty()) {
            crate::bounds::check_pos(write.col, self.columns.len(), "column position")?;
            let n = write.rows.len();
            if write.values.len() != 1 && write.values.len() != n {
                return Err(VolasError::Shape(format!("cannot assign {} values to {n} selected rows", write.values.len())));
            }
            crate::bounds::check_positions(write.rows.iter().copied(), self.height, "row position")?;
            self.columns[write.col].check_write_dtype(write.values.dtype())?;
        }
        let mut res = budget.try_reserve(0, "staged cell writes")?;
        let mut staged_columns: Vec<(usize, Column)> = Vec::new();
        {
            let mut col_map = ReservationHashMap::<usize, usize>::try_with_capacity(0, budget, "cell write grouping")?;
            for write in writes.iter().filter(|w| !w.rows.is_empty()) {
                let idx = match col_map.get(&write.col) {
                    Some(&idx) => idx,
                    None => {
                        let idx = staged_columns.len();
                        try_push_exact_vec(&mut staged_columns, (write.col, self.columns[write.col].clone()), &mut res, "staged cell writes")?;
                        col_map.try_insert(write.col, idx)?;
                        idx
                    }
                };
                let target = &mut staged_columns[idx].1;
                if write.values.dtype() == target.dtype() {
                    target.scatter_funded(&write.rows, &write.values, budget)?;
                } else {
                    let conv = write.values.convert_lossless_funded(target.dtype(), budget)?;
                    target.scatter_funded(&write.rows, &conv, budget)?;
                }
            }
            drop(col_map);
        }
        Ok(StagedCellWritesFunded { frame: self, staged_columns, _res: res })
    }
}

/// AR7 staged batch of cell writes. Dropping without `.land()` leaves `frame` unchanged.
#[doc(hidden)]
pub struct StagedCellWritesFunded<'a> {
    frame: &'a mut DataFrame,
    // Declared BEFORE `_res` so staged columns drop strictly before `_res` refunds.
    staged_columns: Vec<(usize, Column)>,
    _res: MemoryReservation,
}

impl StagedCellWritesFunded<'_> {
    #[doc(hidden)]
    pub fn frame(&self) -> &DataFrame { self.frame }
    #[doc(hidden)]
    pub fn land(self) {
        let Self { frame, staged_columns, _res } = self;
        for (pos, col) in staged_columns { frame.columns[pos] = col; }
        drop(_res);
        #[cfg(debug_assertions)]
        frame.debug_check();
    }
}

impl std::fmt::Debug for StagedCellWritesFunded<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StagedCellWritesFunded").field("columns", &self.staged_columns.len()).finish()
    }
}
