//! Upfront multi-column metadata-only aggregate floor preflight helpers,
//! schema-name validation, and AR7 quantized-reservation `DataFrame` slicing,
//! gathering, compaction, and casting kernels.

use crate::budget::{
    capacity_overflow, carve_vec_hold, try_alloc_exact_vec, MemoryBudget,
    ReservationHashSet,
};
use crate::buffer::Buffer;
use crate::column::capacity::IdentityCache;
use crate::column::{CastTarget, Column, ColumnIdentity};
use crate::dtype::DType;
use crate::error::{Result, VolasError};
use crate::index::{Index, RowStride, SharedIndex};
use crate::validity::Validity;
use crate::SeededHashMap;

use super::funded::held_string_funded;
use super::{DataFrame, SliceMode};

#[inline]
pub(super) fn col_vec_bytes(width: usize) -> u128 {
    (width as u128).saturating_mul(std::mem::size_of::<Column>() as u128)
}

#[inline]
pub(super) fn na_column_floor_bytes(dtype: DType, len: usize) -> u128 {
    match dtype {
        DType::Utf8 => ((len as u128).saturating_add(1)).saturating_mul(8),
        other => (len as u128)
            .saturating_mul(crate::column::capacity::fixed_elem_bytes(other) as u128),
    }
}

pub(super) fn schema_map_table_bytes(cap: usize) -> u128 {
    if cap == 0 {
        return 0;
    }
    let buckets = if cap < 8 {
        ((cap + 1) as u128).next_power_of_two().max(4)
    } else {
        ((cap as u128).saturating_mul(8) / 7 + 1).next_power_of_two()
    };
    buckets.saturating_mul((std::mem::size_of::<(String, usize)>() + 1) as u128)
}

pub(super) fn estimate_owned_schema_bytes(names: &Vec<String>) -> (u128, u128, u128) {
    if names.is_empty() {
        return (0, 0, 0);
    }
    let names_bytes = (names.capacity() as u128)
        .saturating_mul(std::mem::size_of::<String>() as u128)
        .saturating_add(names.iter().map(|s| s.capacity() as u128).sum::<u128>());
    let map_est = schema_map_table_bytes(names.len())
        .saturating_add(names.iter().map(|s| s.len() as u128).sum::<u128>());
    (names_bytes, map_est, names_bytes.saturating_add(map_est))
}

pub(super) fn check_small_duplicate_names(names: &[String]) -> Result<()> {
    if names.len() <= 16 {
        for (i, name) in names.iter().enumerate() {
            if names[..i].iter().any(|prev| prev == name) {
                return Err(VolasError::Value(format!("duplicate column name \"{name}\"")));
            }
        }
    }
    Ok(())
}

pub(super) fn compute_schema_bytes(
    names: &Vec<String>,
    directory: &SeededHashMap<String, usize>,
) -> u64 {
    if names.is_empty() {
        return 0;
    }
    let names_vec =
        (names.capacity() as u128).saturating_mul(std::mem::size_of::<String>() as u128);
    let names_text: u128 = names.iter().map(|s| s.capacity() as u128).sum();
    let map_table = schema_map_table_bytes(directory.capacity());
    let map_keys: u128 = directory.keys().map(|s| s.capacity() as u128).sum();
    names_vec
        .saturating_add(names_text)
        .saturating_add(map_table)
        .saturating_add(map_keys)
        .min(u64::MAX as u128) as u64
}

fn check_unique_funded<T: Copy + Eq + std::hash::Hash>(
    items: impl IntoIterator<Item = T>,
    default: T,
    spill_cap: usize,
    role: &'static str,
    budget: &MemoryBudget,
    mut check: impl FnMut(T) -> Result<()>,
    duplicate_err: impl FnOnce(T) -> VolasError,
) -> Result<()> {
    let mut inline = [default; 16];
    let mut inline_len = 0usize;
    let mut seen: Option<ReservationHashSet<T>> = None;
    for item in items {
        check(item)?;
        let inserted = if let Some(set) = seen.as_mut() {
            set.try_insert(item)?
        } else if inline_len < inline.len() {
            if inline[..inline_len].contains(&item) {
                false
            } else {
                inline[inline_len] = item;
                inline_len += 1;
                true
            }
        } else {
            let mut set = ReservationHashSet::<T>::try_with_capacity(spill_cap, budget, role)?;
            for &prev in &inline {
                set.try_insert(prev)?;
            }
            let ok = set.try_insert(item)?;
            seen = Some(set);
            ok
        };
        if !inserted {
            return Err(duplicate_err(item));
        }
    }
    Ok(())
}

pub(super) fn validate_schema_names_funded<'a>(
    names: impl Iterator<Item = &'a str>,
    check: impl FnMut(&str) -> Result<()>,
    budget: &MemoryBudget,
) -> Result<()> {
    check_unique_funded(
        names,
        "",
        17,
        "frame schema names",
        budget,
        check,
        |name| VolasError::Value(format!("duplicate column name \"{name}\"")),
    )
}

/// Exact O(1) aggregate data-buffer floor across `cols` for slicing `[start, end)` with `spare`.
pub(super) fn slice_columns_floor<'a>(
    cols: impl IntoIterator<Item = &'a Column>,
    start: usize,
    end: usize,
    spare: usize,
) -> Result<u128> {
    let mut total = 0u128;
    for col in cols {
        total = total.saturating_add(col.slice_data_floor_bytes(start, end, spare)?);
    }
    Ok(total)
}

/// Stage-1 O(1) metadata-only gather floor across `cols` for `count` rows
/// (fixed-width data buffers + `(count + 1) * 8` string offsets floor).
fn gather_columns_meta_floor(cols: &[Column], count: usize) -> Result<(u128, bool)> {
    let mut total = 0u128;
    let mut has_str = false;
    let mut str_off_bytes = 0u128;
    for col in cols {
        let dtype = col.dtype();
        let bytes = if dtype == DType::Utf8 {
            if !has_str {
                let off_len = count
                    .checked_add(1)
                    .ok_or_else(|| capacity_overflow("string offsets"))?;
                str_off_bytes = (off_len as u128).saturating_mul(8);
                has_str = true;
            }
            str_off_bytes
        } else {
            (count as u128).saturating_mul(crate::column::capacity::fixed_elem_bytes(dtype) as u128)
        };
        total = total.saturating_add(bytes);
    }
    Ok((total, has_str))
}

/// Stage-2 exact gathered UTF-8 payload bytes across all `Str` columns in `cols`,
/// deduplicating repeated shared columns via a 4-slot stack cache.
fn gather_columns_str_payload(
    cols: &[Column],
    positions: &[usize],
) -> Result<(u128, IdentityCache<ColumnIdentity, usize>)> {
    let mut cache = IdentityCache::<ColumnIdentity, usize>::new();
    let mut total = 0u128;
    for col in cols {
        if col.dtype() == DType::Utf8 {
            let payload = cache.get_or_try_insert(col.storage_identity(), || {
                col.gather_str_payload_bytes(positions)
            })?;
            total = total.saturating_add(payload as u128);
        }
    }
    Ok((total, cache))
}

/// Check that every column in `rows` exists in `target`, returning `(leads, needs_convert)`.
pub(super) fn check_append_columns(target: &DataFrame, rows: &DataFrame) -> Result<(bool, bool)> {
    let leads = target.leads_with(rows);
    let (mut extra, mut convert) = (None, false);
    for (k, (name, col)) in rows.names().iter().zip(&rows.columns).enumerate() {
        let dst = if leads {
            Some(k)
        } else {
            target.column_pos(name)
        };
        let Some(dst) = dst else {
            extra.get_or_insert(name);
            continue;
        };
        convert |= col.dtype() != target.columns[dst].dtype();
    }
    if let Some(name) = extra {
        return Err(VolasError::Value(format!(
            "append: column {name:?} is not in the target frame — appended rows must \
             not introduce a new column (a missing column is NA-padded; an extra one \
             is rejected so data is never silently dropped)"
        )));
    }
    Ok((leads, convert))
}

#[inline]
fn is_zero_copy_cast(src: DType, target: CastTarget<'_>) -> bool {
    src == target.dtype()
        || matches!((src, target), (DType::Datetime, CastTarget::DType(DType::I64)))
}

fn validate_cast_positions_funded(
    width: usize,
    targets: &[(usize, CastTarget<'_>)],
    budget: &MemoryBudget,
) -> Result<()> {
    check_unique_funded(
        targets.iter().map(|&(pos, _)| pos),
        0usize,
        targets.len(),
        "cast positions",
        budget,
        |pos| crate::bounds::check_pos(pos, width, "column position"),
        |pos| VolasError::Value(format!("duplicate column position {pos}")),
    )
}

impl DataFrame {
    /// Admit `rows` against this frame's schema, dtypes, and append window `(from, shown)`,
    /// returning `(rows, leads)` with any lossless column conversions funded on `budget`.
    #[doc(hidden)]
    pub fn admit_append_rows_funded<'a>(
        &self,
        rows: &'a DataFrame,
        from: usize,
        shown: usize,
        budget: &MemoryBudget,
    ) -> Result<(std::borrow::Cow<'a, DataFrame>, bool)> {
        let (leads, convert) = check_append_columns(self, rows)?;
        let _ = self.index.admit_input(&rows.index)?.row_plan(from, shown)?;
        if !convert {
            return Ok((std::borrow::Cow::Borrowed(rows), leads));
        }
        let converted = self.convert_append_columns_funded(rows, budget)?;
        Ok((std::borrow::Cow::Owned(converted), leads))
    }

    /// Validate an empty incoming frame against this frame's schema, dtypes, and index
    /// without allocating or padding omitted columns.
    #[doc(hidden)]
    pub fn validate_empty_append_schema(&self, incoming: &DataFrame) -> Result<()> {
        let (leads, convert) = check_append_columns(self, incoming)?;
        if convert {
            for (k, (name, col)) in incoming.names().iter().zip(&incoming.columns).enumerate() {
                let dst = if leads { k } else { self.schema.name_to_idx[name] };
                let target_dtype = self.columns[dst].dtype();
                if col.dtype() != target_dtype && !target_dtype.accepts_write_from(col.dtype()) {
                    return Err(VolasError::DType(format!(
                        "cannot store {} values in a {target_dtype} column",
                        col.dtype()
                    ))
                    .with_column(name));
                }
            }
        }
        self.index.admit_input(&incoming.index)?.row_plan(0, 0)?;
        Ok(())
    }

    /// Materialize rows `[start, end)` with [`SliceMode::ReadOnly`] (contiguous f64 slab
    /// packing) or [`SliceMode::LiveAppend`] (1x trailing spare) on an AR7 `budget`.
    #[doc(hidden)]
    pub fn slice_rows_funded(
        &self,
        start: usize,
        end: usize,
        mode: SliceMode,
        budget: &MemoryBudget,
    ) -> Result<DataFrame> {
        let kept = crate::bounds::check_range(start, end, self.height, "frame row range")?;
        if mode == SliceMode::ReadOnly && start == 0 && end == self.height {
            return self.try_clone_funded(budget);
        }
        let spare = if mode == SliceMode::LiveAppend { kept } else { 0 };
        let use_slab = mode == SliceMode::ReadOnly
            && kept > 0
            && self.width() > 1
            && self
                .columns
                .iter()
                .all(|c| c.dtype() == DType::F64 && !c.has_missing());
        let cols_bytes = col_vec_bytes(self.width());
        let data_floor = if use_slab {
            let total = kept
                .checked_mul(self.width())
                .ok_or_else(|| capacity_overflow("float slab values"))?;
            (total as u128).saturating_mul(8)
        } else {
            slice_columns_floor(&self.columns, start, end, spare)?
        };
        let index_floor = self.index.slice_data_floor_bytes(start, end);
        let mut res = budget.try_reserve(
            cols_bytes
                .saturating_add(data_floor)
                .saturating_add(index_floor),
            "frame slice bytes",
        )?;
        res.clear_logical_for_prepaid();
        let mut columns = try_alloc_exact_vec::<Column>(self.width(), &mut res, "frame columns")?;
        if use_slab {
            let total = kept
                .checked_mul(self.width())
                .ok_or_else(|| capacity_overflow("float slab values"))?;
            let mut values = try_alloc_exact_vec::<f64>(total, &mut res, "frame slice bytes")?;
            for col in &self.columns {
                values.extend_from_slice(&col.as_f64().expect("floats")[start..end]);
            }
            let slab_bytes =
                (values.capacity() as u128).saturating_mul(8).min(u64::MAX as u128) as u64;
            let slab_res = res.carve_retained(slab_bytes, "frame slice bytes")?;
            let view = Buffer::try_slab_with_reservation(values, slab_res)?;
            for (i, col) in self.columns.iter().enumerate() {
                let buf = view(
                    i * kept..(i + 1) * kept,
                    col.known_has_nan() == Some(false),
                    col.known_input_fact(),
                )
                .expect("complete slab range");
                columns.push(Column::from_f64_buffer(buf, Validity::dense())?);
            }
        } else {
            for col in &self.columns {
                columns.push(col.slice_on_res(start, end, spare, &mut res, "frame slice bytes")?);
            }
        }
        let shared_index = SharedIndex::try_new_funded(
            self.index
                .slice_on_res_with_role(start, end, &mut res, "frame slice bytes")?,
        )?;
        res.trim_to_logical();
        let cols_hold = carve_vec_hold(&columns, &mut res, "frame columns")?;
        drop(res);
        self.same_schema_funded(columns, cols_hold, shared_index, budget)
    }

    /// Atomically compact this frame to `[start, end)` with `index` funded on `budget`.
    #[doc(hidden)]
    pub fn compact_tail_funded(
        &mut self,
        start: usize,
        end: usize,
        mut index: Index,
        budget: &MemoryBudget,
    ) -> Result<()> {
        let kept = crate::bounds::check_range(start, end, self.height, "compact slice")?;
        index.validate()?;
        if index.len() != kept {
            return Err(VolasError::Shape(format!(
                "index length {} != compacted height {kept}",
                index.len()
            )));
        }
        index.admit_on(budget, "compact slice")?;
        let (mut rep_count, mut floor) = (0usize, 0u128);
        for col in &self.columns {
            if !col.can_compact_in_place(start, end, 0) {
                rep_count += 1;
                floor = floor.saturating_add(col.slice_data_floor_bytes(start, end, 0)?);
            }
        }
        floor = floor.saturating_add(
            (rep_count as u128).saturating_mul(std::mem::size_of::<(usize, Column)>() as u128),
        );
        let mut res = budget.try_reserve(floor, "compact slice")?;
        res.clear_logical_for_prepaid();
        let mut replacements =
            try_alloc_exact_vec::<(usize, Column)>(rep_count, &mut res, "compact slice")?;
        for (pos, col) in self.columns.iter().enumerate() {
            if !col.can_compact_in_place(start, end, 0) {
                replacements.push((pos, col.slice_funded(start, end, 0, &mut res)?));
            }
        }
        self.index.replace_funded(index)?;
        let mut iter = replacements.into_iter().peekable();
        for (pos, col) in self.columns.iter_mut().enumerate() {
            if let Some((_, rep)) = iter.next_if(|&(idx, _)| idx == pos) {
                *col = rep;
            } else {
                col.compact_in_place(start, end);
            }
        }
        drop(iter);
        drop(res);
        self.height = kept;
        #[cfg(debug_assertions)]
        self.debug_check();
        Ok(())
    }

    /// Gather rows at `rows` funded on an AR7 `budget`.
    #[doc(hidden)]
    pub fn take_funded(&self, rows: &[usize], budget: &MemoryBudget) -> Result<Self> {
        let strictly_increasing = self.index.validate_take_funded(rows, budget)?;
        let count = rows.len();
        let (cols_meta, has_str_col) = gather_columns_meta_floor(&self.columns, count)?;
        let meta_floor = col_vec_bytes(self.width())
            .saturating_add(self.index.take_meta_floor_bytes(count))
            .saturating_add(cols_meta);
        // Stage 1: O(1) metadata-only aggregate floor (refuses before any string scan or allocation).
        let mut res = budget.try_reserve(meta_floor, "selected frame columns")?;
        // Stage 2: exact gathered UTF-8 payload for Str index + deduped Str columns.
        let idx_str_payload = self.index.take_str_payload_bytes(rows)?;
        let (cols_str_payload, str_cache) = if has_str_col {
            gather_columns_str_payload(&self.columns, rows)?
        } else {
            (0, IdentityCache::new())
        };
        let str_total = (idx_str_payload as u128).saturating_add(cols_str_payload);
        if str_total > 0 {
            res.try_grow(str_total, "selected frame columns")?;
        }
        res.clear_logical_for_prepaid();
        let mut columns = try_alloc_exact_vec::<Column>(self.width(), &mut res, "frame columns")?;
        for col in &self.columns {
            let cached = if col.dtype() == DType::Utf8 {
                str_cache.get(col.storage_identity())
            } else {
                None
            };
            columns.push(col.gather_validated_funded(rows, cached, &mut res)?);
        }
        let shared_index = SharedIndex::try_new_funded(self.index.take_on_res_validated(
            rows,
            Some(idx_str_payload),
            strictly_increasing,
            &mut res,
        )?)?;
        res.trim_to_logical();
        let cols_hold = carve_vec_hold(&columns, &mut res, "frame columns")?;
        drop(res);
        self.same_schema_funded(columns, cols_hold, shared_index, budget)
    }

    /// Gather a positional stride funded on an AR7 `budget`.
    #[doc(hidden)]
    pub fn take_data_stride_funded(&self, rows: RowStride, budget: &MemoryBudget) -> Result<Self> {
        rows.check(self.height)?;
        let (first, len, step) = rows.parts();
        if let Some(mut index) = self.strided_index_without_label_storage(rows)? {
            let name_bytes = index.name().map_or(0, |s| s.len() as u128);
            if step == 1 || len <= 1 || self.columns.is_empty() {
                let end = first.saturating_add(len);
                let floor = col_vec_bytes(self.width())
                    .saturating_add(slice_columns_floor(&self.columns, first, end, 0)?)
                    .saturating_add(name_bytes);
                let mut res = budget.try_reserve(floor, "selected frame columns")?;
                res.clear_logical_for_prepaid();
                let mut columns =
                    try_alloc_exact_vec::<Column>(self.width(), &mut res, "frame columns")?;
                if let Some(name) = index.name() {
                    let held = held_string_funded(name, &mut res, "index name")?;
                    index = index.with_held_name(Some(held))?;
                }
                let shared_index = SharedIndex::try_new_funded(index)?;
                for col in &self.columns {
                    columns.push(col.slice_funded(first, end, 0, &mut res)?);
                }
                res.trim_to_logical();
                let cols_hold = carve_vec_hold(&columns, &mut res, "frame columns")?;
                drop(res);
                return self.same_schema_funded(columns, cols_hold, shared_index, budget);
            }
            let pos_bytes = (len as u128).saturating_mul(std::mem::size_of::<usize>() as u128);
            let (cols_meta, has_str_col) = gather_columns_meta_floor(&self.columns, len)?;
            let meta_floor = col_vec_bytes(self.width())
                .saturating_add(cols_meta)
                .saturating_add(name_bytes);
            let mut res = budget.try_reserve(
                meta_floor.saturating_add(pos_bytes),
                "selected frame columns",
            )?;
            let mut pos_res = res
                .carve_retained(pos_bytes.min(u64::MAX as u128) as u64, "gather positions")?;
            pos_res.clear_logical_for_prepaid();
            let mut positions =
                try_alloc_exact_vec::<usize>(len, &mut pos_res, "gather positions")?;
            positions.extend(rows.iter());
            let (cols_str_payload, str_cache) = if has_str_col {
                gather_columns_str_payload(&self.columns, &positions)?
            } else {
                (0, IdentityCache::new())
            };
            if cols_str_payload > 0 {
                res.try_grow(cols_str_payload, "selected frame columns")?;
            }
            res.clear_logical_for_prepaid();
            let mut columns =
                try_alloc_exact_vec::<Column>(self.width(), &mut res, "frame columns")?;
            if let Some(name) = index.name() {
                let held = held_string_funded(name, &mut res, "index name")?;
                index = index.with_held_name(Some(held))?;
            }
            let shared_index = SharedIndex::try_new_funded(index)?;
            for col in &self.columns {
                let cached = if col.dtype() == DType::Utf8 {
                    str_cache.get(col.storage_identity())
                } else {
                    None
                };
                columns.push(col.gather_validated_funded(&positions, cached, &mut res)?);
            }
            drop(positions);
            drop(pos_res);
            res.trim_to_logical();
            let cols_hold = carve_vec_hold(&columns, &mut res, "frame columns")?;
            drop(res);
            return self.same_schema_funded(columns, cols_hold, shared_index, budget);
        }
        let mut pos_res = budget.try_reserve(0, "gather positions")?;
        let mut positions = try_alloc_exact_vec::<usize>(len, &mut pos_res, "gather positions")?;
        positions.extend(rows.iter());
        let out = self.take_funded(&positions, budget)?;
        drop(positions);
        drop(pos_res);
        Ok(out)
    }

    /// Upfront aggregate output byte floor preflight across cast-targeted columns of `self`.
    ///
    /// Validates column positions and dtype eligibility, checks an O(1) metadata-only
    /// floor (fixed widths + `Utf8` offsets) before scanning any `-> Utf8` payload
    /// (deduplicating `Arc`-shared columns), and releases the preflight guard before
    /// returning so callers incur zero double-charging.
    #[doc(hidden)]
    pub fn preflight_cast_columns_funded<'a>(
        &self,
        targets: impl Iterator<Item = (usize, CastTarget<'a>)> + Clone,
        role: &'static str,
        budget: &MemoryBudget,
    ) -> Result<()> {
        let mut meta_floor = 0u128;
        let mut any_utf8_target = false;
        for (pos, target) in targets.clone() {
            crate::bounds::check_pos(pos, self.width(), "column position")?;
            let col = &self.columns[pos];
            target.check(col.dtype())?;
            if is_zero_copy_cast(col.dtype(), target) {
                continue;
            }
            if target.dtype() == DType::Utf8 {
                any_utf8_target = true;
                let off_len = col
                    .len()
                    .checked_add(1)
                    .ok_or_else(|| capacity_overflow("cast string offsets"))?;
                meta_floor = meta_floor.saturating_add((off_len as u128).saturating_mul(8));
            } else {
                let bytes = crate::column::CastPlan::for_layout_bytes(
                    col.dtype(),
                    col.len(),
                    false,
                    target,
                )?;
                meta_floor = meta_floor.saturating_add(bytes);
            }
        }
        if meta_floor > 0 {
            let preflight = budget.try_reserve(meta_floor, role)?;
            drop(preflight);
        }
        if any_utf8_target {
            let mut cache = IdentityCache::<ColumnIdentity, usize>::new();
            let mut exact_floor = 0u128;
            for (pos, target) in targets {
                let col = &self.columns[pos];
                if is_zero_copy_cast(col.dtype(), target) {
                    continue;
                }
                let col_bytes = if target.dtype() == DType::Utf8 {
                    let off_len = col
                        .len()
                        .checked_add(1)
                        .ok_or_else(|| capacity_overflow("cast string offsets"))?;
                    let offsets = (off_len as u128).saturating_mul(8);
                    let payload = cache.get_or_insert(col.storage_identity(), || {
                        col.utf8_cast_payload_bytes()
                    });
                    offsets.saturating_add(payload as u128)
                } else {
                    crate::column::CastPlan::for_layout_bytes(
                        col.dtype(),
                        col.len(),
                        false,
                        target,
                    )?
                };
                exact_floor = exact_floor.saturating_add(col_bytes);
            }
            if exact_floor > 0 {
                let preflight = budget.try_reserve(exact_floor, role)?;
                drop(preflight);
            }
        }
        Ok(())
    }

    /// Cast the columns at `targets`' positions funded on an AR7 `budget`,
    /// pre-reserving the aggregate output floor before materializing column 0.
    #[doc(hidden)]
    pub fn cast_columns_funded(
        &self,
        targets: &[(usize, CastTarget<'_>)],
        budget: &MemoryBudget,
    ) -> Result<DataFrame> {
        self.cast_columns_with_role_funded(targets, "cast columns", budget)
    }

    /// Cast the columns at `targets`' positions under `role` on an AR7 `budget`,
    /// pre-reserving the aggregate output floor (O(1) fixed/offsets + deduped
    /// UTF-8 payload) in a single reservation before allocating column 0.
    #[doc(hidden)]
    pub fn cast_columns_with_role_funded(
        &self,
        targets: &[(usize, CastTarget<'_>)],
        role: &'static str,
        budget: &MemoryBudget,
    ) -> Result<DataFrame> {
        validate_cast_positions_funded(self.width(), targets, budget)?;
        for &(pos, target) in targets {
            target.check(self.columns[pos].dtype())?;
        }
        let n = self.height;
        let mut meta_floor = col_vec_bytes(self.width());
        let mut has_utf8 = false;
        let mut utf8_off_bytes = 0u128;
        for &(pos, target) in targets {
            let src = self.columns[pos].dtype();
            let dst = target.dtype();
            if is_zero_copy_cast(src, target) {
                continue;
            }
            let col_floor = match dst {
                DType::Utf8 => {
                    if !has_utf8 {
                        let off_len = n
                            .checked_add(1)
                            .ok_or_else(|| capacity_overflow("cast string offsets"))?;
                        utf8_off_bytes = (off_len as u128).saturating_mul(8);
                        has_utf8 = true;
                    }
                    utf8_off_bytes
                }
                DType::Datetime => (n as u128).saturating_mul(8),
                fixed => (n as u128)
                    .saturating_mul(crate::column::capacity::fixed_elem_bytes(fixed) as u128),
            };
            meta_floor = meta_floor.saturating_add(col_floor);
        }
        // Stage 1: O(1) metadata-only aggregate floor (refuses before any row scan or allocation).
        let mut res = budget.try_reserve(meta_floor, role)?;
        // Stage 2: exact formatted UTF-8 payload across -> Utf8 targets with pointer-dedup cache.
        let mut utf8_cache = IdentityCache::<ColumnIdentity, usize>::new();
        if has_utf8 {
            let mut utf8_payload_total = 0u128;
            for &(pos, target) in targets {
                let col = &self.columns[pos];
                if target.dtype() == DType::Utf8 && col.dtype() != DType::Utf8 {
                    let payload = utf8_cache.get_or_insert(col.storage_identity(), || {
                        col.utf8_cast_payload_bytes()
                    });
                    utf8_payload_total = utf8_payload_total.saturating_add(payload as u128);
                }
            }
            if utf8_payload_total > 0 {
                res.try_grow(utf8_payload_total, role)?;
            }
        }
        // Stage 3: materialize every cast column onto the single pre-reserved envelope.
        res.clear_logical_for_prepaid();
        let mut columns = try_alloc_exact_vec::<Column>(self.width(), &mut res, role)?;
        for col in &self.columns {
            columns.push(col.clone());
        }
        for &(pos, target) in targets {
            let col = &self.columns[pos];
            let cached = if target.dtype() == DType::Utf8 && col.dtype() != DType::Utf8 {
                utf8_cache.get(col.storage_identity())
            } else {
                None
            };
            columns[pos] =
                col.astype_on_reservation_with_utf8_payload(target, cached, &mut res)?;
        }
        res.trim_to_logical();
        let cols_hold = carve_vec_hold(&columns, &mut res, role)?;
        drop(res);
        self.same_schema_funded(columns, cols_hold, self.index.clone(), budget)
    }
}
