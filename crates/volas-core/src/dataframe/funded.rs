//! AR7 quantized-reservation `DataFrame` constructors, ownership/lease hooks,
//! duplicate detection, physical record codec, row appends, and staged cell writes.

use std::borrow::Cow;
use std::hash::{BuildHasher, Hash, Hasher};

use crate::budget::{
    capacity_overflow, reservation_error, try_alloc_exact_string, try_alloc_exact_vec,
    try_extend_exact_vec, try_push_exact_vec, FundedStrBuilder, HeldString, LeaseBag,
    MemoryBudget as Ar7Budget, MemoryHold, MemoryReservation, OwnerDescriptor,
    ReservationHashSet, StateShare, TrackedHandle,
};
use crate::buffer::{Buffer, Element};
use crate::column::record::invalid_record;
use crate::column::{Column, DuplicateKeep};
use crate::error::{Result, VolasError};
use crate::index::{AppendMode, Index, IndexKind, RangeLabels, RowPlan, SharedIndex};
use crate::tz::Tz;
use crate::{SeededHashMap, Validity};

use super::funded_preflight::{
    check_small_duplicate_names, col_vec_bytes, compute_schema_bytes, estimate_owned_schema_bytes,
    na_column_floor_bytes,
};
use super::{admit_layout, schema, DataFrame, SliceMode};

pub(super) fn carve_vec_cols_hold(
    cols: &Vec<Column>, res: &mut MemoryReservation, role: &'static str,
) -> Result<MemoryHold> {
    let bytes = (cols.capacity() as u128).saturating_mul(std::mem::size_of::<Column>() as u128);
    res.carve_retained(bytes.min(u64::MAX as u128) as u64, role)?.into_hold()
}

pub(super) fn carve_buffer<T: Element>(
    vec: Vec<T>, res: &mut MemoryReservation, role: &'static str,
) -> Result<Buffer<T>> {
    let bytes = (vec.capacity() as u128).saturating_mul(std::mem::size_of::<T>() as u128);
    let carved = res.carve_retained(bytes.min(u64::MAX as u128) as u64, role)?;
    Buffer::try_from_vec_with_reservation(vec, carved)
}

pub(super) fn clone_columns_funded(
    src: &[Column], res: &mut MemoryReservation, role: &'static str,
) -> Result<(Vec<Column>, MemoryHold)> {
    let mut cols = try_alloc_exact_vec::<Column>(src.len(), res, role)?;
    for col in src { cols.push(col.clone()); }
    let hold = carve_vec_cols_hold(&cols, res, role)?;
    Ok((cols, hold))
}

pub(super) fn held_string_funded(
    text: &str, res: &mut MemoryReservation, role: &'static str,
) -> Result<HeldString> {
    let mut s = try_alloc_exact_string(text.len(), res, role)?;
    s.push_str(text);
    let cap = s.capacity() as u64;
    HeldString::try_from_reservation(s, res.carve_retained(cap, role)?)
}

fn push_owner(out: &mut Vec<OwnerDescriptor>, desc: OwnerDescriptor) -> Result<()> {
    out.try_reserve(1).map_err(|_| VolasError::allocator_failure(1, "frame owner descriptors"))?;
    out.push(desc);
    Ok(())
}

pub(super) fn clone_names_funded<'a>(
    width: usize, names: impl Iterator<Item = &'a str>, res: &mut MemoryReservation,
) -> Result<Vec<String>> {
    let mut out = try_alloc_exact_vec::<String>(width, res, "frame column names")?;
    for name in names {
        let mut s = try_alloc_exact_string(name.len(), res, "frame column names")?;
        s.push_str(name);
        out.push(s);
    }
    Ok(out)
}

fn validate_columns_layout(names: &[String], columns: &[Column], height: usize) -> Result<()> {
    let mut last_dt = None;
    for (n, c) in names.iter().zip(columns) {
        if c.len() != height {
            return Err(VolasError::Shape(format!("column \"{n}\" has length {} but frame height is {height}", c.len())));
        }
        let dt = c.as_datetime().and_then(|vals| {
            let v = c.validity();
            v.covers(vals.len()).then(|| v.fact_version().map(|fv| (vals.as_ptr(), vals.len(), fv)))?
        });
        if dt.is_some() && dt == last_dt { continue; }
        admit_layout(n, c)?;
        if dt.is_some() { last_dt = dt; }
    }
    Ok(())
}

impl DataFrame {
    /// Construct a `DataFrame` on an AR7 `budget`, validating shape, layout, and
    /// unique names, charging column directory + schema, and admitting columns & index.
    #[doc(hidden)]
    pub fn try_new_funded(
        names: Vec<String>, columns: Vec<Column>, index: Option<Index>,
        nominal_height: Option<usize>, budget: &Ar7Budget,
    ) -> Result<Self> {
        if names.len() != columns.len() {
            return Err(VolasError::Shape(format!("{} names but {} columns", names.len(), columns.len())));
        }
        let extent = columns.first().map(Column::extent);
        let height = nominal_height
            .or_else(|| extent.map(|e| e.len()))
            .or_else(|| index.as_ref().map(Index::len))
            .unwrap_or(0);
        validate_columns_layout(&names, &columns, height)?;
        let index = match index {
            Some(ix) => {
                ix.validate()?;
                if ix.len() != height {
                    return Err(VolasError::Shape(format!("index length {} != frame height {height}", ix.len())));
                }
                ix
            }
            None => extent.map_or_else(|| Index::positional(height), |e| Ok(Index::for_extent(e)))?,
        };
        let shared_index = SharedIndex::try_new_funded(index)?;
        check_small_duplicate_names(&names)?;
        let cols_bytes = (columns.capacity() as u128).saturating_mul(std::mem::size_of::<Column>() as u128);
        let (_, _, schema_est) = estimate_owned_schema_bytes(&names);
        let mut res = budget.try_reserve(cols_bytes.saturating_add(schema_est), "frame columns")?;
        let cols_hold = res.carve_retained(cols_bytes.min(u64::MAX as u128) as u64, "frame columns")?.into_hold()?;
        res.clear_logical_for_prepaid();
        Self::assemble_schema_funded_with_res(names, cols_hold, columns, shared_index, height, &mut res, false, budget)
    }

    /// Assemble a `DataFrame` from already-funded `columns` + `columns_hold` and `index`.
    #[doc(hidden)]
    pub fn try_from_funded_parts(
        names: Vec<String>, columns: Vec<Column>, columns_hold: MemoryHold, index: SharedIndex,
        nominal_height: Option<usize>, res: &mut MemoryReservation, budget: &Ar7Budget,
    ) -> Result<Self> {
        if names.len() != columns.len() {
            return Err(VolasError::Shape(format!("{} names but {} columns", names.len(), columns.len())));
        }
        let height = nominal_height.or_else(|| columns.first().map(Column::len)).unwrap_or_else(|| index.len());
        validate_columns_layout(&names, &columns, height)?;
        index.validate()?;
        if index.len() != height {
            return Err(VolasError::Shape(format!("index length {} != frame height {height}", index.len())));
        }
        Self::assemble_schema_funded_with_res(names, columns_hold, columns, index, height, res, false, budget)
    }

    /// Assemble a `DataFrame` from already-funded `names` (on `res`), `columns` + `columns_hold`, and `index`.
    #[doc(hidden)]
    pub fn try_from_funded_parts_with_funded_names(
        names: Vec<String>, columns: Vec<Column>, columns_hold: MemoryHold, index: SharedIndex,
        nominal_height: Option<usize>, res: &mut MemoryReservation, budget: &Ar7Budget,
    ) -> Result<Self> {
        if names.len() != columns.len() {
            return Err(VolasError::Shape(format!("{} names but {} columns", names.len(), columns.len())));
        }
        let height = nominal_height.or_else(|| columns.first().map(Column::len)).unwrap_or_else(|| index.len());
        validate_columns_layout(&names, &columns, height)?;
        index.validate()?;
        if index.len() != height {
            return Err(VolasError::Shape(format!("index length {} != frame height {height}", index.len())));
        }
        Self::assemble_schema_funded_with_res(names, columns_hold, columns, index, height, res, true, budget)
    }

    pub(crate) fn assemble_schema_funded(
        names: Vec<String>, columns: Vec<Column>, columns_hold: MemoryHold, index: SharedIndex,
        height: usize, names_on_res: Option<&mut MemoryReservation>, budget: &Ar7Budget,
    ) -> Result<Self> {
        match names_on_res {
            Some(res) => Self::assemble_schema_funded_with_res(names, columns_hold, columns, index, height, res, true, budget),
            None => {
                let mut res = budget.try_reserve(0, "frame schema")?;
                Self::assemble_schema_funded_with_res(names, columns_hold, columns, index, height, &mut res, false, budget)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble_schema_funded_with_res(
        // `columns_hold` is declared BEFORE `columns` so on any error path `columns` drops
        // strictly before `columns_hold` refunds (AR7 drop-before-refund).
        names: Vec<String>, columns_hold: MemoryHold, columns: Vec<Column>, index: SharedIndex,
        height: usize, res: &mut MemoryReservation, names_already_charged: bool, budget: &Ar7Budget,
    ) -> Result<Self> {
        if names.is_empty() && columns.is_empty() {
            let (empty_names, empty_dir) = schema::empty_schema_parts();
            let mut frame = Self {
                names: empty_names, columns, name_to_idx: empty_dir, index, height,
                ar7_columns_hold: columns_hold, ar7_schema_hold: None, ar7_leases: LeaseBag::empty(),
            };
            frame.admit_on(budget, "frame storage")?;
            #[cfg(debug_assertions)]
            frame.debug_check();
            return Ok(frame);
        }
        check_small_duplicate_names(&names)?;
        let (_, map_est, total_est) = estimate_owned_schema_bytes(&names);
        let mut schema_res = if res.ledger_id() == Some(budget.ledger_id()) {
            res.try_grow(if names_already_charged { map_est } else { total_est }, "frame schema")?;
            res.carve_retained(total_est.min(u64::MAX as u128) as u64, "frame schema")?
        } else {
            budget.try_reserve(total_est, "frame schema")?
        };
        let mut directory = SeededHashMap::default();
        directory.try_reserve(names.len()).map_err(|_| reservation_error(names.len(), "frame schema directory"))?;
        for (i, name) in names.iter().enumerate() {
            if directory.contains_key(name.as_str()) {
                return Err(VolasError::Value(format!("duplicate column name \"{name}\"")));
            }
            let mut key = String::new();
            key.try_reserve_exact(name.len()).map_err(|_| reservation_error(name.len(), "frame schema key bytes"))?;
            key.push_str(name);
            directory.insert(key, i);
        }
        let actual_bytes = compute_schema_bytes(&names, &directory);
        schema_res.try_resize(u128::from(actual_bytes), "frame schema")?;
        let names_share = StateShare::try_new(names, "frame shared names")?;
        let dir_share = StateShare::try_new(directory, "frame shared name directory")?;
        let schema_hold = TrackedHandle::try_new((), schema_res, actual_bytes, "frame schema")?;
        let mut frame = Self {
            names: names_share, columns, name_to_idx: dir_share, index, height,
            ar7_columns_hold: columns_hold, ar7_schema_hold: Some(schema_hold), ar7_leases: LeaseBag::empty(),
        };
        frame.admit_on(budget, "frame storage")?;
        #[cfg(debug_assertions)]
        frame.debug_check();
        Ok(frame)
    }

    /// Share this frame's schema with zero schema copy; admit schema/index/columns onto `budget`.
    #[doc(hidden)]
    pub fn same_schema_funded(
        &self, columns: Vec<Column>, columns_hold: MemoryHold, index: SharedIndex, budget: &Ar7Budget,
    ) -> Result<Self> {
        if columns.len() != self.names.len() {
            return Err(VolasError::Shape(format!("{} names but {} columns", self.names.len(), columns.len())));
        }
        index.validate()?;
        let height = index.len();
        for (name, col) in self.names.iter().zip(&columns) {
            if col.len() != height {
                return Err(VolasError::Shape(format!("column \"{name}\" has length {} but index length is {height}", col.len())));
            }
            admit_layout(name, col)?;
        }
        let mut frame = Self {
            names: self.names.clone(), columns, name_to_idx: self.name_to_idx.clone(), index, height,
            ar7_columns_hold: columns_hold, ar7_schema_hold: self.ar7_schema_hold.clone(),
            ar7_leases: LeaseBag::empty(),
        };
        frame.admit_on(budget, "frame storage")?;
        #[cfg(debug_assertions)]
        frame.debug_check();
        Ok(frame)
    }

    /// Clone this frame onto an AR7 `budget`, sharing schema and COW column/index storage.
    #[doc(hidden)]
    pub fn try_clone_funded(&self, budget: &Ar7Budget) -> Result<Self> {
        let mut res = budget.try_reserve(0, "frame columns")?;
        let (columns, cols_hold) = clone_columns_funded(&self.columns, &mut res, "frame columns")?;
        self.same_schema_funded(columns, cols_hold, self.index.clone(), budget)
    }

    /// Layout-free byte sum of `names` and `name_to_idx` storage capacity.
    #[doc(hidden)]
    pub fn schema_storage_bytes_ar7(&self) -> u64 {
        compute_schema_bytes(self.names.get(), self.name_to_idx.get())
    }

    /// Collect AR7 owner descriptors for `columns` capacity, schema, index, and every column.
    #[doc(hidden)]
    pub fn collect_owners(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        let cols_bytes = (self.columns.capacity() as u128)
            .saturating_mul(std::mem::size_of::<Column>() as u128)
            .min(u64::MAX as u128) as u64;
        if cols_bytes > 0 {
            push_owner(out, OwnerDescriptor::from_hold(self.columns.as_ptr().addr(), &self.ar7_columns_hold, cols_bytes))?;
        }
        if let Some(handle) = &self.ar7_schema_hold {
            push_owner(out, handle.descriptor())?;
        } else {
            let schema_bytes = self.schema_storage_bytes_ar7();
            if schema_bytes > 0 {
                push_owner(out, OwnerDescriptor {
                    owner_id: self.names.identity(), ledger_id: None,
                    chargeable_bytes: schema_bytes, excluded: false,
                })?;
            }
        }
        self.index.collect_owners(out)?;
        for col in &self.columns { col.collect_owners(out)?; }
        Ok(())
    }

    /// Total distinct chargeable storage bytes across this frame's owners.
    #[doc(hidden)]
    pub fn admit_storage_bytes(&self) -> u128 {
        let mut owners = Vec::new();
        if self.collect_owners(&mut owners).is_err() { return 0; }
        owners.retain(|o| !o.excluded);
        owners.sort_unstable_by_key(|o| o.owner_id);
        owners.dedup_by_key(|o| o.owner_id);
        owners.iter().map(|o| u128::from(o.chargeable_bytes)).sum()
    }

    /// Attach cross-ledger serving leases onto frame, index, and every column (AR7 §4.3).
    #[doc(hidden)]
    pub fn attach_leases(&mut self, leases: &LeaseBag) -> Result<()> {
        if leases.is_empty() { return Ok(()); }
        self.ar7_leases.merge_from(leases)?;
        self.index.attach_leases(leases)?;
        for col in &mut self.columns { col.attach_leases(leases)?; }
        Ok(())
    }

    /// Admit all backing owners of this frame onto `serving`.
    #[doc(hidden)]
    pub fn admit_on(&mut self, serving: &Ar7Budget, role: &'static str) -> Result<()> {
        let mut owners = Vec::new();
        self.collect_owners(&mut owners)?;
        let bag = LeaseBag::admit_owners(owners, serving, role)?;
        self.attach_leases(&bag)
    }

    /// Replace serving leases on `ledger_id` across frame, index, and columns.
    #[doc(hidden)]
    pub fn replace_leases_for_ledger(&mut self, ledger_id: usize, replacement: LeaseBag) -> Result<()> {
        self.ar7_leases.replace_for_ledger(ledger_id, replacement.clone())?;
        self.index.replace_leases_for_ledger(ledger_id, replacement.clone())?;
        for col in &mut self.columns { col.replace_leases_for_ledger(ledger_id, replacement.clone())?; }
        Ok(())
    }

    #[doc(hidden)]
    #[inline]
    pub fn ar7_leases(&self) -> &LeaseBag { &self.ar7_leases }

    /// Dense boolean mask marking duplicate rows across `subset` (or all columns
    /// when `None`), charging every temporary allocation on `budget` (AR7 §7).
    #[doc(hidden)]
    pub fn row_duplicated_funded(
        &self, subset: Option<&[&str]>, keep: DuplicateKeep, budget: &Ar7Budget,
    ) -> Result<Column> {
        if let Some(names) = subset {
            for &name in names { self.require_column_pos(name)?; }
        }
        let n = self.height;
        if n == 0 { return Ok(Column::bool(Vec::new())); }
        let mut out_res = budget.try_reserve(0, "row_duplicated result")?;
        let mut out = try_alloc_exact_vec::<bool>(n, &mut out_res, "row_duplicated result")?;
        if subset.map_or(self.columns.is_empty(), <[&str]>::is_empty) {
            match keep {
                DuplicateKeep::First => { out.push(false); out.resize(n, true); }
                DuplicateKeep::Last => { out.resize(n - 1, true); out.push(false); }
                DuplicateKeep::None => out.resize(n, n > 1),
            }
            return Column::from_bool_buffer(Buffer::try_from_vec_with_reservation(out, out_res)?, Validity::dense());
        }
        out.resize(n, false);

        // 1. Key column deduplication (`key_cols` + `seen` ReservationHashSet).
        let total_cols = subset.map_or(self.columns.len(), <[&str]>::len);
        let mut key_res = budget.try_reserve(0, "row_duplicated key columns")?;
        let mut key_cols = try_alloc_exact_vec::<&Column>(total_cols, &mut key_res, "row_duplicated key columns")?;
        {
            let mut seen = ReservationHashSet::<crate::ColumnIdentity>::try_with_capacity(
                0, budget, "row_duplicated column set",
            )?;
            if let Some(names) = subset {
                for &name in names {
                    let col = &self.columns[self.require_column_pos(name)?];
                    if seen.try_insert(col.storage_identity())? { key_cols.push(col); }
                }
            } else {
                for col in &self.columns {
                    if seen.try_insert(col.storage_identity())? { key_cols.push(col); }
                }
            }
            drop(seen);
        }

        // 2. Open-addressed row hash table: initial 16 slots + simultaneous old & new on 2x rehash.
        const EMPTY: usize = usize::MAX;
        let hasher = foldhash::fast::RandomState::default();
        let key_slice = key_cols.as_slice();
        let hash_row = |row: usize| -> u64 {
            let mut state = hasher.build_hasher();
            for col in key_slice { col.cell_key(row).hash(&mut state); }
            state.finish()
        };
        let rows_eq = |a: usize, b: usize| key_slice.iter().all(|c| c.cell_key(a) == c.cell_key(b));
        {
            let mut table_res = budget.try_reserve(0, "row_duplicated hash table")?;
            let mut table = try_alloc_exact_vec::<usize>(16, &mut table_res, "row_duplicated hash table")?;
            table.resize(16, EMPTY);
            let mut used = 0usize;
            let mut insert_or_mark = |row: usize, out_slice: &mut [bool]| -> Result<()> {
                if used * 10 >= table.len() * 7 {
                    let old_bytes = (table.capacity() as u128)
                        .saturating_mul(std::mem::size_of::<usize>() as u128)
                        .min(u64::MAX as u128) as u64;
                    let next_cap = table.len().checked_mul(2)
                        .ok_or_else(|| capacity_overflow("row_duplicated hash table"))?;
                    let mut next = try_alloc_exact_vec::<usize>(next_cap, &mut table_res, "row_duplicated hash table")?;
                    next.resize(next_cap, EMPTY);
                    let mask = next_cap - 1;
                    for &existing in &table {
                        if existing != EMPTY {
                            let mut slot = (hash_row(existing) as usize) & mask;
                            while next[slot] != EMPTY { slot = (slot + 1) & mask; }
                            next[slot] = existing;
                        }
                    }
                    let old = std::mem::replace(&mut table, next);
                    drop(old);
                    table_res.shrink(old_bytes);
                }
                let mask = table.len() - 1;
                let mut slot = (hash_row(row) as usize) & mask;
                loop {
                    let entry = table[slot];
                    if entry == EMPTY { table[slot] = row; used += 1; return Ok(()); }
                    if rows_eq(entry, row) {
                        out_slice[row] = true;
                        if matches!(keep, DuplicateKeep::None) { out_slice[entry] = true; }
                        return Ok(());
                    }
                    slot = (slot + 1) & mask;
                }
            };
            match keep {
                DuplicateKeep::Last => for row in (0..n).rev() { insert_or_mark(row, out.as_mut_slice())?; },
                DuplicateKeep::First | DuplicateKeep::None => for row in 0..n { insert_or_mark(row, out.as_mut_slice())?; },
            }
            drop(table);
            drop(table_res);
        }
        drop(key_cols);
        drop(key_res);
        Column::from_bool_buffer(Buffer::try_from_vec_with_reservation(out, out_res)?, Validity::dense())
    }

    // --- Physical record codec (AR7) -------------------------------------------------------

    /// Encode this frame into the exact little-endian physical record format on `res`.
    #[doc(hidden)]
    pub fn encode_record_funded(&self, out: &mut Vec<u8>, res: &mut MemoryReservation) -> Result<()> {
        let mut record: Vec<u8> = Vec::new();
        let write_result = (|| -> Result<()> {
            write_index_funded(self.index(), &mut record, res)?;
            write_record_len(self.width(), &mut record, res)?;
            for name in self.names() { write_record_text(name, &mut record, res)?; }
            for column in self.columns() { column.encode_record_funded(&mut record, res)?; }
            try_extend_exact_vec(out, &record, res, "frame record")
        })();
        let cap = record.capacity() as u64;
        drop(record);
        res.shrink(cap);
        write_result
    }

    /// Decode a physical frame record funded against an AR7 `budget`.
    #[doc(hidden)]
    pub fn decode_record_funded(bytes: &[u8], budget: &Ar7Budget) -> Result<Self> {
        let mut reader = FundedRecordReader::new(bytes);
        let index = read_index_funded(&mut reader, budget)?;
        let width = reader.len()?;
        reader.require_items(width, 17)?;
        let mut names_reader = reader;
        for _ in 0..width { reader.text()?; }
        let mut res = budget.try_reserve(0, "record frame columns")?;
        let mut names = try_alloc_exact_vec::<String>(width, &mut res, "frame column names")?;
        for _ in 0..width {
            let text = names_reader.text().expect("checked record name");
            let mut s = try_alloc_exact_string(text.len(), &mut res, "frame column names")?;
            s.push_str(text);
            names.push(s);
        }
        super::funded_preflight::validate_schema_names_funded(names.iter().map(String::as_str), |_| Ok(()), budget)?;
        let mut columns = try_alloc_exact_vec::<Column>(width, &mut res, "record frame columns")?;
        for _ in 0..width {
            let col = Column::decode_record_funded(reader.take_column_slice()?, budget)?;
            if col.len() != index.len() {
                return Err(invalid_record("column length does not match the index"));
            }
            columns.push(col);
        }
        reader.finish()?;
        let height = index.len();
        let shared_index = SharedIndex::try_new_funded(index)?;
        let cols_hold = carve_vec_cols_hold(&columns, &mut res, "frame columns")?;
        Self::assemble_schema_funded(names, columns, cols_hold, shared_index, height, Some(&mut res), budget)
    }

    // --- Row admission, appends, and cell writes (AR7) -------------------------------------

    /// Admit `rows` against this frame's schema and dtypes, NA-padding omitted columns.
    #[doc(hidden)]
    pub fn admit_data_rows_funded<'a>(&self, rows: &'a DataFrame, budget: &Ar7Budget) -> Result<Cow<'a, DataFrame>> {
        let admitted = self.admit_rows_funded(rows, budget)?;
        if admitted.leads && admitted.rows.width() == self.width() { return Ok(admitted.rows); }
        let rows = admitted.rows.as_ref();
        let mut floor = col_vec_bytes(self.width());
        for (name, target) in self.names.iter().zip(&self.columns) {
            if rows.column_pos(name).is_none() {
                floor = floor.saturating_add(na_column_floor_bytes(target.dtype(), rows.height));
            }
        }
        let mut res = budget.try_reserve(floor, "padded frame bytes")?;
        res.clear_logical_for_prepaid();
        let mut columns = try_alloc_exact_vec::<Column>(self.width(), &mut res, "padded frame columns")?;
        for (name, target) in self.names.iter().zip(&self.columns) {
            columns.push(match rows.column_pos(name) {
                Some(pos) => rows.columns[pos].clone(),
                None => Column::na_of_funded(target.dtype(), rows.height, &mut res)?,
            });
        }
        res.trim_to_logical();
        let cols_hold = carve_vec_cols_hold(&columns, &mut res, "padded frame columns")?;
        drop(res);
        Ok(Cow::Owned(self.same_schema_funded(columns, cols_hold, rows.index.clone(), budget)?))
    }

    fn admit_rows_funded<'a, 't>(&'t self, rows: &'a DataFrame, budget: &Ar7Budget) -> Result<AdmittedFunded<'a, 't>> {
        let prefix = self.leads_with(rows);
        let (mut extra, mut convert) = (None, false);
        for (k, (name, col)) in rows.names.iter().zip(&rows.columns).enumerate() {
            let target = if prefix { Some(k) } else { self.name_to_idx.get().get(name).copied() };
            let Some(target) = target else { extra.get_or_insert(name); continue; };
            convert |= col.dtype() != self.columns[target].dtype();
        }
        if let Some(name) = extra {
            return Err(VolasError::Value(format!(
                "append: column {name:?} is not in the target frame — appended rows must \
                 not introduce a new column (a missing column is NA-padded; an extra one \
                 is rejected so data is never silently dropped)"
            )));
        }
        let index = self.index.admit_input(&rows.index)?;
        if !convert { return Ok(AdmittedFunded { rows: Cow::Borrowed(rows), leads: prefix, index }); }
        let mut floor = col_vec_bytes(rows.width());
        for (name, col) in rows.names.iter().zip(&rows.columns) {
            let target_dtype = self.columns[self.name_to_idx[name]].dtype();
            if col.dtype() != target_dtype {
                if !target_dtype.accepts_write_from(col.dtype()) {
                    return Err(VolasError::DType(format!(
                        "cannot store {} values in a {target_dtype} column", col.dtype()
                    )).with_column(name));
                }
                floor = floor.saturating_add(
                    (col.len() as u128).saturating_mul(crate::column::capacity::fixed_elem_bytes(target_dtype) as u128),
                );
            }
        }
        let mut res = budget.try_reserve(floor, "converted row columns")?;
        res.clear_logical_for_prepaid();
        let mut columns = try_alloc_exact_vec::<Column>(rows.width(), &mut res, "converted row columns")?;
        for (name, col) in rows.names.iter().zip(&rows.columns) {
            let target_dtype = self.columns[self.name_to_idx[name]].dtype();
            columns.push(if col.dtype() == target_dtype {
                col.clone()
            } else {
                col.convert_lossless_on_res(target_dtype, &mut res).map_err(|e| e.with_column(name))?
            });
        }
        res.trim_to_logical();
        let cols_hold = carve_vec_cols_hold(&columns, &mut res, "converted row columns")?;
        drop(res);
        let converted = rows.same_schema_funded(columns, cols_hold, rows.index.clone(), budget)?;
        Ok(AdmittedFunded { rows: Cow::Owned(converted), leads: prefix, index })
    }

    /// Append `other`'s rows in place with bounded-window retention `(from, shown)` on `budget`.
    #[doc(hidden)]
    pub fn append_in_window_funded(
        &mut self, other: &DataFrame, from: usize, shown: usize, budget: &Ar7Budget,
    ) -> Result<()> {
        self.index.check_append_window(from, shown)?;
        let (rows, leads, plan) = {
            let AdmittedFunded { rows, leads, index } = self.admit_rows_funded(other, budget)?;
            (rows, leads, index.row_plan(from, shown)?)
        };
        let compact = plan.compact_from();
        if compact == 0 {
            self.prepare_row_append_funded(&rows, leads, plan, budget)?.land();
        } else {
            let mut candidate = self.slice_rows_funded(compact, self.height, SliceMode::LiveAppend, budget)?;
            candidate.prepare_row_append_funded(&rows, leads, plan, budget)?.land();
            *self = candidate;
        }
        Ok(())
    }

    /// Append strictly later rows funded on `budget`.
    #[doc(hidden)]
    pub fn append_new_funded(&mut self, other: &DataFrame, budget: &Ar7Budget) -> Result<()> {
        let (rows, leads, row_plan) = {
            let AdmittedFunded { rows, leads, index } = self.admit_rows_funded(other, budget)?;
            (rows, leads, crate::index::AppendTail::new_rows(index.plan(AppendMode::NewRows)?))
        };
        self.prepare_row_append_funded(&rows, leads, row_plan, budget)?.land();
        Ok(())
    }

    /// Stage a row append/replacement transaction funded on `budget`.
    /// Uses zero-allocation in-place landing when columns and index already
    /// hold prepared unique spare capacity, and pre-reserves cumulative growth
    /// across all columns + index upfront before allocating any single column.
    #[doc(hidden)]
    pub fn prepare_row_append_funded<'frame, 'rows>(
        &'frame mut self,
        rows: &'rows DataFrame,
        leads: bool,
        plan: RowPlan<'rows>,
        budget: &Ar7Budget,
    ) -> Result<PreparedRowAppendFunded<'frame, 'rows>> {
        plan.validate_target(&self.index, &rows.index)?;
        if leads != self.leads_with(rows)
            || rows.names.iter().zip(&rows.columns).enumerate().any(|(pos, (name, col))| {
                let dst = if leads { Some(pos) } else { self.column_pos(name) };
                dst.is_none_or(|dst| self.columns[dst].dtype() != col.dtype())
            })
        {
            return Err(VolasError::Shape("row append plan does not match the frame schema".into()));
        }
        let added = plan.appended();
        let replaces = plan.replaces();
        let writes_columns = added != 0 || replaces;
        let append = match &plan {
            RowPlan::Append(tail) => Some(tail.as_plan()).filter(|p| self.index.append_mutates(p)),
            _ => None,
        };
        let extends_range = matches!(&plan, RowPlan::Range(_)) && added != 0;
        let stage_index = append.is_some_and(|p| !self.index.is_growth_prepared(p));
        let shared_index = (append.is_some() || extends_range) && self.index.get_mut().is_none();
        let cols_ready = !writes_columns
            || self.columns.iter().enumerate().all(|(pos, col)| {
                col.growth_is_prepared(added, replaces)
                    && Self::source_of(&self.names[pos], pos, rows, leads)
                        .is_some_and(|source| !rows.columns[source].has_missing())
            });
        if cols_ready && !stage_index && !shared_index {
            let index = if append.is_some() {
                super::admit_prepare::PreparedFrameIndex::InPlace(
                    crate::index::PreparedIndex::InPlace,
                )
            } else if extends_range {
                super::admit_prepare::PreparedFrameIndex::Range(None)
            } else {
                super::admit_prepare::PreparedFrameIndex::Unchanged
            };
            return Ok(PreparedRowAppendFunded {
                frame: self,
                rows,
                leads,
                plan,
                staged_columns: None,
                staged_index: index,
            });
        }

        // Pre-reserve cumulative growth across ALL columns + index upfront
        // before materializing any single column (prevents partial OOM blowup).
        let mut peak = 0u128;
        let mut staged_count = 0usize;
        if !cols_ready {
            for (pos, column) in self.columns.iter().enumerate() {
                let source = Self::source_of(&self.names[pos], pos, rows, leads)
                    .map(|idx| &rows.columns[idx]);
                let (needs_stage, bytes) =
                    column.row_growth_payload_bytes(added, source, replaces)?;
                if needs_stage {
                    staged_count += 1;
                    peak = peak.saturating_add(bytes);
                }
            }
            if staged_count > 0 {
                peak = peak.saturating_add(
                    (staged_count as u128)
                        .saturating_mul(std::mem::size_of::<(usize, Column)>() as u128),
                );
            }
        }
        if let Some(p) = append {
            if stage_index || shared_index {
                peak = peak.saturating_add(self.index.append_growth_payload_bytes(p)?);
            }
        }
        let role = if self.columns.is_empty() {
            self.index.growth_role()
        } else {
            "column growth"
        };
        let mut preflight = budget.try_reserve(peak, role)?;
        let mut res = budget.try_reserve(0, role)?;
        let mut staged_columns = None;
        if !cols_ready {
            for (pos, column) in self.columns.iter().enumerate() {
                let source = Self::source_of(&self.names[pos], pos, rows, leads)
                    .map(|idx| &rows.columns[idx]);
                let (needs_stage, col_bytes) =
                    column.row_growth_payload_bytes(added, source, replaces)?;
                if needs_stage {
                    preflight.shrink(col_bytes.min(u64::MAX as u128) as u64);
                }
                if let Some(candidate) =
                    column.stage_row_growth_funded(added, source, replaces, &mut res)?
                {
                    if staged_columns.is_none() {
                        let dir_bytes = (staged_count as u128)
                            .saturating_mul(std::mem::size_of::<(usize, Column)>() as u128)
                            .min(u64::MAX as u128) as u64;
                        preflight.shrink(dir_bytes);
                        staged_columns = Some(try_alloc_exact_vec::<(usize, Column)>(
                            staged_count,
                            &mut res,
                            "staged frame columns",
                        )?);
                    }
                    staged_columns
                        .as_mut()
                        .expect("staged directory")
                        .push((pos, candidate));
                }
            }
        }
        let staged_index = if let Some(p) = append {
            if stage_index || shared_index {
                let idx_bytes =
                    self.index.append_growth_payload_bytes(p)?.min(u64::MAX as u128) as u64;
                preflight.shrink(idx_bytes);
                let mut candidate = (*self.index).clone();
                let prepared = candidate.prepare_append_funded(p, &mut res)?;
                super::admit_prepare::PreparedFrameIndex::Staged(
                    SharedIndex::try_new_funded(candidate)?,
                    prepared,
                )
            } else {
                super::admit_prepare::PreparedFrameIndex::InPlace(
                    crate::index::PreparedIndex::InPlace,
                )
            }
        } else if extends_range {
            let candidate = if shared_index {
                Some(SharedIndex::try_new_funded((*self.index).clone())?)
            } else {
                None
            };
            super::admit_prepare::PreparedFrameIndex::Range(candidate)
        } else {
            super::admit_prepare::PreparedFrameIndex::Unchanged
        };
        drop(preflight);
        drop(res);
        Ok(PreparedRowAppendFunded {
            frame: self,
            rows,
            leads,
            plan,
            staged_columns,
            staged_index,
        })
    }
}

struct AdmittedFunded<'a, 'target> {
    rows: Cow<'a, DataFrame>,
    leads: bool,
    index: crate::index::IndexInput<'target, 'a>,
}

/// AR7 staged row append/replacement transaction. Dropping without `.land()` leaves `frame` unchanged.
#[doc(hidden)]
pub struct PreparedRowAppendFunded<'frame, 'rows> {
    frame: &'frame mut DataFrame,
    rows: &'rows DataFrame,
    leads: bool,
    plan: RowPlan<'rows>,
    staged_columns: Option<Vec<(usize, Column)>>,
    staged_index: super::admit_prepare::PreparedFrameIndex,
}

impl PreparedRowAppendFunded<'_, '_> {
    #[doc(hidden)]
    pub fn land(self) {
        let Self {
            frame,
            rows,
            leads,
            plan,
            staged_columns,
            staged_index,
        } = self;
        if let Some(columns) = staged_columns {
            frame.install_staged_columns(columns);
        }
        if plan.appended() != 0 || plan.replaces() {
            for column in &mut frame.columns {
                column.mark_growth_prepared();
            }
        }
        frame.land_rows(rows, leads, plan, staged_index);
    }
}

// --- Wire-format record helpers (exact match with `dataframe/record.rs`) ---------------

fn write_record_len(len: usize, out: &mut Vec<u8>, res: &mut MemoryReservation) -> Result<()> {
    let len = u64::try_from(len).map_err(|_| capacity_overflow("record length"))?;
    try_extend_exact_vec(out, &len.to_le_bytes(), res, "frame record")
}

fn write_record_text(text: &str, out: &mut Vec<u8>, res: &mut MemoryReservation) -> Result<()> {
    write_record_len(text.len(), out, res)?;
    try_extend_exact_vec(out, text.as_bytes(), res, "frame record")
}

fn write_record_opt_text(text: Option<&str>, out: &mut Vec<u8>, res: &mut MemoryReservation) -> Result<()> {
    try_push_exact_vec(out, u8::from(text.is_some()), res, "frame record")?;
    if let Some(text) = text { write_record_text(text, out, res)?; }
    Ok(())
}

fn write_index_funded(index: &Index, out: &mut Vec<u8>, res: &mut MemoryReservation) -> Result<()> {
    write_record_opt_text(index.name(), out, res)?;
    write_record_len(index.len(), out, res)?;
    match index.kind() {
        IndexKind::Range { start, .. } => {
            try_push_exact_vec(out, 0, res, "frame record")?;
            try_extend_exact_vec(out, &start.to_le_bytes(), res, "frame record")
        }
        IndexKind::IntRange(labels) => {
            let (first, step, _) = labels.parts();
            try_push_exact_vec(out, 1, res, "frame record")?;
            try_extend_exact_vec(out, &first.to_le_bytes(), res, "frame record")?;
            try_extend_exact_vec(out, &step.to_le_bytes(), res, "frame record")
        }
        IndexKind::Int64(labels) => {
            try_push_exact_vec(out, 2, res, "frame record")?;
            for &v in labels.iter() { try_extend_exact_vec(out, &v.to_le_bytes(), res, "frame record")?; }
            Ok(())
        }
        IndexKind::Str(labels) => {
            try_push_exact_vec(out, 3, res, "frame record")?;
            for v in labels.iter() { write_record_text(v, out, res)?; }
            Ok(())
        }
        IndexKind::Datetime(labels, tz) => {
            try_push_exact_vec(out, 4, res, "frame record")?;
            match tz {
                Tz::Naive => try_push_exact_vec(out, 0, res, "frame record")?,
                Tz::Utc => try_push_exact_vec(out, 1, res, "frame record")?,
                Tz::Offset(s) => {
                    try_push_exact_vec(out, 2, res, "frame record")?;
                    try_extend_exact_vec(out, &s.to_le_bytes(), res, "frame record")?;
                }
                Tz::Named(rules) => {
                    try_push_exact_vec(out, 3, res, "frame record")?;
                    write_record_text(rules.key(), out, res)?;
                    write_record_text(rules.source(), out, res)?;
                    write_record_opt_text(rules.version(), out, res)?;
                    write_record_len(rules.bytes().len(), out, res)?;
                    try_extend_exact_vec(out, rules.bytes(), res, "frame record")?;
                }
            }
            for &v in labels.iter() { try_extend_exact_vec(out, &v.to_le_bytes(), res, "frame record")?; }
            Ok(())
        }
    }
}

#[derive(Clone, Copy)]
struct FundedRecordReader<'a> { tail: &'a [u8] }

impl<'a> FundedRecordReader<'a> {
    fn new(bytes: &'a [u8]) -> Self { Self { tail: bytes } }
    fn finish(self) -> Result<()> {
        if self.tail.is_empty() { Ok(()) } else { Err(invalid_record("trailing bytes")) }
    }
    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        let (bytes, tail) = self.tail.split_at_checked(len).ok_or_else(|| invalid_record("truncated record"))?;
        self.tail = tail;
        Ok(bytes)
    }
    fn byte(&mut self) -> Result<u8> { Ok(self.word::<1>()?[0]) }
    fn word<const N: usize>(&mut self) -> Result<[u8; N]> { Ok(self.take(N)?.try_into().expect("checked word")) }
    fn len(&mut self) -> Result<usize> {
        usize::try_from(u64::from_le_bytes(self.word()?)).map_err(|_| invalid_record("length out of range"))
    }
    fn fragment(&mut self) -> Result<&'a [u8]> { let size = self.len()?; self.take(size) }
    fn text(&mut self) -> Result<&'a str> {
        std::str::from_utf8(self.fragment()?).map_err(|_| invalid_record("invalid UTF-8"))
    }
    fn optional_text(&mut self) -> Result<Option<&'a str>> {
        match self.byte()? { 0 => Ok(None), 1 => self.text().map(Some), _ => Err(invalid_record("invalid optional text tag")) }
    }
    fn require_items(&self, count: usize, min_bytes: usize) -> Result<()> {
        if count <= self.tail.len() / min_bytes { Ok(()) } else { Err(invalid_record("truncated item list")) }
    }
    fn i64_buffer(&mut self, rows: usize, budget: &Ar7Budget) -> Result<Buffer<i64>> {
        self.require_items(rows, 8)?;
        let bytes = self.take(rows * 8)?;
        let mut res = budget.try_reserve(0, "record values")?;
        let mut values = try_alloc_exact_vec::<i64>(rows, &mut res, "record values")?;
        for chunk in bytes.chunks_exact(8) { values.push(i64::from_le_bytes(chunk.try_into().expect("8B"))); }
        Buffer::try_from_vec_with_reservation(values, res)
    }
    fn strings(&mut self, rows: usize, budget: &Ar7Budget) -> Result<crate::StrBuffer> {
        self.require_items(rows, 8)?;
        let mut scan = *self;
        let mut total = 0usize;
        for _ in 0..rows { total += scan.text()?.len(); }
        let mut res = budget.try_reserve(0, "record strings")?;
        let mut builder = FundedStrBuilder::try_with_capacity(rows, total, &mut res)?;
        for _ in 0..rows { builder.try_push(self.text()?)?; }
        builder.finish()
    }
    fn take_column_slice(&mut self) -> Result<&'a [u8]> {
        let start = self.tail;
        let tag = self.byte()?;
        let rows = self.len()?;
        crate::bounds::admit_rows(rows)?;
        self.take(rows)?;
        match tag {
            0 | 2 | 5 => { self.require_items(rows, 8)?; self.take(rows * 8)?; }
            1 | 3 => { self.require_items(rows, 4)?; self.take(rows * 4)?; }
            4 => { self.require_items(rows, 1)?; self.take(rows)?; }
            6 => { self.require_items(rows, 8)?; for _ in 0..rows { let _ = self.fragment()?; } }
            _ => return Err(invalid_record("unknown column dtype")),
        }
        Ok(&start[..start.len() - self.tail.len()])
    }
}

fn read_index_funded(reader: &mut FundedRecordReader<'_>, budget: &Ar7Budget) -> Result<Index> {
    let name = reader.optional_text()?;
    let rows = reader.len()?;
    crate::bounds::admit_rows(rows)?;
    let kind = match reader.byte()? {
        0 => IndexKind::Range { start: i64::from_le_bytes(reader.word()?), len: rows },
        1 => IndexKind::IntRange(RangeLabels::checked(
            i64::from_le_bytes(reader.word()?), i64::from_le_bytes(reader.word()?), rows,
        )?),
        2 => IndexKind::Int64(reader.i64_buffer(rows, budget)?),
        3 => IndexKind::Str(reader.strings(rows, budget)?),
        4 => {
            let tz = read_tz_funded(reader, budget)?;
            IndexKind::Datetime(reader.i64_buffer(rows, budget)?, tz)
        }
        _ => return Err(invalid_record("unknown index kind")),
    };
    let mut res = budget.try_reserve(0, "record index name")?;
    let held_name = name.map(|t| held_string_funded(t, &mut res, "record index name")).transpose()?;
    Index::new_funded(None, kind, budget)?.with_held_name(held_name)
}

fn read_tz_funded(reader: &mut FundedRecordReader<'_>, budget: &Ar7Budget) -> Result<Tz> {
    match reader.byte()? {
        0 => Ok(Tz::Naive),
        1 => Ok(Tz::Utc),
        2 => {
            let offset = i32::from_le_bytes(reader.word()?);
            if offset.unsigned_abs() > crate::tz::MAX_ABS_OFFSET_SECS as u32 {
                return Err(invalid_record("invalid timezone offset"));
            }
            Ok(Tz::Offset(offset))
        }
        3 => {
            let (key, source, release, raw) = (reader.text()?, reader.text()?, reader.optional_text()?, reader.fragment()?);
            let peak = (key.len() + source.len() + release.map_or(0, str::len)) as u128
                + (raw.len() as u128).saturating_mul(512) + 512 * 1024;
            let mut tz_res = budget.try_reserve(peak, "record timezone rules")?;
            let mut raw_vec = try_alloc_exact_vec::<u8>(raw.len(), &mut tz_res, "record timezone rules")?;
            raw_vec.extend_from_slice(raw);
            let mut src_str = try_alloc_exact_string(source.len(), &mut tz_res, "record timezone rules")?;
            src_str.push_str(source);
            let rel_str = release.map(|r| -> Result<String> {
                let mut s = try_alloc_exact_string(r.len(), &mut tz_res, "record timezone rules")?;
                s.push_str(r);
                Ok(s)
            }).transpose()?;
            Tz::from_tzif(key, raw_vec, src_str, rel_str)
        }
        _ => Err(invalid_record("unknown timezone kind")),
    }
}
