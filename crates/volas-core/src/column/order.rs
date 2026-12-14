//! `Column` order-based operations — unique, sort/rank, typed running extremes,
//! duplicate detection, and value equality.

use super::*;

/// Which occurrence of a duplicate value/row to keep unflagged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DuplicateKeep {
    First,
    Last,
    None,
}

impl Column {
    /// Count valid cells, including NaN and infinity.
    #[doc(hidden)]
    pub fn count(&self) -> usize {
        self.len() - self.null_count()
    }

    /// Number of distinct present values (pandas `nunique`, `dropna=True`).
    #[doc(hidden)]
    pub fn nunique(&self) -> Result<usize> {
        self.nunique_in_budget(&crate::MemoryBudget::host_default())
    }

    /// Number of distinct present values bounded by `budget`.
    #[doc(hidden)]
    pub fn nunique_in_budget(&self, budget: &MemoryBudget) -> Result<usize> {
        Ok(self
            .group_records_in_budget(budget)?
            .iter()
            .filter(|(_, _, na)| !na)
            .count())
    }

    /// First-appearance index of each distinct value (pandas `unique` order),
    /// **including one missing slot** if the column has any NA — so `take`ing these
    /// indices yields the distinct values with a single `NA` where present.
    #[doc(hidden)]
    pub fn unique_indices(&self) -> Result<Vec<usize>> {
        self.unique_indices_in_budget(&crate::MemoryBudget::host_default())
    }

    /// First-appearance indices bounded by `budget`.
    #[doc(hidden)]
    pub fn unique_indices_in_budget(&self, budget: &MemoryBudget) -> Result<Vec<usize>> {
        let records = self.group_records_in_budget(budget)?;
        let bytes = records.capacity() as u128 * size_of::<(usize, usize, bool)>() as u128
            + records.len() as u128 * size_of::<usize>() as u128;
        budget.check_transient(records.len(), bytes, "unique value positions")?;
        let mut out = crate::reserve_rows(records.len(), "unique value positions")?;
        out.extend(records.into_iter().map(|(first, _, _)| first));
        Ok(out)
    }

    /// Distinct-value group records `(first_index, count, is_na)` in order of first
    /// appearance. Missing values form one group and valid NaNs form another.
    #[doc(hidden)]
    pub fn group_records_in_budget(
        &self,
        budget: &MemoryBudget,
    ) -> Result<Vec<(usize, usize, bool)>> {
        match &self.data {
            ColumnValues::I32(values) => {
                let valid = &self.validity;
                group_by(self.len(), budget, |i| {
                    valid.is_valid_in_bounds(i).then(|| values[i])
                })
            }
            _ => group_by(self.len(), budget, |i| self.cell_key(i)),
        }
    }

    /// Frequency of each distinct value as `(values, counts)`.
    ///
    /// When `dropna` is true, missing (`NA`) cells are excluded; valid `NaN`
    /// floats are kept as their own group. When `sort` is true, rows are sorted
    /// stably by count (`ascending` or descending), preserving first-appearance
    /// order on ties.
    #[doc(hidden)]
    pub fn value_counts(
        &self,
        sort: bool,
        ascending: bool,
        dropna: bool,
        budget: &mut MemoryBudget,
    ) -> Result<(Column, Column)> {
        let mut records = self.group_records_in_budget(budget)?;
        if dropna {
            records.retain(|&(_, _, is_na)| !is_na);
        }
        if sort {
            records.sort_by(|a, b| {
                if ascending {
                    a.1.cmp(&b.1)
                } else {
                    b.1.cmp(&a.1)
                }
            });
        }
        let n = records.len();
        let val_kind = self.gather_buffer_kind(records.iter().map(|&(first, _, _)| first), 0, 0)?;
        let cnt_kind = crate::BufferKind::FixedColumn {
            dtype: DType::I64,
            rows: n,
            spare: 0,
            validity: crate::ValiditySpec::None,
        };
        let live_bytes =
            (records.capacity() as u128).saturating_mul(size_of::<(usize, usize, bool)>() as u128);
        let mut plan = crate::MaterializationPlan::new("value_counts", n);
        let val_slot = plan.push(
            val_kind,
            crate::SharingMode::Owned,
            crate::Lifetime::Persistent,
        );
        let cnt_slot = plan.push(
            cnt_kind,
            crate::SharingMode::Owned,
            crate::Lifetime::Persistent,
        );
        let live_slot = plan.push(
            crate::BufferKind::Overhead { bytes: live_bytes },
            crate::SharingMode::Owned,
            crate::Lifetime::Transient { stage: 0 },
        );
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope)?;
        admitted.claim_external(live_slot, live_bytes);
        let values = self.gather_admitted(
            records.iter().map(|&(first, _, _)| first),
            0,
            0,
            &mut admitted,
            val_slot,
        )?;
        let mut counts = admitted.alloc_vec::<i64>(cnt_slot, n)?;
        for &(_, count, _) in &records {
            counts
                .push(i64::try_from(count).map_err(|_| crate::materialization::capacity_overflow("top counts"))?);
        }
        admitted.finish();
        scope.commit();
        Ok((values, Column::i64(counts)))
    }

    /// The most frequent distinct value(s) in ascending order (ties preserved).
    ///
    /// When `dropna` is true, missing (`NA`) cells are excluded from frequency
    /// counts; valid `NaN` floats participate as their own distinct group.
    #[doc(hidden)]
    pub fn mode(&self, dropna: bool, budget: &mut MemoryBudget) -> Result<Column> {
        let mut records = self.group_records_in_budget(budget)?;
        if dropna {
            records.retain(|&(_, _, is_na)| !is_na);
        }
        let max_count = records.iter().map(|&(_, c, _)| c).max().unwrap_or(0);
        records.retain(|&(_, c, _)| c == max_count);
        let category = |row: usize, is_na: bool| -> u8 {
            if is_na {
                2
            } else if self.valid_float_at(row).is_some_and(f64::is_nan) {
                1
            } else {
                0
            }
        };
        records.sort_by(|&(a, _, a_na), &(b, _, b_na)| {
            let ca = category(a, a_na);
            let cb = category(b, b_na);
            ca.cmp(&cb).then_with(|| {
                if ca == 0 {
                    self.cmp_at(a, b)
                } else {
                    Ordering::Equal
                }
            })
        });
        let val_kind = self.gather_buffer_kind(records.iter().map(|&(first, _, _)| first), 0, 0)?;
        let live_bytes =
            (records.capacity() as u128).saturating_mul(size_of::<(usize, usize, bool)>() as u128);
        let mut plan = crate::MaterializationPlan::new("mode", records.len());
        let slot = plan.push(
            val_kind,
            crate::SharingMode::Owned,
            crate::Lifetime::Persistent,
        );
        let live_slot = plan.push(
            crate::BufferKind::Overhead { bytes: live_bytes },
            crate::SharingMode::Owned,
            crate::Lifetime::Transient { stage: 0 },
        );
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope)?;
        admitted.claim_external(live_slot, live_bytes);
        let out = self.gather_admitted(
            records.iter().map(|&(first, _, _)| first),
            0,
            0,
            &mut admitted,
            slot,
        )?;
        admitted.finish();
        scope.commit();
        Ok(out)
    }

    /// Dense boolean membership mask: `true` where the cell matches any entry in `values`.
    ///
    /// Exact integer values match across numeric widths and `Bool`; `NA` matches
    /// only when `values` contains `NA`, and valid `NaN` matches valid `NaN`.
    #[doc(hidden)]
    pub fn isin(&self, values: &Column, budget: &mut MemoryBudget) -> Result<Column> {
        self.isin_many(std::slice::from_ref(values), budget)
    }

    /// Element-wise membership across one or more probe columns, sharing one
    /// deduplicated [`CellKey`] lookup set.
    #[doc(hidden)]
    pub fn isin_many(&self, values: &[Column], budget: &mut MemoryBudget) -> Result<Column> {
        for probe in values {
            super::pair::Pair::of(self, Operand::Column(probe)).check_comparable()?;
        }
        let mut seen = crate::SeededHashSet::<CellKey<'_>>::default();
        let mut has_na = false;
        let probe_len: usize = values.iter().map(Column::len).sum();
        for probe in values {
            for row in 0..probe.len() {
                match probe.membership_key(row) {
                    None => has_na = true,
                    Some(key) => {
                        if !seen.contains(&key) {
                            if seen.len() == seen.capacity() {
                                crate::grow_hashset_in_budget(
                                    budget,
                                    &mut seen,
                                    probe_len,
                                    "isin membership set",
                                )?;
                            }
                            seen.insert(key);
                        }
                    }
                }
            }
        }
        let n = self.len();
        let live_bytes =
            crate::materialization::hashtable_bytes(seen.capacity(), size_of::<CellKey<'_>>());
        let mut plan = crate::MaterializationPlan::new("isin result", n);
        let slot = plan.push(
            crate::BufferKind::FixedColumn {
                dtype: DType::Bool,
                rows: n,
                spare: 0,
                validity: crate::ValiditySpec::None,
            },
            crate::SharingMode::Owned,
            crate::Lifetime::Persistent,
        );
        let live_slot = plan.push(
            crate::BufferKind::Overhead { bytes: live_bytes },
            crate::SharingMode::Owned,
            crate::Lifetime::Transient { stage: 0 },
        );
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope)?;
        admitted.claim_external(live_slot, live_bytes);
        let mut out = admitted.alloc_vec::<bool>(slot, n)?;
        for row in 0..n {
            out.push(match self.membership_key(row) {
                None => has_na,
                Some(key) => seen.contains(&key),
            });
        }
        admitted.finish();
        scope.commit();
        Ok(Column::bool(out))
    }

    /// Dense boolean duplicate mask honoring `keep` (`First`, `Last`, or `None`).
    ///
    /// Missing (`NA`) cells share one identity and valid `NaN` floats share one
    /// identity (matching [`crate::DataFrame::row_duplicated`]).
    #[doc(hidden)]
    pub fn duplicated(
        &self,
        keep: DuplicateKeep,
        budget: &mut MemoryBudget,
    ) -> Result<Column> {
        let n = self.len();
        if n == 0 {
            return Ok(Column::bool(Vec::new()));
        }
        let (plan, slot) = crate::MaterializationPlan::single(
            "duplicate flags",
            n,
            crate::BufferKind::FixedColumn {
                dtype: DType::Bool,
                rows: n,
                spare: 0,
                validity: crate::ValiditySpec::None,
            },
        );
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope)?;
        let out = admitted.alloc_vec::<bool>(slot, n)?;
        let out = match &self.data {
            ColumnValues::I32(v) => mark_duplicates_typed(n, keep, out, &scope, |i| {
                self.validity.is_valid_in_bounds(i).then(|| v[i])
            })?,
            ColumnValues::I64(v) => mark_duplicates_typed(n, keep, out, &scope, |i| {
                self.validity.is_valid_in_bounds(i).then(|| v[i])
            })?,
            ColumnValues::Bool(v) => mark_duplicates_typed(n, keep, out, &scope, |i| {
                self.validity.is_valid_in_bounds(i).then(|| v[i])
            })?,
            ColumnValues::Datetime(v) => mark_duplicates_typed(n, keep, out, &scope, |i| {
                self.validity.is_valid_in_bounds(i).then(|| v[i])
            })?,
            ColumnValues::Str(v) => mark_duplicates_typed(n, keep, out, &scope, |i| {
                self.validity.is_valid_in_bounds(i).then(|| v.get(i))
            })?,
            _ => mark_duplicates_typed(n, keep, out, &scope, |i| self.cell_key(i))?,
        };
        admitted.finish();
        scope.commit();
        Ok(Column::bool(out))
    }

    /// Whether every cell in this column is distinct (stopping on the first duplicate).
    ///
    /// Missing (`NA`) cells count as one shared identity and valid `NaN` floats
    /// count as one shared identity.
    #[doc(hidden)]
    pub fn is_unique(&self, budget: &MemoryBudget) -> Result<bool> {
        let n = self.len();
        if n <= 1 {
            return Ok(true);
        }
        match &self.data {
            ColumnValues::I32(v) => is_unique_typed(n, budget, |i| {
                self.validity.is_valid_in_bounds(i).then(|| v[i])
            }),
            ColumnValues::I64(v) => is_unique_typed(n, budget, |i| {
                self.validity.is_valid_in_bounds(i).then(|| v[i])
            }),
            ColumnValues::Bool(v) => is_unique_typed(n, budget, |i| {
                self.validity.is_valid_in_bounds(i).then(|| v[i])
            }),
            ColumnValues::Datetime(v) => is_unique_typed(n, budget, |i| {
                self.validity.is_valid_in_bounds(i).then(|| v[i])
            }),
            ColumnValues::Str(v) => is_unique_typed(n, budget, |i| {
                self.validity.is_valid_in_bounds(i).then(|| v.get(i))
            }),
            _ => is_unique_typed(n, budget, |i| self.cell_key(i)),
        }
    }

    /// Stably order positions with independently placed NA and NaN groups.
    #[doc(hidden)]
    pub fn argsort(&self, options: SortOptions) -> Result<Vec<usize>> {
        self.argsort_in_budget(options, &mut crate::MemoryBudget::host_default())
    }

    /// Stable sort positions admitted against `budget`.
    #[doc(hidden)]
    pub fn argsort_in_budget(
        &self,
        options: SortOptions,
        budget: &mut MemoryBudget,
    ) -> Result<Vec<usize>> {
        let n = self.len();
        let mut plan = crate::MaterializationPlan::new("sort positions", n);
        let idx_slot = plan.push(
            crate::BufferKind::RawWords {
                count: n,
                elem_bytes: std::mem::size_of::<usize>(),
            },
            crate::SharingMode::Owned,
            crate::Lifetime::Persistent,
        );
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope)?;
        let mut idx = admitted.alloc_vec::<usize>(idx_slot, n)?;
        idx.extend(0..n);
        let category = |row| {
            if !self.is_valid_in_bounds(row) {
                if options.na_position == Placement::First {
                    0
                } else {
                    4
                }
            } else if self.valid_float_at(row).is_some_and(f64::is_nan) {
                if options.nan_position == Placement::First {
                    1
                } else {
                    3
                }
            } else {
                2
            }
        };
        idx.sort_unstable_by(|&a, &b| {
            let left = category(a);
            let right = category(b);
            left.cmp(&right)
                .then_with(|| {
                    if left != 2 {
                        Ordering::Equal
                    } else if options.ascending {
                        self.cmp_at(a, b)
                    } else {
                        self.cmp_at(b, a)
                    }
                })
                .then_with(|| a.cmp(&b))
        });
        admitted.finish();
        scope.commit();
        Ok(idx)
    }

    /// The first `n` ordinary values in the requested order, with ties by input position.
    #[doc(hidden)]
    pub fn top_positions(&self, n: usize, smallest: bool) -> Result<Vec<usize>> {
        self.require_numeric()?;
        let mut positions = self.argsort(SortOptions {
            ascending: smallest,
            ..SortOptions::default()
        })?;
        positions.retain(|&i| {
            self.is_valid_in_bounds(i) && !self.valid_float_at(i).is_some_and(f64::is_nan)
        });
        positions.truncate(n);
        Ok(positions)
    }

    /// Order two **present** values at `a` / `b` (helper for [`argsort`](Self::argsort);
    /// floats are non-`NaN` here, so `partial_cmp` is total).
    pub(super) fn cmp_at(&self, a: usize, b: usize) -> Ordering {
        match &self.data {
            ColumnValues::F64(v) => v[a].partial_cmp(&v[b]).unwrap_or(Ordering::Equal),
            ColumnValues::F32(v) => v[a].partial_cmp(&v[b]).unwrap_or(Ordering::Equal),
            ColumnValues::I64(v) => v[a].cmp(&v[b]),
            ColumnValues::I32(v) => v[a].cmp(&v[b]),
            ColumnValues::Bool(v) => v[a].cmp(&v[b]),
            // SAFETY: `a`/`b` are present-row indices from `argsort` / `arg_extreme_with_options`,
            // always `< len`; the unchecked accessor avoids redundant offset/data checks.
            ColumnValues::Str(v) => unsafe { v.get_unchecked(a).cmp(v.get_unchecked(b)) },
            ColumnValues::Datetime(v) => v[a].cmp(&v[b]),
        }
    }

    pub(super) fn update_extreme(&self, best: &mut Option<usize>, row: usize, want_max: bool) {
        let better = if want_max {
            Ordering::Greater
        } else {
            Ordering::Less
        };
        if best.is_none_or(|prev| self.cmp_at(row, prev) == better) {
            *best = Some(row);
        }
    }

    /// Cumulative running extreme (pandas `cummax` if `want_max`, else `cummin`),
    /// dtype-aware and dtype-preserving via [`cmp_at`](Self::cmp_at): numeric by
    /// value, `str` lexically, `datetime` by instant. A present cell takes the
    /// running extreme of the present values seen so far; a missing cell stays
    /// missing (skipped, not filled — pandas `cummax([3, NA, 5]) == [3, NA, 5]`).
    /// Built by gathering the running extreme of each valid row.
    #[doc(hidden)]
    pub fn cum_extreme(&self, want_max: bool) -> Result<Column> {
        let operation = if want_max {
            crate::Reduction::Max
        } else {
            crate::Reduction::Min
        };
        self.cumulatively_reduce(
            operation,
            crate::ReductionOptions::default(),
            &mut MemoryBudget::host_default(),
        )
    }

    pub(super) fn rank_kernel(
        &self,
        method: stats::RankMethod,
        ascending: bool,
        pct: bool,
    ) -> Result<Column> {
        let mut ranks = stats::rank_by(
            self.len(),
            |i| self.is_valid_in_bounds(i) && !self.valid_float_at(i).is_some_and(f64::is_nan),
            |a, b| self.cmp_at(a, b),
            method,
            ascending,
            pct,
        )?;
        if self.dtype().is_float() {
            for (row, rank) in ranks.iter_mut().enumerate() {
                if let Some(value) = self.valid_float_at(row).filter(|value| value.is_nan()) {
                    *rank = value;
                }
            }
        }
        Column::f64_with(ranks, self.validity.clone())
    }

    /// Equality for change detection: present floats must have identical bits
    /// (including the sign of zero). Missing payloads are immaterial, just as in
    /// [`equals`](Self::equals); other dtypes retain their native value comparison.
    #[doc(hidden)]
    pub fn equals_exact(&self, other: &Column) -> bool {
        match (&self.data, &other.data) {
            (ColumnValues::F64(a), ColumnValues::F64(b)) => {
                a.len() == b.len()
                    && (0..a.len()).all(|i| {
                        match (self.is_valid_in_bounds(i), other.is_valid_in_bounds(i)) {
                            (true, true) => a[i].to_bits() == b[i].to_bits(),
                            (left, right) => left == right,
                        }
                    })
            }
            (ColumnValues::F32(a), ColumnValues::F32(b)) => {
                a.len() == b.len()
                    && (0..a.len()).all(|i| {
                        match (self.is_valid_in_bounds(i), other.is_valid_in_bounds(i)) {
                            (true, true) => a[i].to_bits() == b[i].to_bits(),
                            (left, right) => left == right,
                        }
                    })
            }
            _ => self.equals(other),
        }
    }

    /// Value equality (pandas `equals`): the same dtype and length, missing in the
    /// same positions, and equal present values. A missing cell is compared by its
    /// presence only — never by the payload it happens to hold (two all-NA int
    /// columns are equal whatever their placeholders) — and `NaN == NaN`, unlike the
    /// derived structural `PartialEq`.
    #[doc(hidden)]
    pub fn equals(&self, other: &Column) -> bool {
        let n = self.len();
        if other.len() != n {
            return false;
        }
        let cells = |same: &dyn Fn(usize) -> bool| {
            (0..n).all(
                |i| match (self.is_valid_in_bounds(i), other.is_valid_in_bounds(i)) {
                    (true, true) => same(i),
                    (a, b) => a == b,
                },
            )
        };
        match (&self.data, &other.data) {
            (ColumnValues::F64(a), ColumnValues::F64(b)) => {
                cells(&|i| a[i] == b[i] || (a[i].is_nan() && b[i].is_nan()))
            }
            (ColumnValues::F32(a), ColumnValues::F32(b)) => {
                cells(&|i| a[i] == b[i] || (a[i].is_nan() && b[i].is_nan()))
            }
            (ColumnValues::I64(a), ColumnValues::I64(b)) => cells(&|i| a[i] == b[i]),
            (ColumnValues::I32(a), ColumnValues::I32(b)) => cells(&|i| a[i] == b[i]),
            (ColumnValues::Bool(a), ColumnValues::Bool(b)) => cells(&|i| a[i] == b[i]),
            (ColumnValues::Str(a), ColumnValues::Str(b)) => cells(&|i| a.get(i) == b.get(i)),
            (ColumnValues::Datetime(a), ColumnValues::Datetime(b)) => cells(&|i| a[i] == b[i]),
            _ => false,
        }
    }
}

fn mark_duplicates_typed<K: Eq + std::hash::Hash + Copy>(
    n: usize,
    keep: DuplicateKeep,
    mut out: Vec<bool>,
    budget: &MemoryBudget,
    key_at: impl Fn(usize) -> K,
) -> Result<Vec<bool>> {
    match keep {
        DuplicateKeep::First => {
            let mut seen = crate::SeededHashSet::<K>::default();
            for i in 0..n {
                let k = key_at(i);
                if seen.contains(&k) {
                    out.push(true);
                } else {
                    if seen.len() == seen.capacity() {
                        crate::grow_hashset_in_budget(budget, &mut seen, n, "duplicate value set")?;
                    }
                    seen.insert(k);
                    out.push(false);
                }
            }
        }
        DuplicateKeep::Last => {
            out.resize(n, false);
            let mut seen = crate::SeededHashSet::<K>::default();
            for i in (0..n).rev() {
                let k = key_at(i);
                if seen.contains(&k) {
                    out[i] = true;
                } else {
                    if seen.len() == seen.capacity() {
                        crate::grow_hashset_in_budget(budget, &mut seen, n, "duplicate value set")?;
                    }
                    seen.insert(k);
                }
            }
        }
        DuplicateKeep::None => {
            out.resize(n, false);
            let mut first = crate::SeededHashMap::<K, usize>::default();
            for i in 0..n {
                let k = key_at(i);
                if let Some(&prev) = first.get(&k) {
                    out[prev] = true;
                    out[i] = true;
                } else {
                    if first.len() == first.capacity() {
                        crate::materialization::grow_hashmap_with_base(
                            budget,
                            0,
                            &mut first,
                            n,
                            "duplicate value set",
                        )?;
                    }
                    first.insert(k, i);
                }
            }
        }
    }
    Ok(out)
}

fn is_unique_typed<K: Eq + std::hash::Hash + Copy>(
    n: usize,
    budget: &MemoryBudget,
    key_at: impl Fn(usize) -> K,
) -> Result<bool> {
    let mut seen = crate::SeededHashSet::<K>::default();
    for i in 0..n {
        let k = key_at(i);
        if seen.contains(&k) {
            return Ok(false);
        }
        if seen.len() == seen.capacity() {
            crate::grow_hashset_in_budget(budget, &mut seen, n, "unique value set")?;
        }
        seen.insert(k);
    }
    Ok(true)
}

#[cfg(test)]
mod tests_order_admission {
    use super::*;

    #[test]
    fn value_counts_mode_isin_account_for_live_transient_storage() {
        // 20 distinct 200-byte strings: records Vec is live (>= 480 B) while gathering ~4 KiB output.
        let strings: Vec<String> = (0..20).map(|i| format!("{i:0200}")).collect();
        let col = Column::str(strings);
        let val_bytes = col.gather_buffer_kind(0..20, 0, 0).unwrap().bytes();
        let cnt_bytes = (20 * size_of::<i64>()) as u128;

        let mut vc_budget = MemoryBudget::with_cap(Some((val_bytes + cnt_bytes + 64) as u64));
        let err = col
            .value_counts(false, false, false, &mut vc_budget)
            .unwrap_err();
        assert!(
            matches!(err, VolasError::Memory(_)),
            "value_counts should fail: {err:?}"
        );

        let mut mode_budget = MemoryBudget::with_cap(Some((val_bytes + 64) as u64));
        let err = col.mode(false, &mut mode_budget).unwrap_err();
        assert!(
            matches!(err, VolasError::Memory(_)),
            "mode should fail: {err:?}"
        );

        // isin: 64-entry probe set (~2-3 KiB live) + 4000-row bool output (4000 B).
        let probe = Column::i64((0..64).collect());
        let data = Column::i64((0..4000).collect());
        let mut isin_budget = MemoryBudget::with_cap(Some(4100));
        let err = data.isin(&probe, &mut isin_budget).unwrap_err();
        assert!(
            matches!(err, VolasError::Memory(_)),
            "isin should fail: {err:?}"
        );
    }

    #[test]
    fn column_duplicated_and_is_unique_match_na_nan_and_keep_semantics() {
        let col = Column::f64_with(
            vec![1.0, f64::NAN, 0.0, 1.0, f64::NAN, 0.0],
            Validity::from_valid_iter(6, [true, true, false, true, true, false]).unwrap(),
        )
        .unwrap();
        let mut budget = MemoryBudget::host_default();
        let first = col
            .duplicated(DuplicateKeep::First, &mut budget)
            .unwrap();
        assert_eq!(
            first.as_bool().unwrap(),
            &[false, false, false, true, true, true]
        );
        let last = col
            .duplicated(DuplicateKeep::Last, &mut budget)
            .unwrap();
        assert_eq!(
            last.as_bool().unwrap(),
            &[true, true, true, false, false, false]
        );
        let none = col
            .duplicated(DuplicateKeep::None, &mut budget)
            .unwrap();
        assert_eq!(
            none.as_bool().unwrap(),
            &[true, true, true, true, true, true]
        );
        assert!(!col.is_unique(&budget).unwrap());

        let unique = Column::f64_with(
            vec![1.0, f64::NAN, 0.0],
            Validity::from_valid_iter(3, [true, true, false]).unwrap(),
        )
        .unwrap();
        assert!(unique.is_unique(&budget).unwrap());

        let mut tight = MemoryBudget::with_cap(Some(20));
        let many = Column::i64((0..16).collect());
        assert!(matches!(
            many.duplicated(DuplicateKeep::First, &mut tight),
            Err(VolasError::Memory(_))
        ));
        assert_eq!(tight.committed(), 0);
    }

    #[test]
    fn argsort_and_order_ops_roll_back_budget_on_post_admit_alloc_failure() {
        use crate::materialization::fail_next_alloc_vec;

        let col = Column::i64(vec![3, 1, 2, 1]);
        let probe = Column::i64(vec![1, 3]);
        let mut budget = MemoryBudget::with_cap(Some(1024 * 1024));

        {
            let _guard = fail_next_alloc_vec(0);
            let err = col
                .argsort_in_budget(SortOptions::default(), &mut budget)
                .unwrap_err();
            assert!(matches!(err, VolasError::Memory(_)));
        }
        assert_eq!(
            budget.committed(),
            0,
            "argsort_in_budget leaked committed budget"
        );

        {
            let _guard = fail_next_alloc_vec(0);
            let err = col
                .value_counts(false, false, false, &mut budget)
                .unwrap_err();
            assert!(matches!(err, VolasError::Memory(_)));
        }
        assert_eq!(
            budget.committed(),
            0,
            "value_counts leaked committed budget"
        );

        {
            let _guard = fail_next_alloc_vec(0);
            let err = col.mode(false, &mut budget).unwrap_err();
            assert!(matches!(err, VolasError::Memory(_)));
        }
        assert_eq!(budget.committed(), 0, "mode leaked committed budget");

        {
            let _guard = fail_next_alloc_vec(0);
            let err = col.isin(&probe, &mut budget).unwrap_err();
            assert!(matches!(err, VolasError::Memory(_)));
        }
        assert_eq!(budget.committed(), 0, "isin leaked committed budget");
    }
}
