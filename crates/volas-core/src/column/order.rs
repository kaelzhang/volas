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

impl DuplicateKeep {
    /// Parse a canonical duplicate-keep mode (`"first"`, `"last"`, or `"none"`).
    pub fn from_name(name: &str) -> Result<Self> {
        match name {
            "first" => Ok(Self::First),
            "last" => Ok(Self::Last),
            "none" => Ok(Self::None),
            _ => Err(VolasError::Value(format!(
                "keep must be 'first', 'last', or 'none', got {name:?}"
            ))),
        }
    }
}

impl CellKey<'_> {
    /// Normalize grouping keys for exact comparisons across numeric storage widths.
    pub(super) fn comparable(self) -> Self {
        match self {
            Self::Bool(value) => Self::Int(i64::from(value)),
            Self::Float(bits) => i64::try_from_f64(f64::from_bits(bits)).map_or(self, Self::Int),
            _ => self,
        }
    }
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
        self.nunique_in_budget(&mut crate::MemoryBudget::unbounded())
    }

    /// Number of distinct present values bounded by `budget`.
    #[doc(hidden)]
    pub fn nunique_in_budget(&self, budget: &mut MemoryBudget) -> Result<usize> {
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
        self.unique_indices_in_budget(&mut crate::MemoryBudget::unbounded())
    }

    /// First-appearance indices bounded by `budget`.
    #[doc(hidden)]
    pub fn unique_indices_in_budget(&self, budget: &mut MemoryBudget) -> Result<Vec<usize>> {
        let records = self.group_records_in_budget(budget)?;
        let mut scope = budget.scope();
        let mut sink = scope.sink("unique value positions");
        let mut out = sink.vec::<usize>(records.len())?;
        for (first, _, _) in records {
            out.try_push(first, &mut sink)?;
        }
        drop(sink);
        scope.commit();
        Ok(out.into_parts().0)
    }

    /// Distinct-value group records `(first_index, count, is_na)` in order of first
    /// appearance. Missing values form one group and valid NaNs form another.
    #[doc(hidden)]
    pub fn group_records_in_budget(
        &self,
        budget: &mut MemoryBudget,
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
        let live_bytes =
            (records.capacity() as u128).saturating_mul(size_of::<(usize, usize, bool)>() as u128);
        let mut scope = budget.scope();
        let mut sink = scope.sink("value_counts");
        let _live = sink.reserve(n, live_bytes)?;
        let values = self.gather_with_spare_in(
            records.iter().map(|&(first, _, _)| first),
            0,
            0,
            &mut sink,
        )?;
        let mut counts = sink.vec::<i64>(n)?;
        for &(_, count, _) in &records {
            let count = i64::try_from(count)
                .map_err(|_| crate::materialization::capacity_overflow("top counts"))?;
            counts.try_push(count, &mut sink)?;
        }
        let counts = Column {
            data: ColumnValues::I64(sink.buffer(counts)?),
            validity: Validity::dense(),
        };
        drop(_live);
        drop(sink);
        scope.commit();
        Ok((values, counts))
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
        let live_bytes =
            (records.capacity() as u128).saturating_mul(size_of::<(usize, usize, bool)>() as u128);
        let mut scope = budget.scope();
        let mut sink = scope.sink("mode");
        let _live = sink.reserve(records.len(), live_bytes)?;
        let out = self.gather_with_spare_in(
            records.iter().map(|&(first, _, _)| first),
            0,
            0,
            &mut sink,
        )?;
        drop(_live);
        drop(sink);
        scope.commit();
        Ok(out)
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
        let mut scope = budget.scope();
        let mut sink = scope.sink("duplicate flags");
        let mut out = sink.vec::<bool>(n)?;
        for _ in 0..n {
            out.try_push(false, &mut sink)?;
        }
        match &self.data {
            ColumnValues::I32(v) => mark_duplicates_typed(n, keep, out.as_mut_slice(), &mut sink, |i| {
                self.validity.is_valid_in_bounds(i).then(|| v[i])
            })?,
            ColumnValues::I64(v) => mark_duplicates_typed(n, keep, out.as_mut_slice(), &mut sink, |i| {
                self.validity.is_valid_in_bounds(i).then(|| v[i])
            })?,
            ColumnValues::Bool(v) => mark_duplicates_typed(n, keep, out.as_mut_slice(), &mut sink, |i| {
                self.validity.is_valid_in_bounds(i).then(|| v[i])
            })?,
            ColumnValues::Datetime(v) => mark_duplicates_typed(n, keep, out.as_mut_slice(), &mut sink, |i| {
                self.validity.is_valid_in_bounds(i).then(|| v[i])
            })?,
            ColumnValues::Str(v) => mark_duplicates_typed(n, keep, out.as_mut_slice(), &mut sink, |i| {
                self.validity.is_valid_in_bounds(i).then(|| v.get(i))
            })?,
            _ => mark_duplicates_typed(n, keep, out.as_mut_slice(), &mut sink, |i| self.cell_key(i))?,
        };
        let col = Column {
            data: ColumnValues::Bool(sink.buffer(out)?),
            validity: Validity::dense(),
        };
        drop(sink);
        scope.commit();
        Ok(col)
    }

    /// Whether every cell in this column is distinct (stopping on the first duplicate).
    ///
    /// Missing (`NA`) cells count as one shared identity and valid `NaN` floats
    /// count as one shared identity.
    #[doc(hidden)]
    pub fn is_unique(&self, budget: &mut MemoryBudget) -> Result<bool> {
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
        self.argsort_in_budget(options, &mut crate::MemoryBudget::unbounded())
    }

    /// Stable sort positions admitted against `budget`.
    #[doc(hidden)]
    pub fn argsort_in_budget(
        &self,
        options: SortOptions,
        budget: &mut MemoryBudget,
    ) -> Result<Vec<usize>> {
        let n = self.len();
        let mut scope = budget.scope();
        let mut sink = scope.sink("sort positions");
        let mut idx = sink.vec::<usize>(n)?;
        for i in 0..n {
            idx.try_push(i, &mut sink)?;
        }
        drop(sink);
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
        idx.as_mut_slice().sort_unstable_by(|&a, &b| {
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
        let (idx, _owner) = idx.into_parts();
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


    pub(super) fn rank_kernel_in(
        &self,
        method: stats::RankMethod,
        ascending: bool,
        pct: bool,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<Column> {
        let n = self.len();
        let mut ranks = stats::rank_by_in(
            n,
            |i| self.is_valid_in_bounds(i) && !self.valid_float_at(i).is_some_and(f64::is_nan),
            |a, b| self.cmp_at(a, b),
            method,
            ascending,
            pct,
            sink,
        )?;
        if self.dtype().is_float() {
            for (row, rank) in ranks.as_mut_slice().iter_mut().enumerate() {
                if let Some(value) = self.valid_float_at(row).filter(|value| value.is_nan()) {
                    *rank = value;
                }
            }
        }
        let buf = sink.buffer(ranks)?;
        Column::from_f64_buffer(buf, self.validity.clone())
    }

    pub(super) fn rank_kernel(
        &self,
        method: stats::RankMethod,
        ascending: bool,
        pct: bool,
        scope: &mut crate::BudgetScope<'_>,
    ) -> Result<Column> {
        let peak = self.unary_peak_bytes(UnaryOp::Rank { method, ascending, pct })?;
        let mut sink = scope.pre_reserve("rank values", self.len(), peak)?;
        self.rank_kernel_in(method, ascending, pct, &mut sink)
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
    out: &mut [bool],
    sink: &mut crate::AllocSink<'_, '_>,
    key_at: impl Fn(usize) -> K,
) -> Result<()> {
    let mut set_sink = sink.with_role("duplicate value set");
    match keep {
        DuplicateKeep::First => {
            let mut seen = set_sink.hash_set::<K, crate::SeededHashBuilder>(0)?;
            for (i, slot) in out.iter_mut().enumerate().take(n) {
                let k = key_at(i);
                if !seen.try_insert(k, &mut set_sink)? {
                    *slot = true;
                }
            }
        }
        DuplicateKeep::Last => {
            let mut seen = set_sink.hash_set::<K, crate::SeededHashBuilder>(0)?;
            for i in (0..n).rev() {
                let k = key_at(i);
                if !seen.try_insert(k, &mut set_sink)? {
                    out[i] = true;
                }
            }
        }
        DuplicateKeep::None => {
            let mut first = set_sink.hash_map::<K, usize, crate::SeededHashBuilder>(0)?;
            for i in 0..n {
                let k = key_at(i);
                if let Some(&prev) = first.get(&k) {
                    out[prev] = true;
                    out[i] = true;
                } else {
                    first.try_insert(k, i, &mut set_sink)?;
                }
            }
        }
    }
    Ok(())
}

fn is_unique_typed<K: Eq + std::hash::Hash + Copy>(
    n: usize,
    budget: &mut MemoryBudget,
    key_at: impl Fn(usize) -> K,
) -> Result<bool> {
    let mut scope = budget.scope();
    let mut sink = scope.sink("unique value set");
    let mut seen = sink.hash_set::<K, crate::SeededHashBuilder>(0)?;
    for i in 0..n {
        let k = key_at(i);
        if !seen.try_insert(k, &mut sink)? {
            drop(sink);
            scope.commit();
            return Ok(false);
        }
    }
    drop(sink);
    scope.commit();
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
        let val_bytes = col.slice_bytes(0, 20);
        let cnt_bytes = (20 * size_of::<i64>()) as u128;

        let mut vc_budget = MemoryBudget::with_cap((val_bytes + cnt_bytes + 64) as u64);
        let err = col
            .value_counts(false, false, false, &mut vc_budget)
            .unwrap_err();
        assert!(
            matches!(err, VolasError::Memory(_)),
            "value_counts should fail: {err:?}"
        );

        let mut mode_budget = MemoryBudget::with_cap((val_bytes + 64) as u64);
        let err = col.mode(false, &mut mode_budget).unwrap_err();
        assert!(
            matches!(err, VolasError::Memory(_)),
            "mode should fail: {err:?}"
        );

        // isin: 64-entry probe set (~2-3 KiB live) + 4000-row bool output (4000 B).
        let probe = Column::i64((0..64).collect());
        let data = Column::i64((0..4000).collect());
        let mut isin_budget = MemoryBudget::with_cap(4100);
        let err = data.isin_many(&[crate::column::MembershipInput::Column(&probe)], &mut isin_budget).unwrap_err();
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
        let mut budget = MemoryBudget::unbounded();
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
        assert!(!col.is_unique(&mut budget).unwrap());

        let unique = Column::f64_with(
            vec![1.0, f64::NAN, 0.0],
            Validity::from_valid_iter(3, [true, true, false]).unwrap(),
        )
        .unwrap();
        assert!(unique.is_unique(&mut budget).unwrap());

        let tight_handle = crate::BudgetLedgerHandle::with_cap(20);
        let mut tight = tight_handle.open_budget();
        let many = Column::i64((0..16).collect());
        assert!(matches!(
            many.duplicated(DuplicateKeep::First, &mut tight),
            Err(VolasError::Memory(_))
        ));
        assert_eq!(tight_handle.committed(), 0);
    }

    #[test]
    fn argsort_and_order_ops_roll_back_budget_on_post_admit_alloc_failure() {
        use crate::materialization::fail_next_alloc_vec;

        let col = Column::i64(vec![3, 1, 2, 1]);
        let probe = Column::i64(vec![1, 3]);
        let handle = crate::BudgetLedgerHandle::with_cap(1024 * 1024);
        let mut budget = handle.open_budget();

        {
            let _guard = fail_next_alloc_vec(0);
            let err = col
                .argsort_in_budget(SortOptions::default(), &mut budget)
                .unwrap_err();
            assert!(matches!(err, VolasError::Memory(_)));
        }
        assert_eq!(
            handle.committed(),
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
            handle.committed(),
            0,
            "value_counts leaked committed budget"
        );

        {
            let _guard = fail_next_alloc_vec(0);
            let err = col.mode(false, &mut budget).unwrap_err();
            assert!(matches!(err, VolasError::Memory(_)));
        }
        assert_eq!(handle.committed(), 0, "mode leaked committed budget");

        {
            let _guard = fail_next_alloc_vec(0);
            let err = col.isin_many(&[crate::column::MembershipInput::Column(&probe)], &mut budget).unwrap_err();
            assert!(matches!(err, VolasError::Memory(_)));
        }
        assert_eq!(handle.committed(), 0, "isin leaked committed budget");
    }
}
