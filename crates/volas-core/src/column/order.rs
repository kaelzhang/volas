//! `Column` order-based helpers — duplicate-keep policy, cell key normalization,
//! comparison, extreme tracking, and value equality.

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

    /// The first `n` ordinary values in the requested order, with ties by input position.
    #[doc(hidden)]
    pub fn top_positions(&self, n: usize, smallest: bool) -> Result<Vec<usize>> {
        self.require_numeric()?;
        let mut positions = self.argsort_funded(
            SortOptions {
                ascending: smallest,
                ..SortOptions::default()
            },
            &MemoryBudget::tracked(),
        )?;
        positions.retain(|&i| {
            self.is_valid_in_bounds(i) && !self.valid_float_at(i).is_some_and(f64::is_nan)
        });
        positions.truncate(n);
        Ok(positions)
    }

    /// Order two **present** values at `a` / `b` (floats are non-`NaN` here, so `partial_cmp` is total).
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
    /// same positions, and equal present values.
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

        let vc_budget = MemoryBudget::with_cap_and_quantum((val_bytes + cnt_bytes + 64) as u64, 1);
        let err = col
            .value_counts_funded(false, false, false, &vc_budget)
            .unwrap_err();
        assert!(
            matches!(err, VolasError::Memory(_)),
            "value_counts should fail: {err:?}"
        );

        let mode_budget = MemoryBudget::with_cap_and_quantum((val_bytes + 64) as u64, 1);
        let err = col.mode_funded(false, &mode_budget).unwrap_err();
        assert!(
            matches!(err, VolasError::Memory(_)),
            "mode should fail: {err:?}"
        );

        // isin: 64-entry probe set (~2-3 KiB live) + 4000-row bool output (4000 B).
        let probe = Column::i64((0..64).collect());
        let data = Column::i64((0..4000).collect());
        let isin_budget = MemoryBudget::with_cap_and_quantum(4100, 1);
        let err = data
            .isin_many_funded(crate::column::MembershipInput::Column(&probe), &isin_budget)
            .unwrap_err();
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
        let budget = MemoryBudget::tracked();
        let first = col.duplicated_funded(DuplicateKeep::First, &budget).unwrap();
        assert_eq!(
            first.as_bool().unwrap(),
            &[false, false, false, true, true, true]
        );
        let last = col.duplicated_funded(DuplicateKeep::Last, &budget).unwrap();
        assert_eq!(
            last.as_bool().unwrap(),
            &[true, true, true, false, false, false]
        );
        let none = col.duplicated_funded(DuplicateKeep::None, &budget).unwrap();
        assert_eq!(
            none.as_bool().unwrap(),
            &[true, true, true, true, true, true]
        );
        assert!(!col.is_unique_funded(&budget).unwrap());

        let unique = Column::f64_with(
            vec![1.0, f64::NAN, 0.0],
            Validity::from_valid_iter(3, [true, true, false]).unwrap(),
        )
        .unwrap();
        assert!(unique.is_unique_funded(&budget).unwrap());

        let tight = MemoryBudget::with_cap_and_quantum(20, 1);
        let many = Column::i64((0..16).collect());
        assert!(matches!(
            many.duplicated_funded(DuplicateKeep::First, &tight),
            Err(VolasError::Memory(_))
        ));
        assert_eq!(tight.report().reserved_bytes, 0);
    }

    #[test]
    fn argsort_and_order_ops_roll_back_budget_on_post_admit_alloc_failure() {
        use crate::budget::fail_next_alloc_vec;

        let col = Column::i64(vec![3, 1, 2, 1]);
        let probe = Column::i64(vec![1, 3]);
        let budget = MemoryBudget::with_cap(1024 * 1024);

        {
            let _guard = fail_next_alloc_vec(0);
            let err = col
                .argsort_funded(SortOptions::default(), &budget)
                .unwrap_err();
            assert!(matches!(err, VolasError::Memory(_)));
        }
        assert_eq!(
            budget.report().reserved_bytes,
            0,
            "argsort_funded leaked reserved budget"
        );

        {
            let _guard = fail_next_alloc_vec(0);
            let err = col
                .value_counts_funded(false, false, false, &budget)
                .unwrap_err();
            assert!(matches!(err, VolasError::Memory(_)));
        }
        assert_eq!(
            budget.report().reserved_bytes,
            0,
            "value_counts leaked reserved budget"
        );

        {
            let _guard = fail_next_alloc_vec(0);
            let err = col.mode_funded(false, &budget).unwrap_err();
            assert!(matches!(err, VolasError::Memory(_)));
        }
        assert_eq!(budget.report().reserved_bytes, 0, "mode leaked reserved budget");

        {
            let _guard = fail_next_alloc_vec(0);
            let err = col
                .isin_many_funded(crate::column::MembershipInput::Column(&probe), &budget)
                .unwrap_err();
            assert!(matches!(err, VolasError::Memory(_)));
        }
        assert_eq!(budget.report().reserved_bytes, 0, "isin leaked reserved budget");
    }
}
