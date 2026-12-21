//! Series: a single named column plus the (shared) index it was drawn from.

use crate::index::SharedIndex;

use crate::column::Column;
use crate::dtype::DType;
use crate::error::{Result, VolasError};
use crate::index::Index;
use crate::materialization::MemoryBudget;

/// A one-dimensional, named, indexed column with opaque structure.
///
/// [`Series::new`] checks that values and labels have equal lengths. Parts are
/// available through read-only accessors; external callers cannot replace them.
#[derive(Clone, Debug)]
pub struct Series {
    name: Option<String>,
    data: Column,
    index: SharedIndex,
}

impl Series {
    /// Build a series from equally sized data and a checked index.
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::Shape`] if `data.len() != index.len()`.
    #[inline]
    pub fn new(name: Option<String>, data: Column, index: SharedIndex) -> Result<Self> {
        let data_len = data.len();
        let index_len = index.len();
        if data_len != index_len {
            return Err(shape_error(data_len, index_len));
        }
        Ok(Self { name, data, index })
    }

    /// Assemble parts whose equal length is already owned by this crate's frame.
    #[inline]
    pub(crate) fn from_frame_parts(name: Option<String>, data: Column, index: SharedIndex) -> Self {
        Self { name, data, index }
    }

    /// Optional column name.
    pub fn name(&self) -> Option<&str> { self.name.as_deref() }

    /// Borrow the column values.
    pub fn data(&self) -> &Column { &self.data }

    /// Borrow the shared checked row index.
    pub fn index(&self) -> &SharedIndex { &self.index }

    /// Consume the series and take its column values.
    #[doc(hidden)]
    pub fn into_data(self) -> Column { self.data }

    /// Return a renamed series, preserving its checked values and labels.
    #[doc(hidden)]
    pub fn with_name(&self, name: Option<String>) -> Self {
        Self { name, data: self.data.clone(), index: self.index.clone() }
    }

    /// Build a float series with an implicit range index.
    #[doc(hidden)]
    pub fn from_f64(name: Option<String>, values: Vec<f64>) -> Result<Self> {
        Self::from_column(name, Column::f64(values))
    }

    /// Admit a column with a fresh checked positional index. Its length supplies
    /// both parts of the shape. Valid physical column storage also proves the
    /// positional labels fit i64, so neither fact needs revalidation.
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::Memory`] if allocation of the shared index fails.
    #[inline]
    pub fn from_column(name: Option<String>, data: Column) -> Result<Self> {
        let index = SharedIndex::try_new(Index::for_column(&data))?;
        Ok(Self { name, data, index })
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Whether the series is empty.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// The series dtype.
    pub fn dtype(&self) -> DType {
        self.data.dtype()
    }

    /// Write values without changing the series length or labels.
    ///
    /// A single value broadcasts; otherwise values must cover the selected rows.
    /// Invalid positions or a lossy conversion leave the series unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::Index`] on out-of-bounds positions, [`VolasError::Shape`] on
    /// mismatched value length, or an error if `values` cannot be converted to this series's
    /// dtype or allocation fails.
    pub fn scatter(&mut self, positions: &[usize], values: &Column) -> Result<()> {
        self.data
            .scatter_in_budget(positions, values, &mut MemoryBudget::tracked())
    }

    #[doc(hidden)]
    pub fn scatter_in_budget(
        &mut self, positions: &[usize], values: &Column, budget: &mut MemoryBudget,
    ) -> Result<()> {
        self.data.scatter_in_budget(positions, values, budget)
    }

    /// Drop missing values and preserve the labels at the retained positions.
    #[doc(hidden)]
    pub fn drop_missing(&self, budget: &mut MemoryBudget) -> Result<Self> {
        let count = self.len() - self.data.null_count();
        if count == self.len() {
            return Ok(self.clone());
        }
        let role = "drop missing series bytes";
        let mut scope = budget.scope();
        let positions_bytes = (count as u128).saturating_mul(std::mem::size_of::<usize>() as u128);
        let data_payload = if let crate::ColumnView::Str(values, _) = self.data.view() {
            (0..self.len())
                .filter(|&i| self.data.is_valid(i))
                .map(|i| values.get(i).len() as u128)
                .sum()
        } else {
            0
        };
        let data_peak = crate::column::selection::admitted_peak_bytes(
            self.data.dtype(),
            count,
            false,
            false,
            data_payload,
        );
        let index_peak = match self.index.kind() {
            crate::IndexKind::Str(values) => {
                let label_bytes: u128 = (0..self.len())
                    .filter(|&i| self.data.is_valid(i))
                    .map(|i| values.get(i).len() as u128)
                    .sum();
                crate::column::selection::admitted_peak_bytes(crate::DType::Utf8, count, false, false, label_bytes)
            }
            _ => crate::column::selection::admitted_peak_bytes(crate::DType::I64, count, false, false, 0),
        };
        let shared_index_bytes = SharedIndex::BYTES
            .saturating_add(self.index.name().map_or(0, |name| name.len() as u128));
        let total_peak = positions_bytes
            .saturating_add(data_peak)
            .saturating_add(index_peak)
            .saturating_add(shared_index_bytes);
        struct DropnaLayout<'a> {
            series: &'a Series,
            count: usize,
            total_peak: u128,
        }
        impl crate::materialization::AllocLayout for DropnaLayout<'_> {
            type Output = (Column, SharedIndex);
            fn exact_bytes(&self) -> Result<u128> {
                Ok(self.total_peak)
            }
            fn allocate(self, sink: &mut crate::AllocSink<'_, '_>) -> Result<(Column, SharedIndex)> {
                let mut retained = sink.vec::<usize>(self.count)?;
                for i in 0..self.series.len() {
                    if self.series.data.is_valid(i) {
                        retained.try_push(i, sink)?;
                    }
                }
                let index = self.series.index.gather_in(retained.as_slice().iter().copied(), sink)?;
                let data = self.series.data.gather_in(retained.as_slice().iter().copied(), sink)?;
                let index = SharedIndex::try_new_in(index, sink)?;
                Ok((data, index))
            }
        }
        let mut plan = crate::materialization::AllocPlan::empty();
        let tok = plan.output(DropnaLayout { series: self, count, total_peak })?;
        let funded = plan.fund(&mut scope, role, count)?;
        let (data, index) = funded.alloc(tok)?;
        drop(funded);
        index.admit_storage_in(&mut scope)?;
        let result = Self::new(self.name.clone(), data, index)?;
        scope.commit();
        Ok(result)
    }

    /// Reinterpret a naive `DatetimeIndex`'s wall clock as `tz` (or strip the
    /// timezone when `tz` is `None`), returning a new Series.
    #[doc(hidden)]
    pub fn tz_localize(&self, tz: Option<crate::Tz>, budget: &mut MemoryBudget) -> Result<Series> {
        let mut scope = budget.scope();
        let index = self.index.tz_localize_in_budget(tz, scope.budget_mut())?;
        let shared = SharedIndex::try_new_in_budget(index, scope.budget_mut())?;
        let result = Series::new(self.name.clone(), self.data.clone(), shared)?;
        scope.commit();
        Ok(result)
    }

    /// Change an aware `DatetimeIndex`'s display timezone without moving any
    /// instant (pandas `tz_convert`), returning a new Series.
    #[doc(hidden)]
    pub fn tz_convert(&self, tz: crate::Tz) -> Result<Series> {
        let index = self.index.tz_convert(tz)?;
        Series::new(self.name.clone(), self.data.clone(), SharedIndex::try_new(index)?)
    }

    /// Decompose a `datetime64[ns]` Series into an ISO calendar `DataFrame`
    /// with `year`, `week`, and `day` `int64` columns sharing this Series's index.
    #[doc(hidden)]
    pub fn dt_isocalendar(&self, budget: &mut MemoryBudget) -> Result<crate::DataFrame> {
        let mut scope = budget.scope();
        let [year, week, day] = self.data.dt_isocalendar(scope.budget_mut())?;
        let (names, columns) = {
            let mut sink = scope.sink("isocalendar frame");
            let mut names = sink.vec::<crate::AdmittedString>(3)?;
            for label in ["year", "week", "day"] {
                let mut s = sink.string(label.len())?;
                s.try_push_str(label, &mut sink)?;
                names.push_reserved(s);
            }
            let mut cols = sink.vec::<Column>(3)?;
            cols.push_reserved(year);
            cols.push_reserved(week);
            cols.push_reserved(day);
            (names, cols)
        };
        let df = crate::DataFrame::from_admitted_parts_funded(
            names,
            columns,
            self.index.as_ref().clone(),
            &mut scope,
        )?;
        scope.commit();
        Ok(df)
    }

    // --- AR7 quantized-reservation hooks & operators ---------------------------------------

    /// Scatter `values` at `positions` in place under an AR7 `budget`.
    #[doc(hidden)]
    pub fn scatter_funded(
        &mut self,
        positions: &[usize],
        values: &Column,
        budget: &crate::budget::MemoryBudget,
    ) -> Result<()> {
        self.data.scatter_funded(positions, values, budget)
    }

    /// Drop missing values and preserve the labels at the retained positions under an AR7 `budget`.
    #[doc(hidden)]
    pub fn drop_missing_funded(&self, budget: &crate::budget::MemoryBudget) -> Result<Self> {
        let count = self.len() - self.data.null_count();
        if count == self.len() {
            let mut out = self.clone();
            out.admit_on(budget, "drop missing series")?;
            return Ok(out);
        }
        let mut res = budget.try_reserve(0, "drop missing series")?;
        let mut retained =
            crate::budget::try_alloc_exact_vec::<usize>(count, &mut res, "drop missing series")?;
        for i in 0..self.len() {
            if self.data.is_valid(i) {
                retained.push(i);
            }
        }
        let index = self.index.take_funded(&retained, budget)?;
        let data = self.data.gather_funded(&retained, &mut res)?;
        drop(retained);
        drop(res);
        let shared = SharedIndex::try_new_funded(index)?;
        Self::new(self.name.clone(), data, shared)
    }

    /// Reinterpret a naive `DatetimeIndex`'s wall clock as `tz` (or strip the
    /// timezone when `tz` is `None`), returning a new Series funded on `budget`.
    #[doc(hidden)]
    pub fn tz_localize_funded(
        &self,
        tz: Option<crate::Tz>,
        budget: &crate::budget::MemoryBudget,
    ) -> Result<Self> {
        let index = self.index.tz_localize_funded(tz, budget)?;
        let shared = SharedIndex::try_new_funded(index)?;
        let mut data = self.data.clone();
        data.admit_on(budget, "tz_localize series")?;
        Self::new(self.name.clone(), data, shared)
    }

    /// Decompose a `datetime64[ns]` Series into an ISO calendar `DataFrame`
    /// with `year`, `week`, and `day` `int64` columns sharing this Series's index,
    /// funded on an AR7 `budget`.
    #[doc(hidden)]
    pub fn dt_isocalendar_funded(
        &self,
        budget: &crate::budget::MemoryBudget,
    ) -> Result<crate::DataFrame> {
        let [year, week, day] = self
            .data
            .dt_isocalendar_funded(&crate::Tz::DATETIME_COLUMN, budget)?;
        let mut res = budget.try_reserve(0, "isocalendar frame")?;
        let mut names =
            crate::budget::try_alloc_exact_vec::<String>(3, &mut res, "frame column names")?;
        for label in ["year", "week", "day"] {
            let mut s =
                crate::budget::try_alloc_exact_string(label.len(), &mut res, "frame column names")?;
            s.push_str(label);
            names.push(s);
        }
        let mut cols =
            crate::budget::try_alloc_exact_vec::<Column>(3, &mut res, "frame columns")?;
        cols.push(year);
        cols.push(week);
        cols.push(day);
        let cols_bytes = (cols.capacity() as u128)
            .saturating_mul(std::mem::size_of::<Column>() as u128)
            .min(u64::MAX as u128) as u64;
        let cols_hold = res.carve_retained(cols_bytes, "frame columns")?.into_hold()?;
        crate::DataFrame::assemble_schema_funded(
            names,
            cols,
            cols_hold,
            self.index.clone(),
            self.len(),
            Some(&mut res),
            budget,
        )
    }

    /// Collect AR7 backing-owner descriptors for this series's column and index.
    #[doc(hidden)]
    pub fn collect_owners(&self, out: &mut Vec<crate::budget::OwnerDescriptor>) -> Result<()> {
        self.data.collect_owners(out)?;
        self.index.collect_owners(out)
    }

    /// Attach cross-ledger serving leases onto this series's column and index.
    #[doc(hidden)]
    pub fn attach_leases(&mut self, leases: &crate::budget::LeaseBag) -> Result<()> {
        if leases.is_empty() {
            return Ok(());
        }
        self.data.attach_leases(leases)?;
        self.index.attach_leases(leases)
    }

    /// Admit this series's backing owners onto `serving`.
    #[doc(hidden)]
    pub fn admit_on(
        &mut self,
        serving: &crate::budget::MemoryBudget,
        role: &'static str,
    ) -> Result<()> {
        let mut owners = Vec::new();
        self.collect_owners(&mut owners)?;
        let bag = crate::budget::LeaseBag::admit_owners(owners, serving, role)?;
        self.attach_leases(&bag)
    }
}

/// Formatting an invalid shape must not enlarge the successful constructor path.
#[cold]
#[inline(never)]
fn shape_error(data_len: usize, index_len: usize) -> VolasError {
    VolasError::Shape(format!("Series data length {data_len} != index length {index_len}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_f64_has_range_index_and_query_methods() {
        let s = Series::from_f64(Some("x".into()), vec![1.0, 2.0, 3.0]).unwrap();
        assert_eq!(s.len(), 3);
        assert!(!s.is_empty());
        assert_eq!(s.dtype(), DType::F64);
        assert_eq!(s.name.as_deref(), Some("x"));
        assert_eq!(s.index.len(), 3);
    }

    #[test]
    fn new_preserves_parts_and_empty_is_empty() {
        let s = Series::new(None, Column::i64(vec![7, 8]), SharedIndex::try_new(Index::new(None, crate::IndexKind::Range { start: 0, len: 2 }).unwrap()).unwrap()).unwrap();
        assert_eq!(s.dtype(), DType::I64);
        assert_eq!(s.len(), 2);
        assert!(s.name().is_none());
        assert_eq!(s.data().as_i64(), Some(&[7, 8][..]));
        assert_eq!(s.index().len(), 2);
        let renamed = s.with_name(Some("next".into()));
        assert_eq!(renamed.name(), Some("next"));
        assert_eq!(renamed.into_data(), s.data);

        let empty = Series::from_f64(None, vec![]).unwrap();
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);
    }

    #[test]
    fn checked_constructor_rejects_mismatched_parts() {
        let result = Series::new(None, Column::i64(vec![1]), SharedIndex::try_new(Index::new(None, crate::IndexKind::Range { start: 0, len: 2 }).unwrap()).unwrap());
        assert!(matches!(result, Err(VolasError::Shape(message)) if message == "Series data length 1 != index length 2"));
    }

    #[test]
    fn scatter_preserves_structure_and_rejects_invalid_writes() {
        let mut series = Series::from_f64(Some("v".into()), vec![1.0, 2.0]).unwrap();
        let index = series.index().clone();
        let values_pointer = series.data().as_f64().unwrap().as_ptr();
        series.scatter(&[0], &Column::f64(vec![3.0])).unwrap();
        assert_eq!(series.data().as_f64().unwrap().as_ptr(), values_pointer);
        assert_eq!(series.data().to_f64_vec().unwrap(), vec![3.0, 2.0]);
        assert!(index.ptr_eq(series.index()));
        assert!(series.scatter(&[2], &Column::f64(vec![9.0])).is_err());
        assert!(series.scatter(&[0, 1], &Column::f64(vec![])).is_err());
        assert!(series.scatter(&[0], &Column::str(vec!["bad".into()])).is_err());
        assert_eq!(series.data().to_f64_vec().unwrap(), vec![3.0, 2.0]);
    }

    #[test]
    fn tz_localize_respects_budget_on_unordered_dst_rollback() {
        let tz = crate::Tz::parse("America/New_York").unwrap();
        // 2023-11-05 05:00 UTC (01:00 EDT), 05:30 UTC (01:30 EDT), 06:15 UTC (01:15 EST)
        // Stripping tz produces local wall-clock timestamps that fold backwards (unordered).
        let base_utc_ns: i64 = 1_699_160_400_000_000_000;
        let ts = vec![
            base_utc_ns,
            base_utc_ns + 1_800_000_000_000,
            base_utc_ns + 4_500_000_000_000,
        ];
        let idx = Index::new(None, crate::IndexKind::Datetime(ts.into(), tz)).unwrap();
        let s = Series::new(
            Some("v".into()),
            Column::f64(vec![1.0, 2.0, 3.0]),
            SharedIndex::try_new(idx).unwrap(),
        )
        .unwrap();
        // Enough for the 3*8 = 24 B shifted timestamps, too tight for the uniqueness hash table.
        let handle = crate::BudgetLedgerHandle::with_cap(32);
        let mut budget = handle.open_budget();
        let err = s.tz_localize(None, &mut budget).unwrap_err();
        assert!(
            matches!(err, VolasError::Memory(_)),
            "expected Memory error, got {err:?}"
        );
        assert_eq!(handle.committed(), 0);
    }
}
