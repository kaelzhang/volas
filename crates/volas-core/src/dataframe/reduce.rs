//! Table-level reductions: whole-frame, extreme-label, pairwise, and distinct counts.

use crate::index::SharedIndex;

use crate::column::reduce::{
    reduce_bool_scalars, reduce_scalars, BoolReduction, Reduction,
    ReductionOptions,
};
use crate::column::{Column, ColumnIdentity, DuplicateKeep, Scalar};
use crate::dtype::DType;
use crate::error::{Result, VolasError};
use crate::index::{Index, IndexKind};
use crate::materialization::{BudgetScope, MemoryBudget};
use crate::series::Series;
use crate::strbuf::StrBuffer;
use crate::validity::Validity;

use super::DataFrame;

fn str_index_in_budget<'a>(
    names: impl ExactSizeIterator<Item = &'a str> + Clone,
    scope: &mut BudgetScope<'_>,
) -> Result<Index> {
    let payload_bytes: u128 = names.clone().map(|s| s.len() as u128).sum();
    let data_len = usize::try_from(payload_bytes)
        .map_err(|_| crate::materialization::capacity_overflow("index string bytes"))?;
    let strbuf = {
        let mut sink = scope.sink("index string bytes");
        StrBuffer::build_in(names.len(), data_len, names.map(Ok), &mut sink)?
    };
    Index::new_in_budget(None, IndexKind::Str(strbuf), scope.budget_mut())
}

/// Row labels emitted by [`Column::describe`] and [`DataFrame::describe`].
#[doc(hidden)]
pub const DESCRIBE_LABELS: [&str; 8] = ["count", "mean", "std", "min", "25%", "50%", "75%", "max"];

impl Column {
    /// Summarize a numeric (including `bool`) column into the 8-row `describe`
    /// column (`count`, `mean`, `std`, `min`, `25%`, `50%`, `75%`, `max`).
    #[doc(hidden)]
    pub fn describe(&self, options: ReductionOptions, budget: &mut MemoryBudget) -> Result<Column> {
        self.require_numeric()?;
        let mut scope = budget.scope();
        let mut reduce = |operation| self.reduce(operation, None, options, scope.budget_mut());
        let values = [
            Scalar::F64(self.count() as f64),
            reduce(Reduction::Mean)?,
            reduce(Reduction::Std { ddof: 1 })?,
            reduce(Reduction::Min)?,
            reduce(Reduction::Quantile { q: 0.25, interpolation: volas_numeric::QuantileMethod::Linear })?,
            reduce(Reduction::Median)?,
            reduce(Reduction::Quantile { q: 0.75, interpolation: volas_numeric::QuantileMethod::Linear })?,
            reduce(Reduction::Max)?,
        ];
        let parts = values.map(|value| (DType::F64, value));
        let out = Column::from_scalars_in_budget(&parts, scope.budget_mut())?;
        scope.commit();
        Ok(out)
    }
}

impl DataFrame {
    /// Reduce each numeric (including `bool`) column to one scalar, returning a
    /// `Series` indexed by those column names.
    #[doc(hidden)]
    pub fn reduce_columns(
        &self,
        operation: Reduction,
        options: ReductionOptions,
        budget: &mut MemoryBudget,
    ) -> Result<Series> {
        let mut scope = budget.scope();
        let mut names = Vec::new();
        let mut values = Vec::new();
        for (name, col) in self
            .names()
            .iter()
            .zip(self.columns())
            .filter(|(_, col)| col.require_numeric().is_ok())
        {
            let value = col.reduce(operation, None, options, scope.budget_mut())?;
            names.push(name.clone());
            values.push((value.dtype(), value));
        }
        let data = Column::from_scalars_in_budget(&values, scope.budget_mut())?;
        let index = str_index_in_budget(names.iter().map(String::as_str), &mut scope)?;
        let series = Series::new(None, data, SharedIndex::try_new(index)?)?;
        scope.commit();
        Ok(series)
    }

    /// Reduce each numeric (including `bool`) column with three-valued Kleene
    /// `Any` / `All`, returning a `Series` indexed by those column names.
    #[doc(hidden)]
    pub fn reduce_bool_columns(
        &self,
        operation: BoolReduction,
        skipna: bool,
        budget: &mut MemoryBudget,
    ) -> Result<Series> {
        let mut scope = budget.scope();
        let mut names = Vec::new();
        let mut values = Vec::new();
        for (name, col) in self
            .names()
            .iter()
            .zip(self.columns())
            .filter(|(_, col)| col.require_numeric().is_ok())
        {
            let value = col.reduce_bool(operation, skipna);
            names.push(name.clone());
            values.push((DType::Bool, value));
        }
        let data = Column::from_scalars_in_budget(&values, scope.budget_mut())?;
        let index = str_index_in_budget(names.iter().map(String::as_str), &mut scope)?;
        let series = Series::new(None, data, SharedIndex::try_new(index)?)?;
        scope.commit();
        Ok(series)
    }

    /// Reduce every cell of every numeric (including `bool`) column with
    /// three-valued Kleene `Any` / `All`.
    #[doc(hidden)]
    pub fn reduce_bool_all(&self, operation: BoolReduction, skipna: bool) -> Scalar {
        let col_results: Vec<Scalar> = self
            .columns()
            .iter()
            .filter(|col| col.require_numeric().is_ok())
            .map(|col| col.reduce_bool(operation, skipna))
            .collect();
        reduce_bool_scalars(&col_results, operation, skipna)
    }

    /// Summarize each numeric (including `bool`) column with counts, moments,
    /// and quantiles. Returns a 0×0 frame when the frame has no numeric columns.
    #[doc(hidden)]
    pub fn describe(
        &self,
        options: ReductionOptions,
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        let mut scope = budget.scope();
        let numeric_count = self
            .columns()
            .iter()
            .filter(|col| col.require_numeric().is_ok())
            .count();
        let (mut names, mut cols) = {
            let mut sink = scope.sink("describe columns");
            let names = sink.vec::<crate::AdmittedString>(numeric_count)?;
            let cols = sink.vec::<Column>(numeric_count)?;
            (names, cols)
        };
        for (name, col) in self
            .names()
            .iter()
            .zip(self.columns())
            .filter(|(_, col)| col.require_numeric().is_ok())
        {
            let owned = {
                let mut sink = scope.sink("describe column name");
                let mut s = sink.string(name.len())?;
                s.try_push_str(name, &mut sink)?;
                s
            };
            names.push_reserved(owned);
            cols.push_reserved(col.describe(options, scope.budget_mut())?);
        }
        let index = if cols.is_empty() {
            Index::new(None, IndexKind::Str(Vec::<String>::new().into()))?
        } else {
            str_index_in_budget(DESCRIBE_LABELS.iter().copied(), &mut scope)?
        };
        let frame = DataFrame::from_admitted_parts_funded(names, cols, index, &mut scope)?;
        scope.commit();
        Ok(frame)
    }

    /// Reduce every cell of every numeric (including `bool`) column into one scalar.
    #[doc(hidden)]
    pub fn reduce_all(
        &self,
        operation: Reduction,
        options: ReductionOptions,
        budget: &mut MemoryBudget,
    ) -> Result<Scalar> {
        let columns = self.columns.iter().filter(|col| col.require_numeric().is_ok());
        let count = columns.clone().count().checked_mul(self.height).ok_or_else(|| {
            crate::materialization::capacity_overflow("whole-frame reduction input")
        })?;
        // The flattened scalar slice is transient; dropping `scope` without
        // committing releases it once the scalar result is returned.
        let mut scope = budget.scope();
        let values = {
            let mut sink = scope.sink("whole-frame reduction input");
            let mut values = sink.vec::<Scalar>(count)?;
            for col in columns {
                for row in 0..col.len() {
                    values.push_reserved(col.numeric_scalar_at(row)?);
                }
            }
            values
        };
        reduce_scalars(values.as_slice(), operation, options, scope.budget_mut())
    }

    /// Return a `Series` indexed by column names holding the row label of each
    /// column's first maximum (`want_max = true`) or minimum (`want_max = false`).
    /// Label values follow the frame index's dtype, including exact epoch nanoseconds.
    #[doc(hidden)]
    pub fn idx_extreme(
        &self,
        want_max: bool,
        options: ReductionOptions,
        budget: &mut MemoryBudget,
    ) -> Result<Series> {
        let width = self.width();
        let mut scope = budget.scope();
        let positions = {
            let mut pos_sink = scope.sink("extreme row positions");
            let mut positions = pos_sink.vec::<Option<usize>>(width)?;
            for col in &self.columns {
                positions.push_reserved(col.arg_extreme_with_options(want_max, options)?);
            }
            positions
        };
        let has_nulls = positions.as_slice().iter().any(Option::is_none);
        let validity = if has_nulls {
            let mut sink = scope.sink("extreme validity");
            Validity::from_flags_in(positions.as_slice().iter().map(Option::is_some), false, &mut sink)?
        } else {
            Validity::dense()
        };
        let labels = match self.index.kind() {
            IndexKind::Range { .. } | IndexKind::IntRange(_) | IndexKind::Int64(_) => {
                let buf = {
                    let mut sink = scope.sink("extreme integer labels");
                    let mut values = sink.vec::<i64>(width)?;
                    for p in positions.as_slice() {
                        values.push_reserved(p.map_or(0, |row| self.index.label_at(row).as_i64().unwrap()));
                    }
                    sink.buffer(values)?
                };
                Column::from_i64_buffer(buf, validity)?
            }
            IndexKind::Datetime(values, _) => {
                let buf = {
                    let mut sink = scope.sink("extreme datetime labels");
                    let mut instants = sink.vec::<i64>(width)?;
                    for p in positions.as_slice() {
                        instants.push_reserved(p.map_or(0, |row| values[row]));
                    }
                    sink.buffer(instants)?
                };
                Column::from_datetime_buffer(buf, validity)?
            }
            IndexKind::Str(values) => {
                let payload_bytes: u128 = positions
                    .as_slice()
                    .iter()
                    .map(|p| p.map_or(0, |row| values.get(row).len() as u128))
                    .sum();
                let data_len = usize::try_from(payload_bytes)
                    .map_err(|_| crate::materialization::capacity_overflow("extreme string labels"))?;
                let strbuf = {
                    let mut sink = scope.sink("extreme string labels");
                    StrBuffer::build_in(
                        width,
                        data_len,
                        positions.as_slice().iter().map(|p| Ok(p.map_or("", |row| values.get(row)))),
                        &mut sink,
                    )?
                };
                Column::from_str_buffer(strbuf, validity)?
            }
        };
        drop(positions);
        let index = str_index_in_budget(self.names.iter().map(String::as_str), &mut scope)?;
        let result = Series::new(None, labels, SharedIndex::try_new_in_budget(index, scope.budget_mut())?)?;
        scope.commit();
        Ok(result)
    }

    /// Compute a square pairwise reduction (`Reduction::Corr` or `Reduction::Cov`)
    /// across all numeric (including `bool`) columns.
    #[doc(hidden)]
    pub fn pairwise(
        &self,
        operation: Reduction,
        options: ReductionOptions,
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        if !matches!(operation, Reduction::Corr | Reduction::Cov { .. }) {
            return Err(VolasError::Shape("incorrect number of reduction operands".into()));
        }
        let mut width = 0usize;
        let mut name_bytes = 0u128;
        for (name, col) in self.names.iter().zip(&self.columns) {
            if col.require_numeric().is_ok() {
                width += 1;
                name_bytes = name_bytes.saturating_add(name.len() as u128);
            }
        }
        use crate::materialization::{AllocLayout as _, AllocPlan, BufferLayout, ExternalLayout, VecLayout};
        let mut scope = budget.scope();
        let peak = (width as u128)
            .saturating_mul(BufferLayout::<f64>::new(width).exact_bytes()?)
            .saturating_add(VecLayout::<Column>::new(width).exact_bytes()?)
            .saturating_add(VecLayout::<Option<f64>>::new(width).exact_bytes()?)
            .saturating_add(VecLayout::<crate::AdmittedString>::new(width).exact_bytes()?)
            .saturating_add(VecLayout::<&Column>::new(width).exact_bytes()?)
            .saturating_add(name_bytes);
        {
            let mut floor_plan = AllocPlan::empty();
            floor_plan.output(ExternalLayout::new(width, peak))?;
            let floor = floor_plan.fund(&mut scope, "pairwise output", width)?;
            drop(floor);
        }
        let (names, sources) = {
            let mut sink = scope.sink("pairwise output");
            let mut names = sink.vec::<crate::AdmittedString>(width)?;
            let mut sources = sink.vec::<&Column>(width)?;
            for (name, col) in self.names.iter().zip(&self.columns) {
                if col.require_numeric().is_ok() {
                    let mut owned = sink.string(name.len())?;
                    owned.try_push_str(name, &mut sink)?;
                    names.push_reserved(owned);
                    sources.push_reserved(col);
                }
            }
            (names, sources)
        };
        let mut columns = {
            let mut sink = scope.sink("pairwise output");
            sink.vec::<Column>(width)?
        };
        for right in sources.as_slice() {
            let mut row_values = {
                let mut sink = scope.sink("pairwise output");
                sink.vec::<Option<f64>>(width)?
            };
            let mut has_nulls = false;
            {
                let mut reduce_scope = scope.nested_scope();
                for left in sources.as_slice() {
                    match left.reduce(operation, Some(*right), options, reduce_scope.budget_mut())? {
                        Scalar::NA(_) => {
                            row_values.push_reserved(None);
                            has_nulls = true;
                        }
                        Scalar::F64(v) => row_values.push_reserved(Some(v)),
                        other => {
                            return Err(VolasError::DType(format!(
                                "unexpected pairwise reduction scalar: {other:?}"
                            )));
                        }
                    }
                }
            }
            let col = {
                let mut sink = scope.sink("pairwise output");
                let mut values = sink.vec::<f64>(width)?;
                for v in row_values.as_slice() {
                    values.push_reserved(v.unwrap_or(0.0));
                }
                let validity = if has_nulls {
                    let mut val_sink = sink.with_role("pairwise validity");
                    Validity::from_flags_in(
                        row_values.as_slice().iter().map(Option::is_some),
                        false,
                        &mut val_sink,
                    )?
                } else {
                    Validity::dense()
                };
                drop(row_values);
                Column::from_f64_buffer(sink.buffer(values)?, validity)?
            };
            columns.push_reserved(col);
        }
        drop(sources);
        let index = str_index_in_budget(names.as_slice().iter().map(|s| s.as_str()), &mut scope)?;
        let df = DataFrame::from_admitted_parts_funded(names, columns, index, &mut scope)?;
        scope.commit();
        Ok(df)
    }

    /// Per-column count of distinct present values (excluding NA), sharing work
    /// across columns that alias the same backing storage.
    #[doc(hidden)]
    pub fn nunique(&self, budget: &mut MemoryBudget) -> Result<Series> {
        let width = self.width();
        let mut scope = budget.scope();
        let col = {
            let mut sink = scope.sink("nunique counts");
            let mut counts = sink.vec::<i64>(width)?;
            let mut cache_sink = sink.with_role("nunique column cache");
            let mut cache = cache_sink.hash_map::<ColumnIdentity, i64, crate::SeededHashBuilder>(0)?;
            for col in &self.columns {
                let id = col.storage_identity();
                let count = match cache.get(&id) {
                    Some(&cached) => cached,
                    None => {
                        let computed = {
                            let mut col_scope = cache_sink.scope_mut().nested_scope();
                            col.nunique_in_budget(col_scope.budget_mut())? as i64
                        };
                        cache.try_insert(id, computed, &mut cache_sink)?;
                        computed
                    }
                };
                counts.push_reserved(count);
            }
            drop(cache);
            drop(cache_sink);
            let buf = sink.buffer(counts)?;
            Column::from_i64_buffer(buf, Validity::dense())?
        };
        let index = str_index_in_budget(self.names.iter().map(String::as_str), &mut scope)?;
        let result = Series::new(None, col, SharedIndex::try_new_in_budget(index, scope.budget_mut())?)?;
        scope.commit();
        Ok(result)
    }

    /// Compute the mode of each column as a one-row DataFrame (or 0-row DataFrame
    /// when no column has a mode), choosing the smallest value among tied modes.
    pub fn mode_in_budget(&self, dropna: bool, budget: &mut MemoryBudget) -> Result<DataFrame> {
        let mut scope = budget.scope();
        let mut any_present = false;
        let winners = {
            let mut sink = scope.sink("dataframe mode");
            let mut cache = sink.hash_map::<ColumnIdentity, Option<Column>, crate::SeededHashBuilder>(0)?;
            let mut winners = sink.vec::<Option<Column>>(self.width())?;
            for col in &self.columns {
                let id = col.storage_identity();
                let winner = match cache.get(&id) {
                    Some(cached) => cached.clone(),
                    None => {
                        let modes = col.mode(dropna, sink.scope_mut().budget_mut())?;
                        let first = if modes.is_empty() {
                            None
                        } else {
                            Some(modes.slice_in_budget(0, 1, sink.scope_mut().budget_mut())?)
                        };
                        drop(modes);
                        cache.try_insert(id, first.clone(), &mut sink)?;
                        first
                    }
                };
                any_present |= winner.is_some();
                winners.push_reserved(winner);
            }
            drop(cache);
            winners
        };
        let names = {
            let mut names_sink = scope.sink("mode column names");
            let mut names = names_sink.vec::<crate::AdmittedString>(self.width())?;
            for name in self.names.iter() {
                let mut owned = names_sink.string(name.len())?;
                owned.try_push_str(name, &mut names_sink)?;
                names.push_reserved(owned);
            }
            names
        };
        let mut cols = {
            let mut cols_sink = scope.sink("mode columns");
            cols_sink.vec::<Column>(self.width())?
        };
        if !any_present {
            for col in &self.columns {
                cols.push_reserved(col.slice_in_budget(0, 0, scope.budget_mut())?);
            }
            drop(winners);
            let idx = crate::Index::positional(0)?;
            let df = DataFrame::from_admitted_parts_funded(names, cols, idx, &mut scope)?;
            scope.commit();
            return Ok(df);
        }
        let (winners_vec, _winners_owner) = winners.into_parts();
        for (col, winner) in self.columns.iter().zip(winners_vec) {
            let c = match winner {
                Some(c) => c,
                None => Column::na_of_in_budget(col.dtype(), 1, scope.budget_mut())?,
            };
            cols.push_reserved(c);
        }
        let idx = crate::Index::positional(1)?;
        let df = DataFrame::from_admitted_parts_funded(names, cols, idx, &mut scope)?;
        scope.commit();
        Ok(df)
    }

    /// Return a new DataFrame with duplicate rows removed across `subset` (or all
    /// columns when `subset` is `None`), honoring [`DuplicateKeep`]. Correctly
    /// handles zero-column DataFrames and empty subsets.
    pub fn drop_duplicates_in_budget(
        &self,
        subset: Option<&[&str]>,
        keep: DuplicateKeep,
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        let mut scope = budget.scope();
        let subset_positions = match subset {
            Some(names) => {
                let mut sink = scope.sink("drop_duplicates subset");
                let mut pos = sink.vec::<usize>(names.len())?;
                for &name in names {
                    let p = self.column_pos(name).ok_or_else(|| VolasError::ColumnNotFound(name.to_string()))?;
                    pos.push_reserved(p);
                }
                Some(pos)
            }
            None => None,
        };
        let n = self.height;
        if n == 0 {
            let df = self.take_in_budget(&[], scope.budget_mut())?;
            scope.commit();
            return Ok(df);
        }
        let empty_key = subset_positions.as_ref().map_or(self.columns.is_empty(), |p| p.is_empty());
        if empty_key {
            let kept: &[usize] = match keep {
                DuplicateKeep::First => &[0],
                DuplicateKeep::Last => &[n - 1],
                DuplicateKeep::None => if n == 1 { &[0] } else { &[] },
            };
            let df = self.take_in_budget(kept, scope.budget_mut())?;
            scope.commit();
            return Ok(df);
        }
        let dup = self.row_duplicated(subset_positions.as_ref().map(|p| p.as_slice()), keep, scope.budget_mut())?;
        drop(subset_positions);
        let crate::ColumnView::Bool(flags, _) = dup.view() else {
            unreachable!("row_duplicated returns a bool column");
        };
        let kept = {
            let mut rows_sink = scope.sink("drop_duplicates kept rows");
            let mut kept = rows_sink.vec::<usize>(n)?;
            for (row, &is_dup) in flags.iter().enumerate() {
                if !is_dup {
                    kept.push_reserved(row);
                }
            }
            kept
        };
        drop(dup);
        let df = self.take_in_budget(kept.as_slice(), scope.budget_mut())?;
        scope.commit();
        Ok(df)
    }
}
