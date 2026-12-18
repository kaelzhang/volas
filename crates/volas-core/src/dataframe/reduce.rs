//! Table-level reductions: whole-frame, extreme-label, pairwise, and distinct counts.

use crate::buffer::Buffer;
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

fn str_index_in_budget(names: &[String], scope: &mut BudgetScope<'_>) -> Result<Index> {
    let payload_bytes: u128 = names.iter().map(|s| s.len() as u128).sum();
    let data_len = usize::try_from(payload_bytes)
        .map_err(|_| crate::materialization::capacity_overflow("index string bytes"))?;
    let strbuf = StrBuffer::build_in_budget(names.len(), data_len, names.iter().map(|s| Ok(s.as_str())), scope)?;
    Index::new_in_budget(None, IndexKind::Str(strbuf), scope)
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
        let mut reduce = |operation| self.reduce(operation, None, options, &mut scope);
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
        let out = Column::from_scalars_in_budget(&parts, &mut scope)?;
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
            let value = col.reduce(operation, None, options, &mut scope)?;
            names.push(name.clone());
            values.push((value.dtype(), value));
        }
        let data = Column::from_scalars_in_budget(&values, &mut scope)?;
        let index = str_index_in_budget(&names, &mut scope)?;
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
        let data = Column::from_scalars_in_budget(&values, &mut scope)?;
        let index = str_index_in_budget(&names, &mut scope)?;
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
        let mut names = Vec::new();
        let mut cols = Vec::new();
        for (name, col) in self
            .names()
            .iter()
            .zip(self.columns())
            .filter(|(_, col)| col.require_numeric().is_ok())
        {
            names.push(name.clone());
            cols.push(col.describe(options, &mut scope)?);
        }
        let index = if cols.is_empty() {
            Index::new(None, IndexKind::Str(Vec::<String>::new().into()))?
        } else {
            let labels: Vec<String> = DESCRIBE_LABELS.iter().map(|&s| s.to_owned()).collect();
            str_index_in_budget(&labels, &mut scope)?
        };
        let frame = DataFrame::new(names, cols, Some(index))?;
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
        let workspace = scope.workspace("whole-frame reduction input");
        let mut values = workspace.vec::<Scalar>(count)?;
        for col in columns {
            for row in 0..col.len() {
                values.try_push(col.numeric_scalar_at(row)?, &workspace)?;
            }
        }
        reduce_scalars(values.as_slice(), operation, options, &mut scope)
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
        let pos_ws = scope.workspace("extreme row positions");
        let mut positions = pos_ws.vec::<Option<usize>>(width)?;
        for col in &self.columns {
            positions.try_push(col.arg_extreme_with_options(want_max, options)?, &pos_ws)?;
        }
        let has_nulls = positions.as_slice().iter().any(Option::is_none);
        let validity = if has_nulls {
            Validity::from_flags_in(positions.as_slice().iter().map(Option::is_some), false, &mut scope)?
        } else {
            Validity::dense()
        };
        let labels = match self.index.kind() {
            IndexKind::Range { .. } | IndexKind::IntRange(_) | IndexKind::Int64(_) => {
                let workspace = scope.workspace("extreme integer labels");
                let mut values = workspace.vec::<i64>(width)?;
                for p in positions.as_slice() {
                    values.try_push(p.map_or(0, |row| self.index.label_at(row).as_i64().unwrap()), &workspace)?;
                }
                Column::from_i64_buffer(Buffer::from_admitted(values, &workspace)?, validity)?
            }
            IndexKind::Datetime(values, _) => {
                let workspace = scope.workspace("extreme datetime labels");
                let mut instants = workspace.vec::<i64>(width)?;
                for p in positions.as_slice() {
                    instants.try_push(p.map_or(0, |row| values[row]), &workspace)?;
                }
                Column::from_datetime_buffer(Buffer::from_admitted(instants, &workspace)?, validity)?
            }
            IndexKind::Str(values) => {
                let payload_bytes: u128 = positions
                    .as_slice()
                    .iter()
                    .map(|p| p.map_or(0, |row| values.get(row).len() as u128))
                    .sum();
                let data_len = usize::try_from(payload_bytes)
                    .map_err(|_| crate::materialization::capacity_overflow("extreme string labels"))?;
                let strbuf = StrBuffer::build_in_budget(
                    width,
                    data_len,
                    positions.as_slice().iter().map(|p| Ok(p.map_or("", |row| values.get(row)))),
                    &mut scope,
                )?;
                Column::from_str_buffer(strbuf, validity)?
            }
        };
        drop(positions);
        let index = str_index_in_budget(&self.names, &mut scope)?;
        let result = Series::new(None, labels, SharedIndex::try_new(index)?)?;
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
        let mut scope = budget.scope();
        let peak = (width as u128)
            .saturating_mul(crate::materialization::buffer_bytes::<f64>(width))
            .saturating_add(crate::materialization::vec_bytes::<Column>(width))
            .saturating_add(crate::materialization::vec_bytes::<Option<f64>>(width))
            .saturating_add(crate::materialization::vec_bytes::<String>(width))
            .saturating_add(crate::materialization::vec_bytes::<&Column>(width))
            .saturating_add(name_bytes);
        let mut batch = scope.workspace("pairwise output").admit_batch(width, peak)?;
        let names_ws = scope.workspace("pairwise column names");
        let mut names = batch.take_vec::<String>(width, "pairwise column names")?;
        let mut sources = batch.take_vec::<&Column>(width, "pairwise source columns")?;
        for (name, col) in self.names.iter().zip(&self.columns) {
            if col.require_numeric().is_ok() {
                let mut owned = batch.take_string(name.len(), "pairwise column names")?;
                owned.try_push_str(name, &names_ws)?;
                names.push_reserved(owned.into_parts().0);
                sources.push_reserved(col);
            }
        }
        let mut columns = batch.take_vec::<Column>(width, "pairwise columns")?;
        for right in sources.as_slice() {
            let mut row_values = batch.take_vec::<Option<f64>>(width, "pairwise reduction results")?;
            let mut has_nulls = false;
            {
                let mut reduce_scope = scope.scope();
                for left in sources.as_slice() {
                    match left.reduce(operation, Some(*right), options, &mut reduce_scope)? {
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
            let mut values = batch.take_vec::<f64>(width, "pairwise output")?;
            for v in row_values.as_slice() {
                values.push_reserved(v.unwrap_or(0.0));
            }
            let validity = if has_nulls {
                Validity::from_flags_in(row_values.as_slice().iter().map(Option::is_some), false, &mut scope)?
            } else {
                Validity::dense()
            };
            batch.reclaim_scratch(row_values);
            columns.push_reserved(Column::from_f64_buffer(batch.take_buffer(values)?, validity)?);
        }
        drop(sources);
        drop(batch);
        let index = str_index_in_budget(names.as_slice(), &mut scope)?;
        let df = DataFrame::new(names.into_parts().0, columns.into_parts().0, Some(index))?;
        scope.commit();
        Ok(df)
    }

    /// Per-column count of distinct present values (excluding NA), sharing work
    /// across columns that alias the same backing storage.
    #[doc(hidden)]
    pub fn nunique(&self, budget: &mut MemoryBudget) -> Result<Series> {
        let width = self.width();
        let mut scope = budget.scope();
        let workspace = scope.workspace("nunique counts");
        let mut counts = workspace.vec::<i64>(width)?;
        let cache_ws = scope.workspace("nunique column cache");
        let mut cache = cache_ws.hash_map::<ColumnIdentity, i64>(0)?;
        for col in &self.columns {
            let id = col.storage_identity();
            let count = match cache.get(&id) {
                Some(&cached) => cached,
                None => {
                    let computed = {
                        let col_scope = scope.scope();
                        col.nunique_in_budget(&col_scope)? as i64
                    };
                    cache.try_insert(id, computed, &cache_ws)?;
                    computed
                }
            };
            counts.try_push(count, &workspace)?;
        }
        drop(cache);
        let col = Column::from_i64_buffer(Buffer::from_admitted(counts, &workspace)?, Validity::dense())?;
        let index = str_index_in_budget(&self.names, &mut scope)?;
        let result = Series::new(None, col, SharedIndex::try_new(index)?)?;
        scope.commit();
        Ok(result)
    }

    /// Compute the mode of each column as a one-row DataFrame (or 0-row DataFrame
    /// when no column has a mode), choosing the smallest value among tied modes.
    pub fn mode_in_budget(&self, dropna: bool, budget: &mut MemoryBudget) -> Result<DataFrame> {
        let mut scope = budget.scope();
        let ws = scope.workspace("dataframe mode");
        let mut cache = ws.hash_map::<ColumnIdentity, Option<Column>>(0)?;
        let mut winners = ws.vec::<Option<Column>>(self.width())?;
        let mut any_present = false;
        for col in &self.columns {
            let id = col.storage_identity();
            let winner = match cache.get(&id) {
                Some(cached) => cached.clone(),
                None => {
                    let modes = col.mode(dropna, &mut scope)?;
                    let first = if modes.is_empty() {
                        None
                    } else {
                        Some(modes.slice(0, 1)?)
                    };
                    drop(modes);
                    cache.try_insert(id, first.clone(), &ws)?;
                    first
                }
            };
            any_present |= winner.is_some();
            winners.try_push(winner, &ws)?;
        }
        drop(cache);
        let names_ws = scope.workspace("mode column names");
        let mut names = names_ws.vec::<String>(self.width())?;
        for name in self.names.iter() {
            let mut owned = names_ws.string(name.len())?;
            owned.try_push_str(name, &names_ws)?;
            names.try_push(owned.into_parts().0, &names_ws)?;
        }
        let cols_ws = scope.workspace("mode columns");
        let mut cols = cols_ws.vec::<Column>(self.width())?;
        if !any_present {
            for col in &self.columns {
                cols.try_push(col.slice(0, 0)?, &cols_ws)?;
            }
            drop(winners);
            let idx = crate::Index::new(None, crate::IndexKind::Range { start: 0, len: 0 })?;
            let df = DataFrame::from_admitted_parts(names, cols, idx, &mut scope)?;
            scope.commit();
            return Ok(df);
        }
        let (winners_vec, _winners_owner) = winners.into_parts();
        for (col, winner) in self.columns.iter().zip(winners_vec) {
            let c = match winner {
                Some(c) => c,
                None => Column::na_of(col.dtype(), 1)?,
            };
            cols.try_push(c, &cols_ws)?;
        }
        let idx = crate::Index::new(None, crate::IndexKind::Range { start: 0, len: 1 })?;
        let df = DataFrame::from_admitted_parts(names, cols, idx, &mut scope)?;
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
                let ws = scope.workspace("drop_duplicates subset");
                let mut pos = ws.vec::<usize>(names.len())?;
                for &name in names {
                    let p = self.column_pos(name).ok_or_else(|| VolasError::ColumnNotFound(name.to_string()))?;
                    pos.try_push(p, &ws)?;
                }
                Some(pos)
            }
            None => None,
        };
        let n = self.height;
        if n == 0 {
            let df = self.take_in_budget(&[], &mut scope)?;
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
            let df = self.take_in_budget(kept, &mut scope)?;
            scope.commit();
            return Ok(df);
        }
        let dup = self.row_duplicated(subset_positions.as_ref().map(|p| p.as_slice()), keep, &mut scope)?;
        drop(subset_positions);
        let crate::ColumnView::Bool(flags, _) = dup.view() else {
            unreachable!("row_duplicated returns a bool column");
        };
        let rows_ws = scope.workspace("drop_duplicates kept rows");
        let mut kept = rows_ws.vec::<usize>(n)?;
        for (row, &is_dup) in flags.iter().enumerate() {
            if !is_dup {
                kept.try_push(row, &rows_ws)?;
            }
        }
        drop(dup);
        let df = self.take_in_budget(kept.as_slice(), &mut scope)?;
        scope.commit();
        Ok(df)
    }
}
