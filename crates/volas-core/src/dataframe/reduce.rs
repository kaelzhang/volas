//! Table-level reductions: whole-frame, extreme-label, pairwise, and distinct counts.

use crate::index::SharedIndex;

use crate::column::reduce::{
    reduce_bool_scalars, reduce_scalars, BoolReduction, QuantileInterpolation, Reduction,
    ReductionOptions,
};
use crate::column::{Column, ColumnIdentity, Scalar};
use crate::dtype::DType;
use crate::error::{Result, VolasError};
use crate::index::{Index, IndexKind};
use crate::materialization::{
    grow_hashmap_with_base, reservation_error, BudgetScope, BufferKind, MaterializationPlan,
    MemoryBudget, ValiditySpec,
};
use crate::seeded_hash::SeededHashMap;
use crate::series::Series;
use crate::validity::Validity;

use super::DataFrame;

fn str_index_in_budget(names: &[String], scope: &mut BudgetScope<'_>) -> Result<Index> {
    let n = names.len();
    let payload_bytes: u128 = names.iter().map(|s| s.len() as u128).sum();
    let kind = BufferKind::StrColumn {
        rows: n,
        spare_rows: 0,
        payload_bytes,
        spare_bytes: 0,
        validity: ValiditySpec::None,
    };
    let (plan, slot) = MaterializationPlan::single("index string bytes", n, kind);
    let mut admitted = plan.admit(scope)?;
    let data_len = usize::try_from(payload_bytes).map_err(|_| crate::materialization::capacity_overflow("index string bytes"))?;
    let mut builder = admitted.alloc_str_builder(slot, n, 0, data_len, 0)?;
    for name in names {
        builder.push(name);
    }
    admitted.finish();
    Index::new_in_budget(None, IndexKind::Str(builder.finish()), scope)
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
            reduce(Reduction::Quantile { q: 0.25, interpolation: QuantileInterpolation::Linear })?,
            reduce(Reduction::Median)?,
            reduce(Reduction::Quantile { q: 0.75, interpolation: QuantileInterpolation::Linear })?,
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
        let (plan, slot) = MaterializationPlan::single(
            "whole-frame reduction input",
            count,
            BufferKind::RawWords { count, elem_bytes: std::mem::size_of::<Scalar>() },
        );
        let mut admitted = plan.admit(&mut scope)?;
        let mut values = admitted.alloc_vec(slot, count)?;
        for col in columns {
            for row in 0..col.len() {
                values.push(col.numeric_scalar_at(row)?);
            }
        }
        admitted.finish();
        reduce_scalars(&values, operation, options, &mut scope)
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
        let pos_bytes = (width as u128).saturating_mul(std::mem::size_of::<Option<usize>>() as u128);
        scope.check_transient(width, pos_bytes, "extreme row positions")?;
        let mut positions = Vec::new();
        positions
            .try_reserve_exact(width)
            .map_err(|_| reservation_error(width, "extreme row positions"))?;
        for col in &self.columns {
            positions.push(col.arg_extreme_with_options(want_max, options)?);
        }
        let has_nulls = positions.iter().any(Option::is_none);
        let validity_spec = if has_nulls {
            ValiditySpec::Bitmap { rows: width }
        } else {
            ValiditySpec::None
        };
        let labels = match self.index.kind() {
            IndexKind::Range { .. } | IndexKind::IntRange(_) | IndexKind::Int64(_) => {
                let kind = BufferKind::FixedColumn {
                    dtype: DType::I64,
                    rows: width,
                    spare: 0,
                    validity: validity_spec,
                };
                let (plan, slot) = MaterializationPlan::single("extreme integer labels", width, kind);
                scope.check_transient(width, pos_bytes.saturating_add(plan.peak_bytes()), "extreme integer labels")?;
                let mut admitted = plan.admit(&mut scope)?;
                let mut values = admitted.alloc_vec::<i64>(slot, width)?;
                values.extend(positions.iter().map(|p| p.map_or(0, |row| self.index.label_at(row).as_i64().unwrap())));
                let validity = if has_nulls {
                    admitted.alloc_validity_from_iter(slot, width, positions.iter().map(Option::is_some))?
                } else {
                    Validity::dense()
                };
                admitted.finish();
                Column::i64_with(values, validity)?
            }
            IndexKind::Datetime(values, _) => {
                let kind = BufferKind::FixedColumn {
                    dtype: DType::Datetime,
                    rows: width,
                    spare: 0,
                    validity: validity_spec,
                };
                let (plan, slot) = MaterializationPlan::single("extreme datetime labels", width, kind);
                scope.check_transient(width, pos_bytes.saturating_add(plan.peak_bytes()), "extreme datetime labels")?;
                let mut admitted = plan.admit(&mut scope)?;
                let mut instants = admitted.alloc_vec::<i64>(slot, width)?;
                instants.extend(positions.iter().map(|p| p.map_or(0, |row| values[row])));
                let validity = if has_nulls {
                    admitted.alloc_validity_from_iter(slot, width, positions.iter().map(Option::is_some))?
                } else {
                    Validity::dense()
                };
                admitted.finish();
                Column::datetime_with(instants, validity)?
            }
            IndexKind::Str(values) => {
                let payload_bytes: u128 = positions
                    .iter()
                    .map(|p| p.map_or(0, |row| values.get(row).len() as u128))
                    .sum();
                let kind = BufferKind::StrColumn {
                    rows: width,
                    spare_rows: 0,
                    payload_bytes,
                    spare_bytes: 0,
                    validity: validity_spec,
                };
                let (plan, slot) = MaterializationPlan::single("extreme string labels", width, kind);
                scope.check_transient(width, pos_bytes.saturating_add(plan.peak_bytes()), "extreme string labels")?;
                let mut admitted = plan.admit(&mut scope)?;
                let data_len = usize::try_from(payload_bytes)
                    .map_err(|_| crate::materialization::capacity_overflow("extreme string labels"))?;
                let mut builder = admitted.alloc_str_builder(slot, width, 0, data_len, 0)?;
                for p in &positions {
                    builder.push(p.map_or("", |row| values.get(row)));
                }
                let validity = if has_nulls {
                    admitted.alloc_validity_from_iter(slot, width, positions.iter().map(Option::is_some))?
                } else {
                    Validity::dense()
                };
                admitted.finish();
                Column::from_str_buffer(builder.finish(), validity)?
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
        let names_bytes = (width as u128)
            .saturating_mul(std::mem::size_of::<String>() as u128)
            .saturating_add(name_bytes);
        scope.charge_persistent(width, names_bytes, "pairwise column names")?;
        let col_vec_bytes = (width as u128).saturating_mul(std::mem::size_of::<Column>() as u128);
        scope.charge_persistent(width, col_vec_bytes, "pairwise columns")?;
        let sources_bytes = (width as u128).saturating_mul(std::mem::size_of::<&Column>() as u128);
        let scratch_bytes =
            (width as u128).saturating_mul(std::mem::size_of::<Option<f64>>() as u128);
        let loop_transient = sources_bytes.saturating_add(scratch_bytes);
        scope.check_transient(width, loop_transient, "pairwise reduction scratch")?;
        let mut names = Vec::new();
        names
            .try_reserve_exact(width)
            .map_err(|_| reservation_error(width, "pairwise column names"))?;
        let mut sources = Vec::new();
        sources
            .try_reserve_exact(width)
            .map_err(|_| reservation_error(width, "pairwise source columns"))?;
        for (name, col) in self.names.iter().zip(&self.columns) {
            if col.require_numeric().is_ok() {
                let mut owned = String::new();
                owned
                    .try_reserve_exact(name.len())
                    .map_err(|_| reservation_error(name.len(), "pairwise column name"))?;
                owned.push_str(name);
                names.push(owned);
                sources.push(col);
            }
        }
        let mut columns = Vec::new();
        columns
            .try_reserve_exact(width)
            .map_err(|_| reservation_error(width, "pairwise columns"))?;
        let mut row_values = Vec::new();
        row_values
            .try_reserve_exact(width)
            .map_err(|_| reservation_error(width, "pairwise reduction results"))?;
        for right in &sources {
            row_values.clear();
            let mut has_nulls = false;
            scope.transient(|reduce_scope| -> Result<()> {
                reduce_scope.charge_persistent(width, loop_transient, "pairwise reduction scratch")?;
                for left in &sources {
                    match left.reduce(operation, Some(*right), options, reduce_scope)? {
                        Scalar::NA(_) => {
                            row_values.push(None);
                            has_nulls = true;
                        }
                        Scalar::F64(v) => row_values.push(Some(v)),
                        other => {
                            return Err(VolasError::DType(format!(
                                "unexpected pairwise reduction scalar: {other:?}"
                            )));
                        }
                    }
                }
                Ok(())
            })?;
            let kind = BufferKind::FixedColumn {
                dtype: DType::F64,
                rows: width,
                spare: 0,
                validity: if has_nulls {
                    ValiditySpec::Bitmap { rows: width }
                } else {
                    ValiditySpec::None
                },
            };
            let (plan, slot) = MaterializationPlan::single("pairwise output", width, kind);
            scope.check_transient(width, loop_transient.saturating_add(plan.peak_bytes()), "pairwise output")?;
            let mut admitted = plan.admit(&mut scope)?;
            let mut values = admitted.alloc_vec::<f64>(slot, width)?;
            values.extend(row_values.iter().map(|v| v.unwrap_or(0.0)));
            let validity = if has_nulls {
                admitted.alloc_validity_from_iter(slot, width, row_values.iter().map(Option::is_some))?
            } else {
                Validity::dense()
            };
            admitted.finish();
            columns.push(Column::f64_with(values, validity)?);
        }
        drop(row_values);
        drop(sources);
        let index = str_index_in_budget(&names, &mut scope)?;
        let df = DataFrame::new(names, columns, Some(index))?;
        scope.commit();
        Ok(df)
    }

    /// Per-column count of distinct present values (excluding NA), sharing work
    /// across columns that alias the same backing storage.
    #[doc(hidden)]
    pub fn nunique(&self, budget: &mut MemoryBudget) -> Result<Series> {
        let width = self.width();
        let mut scope = budget.scope();
        let kind = BufferKind::FixedColumn {
            dtype: DType::I64,
            rows: width,
            spare: 0,
            validity: ValiditySpec::None,
        };
        let (plan, slot) = MaterializationPlan::single("nunique counts", width, kind);
        let mut admitted = plan.admit(&mut scope)?;
        let mut counts = admitted.alloc_vec::<i64>(slot, width)?;
        let mut cache: SeededHashMap<ColumnIdentity, i64> = SeededHashMap::default();
        for col in &self.columns {
            let id = col.storage_identity();
            let count = match cache.get(&id) {
                Some(&cached) => cached,
                None => {
                    let computed = scope.transient(|col_scope| -> Result<i64> {
                        let cache_bytes = crate::materialization::hashmap_table_bytes::<
                            ColumnIdentity,
                            i64,
                        >(cache.capacity());
                        col_scope.charge_persistent(cache.len(), cache_bytes, "nunique column cache")?;
                        Ok(col.nunique_in_budget(col_scope)? as i64)
                    })?;
                    if cache.len() == cache.capacity() {
                        grow_hashmap_with_base(&scope, 0, &mut cache, width, "nunique column cache")?;
                    }
                    cache.insert(id, computed);
                    computed
                }
            };
            counts.push(count);
        }
        drop(cache);
        admitted.finish();
        let index = str_index_in_budget(&self.names, &mut scope)?;
        let result = Series::new(None, Column::i64(counts), SharedIndex::try_new(index)?)?;
        scope.commit();
        Ok(result)
    }
}
