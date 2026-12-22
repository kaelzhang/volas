//! AR7 quantized-reservation table-level column transforms with single-pass upfront
//! multi-column floor preflight (`unary_funded`, `map_float_funded`, `fill_dir_funded`,
//! `cumulatively_reduce_funded`, `isnan_funded`/`isfinite_funded`, `fillna_funded`,
//! `fill_nan_funded`, `where_mask_funded`, `replace_cells_funded`).

use crate::budget::{carve_vec_hold, try_alloc_exact_vec, MemoryBudget, MemoryReservation};
use crate::column::capacity::IdentityCache;
use crate::column::selection::{Keep, Replacement, Selection};
use crate::column::{Column, ColumnIdentity, ColumnView};
use crate::dtype::DType;
use crate::error::{Result, VolasError};
use crate::ops::{ClipBound, UnaryFloatOp, UnaryOp};
use crate::{Reduction, ReductionOptions};

use super::DataFrame;

#[inline]
fn push_unique_dtype(out: &mut [DType; DType::ALL.len()], len: &mut usize, dtype: DType) {
    if !out[..*len].contains(&dtype) {
        out[*len] = dtype;
        *len += 1;
    }
}

fn validate_where_condition(base: &DataFrame, cond: &DataFrame) -> Result<()> {
    if cond.width() != base.width() || cond.height() != base.height() {
        return Err(VolasError::Value(
            "where/mask: `cond` must have the same shape as the frame".into(),
        ));
    }
    if base.names() != cond.names() {
        return Err(VolasError::Value(
            "where/mask: condition columns must match the frame in the same order".into(),
        ));
    }
    if let Some(cc) = cond.columns().iter().find(|c| c.dtype() != DType::Bool) {
        return Err(VolasError::DType(format!(
            "where/mask: condition must be a boolean frame, got a {} column",
            cc.dtype()
        )));
    }
    Ok(())
}

impl DataFrame {
    /// Apply a column-wise operation across `self` funded on `budget`, reserving the
    /// aggregate floor across all columns before column 0 allocates and shrinking each
    /// column's share right before it runs (zero double-charging).
    fn apply_columns_with_floor_fn(
        &self,
        role: &'static str,
        budget: &MemoryBudget,
        mut col_floor: impl FnMut(usize, &Column) -> u128,
        mut apply: impl FnMut(usize, &Column, &MemoryBudget) -> Result<Column>,
    ) -> Result<DataFrame> {
        let total_floor = self
            .columns
            .iter()
            .enumerate()
            .fold(0u128, |acc, (pos, col)| acc.saturating_add(col_floor(pos, col)));
        let mut preflight = budget.try_reserve(total_floor, role)?;
        let mut cols_res = budget.try_reserve(0, role)?;
        let mut cols = try_alloc_exact_vec::<Column>(self.width(), &mut cols_res, role)?;
        for (pos, col) in self.columns.iter().enumerate() {
            preflight.shrink(col_floor(pos, col).min(u64::MAX as u128) as u64);
            cols.push(apply(pos, col, budget)?);
        }
        drop(preflight);
        let cols_hold = carve_vec_hold(&cols, &mut cols_res, role)?;
        drop(cols_res);
        self.same_schema_funded(cols, cols_hold, self.index.clone(), budget)
    }

    /// Apply a column-wise operation across `self` sharing one operator
    /// [`MemoryReservation`], pre-admitting the aggregate per-column `floors` upfront
    /// and shrinking each column's share right before it runs (zero double-charging).
    fn apply_columns_on_res_with_floors(
        &self,
        role: &'static str,
        floors: &[u128],
        budget: &MemoryBudget,
        mut apply: impl FnMut(usize, &Column, &mut MemoryReservation) -> Result<Column>,
    ) -> Result<DataFrame> {
        debug_assert_eq!(floors.len(), self.width());
        let total_floor = floors.iter().copied().fold(0u128, u128::saturating_add);
        let mut preflight = budget.try_reserve(total_floor, role)?;
        let mut cols_res = budget.try_reserve(0, role)?;
        let mut op_res = budget.try_reserve(0, role)?;
        let mut cols = try_alloc_exact_vec::<Column>(self.width(), &mut cols_res, role)?;
        for (pos, col) in self.columns.iter().enumerate() {
            preflight.shrink(floors[pos].min(u64::MAX as u128) as u64);
            cols.push(apply(pos, col, &mut op_res)?);
        }
        drop(op_res);
        drop(preflight);
        let cols_hold = carve_vec_hold(&cols, &mut cols_res, role)?;
        drop(cols_res);
        self.same_schema_funded(cols, cols_hold, self.index.clone(), budget)
    }

    /// Apply an element-wise floating-point math transform ([`UnaryFloatOp`]) across
    /// every column of `self` with upfront aggregate floor preflight on `budget`.
    #[doc(hidden)]
    pub fn map_float_funded(&self, op: UnaryFloatOp, budget: &MemoryBudget) -> Result<DataFrame> {
        for col in &self.columns {
            col.require_numeric()?;
            col.check_f64_domain("a math transform")?;
        }
        self.apply_columns_with_floor_fn(
            "math transform bytes",
            budget,
            |_, col| (col.len() as u128).saturating_mul(8),
            |_, col, b| col.map_float_funded(op, b),
        )
    }

    /// Apply a table-wide [`UnaryOp`] across `self` with authoritative dtype validation
    /// and upfront aggregate floor preflight on `budget`.
    ///
    /// Matches pandas table semantics: `Round` transforms numeric columns and leaves
    /// `Bool` / `Utf8` / `Datetime` columns unchanged; `Abs` / `Diff` require numeric
    /// columns; `Clip` validates the interval and clippable dtypes upfront.
    #[doc(hidden)]
    pub fn unary_funded(&self, op: UnaryOp, budget: &MemoryBudget) -> Result<DataFrame> {
        match op {
            UnaryOp::Abs => {
                for col in &self.columns {
                    col.require_numeric()?;
                }
                self.apply_columns_with_floor_fn(
                    "absolute frame bytes",
                    budget,
                    |_, col| {
                        if col.dtype() == DType::Bool {
                            0
                        } else {
                            (col.len() as u128)
                                .saturating_mul(col.dtype().fixed_byte_width() as u128)
                        }
                    },
                    |_, col, b| col.unary_funded(op, b),
                )
            }
            UnaryOp::Neg => {
                for col in &self.columns {
                    if !col.dtype().is_numeric() {
                        return Err(VolasError::DType(format!(
                            "cannot negate a {} column",
                            col.dtype()
                        )));
                    }
                }
                self.apply_columns_with_floor_fn(
                    "negated frame bytes",
                    budget,
                    |_, col| {
                        (col.len() as u128).saturating_mul(col.dtype().fixed_byte_width() as u128)
                    },
                    |_, col, b| col.unary_funded(op, b),
                )
            }
            UnaryOp::Not => {
                for col in &self.columns {
                    if !matches!(col.dtype(), DType::Bool | DType::I32 | DType::I64) {
                        return Err(crate::bitwise_dtype_error());
                    }
                }
                self.apply_columns_with_floor_fn(
                    "inverted frame bytes",
                    budget,
                    |_, col| {
                        (col.len() as u128).saturating_mul(col.dtype().fixed_byte_width() as u128)
                    },
                    |_, col, b| col.unary_funded(op, b),
                )
            }
            UnaryOp::Round { .. } => self.apply_columns_with_floor_fn(
                "rounded frame bytes",
                budget,
                |_, col| {
                    if col.dtype().is_numeric() {
                        (col.len() as u128).saturating_mul(col.dtype().fixed_byte_width() as u128)
                    } else {
                        0
                    }
                },
                |_, col, b| {
                    if col.dtype().is_numeric() {
                        col.unary_funded(op, b)
                    } else {
                        Ok(col.clone())
                    }
                },
            ),
            UnaryOp::Clip { lower, upper } => {
                ClipBound::validate_interval(lower, upper)?;
                let lower_clean = lower.filter(|b| !b.is_nan());
                let upper_clean = upper.filter(|b| !b.is_nan());
                for col in &self.columns {
                    if ClipBound::output_dtype(col.dtype(), lower_clean, upper_clean).is_none() {
                        return Err(VolasError::DType(format!(
                            "cannot clip a {} column",
                            col.dtype()
                        )));
                    }
                }
                self.apply_columns_with_floor_fn(
                    "clipped frame bytes",
                    budget,
                    |_, col| {
                        let out_dtype =
                            ClipBound::output_dtype(col.dtype(), lower_clean, upper_clean)
                                .expect("validated clippable dtype above");
                        (col.len() as u128).saturating_mul(out_dtype.fixed_byte_width() as u128)
                    },
                    |_, col, b| col.unary_funded(op, b),
                )
            }
            UnaryOp::Diff { .. } => {
                for col in &self.columns {
                    col.require_numeric()?;
                }
                self.apply_columns_with_floor_fn(
                    "differenced frame bytes",
                    budget,
                    |_, col| {
                        (col.len() as u128).saturating_mul(col.dtype().fixed_byte_width() as u128)
                    },
                    |_, col, b| col.unary_funded(op, b),
                )
            }
            UnaryOp::Shift { n } => self.apply_columns_with_floor_fn(
                "shifted frame bytes",
                budget,
                |_, col| col.shift_output_floor_bytes(n),
                |_, col, b| col.unary_funded(op, b),
            ),
            UnaryOp::Rank { .. } => self.apply_columns_with_floor_fn(
                "ranked frame bytes",
                budget,
                |_, col| (col.len() as u128).saturating_mul(8),
                |_, col, b| col.unary_funded(op, b),
            ),
            UnaryOp::NaMask { .. } => self.apply_columns_with_floor_fn(
                "missing-mask frame bytes",
                budget,
                |_, col| col.len() as u128,
                |_, col, b| col.unary_funded(op, b),
            ),
            UnaryOp::FillDir { forward } => self.fill_dir_funded(forward, budget),
            UnaryOp::CumSum => {
                self.cumulatively_reduce_funded(Reduction::Sum, ReductionOptions::default(), budget)
            }
            UnaryOp::CumProd => self.cumulatively_reduce_funded(
                Reduction::Prod,
                ReductionOptions::default(),
                budget,
            ),
            UnaryOp::CumMax => {
                self.cumulatively_reduce_funded(Reduction::Max, ReductionOptions::default(), budget)
            }
            UnaryOp::CumMin => {
                self.cumulatively_reduce_funded(Reduction::Min, ReductionOptions::default(), budget)
            }
        }
    }

    /// Directional fill (`forward` = `ffill`, else `bfill`) across every column with
    /// two-stage M16 preflight (O(1) metadata probe before any `Utf8` scan) on `budget`.
    #[doc(hidden)]
    pub fn fill_dir_funded(&self, forward: bool, budget: &MemoryBudget) -> Result<DataFrame> {
        const ROLE: &str = "filled frame bytes";
        let op = UnaryOp::FillDir { forward };
        let mut has_missing_str = false;
        let meta_floor = self.columns.iter().fold(0u128, |acc, col| {
            if !col.has_missing() {
                return acc;
            }
            let bytes = match col.view() {
                ColumnView::Str(sb, _) => {
                    has_missing_str = true;
                    sb.storage_bytes()
                }
                _ => (col.len() as u128).saturating_mul(col.dtype().fixed_byte_width() as u128),
            };
            acc.saturating_add(bytes)
        });
        if !has_missing_str {
            return self.apply_columns_with_floor_fn(
                ROLE,
                budget,
                |_, col| {
                    if !col.has_missing() {
                        0
                    } else {
                        (col.len() as u128).saturating_mul(col.dtype().fixed_byte_width() as u128)
                    }
                },
                |_, col, b| col.unary_funded(op, b),
            );
        }
        let meta_probe = budget.try_reserve(meta_floor, ROLE)?;
        drop(meta_probe);

        let mut floors_res = budget.try_reserve(0, ROLE)?;
        let mut floors = try_alloc_exact_vec::<u128>(self.width(), &mut floors_res, ROLE)?;
        let mut cache = IdentityCache::<ColumnIdentity, u128>::new();
        for col in &self.columns {
            let floor = if !col.has_missing() {
                0
            } else if col.dtype() == DType::Utf8 {
                cache.get_or_insert(col.storage_identity(), || {
                    col.fill_dir_output_bytes(forward)
                })
            } else {
                (col.len() as u128).saturating_mul(col.dtype().fixed_byte_width() as u128)
            };
            floors.push(floor);
        }
        let out = self.apply_columns_with_floor_fn(
            ROLE,
            budget,
            |pos, _| floors[pos],
            |_, col, b| col.unary_funded(op, b),
        );
        drop(floors);
        drop(floors_res);
        out
    }

    /// Cumulative reduction (`Sum` / `Prod` / `Min` / `Max`) across every column with
    /// authoritative dtype promotion and two-stage M16 preflight on `budget`.
    #[doc(hidden)]
    pub fn cumulatively_reduce_funded(
        &self,
        operation: Reduction,
        options: ReductionOptions,
        budget: &MemoryBudget,
    ) -> Result<DataFrame> {
        const ROLE: &str = "cumulative frame values";
        if !matches!(
            operation,
            Reduction::Sum | Reduction::Prod | Reduction::Min | Reduction::Max
        ) {
            return Err(VolasError::Value("operation has no cumulative reduction".into()));
        }
        let is_extreme = matches!(operation, Reduction::Min | Reduction::Max);
        let mut has_utf8 = false;
        for col in &self.columns {
            if is_extreme && matches!(col.dtype(), DType::Utf8 | DType::Datetime) {
                has_utf8 |= col.dtype() == DType::Utf8;
            } else {
                col.require_numeric()?;
            }
        }
        let fixed_floor = |col: &Column| -> u128 {
            let rows = col.len() as u128;
            if rows == 0 {
                return 0;
            }
            let out_dtype = match (col.dtype(), operation) {
                (DType::Bool, Reduction::Sum | Reduction::Prod) => DType::I64,
                (dtype, _) => dtype,
            };
            rows.saturating_mul(out_dtype.fixed_byte_width() as u128)
        };
        if !has_utf8 {
            return self.apply_columns_with_floor_fn(
                ROLE,
                budget,
                |_, col| fixed_floor(col),
                |_, col, b| col.cumulatively_reduce_funded(operation, options, b),
            );
        }
        let meta_floor = self.columns.iter().fold(0u128, |acc, col| {
            let bytes = if col.dtype() == DType::Utf8 {
                (col.len() as u128).saturating_add(1).saturating_mul(8)
            } else {
                fixed_floor(col)
            };
            acc.saturating_add(bytes)
        });
        let meta_probe = budget.try_reserve(meta_floor, ROLE)?;
        drop(meta_probe);

        let mut floors_res = budget.try_reserve(0, ROLE)?;
        let mut floors = try_alloc_exact_vec::<u128>(self.width(), &mut floors_res, ROLE)?;
        let mut cache = IdentityCache::<ColumnIdentity, u128>::new();
        for col in &self.columns {
            let col_bytes = if col.dtype() == DType::Utf8 {
                cache.get_or_insert(col.storage_identity(), || {
                    col.cumulative_reduce_output_bytes(operation, options)
                })
            } else {
                fixed_floor(col)
            };
            floors.push(col_bytes);
        }
        let out = self.apply_columns_with_floor_fn(
            ROLE,
            budget,
            |pos, _| floors[pos],
            |_, col, b| col.cumulatively_reduce_funded(operation, options, b),
        );
        drop(floors);
        drop(floors_res);
        out
    }

    /// Identify valid IEEE `NaN` cells across every column on `budget`.
    #[doc(hidden)]
    pub fn isnan_funded(&self, budget: &MemoryBudget) -> Result<DataFrame> {
        self.apply_columns_with_floor_fn(
            "classified frame bytes",
            budget,
            |_, col| col.len() as u128,
            |_, col, b| col.isnan_funded(b),
        )
    }

    /// Identify valid finite cells across every column on `budget`.
    #[doc(hidden)]
    pub fn isfinite_funded(&self, budget: &MemoryBudget) -> Result<DataFrame> {
        self.apply_columns_with_floor_fn(
            "classified frame bytes",
            budget,
            |_, col| col.len() as u128,
            |_, col, b| col.isfinite_funded(b),
        )
    }

    /// Fill missing cells across every column with `replacement(col.dtype())` up to
    /// `limit` per column, preflighting the exact aggregate output floor on `budget`.
    #[doc(hidden)]
    pub fn fillna_funded<'a>(
        &self,
        limit: Option<usize>,
        replacement: impl Fn(DType) -> Replacement<'a>,
        budget: &MemoryBudget,
    ) -> Result<DataFrame> {
        const ROLE: &str = "filled frame bytes";
        if limit == Some(0) || !self.columns.iter().any(Column::has_missing) {
            return self.try_clone_funded(budget);
        }
        let keep = Keep::ValidOrBeyondLimit { limit };
        let mut floors_res = budget.try_reserve(0, ROLE)?;
        let mut floors = try_alloc_exact_vec::<u128>(self.width(), &mut floors_res, ROLE)?;
        let mut cache = IdentityCache::<ColumnIdentity, u128>::new();
        for col in &self.columns {
            let floor = if !col.has_missing() {
                0
            } else {
                cache.get_or_try_insert(col.storage_identity(), || {
                    Ok(Selection::new(col, keep, replacement(col.dtype()))?.peak_bytes())
                })?
            };
            floors.push(floor);
        }
        let out = self.apply_columns_on_res_with_floors(ROLE, &floors, budget, |_, col, res| {
            if col.has_missing() {
                Selection::new(col, keep, replacement(col.dtype()))?.execute_on_res(res)
            } else {
                Ok(col.clone())
            }
        });
        drop(floors);
        drop(floors_res);
        out
    }

    /// Replace valid IEEE `NaN` cells across every float column with
    /// `replacement(col.dtype())`, preflighting the exact aggregate output floor on `budget`.
    #[doc(hidden)]
    pub fn fill_nan_funded<'a>(
        &self,
        replacement: impl Fn(DType) -> Replacement<'a>,
        budget: &MemoryBudget,
    ) -> Result<DataFrame> {
        const ROLE: &str = "fill NaN values";
        let mut floors_res = budget.try_reserve(0, ROLE)?;
        let mut floors = try_alloc_exact_vec::<u128>(self.width(), &mut floors_res, ROLE)?;
        let mut cache = IdentityCache::<ColumnIdentity, u128>::new();
        for col in &self.columns {
            let floor = if col.nan_count() == 0 {
                0
            } else {
                cache.get_or_try_insert(col.storage_identity(), || {
                    Ok(Selection::new_replace_nan(col, replacement(col.dtype()))?.peak_bytes())
                })?
            };
            floors.push(floor);
        }
        let out = self.apply_columns_on_res_with_floors(ROLE, &floors, budget, |_, col, res| {
            if col.nan_count() == 0 {
                Ok(col.clone())
            } else {
                Selection::new_replace_nan(col, replacement(col.dtype()))?.execute_on_res(res)
            }
        });
        drop(floors);
        drop(floors_res);
        out
    }

    /// Validate `cond` for `where` / `mask` and return the unique column dtypes (in
    /// column order) where at least one known condition cell selects the replacement.
    #[doc(hidden)]
    pub fn where_needed_dtypes(
        &self,
        cond: &DataFrame,
        keep_on_true: bool,
    ) -> Result<([DType; DType::ALL.len()], usize)> {
        validate_where_condition(self, cond)?;
        let mut needed_dtypes = [DType::F64; DType::ALL.len()];
        let mut needed_len = 0usize;
        let mut need_cache = IdentityCache::<ColumnIdentity, bool>::new();
        for (col, condition) in self.columns.iter().zip(cond.columns()) {
            let needed = need_cache.get_or_insert(condition.storage_identity(), || {
                condition.needs_replacement(keep_on_true)
            });
            if needed {
                push_unique_dtype(&mut needed_dtypes, &mut needed_len, col.dtype());
            }
        }
        Ok((needed_dtypes, needed_len))
    }

    /// Apply table-wide `where` (`keep_on_true = true`) / `mask` (`keep_on_true = false`)
    /// against boolean condition frame `cond` with `replacement(col.dtype())` and upfront
    /// exact aggregate floor preflight on `budget`.
    #[doc(hidden)]
    pub fn where_mask_funded<'a>(
        &self,
        cond: &DataFrame,
        keep_on_true: bool,
        replacement: impl Fn(DType) -> Replacement<'a>,
        budget: &MemoryBudget,
    ) -> Result<DataFrame> {
        validate_where_condition(self, cond)?;
        const ROLE: &str = "masked frame bytes";
        let conditions = cond.columns();
        let mut floors_res = budget.try_reserve(0, ROLE)?;
        let mut floors = try_alloc_exact_vec::<u128>(self.width(), &mut floors_res, ROLE)?;
        let mut cache = IdentityCache::<(ColumnIdentity, ColumnIdentity), u128>::new();
        let mut need_cache = IdentityCache::<ColumnIdentity, bool>::new();
        for (pos, col) in self.columns.iter().enumerate() {
            let condition = &conditions[pos];
            let pair = (col.storage_identity(), condition.storage_identity());
            let floor = cache.get_or_try_insert(pair, || {
                let keep = Keep::Condition {
                    values: condition,
                    keep_on_true,
                };
                let repl = if need_cache.get_or_insert(condition.storage_identity(), || {
                    condition.needs_replacement(keep_on_true)
                }) {
                    replacement(col.dtype())
                } else {
                    Replacement::Missing
                };
                Ok(Selection::new(col, keep, repl)?.peak_bytes())
            })?;
            floors.push(floor);
        }
        let out = self.apply_columns_on_res_with_floors(ROLE, &floors, budget, |pos, col, res| {
            let condition = &conditions[pos];
            let keep = Keep::Condition {
                values: condition,
                keep_on_true,
            };
            let repl = if need_cache.get_or_insert(condition.storage_identity(), || {
                condition.needs_replacement(keep_on_true)
            }) {
                replacement(col.dtype())
            } else {
                Replacement::Missing
            };
            Selection::new(col, keep, repl)?.execute_on_res(res)
        });
        drop(floors);
        drop(floors_res);
        out
    }

    /// Return the unique column dtypes (in column order) that contain at least one cell
    /// matching the corresponding target cell in `olds` under [`Column::replacement_key`].
    #[doc(hidden)]
    pub fn replacement_matched_dtypes(
        &self,
        olds: &[Option<Column>],
    ) -> Result<([DType; DType::ALL.len()], usize)> {
        if olds.len() != self.width() {
            return Err(VolasError::Shape(format!(
                "replace target count {} != frame width {}",
                olds.len(),
                self.width()
            )));
        }
        let mut matched_dtypes = [DType::F64; DType::ALL.len()];
        let mut matched_len = 0usize;
        for (col, old) in self.columns.iter().zip(olds) {
            if old.as_ref().is_some_and(|cell| col.has_replacement_match(cell)) {
                push_unique_dtype(&mut matched_dtypes, &mut matched_len, col.dtype());
            }
        }
        Ok((matched_dtypes, matched_len))
    }

    /// Execute a multi-column scalar replacement funded on `budget` with upfront
    /// aggregate output byte floor preflight.
    ///
    /// `olds` supplies one optional 1-row target cell per column (`None` skips that
    /// column). `written_by_dtype` supplies the 1-row replacement cell for every column
    /// dtype matched by [`Self::replacement_matched_dtypes`].
    #[doc(hidden)]
    pub fn replace_cells_funded<'a>(
        &'a self,
        olds: &'a [Option<Column>],
        written_by_dtype: &[Option<Column>; DType::ALL.len()],
        budget: &MemoryBudget,
    ) -> Result<DataFrame> {
        if olds.len() != self.width() {
            return Err(VolasError::Shape(format!(
                "replace target count {} != frame width {}",
                olds.len(),
                self.width()
            )));
        }
        const PLAN_ROLE: &str = "replace column plans";
        const OUT_ROLE: &str = "replacement values";
        let mut plans_res = budget.try_reserve(0, PLAN_ROLE)?;
        let mut plans = try_alloc_exact_vec(self.width(), &mut plans_res, PLAN_ROLE)?;
        let mut floors_res = budget.try_reserve(0, PLAN_ROLE)?;
        let mut floors = try_alloc_exact_vec::<u128>(self.width(), &mut floors_res, PLAN_ROLE)?;
        let mut floor_cache = IdentityCache::<ColumnIdentity, u128>::new();
        for (col, old) in self.columns.iter().zip(olds) {
            let key = old
                .as_ref()
                .and_then(|cell| (!cell.is_empty()).then(|| cell.replacement_key(0)));
            let mut matched_any = false;
            let plan = col.plan_replace(
                move |i| key.as_ref().is_some_and(|k| col.replacement_key(i) == *k),
                || {
                    matched_any = true;
                    written_by_dtype[col.dtype() as usize]
                        .clone()
                        .ok_or_else(|| {
                            VolasError::Value(format!(
                                "replace: missing replacement cell for matched {} column",
                                col.dtype()
                            ))
                        })
                },
            )??;
            let col_floor = if !matched_any {
                0
            } else {
                floor_cache.get_or_insert(col.storage_identity(), || plan.output_bytes())
            };
            floors.push(col_floor);
            plans.push(plan);
        }
        let total_floor = floors.iter().copied().fold(0u128, u128::saturating_add);
        let mut preflight = budget.try_reserve(total_floor, OUT_ROLE)?;
        let mut cols_res = budget.try_reserve(0, OUT_ROLE)?;
        let mut cols = try_alloc_exact_vec::<Column>(self.width(), &mut cols_res, OUT_ROLE)?;
        for (pos, plan) in plans.into_iter().enumerate() {
            preflight.shrink(floors[pos].min(u64::MAX as u128) as u64);
            cols.push(plan.run_funded(budget)?);
        }
        drop(preflight);
        drop(floors);
        drop(floors_res);
        drop(plans_res);
        let cols_hold = carve_vec_hold(&cols, &mut cols_res, OUT_ROLE)?;
        drop(cols_res);
        self.same_schema_funded(cols, cols_hold, self.index.clone(), budget)
    }
}
