use crate::{BufferKind, Column, DType, MemoryBudget, NanPolicy, Result, Scalar, VolasError};
use volas_numeric::{exact::SliceSum, moments, SpillBudget};

use super::{compare_numeric, plan::fixed_maybe_masked, ColumnOp, UnaryOp};

/// Options governing missing-value skipping, minimum observation count, and NaN handling in reductions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReductionOptions {
    /// Whether missing (`NA`) cells are skipped (`true`) or propagate missingness (`false`).
    pub skipna: bool,
    /// Minimum number of participating valid observations required to emit a non-missing result.
    pub min_count: usize,
    /// Policy applied to valid floating-point `NaN` cells.
    pub nan_policy: NanPolicy,
}

impl Default for ReductionOptions {
    fn default() -> Self {
        Self { skipna: true, min_count: 1, nan_policy: NanPolicy::Propagate }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Reduction {
    Sum,
    Prod,
    Mean,
    Min,
    Max,
    Var { ddof: usize },
    Std { ddof: usize },
    Sem { ddof: usize },
    Skew,
    Kurt,
    Median,
    Quantile { q: f64, interpolation: QuantileInterpolation },
    Corr,
    Cov { ddof: usize },
}

impl Reduction {
    /// Minimum number of observations required by the reduction's definition.
    pub fn minimum_observations(self) -> usize {
        match self {
            Reduction::Sum | Reduction::Prod => 0,
            Reduction::Var { ddof } | Reduction::Std { ddof } | Reduction::Sem { ddof }
            | Reduction::Cov { ddof } => ddof.saturating_add(1),
            Reduction::Corr => 2,
            Reduction::Skew => 3,
            Reduction::Kurt => 4,
            _ => 1,
        }
    }
}

/// Three-valued Kleene boolean reduction (`Any` / `All`), honoring only `skipna`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoolReduction {
    /// Three-valued Kleene OR reduction.
    Any,
    /// Three-valued Kleene AND reduction.
    All,
}

/// Validate a quantile parameter `q` in `[0.0, 1.0]`.
#[inline]
pub fn validate_quantile(q: f64) -> Result<()> {
    if !(0.0..=1.0).contains(&q) {
        return Err(VolasError::Value("q must be in [0, 1]".into()));
    }
    Ok(())
}

fn kleene_truth(values: impl IntoIterator<Item = Option<bool>>, want_any: bool, skipna: bool) -> Scalar {
    let mut unknown = false;
    for value in values {
        match value {
            Some(v) if v == want_any => return Scalar::Bool(v),
            None => unknown = true,
            _ => {}
        }
    }
    if skipna || !unknown {
        Scalar::Bool(!want_any)
    } else {
        Scalar::NA(DType::Bool)
    }
}

/// Interpolation method used when a requested quantile falls between two order statistics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QuantileInterpolation {
    /// Linear interpolation `i + (j - i) * fraction`.
    Linear,
    /// Lower order statistic `i`.
    Lower,
    /// Higher order statistic `j`.
    Higher,
    /// Midpoint `(i + j) / 2`.
    Midpoint,
    /// Nearest order statistic (ties round to the even index).
    Nearest,
}

impl Column {
    /// Apply three-valued Kleene `Any` / `All` reduction over this column's truth values.
    #[doc(hidden)]
    pub fn reduce_bool(&self, operation: BoolReduction, skipna: bool) -> Scalar {
        let want_any = matches!(operation, BoolReduction::Any);
        kleene_truth((0..self.len()).map(|row| self.truth_at(row)), want_any, skipna)
    }

    /// Reduce this column to its minimum or maximum cell (as a 1-row column)
    /// across all orderable dtypes (numeric, bool, datetime, and string).
    #[doc(hidden)]
    pub fn reduce_extreme(
        &self,
        want_max: bool,
        options: ReductionOptions,
        budget: &mut MemoryBudget,
    ) -> Result<Column> {
        if matches!(self.dtype(), DType::Utf8 | DType::Datetime) {
            let selected = self.arg_extreme_with_options(want_max, options)?;
            let kind = match selected {
                Some(row) => self.slice_buffer_kind(row, row + 1, 0),
                None => Self::na_buffer_kind(self.dtype(), 1),
            };
            let (plan, slot) = crate::MaterializationPlan::single("extreme column value", 1, kind);
            let mut scope = budget.scope();
            let mut admitted = plan.admit(&mut scope)?;
            let value = match selected {
                Some(row) => self.slice_admitted(row, row + 1, &mut admitted, slot)?,
                None => Self::na_of_admitted(self.dtype(), 1, &mut admitted, slot)?,
            };
            admitted.finish();
            scope.commit();
            return Ok(value);
        }
        let op = if want_max { Reduction::Max } else { Reduction::Min };
        let value = self.reduce(op, None, options, budget)?;
        Column::from_scalars_in_budget(&[(value.dtype(), value)], budget)
    }

    #[doc(hidden)]
    pub fn reduce(
        &self,
        operation: Reduction,
        other: Option<&Column>,
        options: ReductionOptions,
        budget: &mut MemoryBudget,
    ) -> Result<Scalar> {
        self.require_numeric()?;
        let paired = matches!(operation, Reduction::Corr | Reduction::Cov { .. });
        if paired != other.is_some() {
            return Err(VolasError::Shape("incorrect number of reduction operands".into()));
        }
        if let Some(other) = other {
            other.require_numeric()?;
            self.require_same_len(other)?;
        }
        check_operation(operation)?;
        let dtype = result_dtype(self.dtype(), operation);
        // A NaN can short-circuit the reduction or change the number of
        // participating pairs. Use only participation proven before the scan.
        let no_nan_shortcut = |column: &Column| {
            options.nan_policy == NanPolicy::Raise || column.known_has_nan() == Some(false)
        };
        if no_nan_shortcut(self) && other.is_none_or(no_nan_shortcut) {
            let count = self.len() - self.null_count();
            let count = count.saturating_sub(other.map_or(0, Column::null_count));
            let lower = Participation { count, na: self.has_missing() || other.is_some_and(Column::has_missing), ..Participation::default() };
            if lower.special(dtype, operation, options)?.is_none() {
                if paired {
                    budget.check_transient(count, reduction_values_bytes(count), "paired reduction values")?;
                } else if matches!(operation, Reduction::Sum) {
                    budget.check_transient(1, sum_workspace(self.dtype(), operation), "exact reduction accumulator")?;
                } else if !matches!(operation, Reduction::Prod | Reduction::Min | Reduction::Max) {
                    budget.check_transient(count, reduction_values_bytes(count), "reduction values")?;
                }
            }
        }
        let mut participation = Participation::default();
        let policy = observed_nan_policy(options.nan_policy);
        for row in 0..self.len() {
            participation.add(classify_row(self, other, row, policy)?);
        }
        if let Some(other) = other {
            if let Some(result) = participation.special(dtype, operation, options)? {
                // A missing statistic still requires its participating integers to
                // be valid inputs to float64 arithmetic.
                if matches!(result, Scalar::NA(_))
                    && dtype == DType::F64
                    && (self.dtype() == DType::I64 || other.dtype() == DType::I64)
                {
                    for row in 0..self.len() {
                        if matches!(classify_row(self, Some(other), row, policy)?, Row::Value | Row::Infinite) {
                            as_f64(self.numeric_scalar_at(row)?)?;
                            as_f64(other.numeric_scalar_at(row)?)?;
                        }
                    }
                }
                return Ok(result);
            }
            let count = participation.count;
            return budget.transient(|scope| {
                scope.charge_persistent(count, reduction_values_bytes(count), "paired reduction values")?;
                let mut left = crate::reserve_rows(count, "paired reduction values")?;
                let mut right = crate::reserve_rows(count, "paired reduction values")?;
                for row in 0..self.len() {
                    if matches!(classify_row(self, Some(other), row, policy)?, Row::Value | Row::Infinite) {
                        left.push(as_f64(self.numeric_scalar_at(row)?)?);
                        right.push(as_f64(other.numeric_scalar_at(row)?)?);
                    }
                }
                let spill = SpillBudget::new(scope.remaining());
                let spill_err = |_| scope.spill_over_budget(count, "paired reduction spill");
                let value = match operation {
                    // An infinite observation participates. Centering its coordinate produces
                    // NaN, whether its mean is infinite or already NaN from opposite signs.
                    _ if participation.infinity => f64::NAN,
                    Reduction::Corr => moments::try_corr(&left, &right, &spill).map_err(spill_err)?,
                    Reduction::Cov { ddof } => moments::try_cov(&left, &right, ddof, &spill).map_err(spill_err)?,
                    _ => unreachable!(),
                };
                Ok(Scalar::F64(value))
            });
        }

        finish_unpaired_reduction(
            self.dtype(),
            operation,
            options,
            participation,
            (0..self.len()).map(|row| self.numeric_scalar_at(row)),
            budget,
        )
    }

    /// Position of the first minimum or maximum among participating rows.
    /// An empty reduction or a propagated NaN has no extreme position.
    #[doc(hidden)]
    pub fn arg_extreme_with_options(
        &self,
        want_max: bool,
        options: ReductionOptions,
    ) -> Result<Option<usize>> {
        let operation = if want_max { Reduction::Max } else { Reduction::Min };
        let mut participation = Participation::default();
        let mut best = None;
        for row in 0..self.len() {
            let class = classify_row(self, None, row, observed_nan_policy(options.nan_policy))?;
            participation.add(class);
            if matches!(class, Row::Value | Row::Infinite) {
                self.update_extreme(&mut best, row, want_max);
            }
        }
        if participation.special(self.dtype(), operation, options)?.is_some() {
            Ok(None)
        } else {
            Ok(best)
        }
    }

    #[doc(hidden)]
    pub fn cumulatively_reduce(
        &self,
        operation: Reduction,
        options: ReductionOptions,
        budget: &mut MemoryBudget,
    ) -> Result<Column> {
        if matches!(self.dtype(), DType::Utf8 | DType::Datetime)
            && matches!(operation, Reduction::Min | Reduction::Max)
        {
            return self.cumulative_extreme_in_budget(operation == Reduction::Max, options, budget);
        }
        self.require_numeric()?;
        if !matches!(operation, Reduction::Sum | Reduction::Prod | Reduction::Min | Reduction::Max) {
            return Err(VolasError::Value("operation has no cumulative reduction".into()));
        }
        let dtype = match (self.dtype(), operation) {
            (DType::Bool, Reduction::Sum | Reduction::Prod) => DType::I64,
            (dtype, _) => dtype,
        };
        let rows = self.len();
        if rows == 0 {
            return Column::na_of(dtype, 0);
        }
        let scratch = if operation == Reduction::Sum { crate::stats::sum_scratch_bytes(dtype, rows) } else { 0 };
        const ROLE: &str = "cumulative reduction values";
        let known_mask = self.cumulative_known_mask(options);
        budget.check_transient(rows, fixed_maybe_masked(dtype, rows, known_mask).bytes() + scratch, ROLE)?;

        if options.nan_policy == NanPolicy::Raise && dtype.is_float() && self.known_has_nan() != Some(false) {
            for row in 0..rows {
                classify_row(self, None, row, NanPolicy::Raise)?;
            }
        }
        let masked = self.cumulative_mask(options);
        let kind = fixed_maybe_masked(dtype, rows, masked);
        let mut scope = budget.scope();
        let mut sum = SliceSum::default();
        let mut fold = FoldAccumulator::temporary(self.dtype(), operation, options, &mut sum)?;
        fold.dtype = dtype;
        let (mut plan, slot) = crate::MaterializationPlan::single(ROLE, rows, kind);
        let scratch_slot = plan.push(
            BufferKind::Overhead { bytes: scratch },
            crate::SharingMode::Owned,
            crate::Lifetime::Transient { stage: 0 },
        );
        let mut admitted = plan.admit(&mut scope)?;
        admitted.claim_external(scratch_slot, scratch);
        let mut mask = if masked { Some(admitted.alloc_validity_builder(slot, rows)?) } else { None };
        macro_rules! build {
            ($ty:ty, $variant:ident, $new:ident, $convert:expr) => {{
                let mut values = admitted.alloc_vec::<$ty>(slot, rows)?;
                for row in 0..rows {
                    let value = self.numeric_scalar_at(row)?;
                    let class = classify(value, options.nan_policy)?;
                    fold.push(value, &mut scope)?;
                    let result = if matches!(class, Row::NA | Row::Omitted) {
                        Scalar::NA(dtype)
                    } else {
                        fold.finish_in_budget(&scope)?
                    };
                    if let Some(mask) = &mut mask {
                        mask.extend([!matches!(result, Scalar::NA(_))]);
                    }
                    values.push(match result {
                        Scalar::$variant(value) => ($convert)(value),
                        Scalar::NA(_) => <$ty>::default(),
                        _ => unreachable!("cumulative result dtype"),
                    });
                }
                Column::$new(values, mask.take().map_or_else(crate::Validity::dense, |mask| mask.finish()))?
            }};
        }
        let out = match dtype {
            DType::F32 => build!(f32, F32, f32_with, std::convert::identity),
            DType::F64 => build!(f64, F64, f64_with, std::convert::identity),
            DType::I32 => build!(i32, I32, i32_with, std::convert::identity),
            DType::I64 => build!(i64, I64, i64_with, std::convert::identity),
            DType::Bool => build!(bool, Bool, bool_with, std::convert::identity),
            _ => unreachable!("numeric input checked above"),
        };
        admitted.finish();
        scope.commit();
        Ok(out)
    }

    pub(super) fn cumulative_unary_in_budget(&self, op: UnaryOp, budget: &mut MemoryBudget) -> Result<Column> {
        let (reduction, dense): (_, fn(&Self) -> Result<Self>) = match op {
            UnaryOp::CumSum => (Reduction::Sum, Self::cumsum_kernel),
            UnaryOp::CumProd => (Reduction::Prod, Self::cumprod_kernel),
            UnaryOp::CumMin => (Reduction::Min, Self::cummin_kernel),
            UnaryOp::CumMax => (Reduction::Max, Self::cummax_kernel),
            _ => unreachable!("cumulative operation"),
        };
        match self.dtype() {
            DType::Utf8 | DType::Datetime if matches!(reduction, Reduction::Min | Reduction::Max) => {
                return self.cumulatively_reduce(reduction, Default::default(), budget);
            }
            dtype if (dtype.is_numeric() || dtype == DType::Bool) && self.has_missing() => {
                return self.cumulatively_reduce(reduction, Default::default(), budget);
            }
            dtype if dtype.is_float() => {
                let operation = ColumnOp::Unary(op);
                let plan = super::ColumnOpPlan::for_columns(std::slice::from_ref(self), operation, operation.role());
                budget.check_transient(self.len(), plan.peak_bytes(), operation.role())?;
                if self.has_nan() {
                    return self.cumulatively_reduce(reduction, Default::default(), budget);
                }
                return self.admitted_plan(plan, budget, dense);
            }
            _ => {}
        }
        self.admitted(ColumnOp::Unary(op), budget, dense)
    }

    pub(super) fn cumulative_extreme_in_budget(
        &self,
        want_max: bool,
        options: ReductionOptions,
        budget: &mut MemoryBudget,
    ) -> Result<Column> {
        const ROLE: &str = "cumulative extreme values";
        let rows = self.len();
        let lower = self.cumulative_extreme_lower_kind(options);
        budget.check_transient(rows, lower.bytes(), ROLE)?;
        let positions = self.cumulative_extreme_positions(want_max, options);
        let kind = self.cum_extreme_buffer_kind(want_max, options);
        let (plan, slot) = crate::MaterializationPlan::single(ROLE, rows, kind);
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope)?;
        let out = self.optional_gather_admitted(positions, kind, &mut admitted, slot)?;
        admitted.finish();
        scope.commit();
        Ok(out)
    }

    fn cumulative_known_mask(&self, options: ReductionOptions) -> bool {
        self.has_missing() || (!self.is_empty() && options.min_count > 1)
            || (options.nan_policy == NanPolicy::Omit && self.known_has_nan() == Some(true))
    }

    fn cumulative_mask(&self, options: ReductionOptions) -> bool {
        self.cumulative_known_mask(options) || (options.nan_policy == NanPolicy::Omit && self.has_nan())
    }

    pub(super) fn cumulative_extreme_lower_kind(&self, options: ReductionOptions) -> BufferKind {
        super::selection::storage(self.dtype(), self.len(), self.cumulative_known_mask(options), 0)
    }

    /// Output storage for a cumulative min/max under the execution's participation rules.
    pub(super) fn cum_extreme_buffer_kind(&self, want_max: bool, options: ReductionOptions) -> BufferKind {
        if self.dtype() == DType::Utf8 {
            return self.optional_gather_kind(self.cumulative_extreme_positions(want_max, options));
        }
        fixed_maybe_masked(self.dtype(), self.len(), self.cumulative_mask(options))
    }

    fn cumulative_extreme_positions(
        &self,
        want_max: bool,
        options: ReductionOptions,
    ) -> impl ExactSizeIterator<Item = Option<usize>> + Clone + '_ {
        let operation = if want_max { Reduction::Max } else { Reduction::Min };
        let mut participation = Participation::default();
        let mut best = None;
        (0..self.len()).map(move |row| {
            let present = self.is_valid_in_bounds(row);
            participation.add(if present { Row::Value } else { Row::NA });
            if present {
                self.update_extreme(&mut best, row, want_max);
                if participation.special(self.dtype(), operation, options).expect("non-numeric extrema have no NaN").is_none() {
                    return best;
                }
            }
            None
        })
    }
}

fn reduction_values_bytes(count: usize) -> u128 {
    count as u128 * 2 * size_of::<f64>() as u128
}

mod participation;
pub(super) use participation::{classify, Row};
use participation::{classify_row, observed_nan_policy, Participation};

fn check_operation(operation: Reduction) -> Result<()> {
    if let Reduction::Quantile { q, .. } = operation {
        validate_quantile(q)?;
    }
    Ok(())
}

fn result_dtype(source: DType, operation: Reduction) -> DType {
    match operation {
        Reduction::Sum | Reduction::Prod if matches!(source, DType::I32 | DType::Bool) => {
            DType::I64
        }
        Reduction::Sum | Reduction::Prod | Reduction::Min | Reduction::Max => source,
        Reduction::Corr | Reduction::Cov { .. } => DType::F64,
        _ if source == DType::F32 => DType::F32,
        _ => DType::F64,
    }
}

fn as_f64(value: Scalar) -> Result<f64> {
    Ok(match value {
        Scalar::F64(x) => x,
        Scalar::F32(x) => f64::from(x),
        Scalar::I32(x) => f64::from(x),
        Scalar::Bool(x) => f64::from(u8::from(x)),
        Scalar::I64(x) if crate::numeric::in_f64_domain(x) => x as f64,
        Scalar::I64(x) => return Err(crate::numeric::outside_f64_domain(x, "reduction")),
        Scalar::NA(_) => unreachable!("a participating numeric value"),
    })
}

/// Apply three-valued Kleene `Any` / `All` reduction over scalar truth values.
pub fn reduce_bool_scalars(values: &[Scalar], operation: BoolReduction, skipna: bool) -> Scalar {
    let want_any = matches!(operation, BoolReduction::Any);
    kleene_truth(values.iter().map(Scalar::truth), want_any, skipna)
}

/// Reduce heterogeneous numeric values using the participating inputs' common dtype.
/// When none participate, use the common numeric dtype of the skipped inputs, or F64.
pub fn reduce_scalars(values: &[Scalar], reduction: Reduction, options: ReductionOptions, budget: &mut MemoryBudget) -> Result<Scalar> {
    check_operation(reduction)?;
    if matches!(reduction, Reduction::Corr | Reduction::Cov { .. }) {
        return Err(VolasError::Shape("paired reduction requires two operands".into()));
    }

    let mut participation = Participation::default();
    let mut source = None;
    let mut empty_source = None;
    for &value in values {
        let row = classify(value, observed_nan_policy(options.nan_policy))?;
        participation.add(row);
        let dtype = value.dtype();
        if matches!(row, Row::NA | Row::Omitted) {
            if dtype.is_numeric() || dtype == DType::Bool {
                promote(&mut empty_source, dtype);
            }
        } else {
            promote(&mut source, dtype);
        }
    }
    let source = source.or(empty_source).unwrap_or(DType::F64);
    let dtype = result_dtype(source, reduction);
    let result = finish_unpaired_reduction(
        source,
        reduction,
        options,
        participation,
        values.iter().copied().map(Ok),
        budget,
    )?;
    // Extrema compare values in their original types, then widen the selected value.
    Ok(match (result, dtype) {
        (Scalar::Bool(value), DType::I32) => Scalar::I32(i32::from(value)),
        (Scalar::Bool(value), DType::I64) => Scalar::I64(i64::from(value)),
        (Scalar::I32(value), DType::I64) => Scalar::I64(i64::from(value)),
        (Scalar::I64(value), DType::F64) => {
            Scalar::F64(crate::numeric::i64_to_f64_exact(value).ok_or_else(|| {
                VolasError::PrecisionLoss(format!("reduction: {value} is not exactly representable as float64"))
            })?)
        }
        (value @ (Scalar::Bool(_) | Scalar::I32(_) | Scalar::F32(_)), DType::F64) => {
            Scalar::F64(as_f64(value)?)
        }
        (value, _) => value,
    })
}

fn finish_unpaired_reduction(
    source: DType,
    operation: Reduction,
    options: ReductionOptions,
    participation: Participation,
    values: impl IntoIterator<Item = Result<Scalar>>,
    budget: &mut MemoryBudget,
) -> Result<Scalar> {
    let dtype = result_dtype(source, operation);
    if let Some(result) = participation.special(dtype, operation, options)? {
        // A missing statistic still requires its participating integers to
        // be valid inputs to float64 arithmetic.
        if matches!(result, Scalar::NA(_))
            && dtype == DType::F64
            && !matches!(operation, Reduction::Min | Reduction::Max)
        {
            for value in values {
                let value = value?;
                if matches!(value, Scalar::I64(_)) {
                    as_f64(value)?;
                }
            }
        }
        return Ok(result);
    }
    if participation.undefined_moment(operation) {
        return Ok(if dtype == DType::F32 { Scalar::F32(f32::NAN) } else { Scalar::F64(f64::NAN) });
    }
    // Buffered statistics release their input workspace as soon as the scalar is returned.
    let mut scope = budget.scope();
    let mut sum = SliceSum::default();
    scope.check_transient(1, sum_workspace(source, operation), "exact reduction accumulator")?;
    let mut fold = FoldAccumulator::temporary(source, operation, options, &mut sum)?;
    for value in values {
        let value = value?;
        if matches!(classify(value, options.nan_policy)?, Row::Value | Row::Infinite) {
            fold.accumulate(value, &mut scope)?;
        }
    }
    fold.participation = participation;
    fold.finish_in_budget(&scope)
}

fn promote(source: &mut Option<DType>, dtype: DType) {
    *source = Some(match *source {
        Some(previous) if previous != dtype => crate::binary_supertype(previous, dtype),
        _ => dtype,
    });
}

pub use participation::{FoldAccumulator, NumericFold};
pub(super) use participation::sum_workspace;

#[cfg(test)]
mod tests_numeric_fold {
    use super::*;

    #[test]
    fn reduce_bool_scalars_kleene_any_and_all_match_three_valued_logic() {
        assert_eq!(
            reduce_bool_scalars(&[], BoolReduction::Any, true),
            Scalar::Bool(false)
        );
        assert_eq!(
            reduce_bool_scalars(&[], BoolReduction::All, true),
            Scalar::Bool(true)
        );
        assert_eq!(
            reduce_bool_scalars(&[], BoolReduction::Any, false),
            Scalar::Bool(false)
        );
        assert_eq!(
            reduce_bool_scalars(&[], BoolReduction::All, false),
            Scalar::Bool(true)
        );

        let na = Scalar::NA(DType::Bool);
        assert_eq!(
            reduce_bool_scalars(&[Scalar::Bool(false), na], BoolReduction::Any, true),
            Scalar::Bool(false)
        );
        assert_eq!(
            reduce_bool_scalars(&[Scalar::Bool(false), na], BoolReduction::Any, false),
            na
        );
        assert_eq!(
            reduce_bool_scalars(&[Scalar::Bool(true), na], BoolReduction::Any, false),
            Scalar::Bool(true)
        );

        assert_eq!(
            reduce_bool_scalars(&[Scalar::Bool(true), na], BoolReduction::All, true),
            Scalar::Bool(true)
        );
        assert_eq!(
            reduce_bool_scalars(&[Scalar::Bool(true), na], BoolReduction::All, false),
            na
        );
        assert_eq!(
            reduce_bool_scalars(&[Scalar::Bool(false), na], BoolReduction::All, false),
            Scalar::Bool(false)
        );
    }
}
