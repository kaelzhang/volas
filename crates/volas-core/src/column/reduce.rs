use std::cmp::Ordering;

use crate::{BufferKind, Column, DType, MemoryBudget, NanPolicy, Result, Scalar, VolasError};
use volas_numeric::{exact::SliceSum, moments, product::ScaledProduct, SpillBudget};

use super::{compare_numeric, plan::fixed_maybe_masked, CmpOp, ColumnOp, UnaryOp};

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
            return match self.arg_extreme_with_options(want_max, options)? {
                Some(row) => self.slice(row, row + 1),
                None => Column::na_of(self.dtype(), 1),
            };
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
            if !lower.empty(operation, options) {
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
        for row in 0..self.len() {
            participation.add(classify_row(self, other, row, options.nan_policy)?);
        }
        if let Some(other) = other {
            if let Some(result) = participation.special(dtype, operation, options) {
                // A missing statistic still requires its participating integers to
                // be valid inputs to float64 arithmetic.
                if matches!(result, Scalar::NA(_))
                    && dtype == DType::F64
                    && (self.dtype() == DType::I64 || other.dtype() == DType::I64)
                {
                    for row in 0..self.len() {
                        if matches!(classify_row(self, Some(other), row, options.nan_policy)?, Row::Value | Row::Infinite) {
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
                    if matches!(classify_row(self, Some(other), row, options.nan_policy)?, Row::Value | Row::Infinite) {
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
                    Reduction::Corr => moments::try_corr(&left, &right, Some(&spill)).map_err(spill_err)?,
                    Reduction::Cov { ddof } => moments::try_cov(&left, &right, ddof, Some(&spill)).map_err(spill_err)?,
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
            let class = classify_row(self, None, row, options.nan_policy)?;
            participation.add(class);
            if matches!(class, Row::Value | Row::Infinite) {
                self.update_extreme(&mut best, row, want_max);
            }
        }
        if participation.empty(operation, options) || participation.nan {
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
                if !participation.empty(operation, options) {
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

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Row {
    NA,
    Omitted,
    NaN,
    Infinite,
    Value,
}

pub(super) fn classify(value: Scalar, policy: NanPolicy) -> Result<Row> {
    let float = match value {
        Scalar::NA(_) => return Ok(Row::NA),
        Scalar::F64(value) => value,
        Scalar::F32(value) => f64::from(value),
        _ => return Ok(Row::Value),
    };
    classify_float(float, policy)
}

fn classify_float(float: f64, policy: NanPolicy) -> Result<Row> {
    if float.is_nan() {
        match policy {
            NanPolicy::Propagate => Ok(Row::NaN),
            NanPolicy::Omit => Ok(Row::Omitted),
            NanPolicy::Raise => Err(VolasError::Value("reduction input contains NaN".into())),
        }
    } else if float.is_infinite() {
        Ok(Row::Infinite)
    } else {
        Ok(Row::Value)
    }
}

fn classify_row(source: &Column, other: Option<&Column>, row: usize, policy: NanPolicy) -> Result<Row> {
    if !source.is_valid_in_bounds(row) || other.is_some_and(|col| !col.is_valid_in_bounds(row)) {
        return Ok(Row::NA);
    }
    let classify_present = |col: &Column| match col.valid_float_at(row) {
        Some(value) => classify_float(value, policy),
        None => Ok(Row::Value),
    };
    let left = classify_present(source)?;
    let Some(other) = other else { return Ok(left) };
    let right = classify_present(other)?;
    Ok(match (left, right) {
        (Row::Omitted, _) | (_, Row::Omitted) => Row::Omitted,
        (Row::NaN, _) | (_, Row::NaN) => Row::NaN,
        (Row::Infinite, _) | (_, Row::Infinite) => Row::Infinite,
        _ => Row::Value,
    })
}

#[derive(Clone, Copy, Default)]
struct Participation {
    count: usize,
    na: bool,
    nan: bool,
    infinity: bool,
}

impl Participation {
    fn add(&mut self, row: Row) {
        self.na |= row == Row::NA;
        self.nan |= row == Row::NaN;
        self.infinity |= row == Row::Infinite;
        self.count += usize::from(matches!(row, Row::Value | Row::NaN | Row::Infinite));
    }

    fn empty(&self, operation: Reduction, options: ReductionOptions) -> bool {
        let required = match operation {
            Reduction::Sum | Reduction::Prod => 0,
            Reduction::Var { ddof } | Reduction::Std { ddof } | Reduction::Sem { ddof }
            | Reduction::Cov { ddof } => ddof.saturating_add(1),
            Reduction::Corr => 2,
            Reduction::Skew => 3,
            Reduction::Kurt => 4,
            _ => 1,
        };
        (!options.skipna && self.na) || self.count < options.min_count.max(required)
    }

    fn special(&self, dtype: DType, operation: Reduction, options: ReductionOptions) -> Option<Scalar> {
        if self.empty(operation, options) {
            Some(Scalar::NA(dtype))
        } else if self.nan {
            Some(if dtype == DType::F32 { Scalar::F32(f32::NAN) } else { Scalar::F64(f64::NAN) })
        } else {
            None
        }
    }

    fn undefined_moment(&self, operation: Reduction) -> bool {
        self.infinity && matches!(
            operation,
            Reduction::Var { .. } | Reduction::Std { .. } | Reduction::Sem { .. }
                | Reduction::Skew | Reduction::Kurt
        )
    }
}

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
        let row = classify(value, options.nan_policy)?;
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
    if let Some(result) = participation.special(dtype, operation, options) {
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

/// An independently retained numeric reduction.
pub type NumericFold = FoldAccumulator<Box<SliceSum>>;

/// Reduction logic shared by retained and temporary accumulators.
#[doc(hidden)]
pub struct FoldAccumulator<S> {
    source: DType,
    dtype: DType,
    operation: Reduction,
    options: ReductionOptions,
    participation: Participation,
    state: FoldState<S>,
}

enum FoldState<S> {
    Sum(S),
    Product(ScaledProduct),
    Integer { value: Option<i128>, zero: bool },
    Extreme(Option<Scalar>),
    Values(Vec<f64>),
}

impl NumericFold {
    pub fn new(
        source_dtype: DType,
        operation: Reduction,
        options: ReductionOptions,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        Self::new_with_sum(source_dtype, operation, options, || {
            const ROLE: &str = "exact reduction accumulator";
            let mut scope = budget.scope();
            scope.charge_persistent(1, size_of::<SliceSum>() as u128, ROLE)?;
            let sum = crate::materialization::try_box(SliceSum::default(), ROLE)?;
            scope.commit();
            Ok(sum)
        })
    }

    /// Copy the current accumulator and reserve budget for the independent state.
    pub fn try_clone_in(&self, budget: &mut MemoryBudget) -> Result<Self> {
        let mut scope = budget.scope();
        scope.charge_persistent(1, size_of::<Self>() as u128, "reduction state copy")?;
        let copy = self.try_clone_payload_in(&mut scope)?;
        scope.commit();
        Ok(copy)
    }

    /// Copy allocations whose enclosing fold slot has already been admitted.
    pub(super) fn try_clone_payload_in(&self, budget: &mut MemoryBudget) -> Result<Self> {
        const ROLE: &str = "reduction state copy";
        let buffered = match &self.state {
            FoldState::Values(values) => values.len(),
            _ => 0,
        };
        // Match the buffered fold's admission of the values and its statistics workspace.
        let bytes = match &self.state {
            FoldState::Sum(_) => size_of::<SliceSum>() as u128,
            _ => buffered as u128 * 2 * size_of::<f64>() as u128,
        };
        let mut scope = budget.scope();
        scope.charge_persistent(1, bytes, ROLE)?;
        let state = match &self.state {
            FoldState::Sum(sum) => {
                FoldState::Sum(crate::materialization::try_box((**sum).clone(), ROLE)?)
            }
            FoldState::Product(product) => FoldState::Product(product.clone()),
            FoldState::Integer { value, zero } => FoldState::Integer { value: *value, zero: *zero },
            FoldState::Extreme(best) => FoldState::Extreme(*best),
            FoldState::Values(values) => {
                let mut copy = Vec::new();
                copy.try_reserve_exact(buffered)
                    .map_err(|_| crate::materialization::reservation_error(buffered, ROLE))?;
                copy.extend_from_slice(values);
                FoldState::Values(copy)
            }
        };
        scope.commit();
        Ok(Self { state, ..*self })
    }

    pub(super) fn workspace_bytes(source: DType, operation: Reduction) -> usize {
        size_of::<Self>() + sum_workspace(source, operation) as usize
    }
}

pub(super) fn sum_workspace(source: DType, operation: Reduction) -> u128 {
    if source.is_float() && operation == Reduction::Sum { size_of::<SliceSum>() as u128 } else { 0 }
}

impl<'a> FoldAccumulator<&'a mut SliceSum> {
    pub(super) fn temporary(source: DType, operation: Reduction, options: ReductionOptions, sum: &'a mut SliceSum) -> Result<Self> {
        Self::new_with_sum(source, operation, options, || Ok(sum))
    }
}

impl<S: std::ops::DerefMut<Target = SliceSum>> FoldAccumulator<S> {
    fn new_with_sum(
        source_dtype: DType,
        operation: Reduction,
        options: ReductionOptions,
        sum: impl FnOnce() -> Result<S>,
    ) -> Result<Self> {
        if !source_dtype.is_numeric() && source_dtype != DType::Bool {
            return Err(VolasError::DType(format!("cannot reduce a {source_dtype} column")));
        }
        check_operation(operation)?;
        if matches!(operation, Reduction::Corr | Reduction::Cov { .. }) {
            return Err(VolasError::Shape("paired reduction requires two operands".into()));
        }
        let dtype = result_dtype(source_dtype, operation);
        let state = match operation {
            Reduction::Sum if dtype.is_float() => FoldState::Sum(sum()?),
            Reduction::Prod if dtype.is_float() => FoldState::Product(ScaledProduct::default()),
            Reduction::Sum => FoldState::Integer { value: Some(0), zero: false },
            Reduction::Prod => FoldState::Integer { value: Some(1), zero: false },
            Reduction::Min | Reduction::Max => FoldState::Extreme(None),
            _ => FoldState::Values(Vec::new()),
        };
        Ok(Self { source: source_dtype, dtype, operation, options, participation: Participation::default(), state })
    }

    pub fn push(&mut self, value: Scalar, budget: &mut MemoryBudget) -> Result<()> {
        let dtype = value.dtype();
        if dtype != self.source {
            return Err(VolasError::DType(format!("expected a {} reduction value, got {dtype}", self.source)));
        }
        let class = classify(value, self.options.nan_policy)?;
        if matches!(class, Row::Value | Row::Infinite) && !self.participation.nan {
            self.accumulate(value, budget)?;
        }
        self.participation.add(class);
        Ok(())
    }

    fn accumulate(&mut self, value: Scalar, budget: &mut MemoryBudget) -> Result<()> {
        match &mut self.state {
            FoldState::Sum(sum) => sum.add(as_f64(value)?),
            FoldState::Product(product) => product.multiply(as_f64(value)?),
            FoldState::Integer { value: acc, zero } => {
                let term = match value {
                    Scalar::I64(x) => i128::from(x),
                    Scalar::I32(x) => i128::from(x),
                    Scalar::Bool(x) => i128::from(x),
                    _ => unreachable!(),
                };
                if self.operation == Reduction::Sum {
                    *acc = acc.and_then(|cur| cur.checked_add(term));
                } else if term == 0 {
                    *zero = true;
                } else if !*zero {
                    *acc = acc.and_then(|cur| cur.checked_mul(term));
                }
            }
            FoldState::Extreme(best) => {
                let op = if self.operation == Reduction::Max { CmpOp::Gt } else { CmpOp::Lt };
                if best.is_none_or(|current| compare_numeric(value, current, op) == Ok(Some(true))) {
                    *best = Some(value);
                }
            }
            FoldState::Values(values) => {
                let value = as_f64(value)?;
                if values.len() == values.capacity() {
                    let increment = values.capacity().max(4);
                    let mut scope = budget.scope();
                    // Charge space for the buffered values and the statistics' working copy.
                    scope.charge_persistent(values.len() + 1, reduction_values_bytes(increment), "reduction values")?;
                    values.try_reserve_exact(increment)
                        .map_err(|_| {
                        crate::materialization::reservation_error(values.len(), "reduction values")
                    })?;
                    scope.commit();
                }
                values.push(value);
            }
        }
        Ok(())
    }

    pub fn finish_in_budget(&self, budget: &MemoryBudget) -> Result<Scalar> {
        if let Some(result) = self.participation.special(self.dtype, self.operation, self.options) {
            return Ok(result);
        }
        Ok(match &self.state {
            FoldState::Sum(sum) if self.dtype == DType::F32 => Scalar::F32(sum.total_f32()),
            FoldState::Sum(sum) => Scalar::F64(sum.total()),
            FoldState::Product(product) if self.dtype == DType::F32 => {
                Scalar::F32(product.total_f32())
            }
            FoldState::Product(product) => Scalar::F64(product.total()),
            FoldState::Integer { value: acc, zero } => {
                let wide = if self.operation == Reduction::Prod && *zero {
                    0i128
                } else {
                    acc.ok_or_else(|| crate::numeric::overflow(self.dtype, "reduction"))?
                };
                if self.dtype == DType::I32 {
                    Scalar::I32(i32::try_from(wide).map_err(|_| crate::numeric::overflow(self.dtype, "reduction"))?)
                } else {
                    Scalar::I64(i64::try_from(wide).map_err(|_| crate::numeric::overflow(self.dtype, "reduction"))?)
                }
            }
            FoldState::Extreme(best) => best.unwrap_or(Scalar::NA(self.dtype)),
            FoldState::Values(values) => {
                let stat = self.statistic(values, budget)?;
                if self.dtype == DType::F32 {
                    Scalar::F32(stat as f32)
                } else {
                    Scalar::F64(stat)
                }
            }
        })
    }

    fn statistic(&self, values: &[f64], budget: &MemoryBudget) -> Result<f64> {
        if self.participation.undefined_moment(self.operation) {
            return Ok(f64::NAN);
        }
        let n = values.len();
        let spill = SpillBudget::new(budget.remaining());
        let spill_err = |_| budget.spill_over_budget(n, "reduction moment spill");
        let result = match self.operation {
            Reduction::Mean => moments::mean(values),
            Reduction::Var { ddof } => moments::try_var_ddof(values, ddof, Some(&spill)).map_err(spill_err)?,
            Reduction::Std { ddof } => moments::try_std_ddof(values, ddof, Some(&spill)).map_err(spill_err)?,
            Reduction::Sem { ddof } => {
                moments::try_std_ddof(values, ddof, Some(&spill)).map_err(spill_err)? / (n as f64).sqrt()
            }
            Reduction::Skew => moments::try_skew(values, Some(&spill)).map_err(spill_err)?,
            Reduction::Kurt => moments::try_kurt(values, Some(&spill)).map_err(spill_err)?,
            Reduction::Median | Reduction::Quantile { .. } => {
                let mut sorted = crate::reserve_rows(n, "quantile values")?;
                sorted.extend_from_slice(values);
                sorted.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
                let (q, interpolation) = match self.operation {
                    Reduction::Quantile { q, interpolation } => (q, interpolation),
                    _ => return Ok(moments::sorted_median(&sorted)),
                };
                let position = q * (n - 1) as f64;
                let (left, right) = (sorted[position.floor() as usize], sorted[position.ceil() as usize]);
                match interpolation {
                    QuantileInterpolation::Lower => left,
                    QuantileInterpolation::Higher => right,
                    QuantileInterpolation::Nearest => sorted[position.round_ties_even() as usize],
                    QuantileInterpolation::Midpoint => {
                        volas_numeric::algebra::midpoint(left, right)
                    }
                    QuantileInterpolation::Linear => moments::sorted_quantile(&sorted, q),
                }
            }
            _ => unreachable!("buffered statistic"),
        };
        Ok(result)
    }

    pub fn count(&self) -> usize {
        self.participation.count
    }
}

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
