//! Classify observations and enforce reduction participation.

use std::cmp::Ordering;

use super::{
    as_f64, check_operation, compare_numeric, reduction_values_bytes, result_dtype, Column,
    DType, MemoryBudget, NanPolicy, QuantileInterpolation, Reduction, ReductionOptions, Result,
    Scalar, VolasError,
};
use crate::CmpOp;
use volas_numeric::{exact::SliceSum, moments, product::ScaledProduct, SpillBudget};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::column) enum Row {
    NA,
    Omitted,
    NaN,
    Infinite,
    Value,
}

pub(in crate::column) fn classify(value: Scalar, policy: NanPolicy) -> Result<Row> {
    let float = match value {
        Scalar::NA(_) => return Ok(Row::NA),
        Scalar::F64(value) => value,
        Scalar::F32(value) => f64::from(value),
        _ => return Ok(Row::Value),
    };
    classify_float(float, policy)
}

/// Record a present NaN during a whole-input scan so its error or value can
/// be decided after the explicit validity and count checks.
pub(super) fn observed_nan_policy(policy: NanPolicy) -> NanPolicy {
    match policy {
        NanPolicy::Raise => NanPolicy::Propagate,
        policy => policy,
    }
}

fn nan_reduction_error() -> VolasError {
    VolasError::Value("reduction input contains NaN".into())
}

fn classify_float(float: f64, policy: NanPolicy) -> Result<Row> {
    if float.is_nan() {
        match policy {
            NanPolicy::Propagate => Ok(Row::NaN),
            NanPolicy::Omit => Ok(Row::Omitted),
            NanPolicy::Raise => Err(nan_reduction_error()),
        }
    } else if float.is_infinite() {
        Ok(Row::Infinite)
    } else {
        Ok(Row::Value)
    }
}

pub(super) fn classify_row(source: &Column, other: Option<&Column>, row: usize, policy: NanPolicy) -> Result<Row> {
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
pub(super) struct Participation {
    pub(super) count: usize,
    pub(super) na: bool,
    pub(super) nan: bool,
    pub(super) infinity: bool,
}

impl Participation {
    pub(super) fn add(&mut self, row: Row) {
        self.na |= row == Row::NA;
        self.nan |= row == Row::NaN;
        self.infinity |= row == Row::Infinite;
        self.count += usize::from(matches!(row, Row::Value | Row::NaN | Row::Infinite));
    }

    pub(super) fn special(
        &self, dtype: DType, operation: Reduction, options: ReductionOptions,
    ) -> Result<Option<Scalar>> {
        if (!options.skipna && self.na) || self.count < options.min_count {
            return Ok(Some(Scalar::NA(dtype)));
        }
        if self.nan {
            if options.nan_policy == NanPolicy::Raise {
                return Err(nan_reduction_error());
            }
            let nan = if dtype == DType::F32 { Scalar::F32(f32::NAN) } else { Scalar::F64(f64::NAN) };
            return Ok(Some(nan));
        }
        Ok((self.count < operation.minimum_observations()).then_some(Scalar::NA(dtype)))
    }

    pub(super) fn undefined_moment(&self, operation: Reduction) -> bool {
        self.infinity && matches!(
            operation,
            Reduction::Var { .. } | Reduction::Std { .. } | Reduction::Sem { .. }
                | Reduction::Skew | Reduction::Kurt
        )
    }
}

/// An independently retained numeric reduction.
pub type NumericFold = FoldAccumulator<Box<SliceSum>>;

/// Reduction logic shared by retained and temporary accumulators.
#[doc(hidden)]
pub struct FoldAccumulator<S> {
    source: DType,
    pub(super) dtype: DType,
    operation: Reduction,
    options: ReductionOptions,
    pub(super) participation: Participation,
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
    pub(in crate::column) fn try_clone_payload_in(&self, budget: &mut MemoryBudget) -> Result<Self> {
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

    pub(in crate::column) fn workspace_bytes(source: DType, operation: Reduction) -> usize {
        size_of::<Self>() + sum_workspace(source, operation) as usize
    }
}

pub(in crate::column) fn sum_workspace(source: DType, operation: Reduction) -> u128 {
    if source.is_float() && operation == Reduction::Sum { size_of::<SliceSum>() as u128 } else { 0 }
}

impl<'a> FoldAccumulator<&'a mut SliceSum> {
    pub(in crate::column) fn temporary(source: DType, operation: Reduction, options: ReductionOptions, sum: &'a mut SliceSum) -> Result<Self> {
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

    pub(super) fn accumulate(&mut self, value: Scalar, budget: &mut MemoryBudget) -> Result<()> {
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
        if let Some(result) = self.participation.special(self.dtype, self.operation, self.options)? {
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
            Reduction::Var { ddof } => moments::try_var_ddof(values, ddof, &spill).map_err(spill_err)?,
            Reduction::Std { ddof } => moments::try_std_ddof(values, ddof, &spill).map_err(spill_err)?,
            Reduction::Sem { ddof } => moments::try_sem_ddof(values, ddof, &spill).map_err(spill_err)?,
            Reduction::Skew => moments::try_skew(values, &spill).map_err(spill_err)?,
            Reduction::Kurt => moments::try_kurt(values, &spill).map_err(spill_err)?,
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
