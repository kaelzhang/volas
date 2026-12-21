//! Classify observations and enforce reduction participation.

use std::cmp::Ordering;

use super::{
    as_f64, check_operation, compare_numeric, result_dtype, Column, DType, NanPolicy, Reduction,
    ReductionOptions, Result, Scalar, VolasError,
};
use crate::missing::{joint_cell_fact, CellFact, JointCellFact};
use crate::CmpOp;
use volas_numeric::{
    exact::SliceSum,
    moments::{self, Dispersion},
    product::ScaledProduct,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::column) enum Row {
    NA,
    Omitted,
    NaN,
    Infinite,
    Value,
}

pub(in crate::column) fn classify(value: Scalar, policy: NanPolicy) -> Row {
    classify_joint(joint_cell_fact([CellFact::of_scalar(value)]), policy)
}

fn classify_joint(fact: JointCellFact, policy: NanPolicy) -> Row {
    match fact {
        JointCellFact::Na => Row::NA,
        JointCellFact::Nan if policy == NanPolicy::Omit => Row::Omitted,
        JointCellFact::Nan => Row::NaN,
        JointCellFact::PositiveInfinity
        | JointCellFact::NegativeInfinity
        | JointCellFact::MixedInfinity => Row::Infinite,
        JointCellFact::Finite => Row::Value,
    }
}

pub(in crate::column) fn classify_row(
    source: &Column,
    other: Option<&Column>,
    row: usize,
    policy: NanPolicy,
) -> Row {
    let facts = std::iter::once(source.cell_fact_in_bounds(row))
        .chain(other.map(|col| col.cell_fact_in_bounds(row)));
    classify_joint(joint_cell_fact(facts), policy)
}

/// Decide the result after missing and omitted rows have been classified.
/// Explicit availability precedes the NaN policy and the mathematical minimum.
pub fn reduction_special(
    dtype: DType,
    present: usize,
    has_na: bool,
    has_nan: bool,
    options: ReductionOptions,
    mathematical_minimum: usize,
) -> Result<Option<Scalar>> {
    if (!options.skipna && has_na) || present < options.min_count {
        return Ok(Some(Scalar::NA(dtype)));
    }
    if has_nan {
        if options.nan_policy == NanPolicy::Raise {
            return Err(VolasError::Value("reduction input contains NaN".into()));
        }
        return Ok(Some(if dtype == DType::F32 {
            Scalar::F32(f32::NAN)
        } else {
            Scalar::F64(f64::NAN)
        }));
    }
    Ok((present < mathematical_minimum).then_some(Scalar::NA(dtype)))
}

#[derive(Clone, Copy, Default)]
pub(in crate::column) struct Participation {
    pub(in crate::column) count: usize,
    pub(in crate::column) na: bool,
    pub(in crate::column) nan: bool,
    pub(in crate::column) infinity: bool,
}

impl Participation {
    pub(in crate::column) fn add(&mut self, row: Row) {
        self.na |= row == Row::NA;
        self.nan |= row == Row::NaN;
        self.infinity |= row == Row::Infinite;
        self.count += usize::from(matches!(row, Row::Value | Row::NaN | Row::Infinite));
    }

    pub(in crate::column) fn special(
        &self,
        dtype: DType,
        operation: Reduction,
        options: ReductionOptions,
    ) -> Result<Option<Scalar>> {
        reduction_special(
            dtype,
            self.count,
            self.na,
            self.nan,
            options,
            operation.minimum_observations(),
        )
    }

    pub(in crate::column) fn undefined_moment(&self, operation: Reduction) -> bool {
        self.infinity
            && matches!(
                operation,
                Reduction::Var { .. }
                    | Reduction::Std { .. }
                    | Reduction::Sem { .. }
                    | Reduction::Skew
                    | Reduction::Kurt
            )
    }
}

/// An independently retained numeric reduction.
pub type NumericFold = FoldAccumulator<Box<SliceSum>>;

/// Reduction logic shared by retained and temporary accumulators.
#[doc(hidden)]
pub struct FoldAccumulator<S> {
    source: DType,
    pub(in crate::column) dtype: DType,
    operation: Reduction,
    options: ReductionOptions,
    pub(in crate::column) participation: Participation,
    state: FoldState<S>,
    _ar7_hold: crate::budget::MemoryHold,
    _ar7_values_hold: crate::budget::MemoryHold,
}

enum FoldState<S> {
    Sum(S),
    Product(ScaledProduct),
    Integer { value: Option<i128>, zero: bool },
    Extreme(Option<Scalar>),
    Values(Vec<f64>),
}

impl NumericFold {
    /// Construct a `NumericFold` funded on an AR7 [`crate::budget::MemoryBudget`].
    #[doc(hidden)]
    pub fn new_funded(
        source_dtype: DType,
        operation: Reduction,
        options: ReductionOptions,
        budget: &crate::budget::MemoryBudget,
    ) -> Result<Self> {
        let mut hold = crate::budget::MemoryHold::empty();
        let mut fold = Self::new_with_sum(source_dtype, operation, options, || {
            const ROLE: &str = "exact reduction accumulator";
            let res = budget.try_reserve(size_of::<SliceSum>() as u128, ROLE)?;
            let sum = crate::budget::try_box(SliceSum::default(), ROLE)?;
            hold = res.into_hold_infallible();
            Ok(sum)
        })?;
        fold._ar7_hold = hold;
        Ok(fold)
    }

    /// Clone this `NumericFold` funded on an AR7 [`crate::budget::MemoryBudget`].
    #[doc(hidden)]
    pub fn try_clone_funded(&self, budget: &crate::budget::MemoryBudget) -> Result<Self> {
        const ROLE: &str = "reduction state copy";
        let mut ar7_hold = crate::budget::MemoryHold::empty();
        let mut ar7_values_hold = crate::budget::MemoryHold::empty();
        let state = match &self.state {
            FoldState::Sum(sum) => {
                let res = budget.try_reserve(size_of::<SliceSum>() as u128, ROLE)?;
                let boxed = crate::budget::try_box((**sum).clone(), ROLE)?;
                ar7_hold = res.into_hold_infallible();
                FoldState::Sum(boxed)
            }
            FoldState::Product(product) => FoldState::Product(product.clone()),
            FoldState::Integer { value, zero } => FoldState::Integer { value: *value, zero: *zero },
            FoldState::Extreme(best) => FoldState::Extreme(*best),
            FoldState::Values(values) => {
                let mut res = budget.try_reserve(0, ROLE)?;
                let mut copy = crate::budget::try_alloc_exact_vec::<f64>(values.len(), &mut res, ROLE)?;
                copy.extend_from_slice(values);
                ar7_values_hold = res.into_hold_infallible();
                FoldState::Values(copy)
            }
        };
        Ok(Self {
            source: self.source,
            dtype: self.dtype,
            operation: self.operation,
            options: self.options,
            participation: self.participation,
            state,
            _ar7_hold: ar7_hold,
            _ar7_values_hold: ar7_values_hold,
        })
    }
}

pub(in crate::column) fn accumulate_integer_term(
    operation: Reduction,
    value: Scalar,
    acc: &mut Option<i128>,
    zero: &mut bool,
) {
    let term = match value {
        Scalar::I64(x) => i128::from(x),
        Scalar::I32(x) => i128::from(x),
        Scalar::Bool(x) => i128::from(x),
        _ => unreachable!(),
    };
    if operation == Reduction::Sum {
        *acc = acc.and_then(|cur| cur.checked_add(term));
    } else if term == 0 {
        *zero = true;
    } else if !*zero {
        *acc = acc.and_then(|cur| cur.checked_mul(term));
    }
}

pub(in crate::column) fn finish_integer_reduction(
    operation: Reduction,
    dtype: DType,
    acc: Option<i128>,
    zero: bool,
) -> Result<Scalar> {
    let wide = if operation == Reduction::Prod && zero {
        0i128
    } else {
        acc.ok_or_else(|| crate::numeric::overflow(dtype, "reduction"))?
    };
    if dtype == DType::I32 {
        Ok(Scalar::I32(
            i32::try_from(wide)
                .map_err(|_| crate::numeric::overflow(dtype, "reduction"))?,
        ))
    } else {
        Ok(Scalar::I64(
            i64::try_from(wide)
                .map_err(|_| crate::numeric::overflow(dtype, "reduction"))?,
        ))
    }
}

pub(in crate::column) fn eval_moment_funded(
    operation: Reduction,
    values: &[f64],
    budget: &crate::budget::MemoryBudget,
) -> Result<Option<f64>> {
    let stat = match operation {
        Reduction::Mean => moments::mean(values),
        Reduction::Var { ddof } => {
            let spill = budget.try_spill_budget("reduction moment spill")?;
            moments::try_dispersion(values, ddof, Dispersion::Variance, &spill)
                .map_err(|_| budget.spill_refusal_error("reduction moment spill"))?
        }
        Reduction::Std { ddof } => {
            let spill = budget.try_spill_budget("reduction moment spill")?;
            moments::try_dispersion(values, ddof, Dispersion::StandardDeviation, &spill)
                .map_err(|_| budget.spill_refusal_error("reduction moment spill"))?
        }
        Reduction::Sem { ddof } => {
            let spill = budget.try_spill_budget("reduction moment spill")?;
            moments::try_dispersion(values, ddof, Dispersion::StandardError, &spill)
                .map_err(|_| budget.spill_refusal_error("reduction moment spill"))?
        }
        Reduction::Skew => {
            let spill = budget.try_spill_budget("reduction moment spill")?;
            moments::try_skew(values, &spill)
                .map_err(|_| budget.spill_refusal_error("reduction moment spill"))?
        }
        Reduction::Kurt => {
            let spill = budget.try_spill_budget("reduction moment spill")?;
            moments::try_kurt(values, &spill)
                .map_err(|_| budget.spill_refusal_error("reduction moment spill"))?
        }
        _ => return Ok(None),
    };
    Ok(Some(stat))
}

pub(in crate::column) fn eval_order_stat_in_place(operation: Reduction, values: &mut [f64]) -> f64 {
    match operation {
        Reduction::Quantile { q, interpolation } => {
            values.sort_unstable_by(f64::total_cmp);
            interpolation.project_sorted(values.len(), q, |rank| values[rank])
        }
        Reduction::Median => {
            values.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
            moments::sorted_median(values)
        }
        _ => unreachable!("order statistic reduction"),
    }
}

pub(in crate::column) fn sum_workspace(source: DType, operation: Reduction) -> u128 {
    if source.is_float() && operation == Reduction::Sum {
        size_of::<SliceSum>() as u128
    } else {
        0
    }
}

impl<'a> FoldAccumulator<&'a mut SliceSum> {
    pub(in crate::column) fn temporary(
        source: DType,
        operation: Reduction,
        options: ReductionOptions,
        sum: &'a mut SliceSum,
    ) -> Result<Self> {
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
        Ok(Self {
            source: source_dtype,
            dtype,
            operation,
            options,
            participation: Participation::default(),
            state,
            _ar7_hold: crate::budget::MemoryHold::empty(),
            _ar7_values_hold: crate::budget::MemoryHold::empty(),
        })
    }

    #[doc(hidden)]
    pub fn push_funded(&mut self, value: Scalar, budget: &crate::budget::MemoryBudget) -> Result<()> {
        let dtype = value.dtype();
        if dtype != self.source {
            return Err(VolasError::DType(format!(
                "expected a {} reduction value, got {dtype}",
                self.source
            )));
        }
        let class = classify(value, self.options.nan_policy);
        if matches!(class, Row::Value | Row::Infinite) && !self.participation.nan {
            self.accumulate_funded(value, budget)?;
        }
        self.participation.add(class);
        Ok(())
    }

    pub(super) fn accumulate_funded(
        &mut self,
        value: Scalar,
        budget: &crate::budget::MemoryBudget,
    ) -> Result<()> {
        match &mut self.state {
            FoldState::Sum(sum) => sum.add(as_f64(value)?),
            FoldState::Product(product) => product.multiply(as_f64(value)?),
            FoldState::Integer { value: acc, zero } => {
                accumulate_integer_term(self.operation, value, acc, zero);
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
                    let next_cap = values.capacity().saturating_add(values.capacity().max(4));
                    let mut res = budget.try_reserve(0, "reduction values")?;
                    let mut replacement =
                        crate::budget::try_alloc_exact_vec::<f64>(next_cap, &mut res, "reduction values")?;
                    replacement.extend_from_slice(values);
                    let old = std::mem::replace(values, replacement);
                    drop(old);
                    self._ar7_values_hold = res.into_hold_infallible();
                }
                values.push(value);
            }
        }
        Ok(())
    }

    #[doc(hidden)]
    pub fn finish_funded(&self, budget: &crate::budget::MemoryBudget) -> Result<Scalar> {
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
                finish_integer_reduction(self.operation, self.dtype, *acc, *zero)?
            }
            FoldState::Extreme(best) => best.unwrap_or(Scalar::NA(self.dtype)),
            FoldState::Values(values) => {
                let stat = self.statistic_funded(values, budget)?;
                if self.dtype == DType::F32 {
                    Scalar::F32(stat as f32)
                } else {
                    Scalar::F64(stat)
                }
            }
        })
    }

    fn statistic_funded(&self, values: &[f64], budget: &crate::budget::MemoryBudget) -> Result<f64> {
        if self.participation.undefined_moment(self.operation) {
            return Ok(f64::NAN);
        }
        if let Some(stat) = eval_moment_funded(self.operation, values, budget)? {
            return Ok(stat);
        }
        match self.operation {
            Reduction::Median | Reduction::Quantile { .. } => {
                let mut res = budget.try_reserve(0, "quantile values")?;
                let mut sorted = crate::budget::try_alloc_exact_vec::<f64>(
                    values.len(),
                    &mut res,
                    "quantile values",
                )?;
                sorted.extend_from_slice(values);
                let out = eval_order_stat_in_place(self.operation, &mut sorted);
                drop(sorted);
                Ok(out)
            }
            _ => unreachable!("buffered statistic"),
        }
    }

    pub fn count(&self) -> usize {
        self.participation.count
    }
}
