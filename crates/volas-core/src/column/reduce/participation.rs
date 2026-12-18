//! Classify observations and enforce reduction participation.

use std::cmp::Ordering;

use super::{
    as_f64, check_operation, compare_numeric, reduction_values_bytes, result_dtype, Column,
    DType, MemoryBudget, NanPolicy, Reduction, ReductionOptions, Result,
    Scalar, VolasError,
};
use crate::missing::{joint_cell_fact, CellFact, JointCellFact};
use crate::CmpOp;
use volas_numeric::{exact::SliceSum, moments::{self, Dispersion}, product::ScaledProduct};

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
        JointCellFact::PositiveInfinity | JointCellFact::NegativeInfinity | JointCellFact::MixedInfinity => Row::Infinite,
        JointCellFact::Finite => Row::Value,
    }
}

pub(super) fn classify_row(source: &Column, other: Option<&Column>, row: usize, policy: NanPolicy) -> Row {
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
        return Ok(Some(if dtype == DType::F32 { Scalar::F32(f32::NAN) } else { Scalar::F64(f64::NAN) }));
    }
    Ok((present < mathematical_minimum).then_some(Scalar::NA(dtype)))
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
        reduction_special(dtype, self.count, self.na, self.nan, options, operation.minimum_observations())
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
    _owner: Option<crate::materialization::AllocationOwner>,
    _copy_owner: Option<crate::materialization::AllocationOwner>,
    _values_owner: Option<crate::materialization::AllocationOwner>,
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
        let mut sum_owner = None;
        let mut fold = Self::new_with_sum(source_dtype, operation, options, || {
            const ROLE: &str = "exact reduction accumulator";
            let bytes = size_of::<SliceSum>() as u128;
            let owner = budget.workspace(ROLE).reserve(1, bytes)?.into_owner(bytes)?;
            let sum = crate::materialization::try_box(SliceSum::default(), ROLE)?;
            sum_owner = Some(owner);
            Ok(sum)
        })?;
        fold._owner = sum_owner;
        Ok(fold)
    }

    /// Exact byte cost of [`Self::try_clone_in`] for this accumulator's current state.
    pub fn clone_bytes(&self) -> u128 {
        let payload = match &self.state {
            FoldState::Sum(_) => size_of::<SliceSum>() as u128,
            FoldState::Values(values) => (values.len() as u128)
                .saturating_mul(2)
                .saturating_mul(size_of::<f64>() as u128),
            FoldState::Product(_) | FoldState::Integer { .. } | FoldState::Extreme(_) => 0,
        };
        (size_of::<Self>() as u128).saturating_add(payload)
    }

    /// Copy the current accumulator and reserve budget for the independent state.
    pub fn try_clone_in(&self, budget: &mut MemoryBudget) -> Result<Self> {
        let bytes = size_of::<Self>() as u128;
        let copy_owner = budget
            .workspace("reduction state copy")
            .reserve(1, bytes)?
            .into_owner(bytes)?;
        let mut copy = self.try_clone_payload_in(budget)?;
        copy._copy_owner = Some(copy_owner);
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
        let payload_owner = if bytes != 0 {
            Some(budget.workspace(ROLE).reserve(1, bytes)?.into_owner(bytes)?)
        } else {
            None
        };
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
        let (sum_owner, values_owner) = match &state {
            FoldState::Sum(_) => (payload_owner, None),
            FoldState::Values(_) => (None, payload_owner),
            _ => (None, None),
        };
        Ok(Self {
            source: self.source,
            dtype: self.dtype,
            operation: self.operation,
            options: self.options,
            participation: self.participation,
            state,
            _owner: sum_owner,
            _copy_owner: None,
            _values_owner: values_owner,
        })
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
        Ok(Self {
            source: source_dtype,
            dtype,
            operation,
            options,
            participation: Participation::default(),
            state,
            _owner: None,
            _copy_owner: None,
            _values_owner: None,
        })
    }

    pub fn push(&mut self, value: Scalar, budget: &mut MemoryBudget) -> Result<()> {
        let dtype = value.dtype();
        if dtype != self.source {
            return Err(VolasError::DType(format!("expected a {} reduction value, got {dtype}", self.source)));
        }
        let class = classify(value, self.options.nan_policy);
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
                    let next_cap = values.capacity().saturating_add(increment);
                    let total_bytes = reduction_values_bytes(next_cap);
                    // Charge space for the buffered values and the statistics' working copy.
                    let owner = budget
                        .workspace("reduction values")
                        .reserve(values.len() + 1, total_bytes)?
                        .into_owner(total_bytes)?;
                    values.try_reserve_exact(increment).map_err(|_| {
                        crate::materialization::reservation_error(values.len(), "reduction values")
                    })?;
                    self._values_owner = Some(owner);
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
        let spill = budget.workspace("reduction moment spill").admit_wide_spill()?;
        let spill_err = |_| budget.spill_over_budget(n, "reduction moment spill");
        let result = match self.operation {
            Reduction::Mean => moments::mean(values),
            Reduction::Var { ddof } => moments::try_dispersion(values, ddof, Dispersion::Variance, &spill).map_err(spill_err)?,
            Reduction::Std { ddof } => moments::try_dispersion(values, ddof, Dispersion::StandardDeviation, &spill).map_err(spill_err)?,
            Reduction::Sem { ddof } => moments::try_dispersion(values, ddof, Dispersion::StandardError, &spill).map_err(spill_err)?,
            Reduction::Skew => moments::try_skew(values, &spill).map_err(spill_err)?,
            Reduction::Kurt => moments::try_kurt(values, &spill).map_err(spill_err)?,
            Reduction::Median | Reduction::Quantile { .. } => {
                let q_ws = budget.workspace("quantile values");
                let mut sorted = q_ws.vec::<f64>(n)?;
                sorted.try_extend_from_slice(values, &q_ws)?;
                let sorted = sorted.as_mut_slice();
                match self.operation {
                    Reduction::Quantile { q, interpolation } => {
                        sorted.sort_unstable_by(f64::total_cmp);
                        interpolation.project_sorted(n, q, |rank| sorted[rank])
                    }
                    _ => {
                        sorted.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
                        return Ok(moments::sorted_median(sorted));
                    }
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
