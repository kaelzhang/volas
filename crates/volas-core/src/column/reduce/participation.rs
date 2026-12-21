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

pub(in crate::column) fn classify_row(source: &Column, other: Option<&Column>, row: usize, policy: NanPolicy) -> Row {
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
        &self, dtype: DType, operation: Reduction, options: ReductionOptions,
    ) -> Result<Option<Scalar>> {
        reduction_special(dtype, self.count, self.na, self.nan, options, operation.minimum_observations())
    }

    pub(in crate::column) fn undefined_moment(&self, operation: Reduction) -> bool {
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
    pub(in crate::column) dtype: DType,
    operation: Reduction,
    options: ReductionOptions,
    pub(in crate::column) participation: Participation,
    state: FoldState<S>,
    _owner: Option<crate::materialization::AllocationOwner>,
    _copy_owner: Option<crate::materialization::AllocationOwner>,
    _values_owner: Option<crate::materialization::AllocationOwner>,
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
    pub(in crate::column) fn new_in(
        source_dtype: DType,
        operation: Reduction,
        options: ReductionOptions,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<Self> {
        let mut sum_owner = None;
        let mut fold = Self::new_with_sum(source_dtype, operation, options, || {
            const ROLE: &str = "exact reduction accumulator";
            let bytes = size_of::<SliceSum>() as u128;
            let owner = sink.with_role(ROLE).reserve(1, bytes)?.into_owner(bytes)?;
            let sum = crate::materialization::try_box(SliceSum::default(), ROLE)?;
            sum_owner = Some(owner);
            Ok(sum)
        })?;
        fold._owner = sum_owner;
        Ok(fold)
    }

    pub fn new(
        source_dtype: DType,
        operation: Reduction,
        options: ReductionOptions,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        let mut scope = budget.scope();
        let fold = {
            let mut sink = scope.sink("exact reduction accumulator");
            Self::new_in(source_dtype, operation, options, &mut sink)?
        };
        scope.commit();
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
        let mut scope = budget.scope();
        let copy = {
            let mut sink = scope.sink("reduction state copy");
            let copy_owner = sink.reserve(1, bytes)?.into_owner(bytes)?;
            let mut copy = self.try_clone_payload_in_sink(&mut sink)?;
            copy._copy_owner = Some(copy_owner);
            copy
        };
        scope.commit();
        Ok(copy)
    }

    /// Copy allocations whose enclosing fold slot has already been admitted.
    pub(in crate::column) fn try_clone_payload_in_sink(
        &self,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<Self> {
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
            Some(sink.with_role(ROLE).reserve(1, bytes)?.into_owner(bytes)?)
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
            _ar7_hold: crate::budget::MemoryHold::empty(),
            _ar7_values_hold: crate::budget::MemoryHold::empty(),
        })
    }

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
            _owner: None,
            _copy_owner: None,
            _values_owner: None,
            _ar7_hold: ar7_hold,
            _ar7_values_hold: ar7_values_hold,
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
            _ar7_hold: crate::budget::MemoryHold::empty(),
            _ar7_values_hold: crate::budget::MemoryHold::empty(),
        })
    }

    #[doc(hidden)]
    pub fn push_funded(&mut self, value: Scalar, budget: &crate::budget::MemoryBudget) -> Result<()> {
        let dtype = value.dtype();
        if dtype != self.source {
            return Err(VolasError::DType(format!("expected a {} reduction value, got {dtype}", self.source)));
        }
        let class = classify(value, self.options.nan_policy);
        if matches!(class, Row::Value | Row::Infinite) && !self.participation.nan {
            self.accumulate_funded(value, budget)?;
        }
        self.participation.add(class);
        Ok(())
    }

    fn accumulate_funded(&mut self, value: Scalar, budget: &crate::budget::MemoryBudget) -> Result<()> {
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
                    let next_cap = values.capacity().saturating_add(values.capacity().max(4));
                    let mut res = budget.try_reserve(0, "reduction values")?;
                    let mut replacement = crate::budget::try_alloc_exact_vec::<f64>(next_cap, &mut res, "reduction values")?;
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
            FoldState::Product(product) if self.dtype == DType::F32 => Scalar::F32(product.total_f32()),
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
                let stat = self.statistic_funded(values, budget)?;
                if self.dtype == DType::F32 { Scalar::F32(stat as f32) } else { Scalar::F64(stat) }
            }
        })
    }

    fn statistic_funded(&self, values: &[f64], budget: &crate::budget::MemoryBudget) -> Result<f64> {
        if self.participation.undefined_moment(self.operation) {
            return Ok(f64::NAN);
        }
        let n = values.len();
        match self.operation {
            Reduction::Mean => Ok(moments::mean(values)),
            Reduction::Var { ddof } => {
                let spill = budget.try_spill_budget("reduction moment spill")?;
                moments::try_dispersion(values, ddof, Dispersion::Variance, &spill)
                    .map_err(|_| budget.spill_refusal_error("reduction moment spill"))
            }
            Reduction::Std { ddof } => {
                let spill = budget.try_spill_budget("reduction moment spill")?;
                moments::try_dispersion(values, ddof, Dispersion::StandardDeviation, &spill)
                    .map_err(|_| budget.spill_refusal_error("reduction moment spill"))
            }
            Reduction::Sem { ddof } => {
                let spill = budget.try_spill_budget("reduction moment spill")?;
                moments::try_dispersion(values, ddof, Dispersion::StandardError, &spill)
                    .map_err(|_| budget.spill_refusal_error("reduction moment spill"))
            }
            Reduction::Skew => {
                let spill = budget.try_spill_budget("reduction moment spill")?;
                moments::try_skew(values, &spill)
                    .map_err(|_| budget.spill_refusal_error("reduction moment spill"))
            }
            Reduction::Kurt => {
                let spill = budget.try_spill_budget("reduction moment spill")?;
                moments::try_kurt(values, &spill)
                    .map_err(|_| budget.spill_refusal_error("reduction moment spill"))
            }
            Reduction::Median | Reduction::Quantile { .. } => {
                let mut res = budget.try_reserve(0, "quantile values")?;
                let mut sorted = crate::budget::try_alloc_exact_vec::<f64>(n, &mut res, "quantile values")?;
                sorted.extend_from_slice(values);
                let out = match self.operation {
                    Reduction::Quantile { q, interpolation } => {
                        sorted.sort_unstable_by(f64::total_cmp);
                        interpolation.project_sorted(n, q, |rank| sorted[rank])
                    }
                    _ => {
                        sorted.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
                        moments::sorted_median(&sorted)
                    }
                };
                drop(sorted);
                Ok(out)
            }
            _ => unreachable!("buffered statistic"),
        }
    }

    pub(in crate::column) fn push_in(
        &mut self,
        value: Scalar,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<()> {
        let dtype = value.dtype();
        if dtype != self.source {
            return Err(VolasError::DType(format!("expected a {} reduction value, got {dtype}", self.source)));
        }
        let class = classify(value, self.options.nan_policy);
        if matches!(class, Row::Value | Row::Infinite) && !self.participation.nan {
            self.accumulate_in(value, sink)?;
        }
        self.participation.add(class);
        Ok(())
    }

    pub fn push(&mut self, value: Scalar, budget: &mut MemoryBudget) -> Result<()> {
        let mut scope = budget.scope();
        {
            let mut sink = scope.sink("reduction values");
            self.push_in(value, &mut sink)?;
        }
        scope.commit();
        Ok(())
    }

    pub(super) fn accumulate(&mut self, value: Scalar, budget: &mut MemoryBudget) -> Result<()> {
        let mut scope = budget.scope();
        {
            let mut sink = scope.sink("reduction values");
            self.accumulate_in(value, &mut sink)?;
        }
        scope.commit();
        Ok(())
    }

    pub(super) fn accumulate_in(
        &mut self,
        value: Scalar,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<()> {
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
                    let owner = sink
                        .with_role("reduction values")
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

    pub(in crate::column) fn finish_in(
        &self,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<Scalar> {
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
                let stat = self.statistic_in(values, sink)?;
                if self.dtype == DType::F32 {
                    Scalar::F32(stat as f32)
                } else {
                    Scalar::F64(stat)
                }
            }
        })
    }

    pub fn finish_in_budget(&self, budget: &mut MemoryBudget) -> Result<Scalar> {
        let mut scope = budget.scope();
        let result = {
            let mut sink = scope.sink("reduction moment spill");
            self.finish_in(&mut sink)?
        };
        scope.commit();
        Ok(result)
    }

    fn statistic_in(&self, values: &[f64], sink: &mut crate::AllocSink<'_, '_>) -> Result<f64> {
        if self.participation.undefined_moment(self.operation) {
            return Ok(f64::NAN);
        }
        let n = values.len();
        let mut spill_sink = sink.with_role("reduction moment spill");
        let spill = spill_sink.admit_wide_spill()?;
        let spill_err = |_| spill_sink.over_budget_for_spill("reduction moment spill");
        let result = match self.operation {
            Reduction::Mean => moments::mean(values),
            Reduction::Var { ddof } => moments::try_dispersion(values, ddof, Dispersion::Variance, &spill).map_err(spill_err)?,
            Reduction::Std { ddof } => moments::try_dispersion(values, ddof, Dispersion::StandardDeviation, &spill).map_err(spill_err)?,
            Reduction::Sem { ddof } => moments::try_dispersion(values, ddof, Dispersion::StandardError, &spill).map_err(spill_err)?,
            Reduction::Skew => moments::try_skew(values, &spill).map_err(spill_err)?,
            Reduction::Kurt => moments::try_kurt(values, &spill).map_err(spill_err)?,
            Reduction::Median | Reduction::Quantile { .. } => {
                drop(spill);
                let mut q_sink = spill_sink.with_role("quantile values");
                let mut sorted = q_sink.vec::<f64>(n)?;
                sorted.try_extend_from_slice(values, &mut q_sink)?;
                let sorted_slice = sorted.as_mut_slice();
                let res = match self.operation {
                    Reduction::Quantile { q, interpolation } => {
                        sorted_slice.sort_unstable_by(f64::total_cmp);
                        interpolation.project_sorted(n, q, |rank| sorted_slice[rank])
                    }
                    _ => {
                        sorted_slice.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
                        moments::sorted_median(sorted_slice)
                    }
                };
                drop(sorted);
                return Ok(res);
            }
            _ => unreachable!("buffered statistic"),
        };
        drop(spill);
        Ok(result)
    }

    pub fn count(&self) -> usize {
        self.participation.count
    }
}
