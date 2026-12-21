//! Fixed-window reductions over the original typed operands.

use std::cell::RefCell;
use std::cmp::Ordering;

use volas_core::missing::{CellFact, JointCellFact, joint_cell_fact};
use crate::raw::exact_average::Numerator;
use volas_core::materialization::{
    AdmittedDeque, AdmittedVec, AllocPlan, AllocSink, DequeLayout, FundedPlan, LayoutToken,
    ScratchGuard, VecLayout,
};
use volas_core::{Column, DType, NanPolicy, Reduction, ReductionOptions, Result, Scalar, VolasError};
use volas_numeric::exact::{Csum, SliceSum};
use volas_numeric::moments::{Dispersion, FixedVariance};
use volas_numeric::window::{
    PairStatistic, SlidingPairState, SlidingPowerState,
};

#[derive(Clone, Copy)]
pub(super) enum SlidingObservation {
    Single(Scalar),
    Pair(Scalar, Scalar),
}

#[derive(Clone, Copy)]
struct Entry {
    row: usize,
    original: SlidingObservation,
    class: JointCellFact,
    x: f64,
    y: f64,
}

type PairTokens = [LayoutToken<VecLayout<(f64, f64)>>; 2];

#[derive(Clone, Copy, Debug)]
pub(super) struct SlidingTokens {
    rows: LayoutToken<DequeLayout<Entry>>,
    extreme: Option<LayoutToken<DequeLayout<(usize, Scalar)>>>,
    pair: Option<PairTokens>,
    power: Option<[LayoutToken<VecLayout<f64>>; 2]>,
}

impl SlidingTokens {
    pub(super) fn plan_scratch(
        reduction: Reduction,
        source: Option<&Column>,
        active: usize,
        plan: &mut AllocPlan,
    ) -> Result<Self> {
        let borrow = source.is_some_and(|col| SlidingReduction::can_borrow(reduction, col));
        let rows = plan.scratch(DequeLayout::<Entry>::new(if borrow { 0 } else { active }))?;
        let extreme = matches!(reduction, Reduction::Min | Reduction::Max)
            .then(|| plan.scratch(DequeLayout::<(usize, Scalar)>::new(active)))
            .transpose()?;
        let direct_cap = active.min(super::moments::DIRECT_ROWS);
        let pair = matches!(reduction, Reduction::Cov { .. } | Reduction::Corr)
            .then(|| {
                Ok::<_, VolasError>([
                    plan.scratch(VecLayout::<(f64, f64)>::new(direct_cap))?,
                    plan.scratch(VecLayout::<(f64, f64)>::new(direct_cap))?,
                ])
            })
            .transpose()?;
        let power = matches!(reduction, Reduction::Skew | Reduction::Kurt)
            .then(|| {
                Ok::<_, VolasError>([
                    plan.scratch(VecLayout::<f64>::new(direct_cap))?,
                    plan.scratch(VecLayout::<f64>::new(direct_cap))?,
                ])
            })
            .transpose()?;
        Ok(Self { rows, extreme, pair, power })
    }

    pub(super) fn release(&self, plan: &mut AllocPlan) {
        plan.release_scratch(&self.rows);
        if let Some(tok) = &self.extreme {
            plan.release_scratch(tok);
        }
        if let Some([a, b]) = &self.pair {
            plan.release_scratch(a);
            plan.release_scratch(b);
        }
        if let Some([a, b]) = &self.power {
            plan.release_scratch(a);
            plan.release_scratch(b);
        }
    }
}

#[allow(
    clippy::large_enum_variant,
    reason = "retain inline storage without an additional heap allocation"
)]
enum Accumulator<'f, 'a> {
    Integer(i128),
    Sum(SliceSum),
    Mean {
        narrow: Csum,
        exact: Numerator,
    },
    Extreme(ScratchGuard<'f, AdmittedDeque<(usize, Scalar)>>),
    Variance(FixedVariance),
    Pair(SlidingPairState<'a>, RefCell<DirectScratch<'f, (f64, f64)>>),
    Power(SlidingPowerState<'a>, RefCell<DirectScratch<'f, f64>>),
}

struct DirectScratch<'f, T> {
    values: ScratchGuard<'f, AdmittedVec<T>>,
    normalized: ScratchGuard<'f, AdmittedVec<T>>,
}

impl<'f, T: Default> DirectScratch<'f, T> {
    fn new(
        tokens: [LayoutToken<VecLayout<T>>; 2],
        funded: &'f FundedPlan<'_, '_>,
        aux_sink: &mut AllocSink<'_, '_>,
    ) -> Result<RefCell<Self>> {
        let mut values = funded.alloc_scratch(tokens[0])?;
        let mut normalized = funded.alloc_scratch(tokens[1])?;
        let capacity = values.capacity();
        for _ in 0..capacity {
            values.try_push(T::default(), aux_sink)?;
            normalized.try_push(T::default(), aux_sink)?;
        }
        Ok(RefCell::new(Self { values, normalized }))
    }
}

pub(super) struct SlidingReduction<'f, 'a> {
    reduction: Reduction,
    options: ReductionOptions,
    dtype: DType,
    other: Option<DType>,
    result_dtype: DType,
    window: usize,
    borrowed: Option<(&'a Column, &'a [f64])>,
    rows: ScratchGuard<'f, AdmittedDeque<Entry>>,
    active: usize,
    last: Option<usize>,
    inserted: usize,
    present: usize,
    gaps: usize,
    nans: usize,
    positive: usize,
    negative: usize,
    spill: &'a volas_numeric::SpillBudget,
    accumulator: Accumulator<'f, 'a>,
}

impl<'f, 'a> SlidingReduction<'f, 'a> {
    pub(super) fn can_borrow(reduction: Reduction, source: &Column) -> bool {
        matches!(
            reduction,
            Reduction::Var { .. } | Reduction::Std { .. } | Reduction::Sem { .. }
        ) && source.as_f64().is_some()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn new_funded(
        reduction: Reduction,
        options: ReductionOptions,
        dtype: DType,
        other: Option<DType>,
        window: usize,
        tokens: SlidingTokens,
        funded: &'f FundedPlan<'_, '_>,
        aux_sink: &mut AllocSink<'_, '_>,
        spill: &'a volas_numeric::SpillBudget,
        source: Option<&'a Column>,
    ) -> Result<Self> {
        super::validate_window(window, 1)?;
        let paired = matches!(reduction, Reduction::Cov { .. } | Reduction::Corr);
        if paired != other.is_some()
            || !numeric(dtype)
            || other.is_some_and(|other| !numeric(other))
        {
            return Err(VolasError::Value(
                "invalid sliding reduction operands".into(),
            ));
        }
        if !matches!(
            reduction,
            Reduction::Sum
                | Reduction::Mean
                | Reduction::Min
                | Reduction::Max
                | Reduction::Var { .. }
                | Reduction::Std { .. }
                | Reduction::Sem { .. }
                | Reduction::Skew
                | Reduction::Kurt
                | Reduction::Cov { .. }
                | Reduction::Corr
        ) {
            return Err(VolasError::Value("unsupported sliding reduction".into()));
        }
        let borrowed = source
            .filter(|col| Self::can_borrow(reduction, col))
            .and_then(|col| col.as_f64().map(|data| (col, data)));
        let rows = funded.alloc_scratch(tokens.rows)?;
        let accumulator = match reduction {
            Reduction::Sum if integer(dtype) => Accumulator::Integer(0),
            Reduction::Sum => Accumulator::Sum(SliceSum::default()),
            Reduction::Mean => Accumulator::Mean {
                narrow: Csum::default(),
                exact: Numerator::default(),
            },
            Reduction::Min | Reduction::Max => Accumulator::Extreme(
                funded.alloc_scratch(tokens.extreme.expect("extreme deque token"))?,
            ),
            Reduction::Cov { .. } | Reduction::Corr => Accumulator::Pair(
                SlidingPairState::with_budget(spill),
                DirectScratch::new(tokens.pair.expect("pair scratch tokens"), funded, aux_sink)?,
            ),
            Reduction::Skew | Reduction::Kurt => Accumulator::Power(
                SlidingPowerState::with_budget(spill),
                DirectScratch::new(tokens.power.expect("power scratch tokens"), funded, aux_sink)?,
            ),
            _ => Accumulator::Variance(FixedVariance::new()),
        };
        let result_dtype = match reduction {
            Reduction::Sum if integer(dtype) => DType::I64,
            Reduction::Sum | Reduction::Min | Reduction::Max => dtype,
            _ => DType::F64,
        };
        Ok(Self {
            reduction,
            options,
            dtype,
            other,
            result_dtype,
            window,
            borrowed,
            rows,
            active: 0,
            last: None,
            inserted: 0,
            present: 0,
            gaps: 0,
            nans: 0,
            positive: 0,
            negative: 0,
            spill,
            accumulator,
        })
    }

    pub(super) fn insert(
        &mut self,
        row: usize,
        observation: SlidingObservation,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<()> {
        if self.active == self.window || self.last.is_some_and(|last| row <= last) {
            return Err(VolasError::Value(
                "sliding observations must enter in row order".into(),
            ));
        }
        if self.borrowed.is_some() && row != self.inserted {
            return Err(VolasError::Value(
                "borrowed sliding observations must enter contiguously".into(),
            ));
        }
        let entry = self.classify(row, observation)?;
        self.update(entry, true, sink)?;
        if self.borrowed.is_none() {
            self.rows.try_push_back(entry, sink)?;
        }
        self.active += 1;
        self.last = Some(row);
        self.inserted += 1;
        Ok(())
    }

    pub(super) fn remove(
        &mut self,
        row: usize,
        observation: SlidingObservation,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<()> {
        let entry = if let Some((col, data)) = self.borrowed {
            let first = self
                .inserted
                .checked_sub(self.active)
                .filter(|_| self.active > 0)
                .ok_or_else(|| {
                    VolasError::Value(
                        "sliding removal does not match the oldest observation".into(),
                    )
                })?;
            let expected = if col.is_valid(first) {
                SlidingObservation::Single(Scalar::F64(data[first]))
            } else {
                SlidingObservation::Single(Scalar::NA(DType::F64))
            };
            if row != first || !equal(expected, observation) {
                return Err(VolasError::Value(
                    "sliding removal does not match the oldest observation".into(),
                ));
            }
            self.classify(row, observation)?
        } else {
            self.rows
                .front()
                .copied()
                .filter(|entry| entry.row == row && equal(entry.original, observation))
                .ok_or_else(|| {
                    VolasError::Value(
                        "sliding removal does not match the oldest observation".into(),
                    )
                })?
        };
        self.update(entry, false, sink)?;
        if self.borrowed.is_none() {
            self.rows.pop_front();
        }
        self.active -= 1;
        Ok(())
    }

    fn classify(&self, row: usize, original: SlidingObservation) -> Result<Entry> {
        let (left, right) = match original {
            SlidingObservation::Single(value) => (value, None),
            SlidingObservation::Pair(left, right) => (left, Some(right)),
        };
        if left.dtype() != self.dtype || right.as_ref().map(Scalar::dtype) != self.other {
            return Err(VolasError::Value(
                "sliding observation dtype differs from the request".into(),
            ));
        }
        let class = joint_cell_fact(
            std::iter::once(CellFact::of_scalar(left)).chain(right.map(CellFact::of_scalar)),
        );
        if class == JointCellFact::Nan && self.options.nan_policy == NanPolicy::Raise {
            return Err(crate::missing::nan_input_error_at_row(row));
        }
        let (x, y) = if matches!(class, JointCellFact::Finite)
            && !matches!(
                &self.accumulator,
                Accumulator::Integer(_) | Accumulator::Extreme(_)
            ) {
            (
                project(left)?,
                right.map(project).transpose()?.unwrap_or(0.0),
            )
        } else {
            (0.0, 0.0)
        };
        Ok(Entry {
            row,
            original,
            class,
            x,
            y,
        })
    }

    fn update(&mut self, entry: Entry, entering: bool, sink: &mut AllocSink<'_, '_>) -> Result<()> {
        volas_numeric::fma_dispatch! {
        #[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
        fn update(this: &mut SlidingReduction<'_, '_>, entry: Entry, entering: bool, sink: &mut AllocSink<'_, '_>) -> Result<()> {
            let count = |n: &mut usize| if entering { *n += 1 } else { *n -= 1 };
            match entry.class {
                JointCellFact::Na => { count(&mut this.gaps); return Ok(()); }
                JointCellFact::Nan => {
                    if this.options.nan_policy != NanPolicy::Omit {
                        count(&mut this.present);
                        count(&mut this.nans);
                    }
                    return Ok(());
                }
                class => {
                    count(&mut this.present);
                    if matches!(class, JointCellFact::PositiveInfinity | JointCellFact::MixedInfinity) { count(&mut this.positive); }
                    if matches!(class, JointCellFact::NegativeInfinity | JointCellFact::MixedInfinity) { count(&mut this.negative); }
                    if class != JointCellFact::Finite && !matches!(&this.accumulator, Accumulator::Extreme(_)) {
                        return Ok(());
                    }
                }
            }
            let sign = if entering { 1.0 } else { -1.0 };
            match &mut this.accumulator {
                Accumulator::Integer(sum) => {
                    let value = i128::from(as_integer(left(entry.original)));
                    if entering { *sum += value; } else { *sum -= value; }
                }
                Accumulator::Sum(total) => {
                    total.add(sign * entry.x);
                }
                Accumulator::Mean { narrow, exact } => {
                    narrow.add(sign * entry.x);
                    exact.add_product(sign * entry.x, 1);
                    if this.present == 0 { *narrow = Csum::default(); }
                }
                Accumulator::Extreme(queue) => {
                    let value = left(entry.original);
                    if entering {
                        let better = if this.reduction == Reduction::Min { Ordering::Less } else { Ordering::Greater };
                        while queue.back().is_some_and(|&(_, old)| {
                            let order = compare(value, old);
                            order == better || order == Ordering::Equal
                        }) {
                            queue.pop_back();
                        }
                        queue.try_push_back((entry.row, value), sink)?;
                    } else if queue.front().is_some_and(|&(row, _)| row == entry.row) {
                        queue.pop_front();
                    }
                }
                Accumulator::Variance(moments) => moments.update(entry.x, entering),
                Accumulator::Pair(sums, _) => sums
                    .try_update((entry.x, entry.y), entering, this.reduction == Reduction::Corr)
                    .map_err(|_| sink.over_budget_for_spill("window expansion scratch"))?,
                Accumulator::Power(sums, _) => {
                    let result = if this.reduction == Reduction::Kurt {
                        sums.try_update::<true>(entry.x, entering)
                    } else {
                        sums.try_update::<false>(entry.x, entering)
                    };
                    result.map_err(|_| sink.over_budget_for_spill("window expansion scratch"))?;
                }
            }
            Ok(())
        }
        }
        update(self, entry, entering, sink)
    }

    pub(super) fn current(&self, sink: &AllocSink<'_, '_>) -> Result<Scalar> {
        volas_numeric::fma_dispatch! {
        #[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
        fn current(this: &SlidingReduction<'_, '_>, sink: &AllocSink<'_, '_>) -> Result<Scalar> {
            let mathematical = this.reduction.minimum_observations();
            if let Some(value) = volas_core::column::reduce::reduction_special(
                this.result_dtype, this.present, this.gaps != 0, this.nans != 0, this.options, mathematical,
            )? {
                return Ok(value);
            }
            let minimum = mathematical.max(this.options.min_count);
            if this.positive != 0 || this.negative != 0 {
                match this.reduction {
                    Reduction::Min | Reduction::Max => {}
                    Reduction::Mean | Reduction::Sum => {
                        return Ok(this.float(match (this.positive != 0, this.negative != 0) {
                            (true, false) => f64::INFINITY,
                            (false, true) => f64::NEG_INFINITY,
                            _ => f64::NAN,
                        }));
                    }
                    _ => return Ok(Scalar::F64(f64::NAN)),
                }
            }
            Ok(match &this.accumulator {
                Accumulator::Integer(sum) => Scalar::I64(i64::try_from(*sum).map_err(|_| volas_core::numeric::overflow(DType::I64, "sliding sum"))?),
                Accumulator::Sum(total) => {
                    if this.result_dtype == DType::F32 {
                        Scalar::F32(0.0 + total.total_f32())
                    } else {
                        Scalar::F64(0.0 + total.total())
                    }
                }
                Accumulator::Mean { narrow, exact } => {
                    let mean = if narrow.is_exact() {
                        let m = narrow.mean(this.present as f64);
                        if m.is_finite() { m } else { exact.mean([this.present, 1]) }
                    } else {
                        exact.mean([this.present, 1])
                    };
                    Scalar::F64(mean)
                }
                Accumulator::Extreme(queue) => queue.front().expect("an eligible window has an extremum").1,
                Accumulator::Variance(moments) => Scalar::F64(this.variance(moments)),
                Accumulator::Pair(sums, scratch) => {
                    let statistic = match this.reduction {
                        Reduction::Cov { ddof } => PairStatistic::Covariance(ddof),
                        _ => PairStatistic::Correlation,
                    };
                    let value = if this.rows.len() <= super::moments::DIRECT_ROWS {
                        let DirectScratch { values, .. } = &mut *scratch.borrow_mut();
                        let buf = values.as_mut_slice();
                        let mut len = 0usize;
                        for entry in this.rows.iter().filter(|entry| entry.class == JointCellFact::Finite) {
                            buf[len] = (entry.x, entry.y);
                            len += 1;
                        }
                        super::pair::direct_present(&buf[..len], minimum, statistic, this.spill)
                            .map_err(|_| sink.over_budget_for_spill("window expansion scratch"))?
                    } else {
                        sums.try_read(statistic)
                            .map_err(|_| sink.over_budget_for_spill("window expansion scratch"))?
                    };
                    Scalar::F64(value)
                }
                Accumulator::Power(sums, scratch) => {
                    let kurtosis = this.reduction == Reduction::Kurt;
                    let value = if this.rows.len() <= super::moments::DIRECT_ROWS {
                        let DirectScratch { values, normalized } = &mut *scratch.borrow_mut();
                        let buf = values.as_mut_slice();
                        let mut len = 0usize;
                        for entry in this.rows.iter().filter(|entry| entry.class == JointCellFact::Finite) {
                            buf[len] = entry.x;
                            len += 1;
                        }
                        if kurtosis {
                            super::moments::direct_present::<true>(&buf[..len], normalized.as_mut_slice(), minimum, this.spill)
                        } else {
                            super::moments::direct_present::<false>(&buf[..len], normalized.as_mut_slice(), minimum, this.spill)
                        }.map_err(|_| sink.over_budget_for_spill("window expansion scratch"))?
                    } else if kurtosis {
                        sums.try_read::<true>()
                            .map_err(|_| sink.over_budget_for_spill("window expansion scratch"))?
                    } else {
                        sums.try_read::<false>()
                            .map_err(|_| sink.over_budget_for_spill("window expansion scratch"))?
                    };
                    Scalar::F64(value)
                }
            })
        }
        }
        current(self, sink)
    }

    fn variance(&self, moments: &FixedVariance) -> f64 {
        let (ddof, kind) = match self.reduction {
            Reduction::Var { ddof } => (ddof, Dispersion::Variance),
            Reduction::Std { ddof } => (ddof, Dispersion::StandardDeviation),
            Reduction::Sem { ddof } => (ddof, Dispersion::StandardError),
            _ => unreachable!("variance reduction"),
        };
        moments.readout(self.present)
            .and_then(|sample| sample.project(ddof, kind))
            .unwrap_or(f64::NAN)
    }

    fn float(&self, value: f64) -> Scalar {
        if self.result_dtype == DType::F32 {
            Scalar::F32(value as f32)
        } else {
            Scalar::F64(value)
        }
    }
}

fn numeric(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::F32 | DType::F64 | DType::I32 | DType::I64 | DType::Bool
    )
}
fn integer(dtype: DType) -> bool {
    matches!(dtype, DType::I32 | DType::I64 | DType::Bool)
}

fn left(observation: SlidingObservation) -> Scalar {
    match observation {
        SlidingObservation::Single(left) | SlidingObservation::Pair(left, _) => left,
    }
}

fn equal(a: SlidingObservation, b: SlidingObservation) -> bool {
    let eq = |a, b| match (a, b) {
        (Scalar::F64(a), Scalar::F64(b)) => a.to_bits() == b.to_bits(),
        (Scalar::F32(a), Scalar::F32(b)) => a.to_bits() == b.to_bits(),
        _ => a == b,
    };
    match (a, b) {
        (SlidingObservation::Single(a), SlidingObservation::Single(b)) => eq(a, b),
        (SlidingObservation::Pair(x, y), SlidingObservation::Pair(a, b)) => eq(x, a) && eq(y, b),
        _ => false,
    }
}

fn as_integer(value: Scalar) -> i64 {
    match value {
        Scalar::I64(value) => value,
        Scalar::I32(value) => i64::from(value),
        Scalar::Bool(value) => i64::from(value),
        _ => unreachable!("integer reduction operands"),
    }
}

pub(super) fn project(value: Scalar) -> Result<f64> {
    Ok(match value {
        Scalar::F64(value) => value,
        Scalar::F32(value) => f64::from(value),
        Scalar::I64(value) if !volas_core::numeric::in_f64_domain(value) => {
            return Err(volas_core::numeric::outside_f64_domain(
                value,
                "sliding reduction",
            ));
        }
        Scalar::NA(_) => unreachable!("a participating numeric observation"),
        value => as_integer(value) as f64,
    })
}

fn compare(value: Scalar, old: Scalar) -> Ordering {
    if integer(value.dtype()) {
        return as_integer(value).cmp(&as_integer(old));
    }
    project(value)
        .expect("float")
        .partial_cmp(&project(old).expect("float"))
        .expect("ordered numeric observations")
}

#[cfg(test)]
mod tests {
    use super::*;
    use volas_core::MemoryBudget;

    #[test]
    fn exact_integer_min_and_sum_remove_the_original_scalar() {
        let mut budget = MemoryBudget::tracked();
        let ledger = budget.ledger();
        let mut scope = budget.scope();
        let mut aux_budget = ledger.open_budget();
        let mut aux_scope = aux_budget.scope();
        let mut sink = aux_scope.sink("sliding test workspace");
        let spill = sink.admit_wide_spill().unwrap();
        let options = ReductionOptions::default();
        let large = SlidingObservation::Single(Scalar::I64((1 << 54) + 1));
        let next = SlidingObservation::Single(Scalar::I64((1 << 54) + 2));

        let mut min_plan = AllocPlan::empty();
        let min_tokens = SlidingTokens::plan_scratch(Reduction::Min, None, 2, &mut min_plan).unwrap();
        let min_funded = min_plan.fund(&mut scope, "sliding test workspace", 2).unwrap();
        let mut min = SlidingReduction::new_funded(
            Reduction::Min, options, DType::I64, None, 2, min_tokens, &min_funded, &mut sink, &spill, None,
        )
        .unwrap();
        min.insert(1, large, &mut sink).unwrap();
        min.insert(2, next, &mut sink).unwrap();
        assert_eq!(min.current(&sink).unwrap(), left(large));
        assert!(min.remove(1, next, &mut sink).is_err());
        assert_eq!(min.current(&sink).unwrap(), left(large));
        min.remove(1, large, &mut sink).unwrap();
        assert_eq!(min.current(&sink).unwrap(), left(next));
        drop(min);
        drop(min_funded);

        let mut sum_plan = AllocPlan::empty();
        let sum_tokens = SlidingTokens::plan_scratch(Reduction::Sum, None, 2, &mut sum_plan).unwrap();
        let sum_funded = sum_plan.fund(&mut scope, "sliding test workspace", 2).unwrap();
        let mut sum = SlidingReduction::new_funded(
            Reduction::Sum, options, DType::I64, None, 2, sum_tokens, &sum_funded, &mut sink, &spill, None,
        )
        .unwrap();
        sum.insert(1, large, &mut sink).unwrap();
        sum.insert(2, next, &mut sink).unwrap();
        assert_eq!(sum.current(&sink).unwrap(), Scalar::I64((1 << 55) + 3));
        sum.remove(1, large, &mut sink).unwrap();
        assert_eq!(sum.current(&sink).unwrap(), left(next));
    }

    #[test]
    fn pair_admission_raises_only_for_joint_observations_and_rejects_wrong_removal() {
        let mut budget = MemoryBudget::tracked();
        let ledger = budget.ledger();
        let mut scope = budget.scope();
        let mut aux_budget = ledger.open_budget();
        let mut aux_scope = aux_budget.scope();
        let mut sink = aux_scope.sink("sliding test workspace");
        let spill = sink.admit_wide_spill().unwrap();
        let options = ReductionOptions {
            nan_policy: NanPolicy::Raise,
            ..ReductionOptions::default()
        };
        let mut plan = AllocPlan::empty();
        let tokens = SlidingTokens::plan_scratch(Reduction::Cov { ddof: 1 }, None, 3, &mut plan).unwrap();
        let funded = plan.fund(&mut scope, "sliding test workspace", 3).unwrap();
        let mut cov = SlidingReduction::new_funded(
            Reduction::Cov { ddof: 1 },
            options,
            DType::F64,
            Some(DType::F64),
            3,
            tokens,
            &funded,
            &mut sink,
            &spill,
            None,
        )
        .unwrap();
        let omitted = SlidingObservation::Pair(Scalar::F64(f64::NAN), Scalar::NA(DType::F64));
        let pair = |a, b| SlidingObservation::Pair(Scalar::F64(a), Scalar::F64(b));
        cov.insert(4, omitted, &mut sink).unwrap();
        cov.insert(5, pair(1.0, 2.0), &mut sink).unwrap();
        assert!(cov.insert(6, pair(f64::NAN, 2.0), &mut sink).is_err());
        assert_eq!(cov.current(&sink).unwrap(), Scalar::NA(DType::F64));
        cov.insert(6, pair(4.0, 8.0), &mut sink).unwrap();
        assert_eq!(cov.current(&sink).unwrap(), Scalar::F64(9.0));
        assert!(cov.remove(4, pair(1.0, 2.0), &mut sink).is_err());
        cov.remove(4, omitted, &mut sink).unwrap();
        assert_eq!(cov.current(&sink).unwrap(), Scalar::F64(9.0));
        cov.remove(5, pair(1.0, 2.0), &mut sink).unwrap();
        assert_eq!(cov.current(&sink).unwrap(), Scalar::NA(DType::F64));
    }

    #[test]
    fn pair_and_power_respect_spill_budget() {
        let window = super::super::moments::DIRECT_ROWS + 4;
        let mut budget = MemoryBudget::tracked();
        let ledger = budget.ledger();
        let mut scope = budget.scope();
        let mut aux_budget = ledger.open_budget();
        let mut aux_scope = aux_budget.scope();
        let mut sink = aux_scope.sink("tight spill workspace");
        let zero_spill = volas_numeric::SpillBudget::new(0);
        let options = ReductionOptions::default();

        let mut corr_plan = AllocPlan::empty();
        let corr_tokens = SlidingTokens::plan_scratch(Reduction::Corr, None, window, &mut corr_plan).unwrap();
        let corr_funded = corr_plan.fund(&mut scope, "tight spill workspace", window).unwrap();
        let mut corr = SlidingReduction::new_funded(
            Reduction::Corr,
            options,
            DType::F64,
            Some(DType::F64),
            window,
            corr_tokens,
            &corr_funded,
            &mut sink,
            &zero_spill,
            None,
        )
        .unwrap();
        let mut pair_err = None;
        for i in 0..window {
            let exp = -200 + ((i as i32 * 13) % 400);
            let x = 2.0_f64.powi(exp) * (1.0 + (i as f64) * 1e-6);
            let y = 2.0_f64.powi(-exp) * (1.0 + (i as f64) * 2e-6);
            if let Err(err) = corr.insert(i, SlidingObservation::Pair(Scalar::F64(x), Scalar::F64(y)), &mut sink) {
                pair_err = Some(err);
                break;
            }
        }
        let pair_err = pair_err.or_else(|| corr.current(&sink).err());
        assert!(
            matches!(pair_err, Some(VolasError::Memory(_))),
            "expected Memory error for Pair with zero spill budget, got {pair_err:?}"
        );
        drop(corr);
        drop(corr_funded);

        let mut kurt_plan = AllocPlan::empty();
        let kurt_tokens = SlidingTokens::plan_scratch(Reduction::Kurt, None, window, &mut kurt_plan).unwrap();
        let kurt_funded = kurt_plan.fund(&mut scope, "tight spill workspace", window).unwrap();
        let mut kurt = SlidingReduction::new_funded(
            Reduction::Kurt,
            options,
            DType::F64,
            None,
            window,
            kurt_tokens,
            &kurt_funded,
            &mut sink,
            &zero_spill,
            None,
        )
        .unwrap();
        let mut power_err = None;
        for i in 0..window {
            let exp = -70 + ((i as i32 * 11) % 140);
            let x = 2.0_f64.powi(exp) * (1.0 + (i as f64) * 1e-6);
            if let Err(err) = kurt.insert(i, SlidingObservation::Single(Scalar::F64(x)), &mut sink) {
                power_err = Some(err);
                break;
            }
        }
        let power_err = power_err.or_else(|| kurt.current(&sink).err());
        assert!(
            matches!(power_err, Some(VolasError::Memory(_))),
            "expected Memory error for Power with zero spill budget, got {power_err:?}"
        );
    }
}
