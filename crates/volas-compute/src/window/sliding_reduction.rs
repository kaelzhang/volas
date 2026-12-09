//! Fixed-window reductions over the original typed operands.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::VecDeque;

use volas_core::materialization::AdmittedWorkspace;
use volas_core::{DType, NanPolicy, Reduction, ReductionOptions, Result, Scalar, VolasError};
use volas_numeric::exact::{Csum, SliceSum, comoment};
use volas_numeric::wide::Wide;
use crate::missing::WindowClass;
use crate::resume::exact_average::Numerator;
use volas_numeric::window::{PairStatistic, SlidingPairSums, SlidingPowerSums, UnanchoredVariance, variance_from_moment};

#[derive(Clone, Copy)]
pub(super) enum SlidingObservation {
    Single(Scalar),
    Pair(Scalar, Scalar),
}

#[derive(Clone, Copy)]
struct Entry {
    row: usize,
    original: SlidingObservation,
    class: WindowClass,
    x: f64,
    y: f64,
}

#[allow(clippy::large_enum_variant, reason = "retain inline storage without an additional heap allocation")]
enum Accumulator {
    Integer(i128),
    Sum { total: SliceSum, narrow: Csum, exact: Numerator },
    Extreme(VecDeque<(usize, Scalar)>),
    Variance { narrow: [Csum; 3], recovery: RefCell<VarianceRecovery> },
    Pair(SlidingPairSums, RefCell<DirectScratch<(f64, f64)>>),
    Power(SlidingPowerSums, RefCell<DirectScratch<f64>>),
}

// Retain the scaled moment between consecutive reads. The old first entry
// supplies the departing observation after the deque has removed it.
struct VarianceRecovery {
    moment: UnanchoredVariance<'static>,
    base: usize,
    first: usize,
    end: usize,
    removed: Option<Entry>,
}

impl VarianceRecovery {
    fn new() -> Self {
        Self { moment: UnanchoredVariance::with_budget(None), base: 0, first: 0, end: 0, removed: None }
    }

    fn read(&mut self, rows: &VecDeque<Entry>, end: usize, window: usize) -> Result<Wide> {
        let first = end - rows.len();
        if self.end != end || self.first != first {
            let continued = self.end.checked_add(1) == Some(end)
                && first == self.base.max(end.saturating_sub(window))
                && (self.first == first || self.first + 1 == first && self.removed.is_some());
            if !continued {
                self.moment = UnanchoredVariance::with_budget(None);
                self.base = first;
            }
            let base = self.base;
            self.moment.try_advance(end - base - 1, window, end - base, &|index| {
                let index = base + index;
                let entry = if index < first {
                    self.removed.as_ref().expect("the previous window supplies its departing entry")
                } else {
                    &rows[index - first]
                };
                if entry.class == WindowClass::Finite { entry.x } else { f64::NAN }
            }).map_err(super::operation::spill_error)?;
            self.first = first;
            self.end = end;
        }
        self.moment.try_moment().map_err(super::operation::spill_error)
    }
}

struct DirectScratch<T> {
    values: Vec<T>,
    normalized: Vec<T>,
}

impl<T> DirectScratch<T> {
    fn new(window: usize, workspace: &AdmittedWorkspace, resident: u128) -> Result<RefCell<Self>> {
        let capacity = window.min(super::moments::DIRECT_ROWS);
        let values = workspace.alloc_vec::<T>(capacity, resident)?;
        let normalized = workspace.alloc_vec(capacity, resident + values.capacity() as u128 * size_of::<T>() as u128)?;
        Ok(RefCell::new(Self { values, normalized }))
    }
}

pub(super) struct SlidingReduction {
    reduction: Reduction,
    options: ReductionOptions,
    dtype: DType,
    other: Option<DType>,
    result_dtype: DType,
    window: usize,
    rows: VecDeque<Entry>,
    last: Option<usize>,
    inserted: usize,
    present: usize,
    gaps: usize,
    nans: usize,
    positive: usize,
    negative: usize,
    accumulator: Accumulator,
}

impl SlidingReduction {
    pub(super) fn workspace_bytes(reduction: Reduction, window: usize) -> u128 {
        let rows = window as u128 * size_of::<Entry>() as u128;
        let scratch = match reduction {
            Reduction::Min | Reduction::Max => window as u128 * size_of::<(usize, Scalar)>() as u128,
            // Exact expansions use a finite exponent span for degree 2/4 and
            // have scratch that can coexist with the removable accumulators.
            Reduction::Cov { .. } | Reduction::Corr | Reduction::Skew | Reduction::Kurt
            | Reduction::Var { .. } | Reduction::Std { .. } | Reduction::Sem { .. } => {
                window.min(1024) as u128 * 64 * size_of::<Wide>() as u128
                    + window.min(super::moments::DIRECT_ROWS) as u128 * 2 * size_of::<(f64, f64)>() as u128
            }
            _ => 0,
        };
        rows + scratch
    }

    pub(super) fn new(reduction: Reduction, options: ReductionOptions, dtype: DType,
        other: Option<DType>, window: usize, workspace: &AdmittedWorkspace) -> Result<Self> {
        if window == 0 { return Err(VolasError::Value("window must be positive".into())); }
        let paired = matches!(reduction, Reduction::Cov { .. } | Reduction::Corr);
        if paired != other.is_some() || !numeric(dtype) || other.is_some_and(|other| !numeric(other)) {
            return Err(VolasError::Value("invalid sliding reduction operands".into()));
        }
        if !matches!(reduction, Reduction::Sum | Reduction::Mean | Reduction::Min | Reduction::Max
            | Reduction::Var { .. } | Reduction::Std { .. } | Reduction::Sem { .. } | Reduction::Skew
            | Reduction::Kurt | Reduction::Cov { .. } | Reduction::Corr)
        {
            return Err(VolasError::Value("unsupported sliding reduction".into()));
        }
        workspace.check(window, Self::workspace_bytes(reduction, window))?;
        let mut rows = VecDeque::new();
        reserve(&mut rows, window)?;
        let resident = rows.capacity() as u128 * size_of::<Entry>() as u128;
        let accumulator = match reduction {
            Reduction::Sum if integer(dtype) => Accumulator::Integer(0),
            Reduction::Sum | Reduction::Mean => Accumulator::Sum { total: SliceSum::default(), narrow: Csum::default(), exact: Numerator::default() },
            Reduction::Min | Reduction::Max => {
                let mut queue = VecDeque::new();
                reserve(&mut queue, window)?;
                Accumulator::Extreme(queue)
            }
            Reduction::Cov { .. } | Reduction::Corr => {
                Accumulator::Pair(SlidingPairSums::default(), DirectScratch::new(window, workspace, resident)?)
            }
            Reduction::Skew | Reduction::Kurt => {
                Accumulator::Power(SlidingPowerSums::default(), DirectScratch::new(window, workspace, resident)?)
            }
            _ => Accumulator::Variance { narrow: [Csum::default(); 3], recovery: RefCell::new(VarianceRecovery::new()) },
        };
        let result_dtype = match reduction {
            Reduction::Sum if integer(dtype) => DType::I64,
            Reduction::Sum | Reduction::Min | Reduction::Max => dtype,
            _ => DType::F64,
        };
        Ok(Self { reduction, options, dtype, other, result_dtype, window, rows, last: None, inserted: 0, present: 0,
            gaps: 0, nans: 0, positive: 0, negative: 0, accumulator })
    }

    pub(super) fn insert(&mut self, row: usize, observation: SlidingObservation) -> Result<()> {
        if self.rows.len() == self.window || self.last.is_some_and(|last| row <= last) {
            return Err(VolasError::Value("sliding observations must enter in row order".into()));
        }
        let entry = self.classify(row, observation)?;
        self.update(entry, true);
        self.rows.push_back(entry);
        self.last = Some(row);
        self.inserted += 1;
        Ok(())
    }

    pub(super) fn remove(&mut self, row: usize, observation: SlidingObservation) -> Result<()> {
        let entry = self.rows.front().copied().filter(|entry| entry.row == row && equal(entry.original, observation))
            .ok_or_else(|| VolasError::Value("sliding removal does not match the oldest observation".into()))?;
        self.update(entry, false);
        if let Accumulator::Variance { recovery, .. } = &mut self.accumulator {
            recovery.get_mut().removed = Some(entry);
        }
        self.rows.pop_front();
        Ok(())
    }

    fn classify(&self, row: usize, original: SlidingObservation) -> Result<Entry> {
        let (left, right) = match original {
            SlidingObservation::Single(value) => (value, None),
            SlidingObservation::Pair(left, right) => (left, Some(right)),
        };
        if left.dtype() != self.dtype || right.as_ref().map(Scalar::dtype) != self.other {
            return Err(VolasError::Value("sliding observation dtype differs from the request".into()));
        }
        let class = WindowClass::joint(std::iter::once(WindowClass::scalar(left))
            .chain(right.map(WindowClass::scalar)));
        if class == WindowClass::Nan && self.options.nan_policy == NanPolicy::Raise {
            return Err(VolasError::Value("NaN in a participating window observation".into()));
        }
        let (x, y) = if matches!(class, WindowClass::Finite) && !matches!(&self.accumulator, Accumulator::Integer(_) | Accumulator::Extreme(_)) {
            (project(left)?, right.map(project).transpose()?.unwrap_or(0.0))
        } else { (0.0, 0.0) };
        Ok(Entry { row, original, class, x, y })
    }

    fn update(&mut self, entry: Entry, entering: bool) {
        volas_numeric::fma_dispatch! {
        #[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
        fn update(this: &mut SlidingReduction, entry: Entry, entering: bool) {
            #[cfg(test)]
            super::tests::count_statistic_work(1);
            let count = |n: &mut usize| if entering { *n += 1 } else { *n -= 1 };
            match entry.class {
                WindowClass::Gap => { count(&mut this.gaps); return; }
                WindowClass::Nan => {
                    if this.options.nan_policy != NanPolicy::Omit {
                        count(&mut this.present);
                        count(&mut this.nans);
                    }
                    return;
                }
                class => {
                    count(&mut this.present);
                    if matches!(class, WindowClass::Positive | WindowClass::Mixed) { count(&mut this.positive); }
                    if matches!(class, WindowClass::Negative | WindowClass::Mixed) { count(&mut this.negative); }
                    if class != WindowClass::Finite && !matches!(&this.accumulator, Accumulator::Extreme(_)) {
                        return;
                    }
                }
            }
            let sign = if entering { 1.0 } else { -1.0 };
            match &mut this.accumulator {
                Accumulator::Integer(sum) => {
                    let value = i128::from(as_integer(left(entry.original)));
                    if entering { *sum += value; } else { *sum -= value; }
                }
                Accumulator::Sum { total, narrow, exact } => {
                    total.add(sign * entry.x);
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
                        queue.push_back((entry.row, value));
                    } else if queue.front().is_some_and(|&(row, _)| row == entry.row) {
                        queue.pop_front();
                    }
                }
                Accumulator::Variance { narrow, .. } => {
                    for (total, term) in narrow.iter_mut().zip(volas_numeric::exact::square_terms(entry.x)) {
                        total.add(sign * term);
                    }
                    if this.present == 0 { *narrow = [Csum::default(); 3]; }
                }
                Accumulator::Pair(sums, _) => sums.update((entry.x, entry.y), entering, this.reduction == Reduction::Corr),
                Accumulator::Power(sums, _) => {
                    if this.reduction == Reduction::Kurt { sums.update::<true>(entry.x, entering); }
                    else { sums.update::<false>(entry.x, entering); }
                }
            }
        }
        }
        update(self, entry, entering)
    }

    pub(super) fn current(&self) -> Result<Scalar> {
        volas_numeric::fma_dispatch! {
        #[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
        fn current(this: &SlidingReduction) -> Result<Scalar> {
            let minimum = this.options.min_count.max(match this.reduction {
                Reduction::Sum => 0,
                Reduction::Cov { ddof } | Reduction::Var { ddof } | Reduction::Std { ddof } | Reduction::Sem { ddof } => ddof.saturating_add(1),
                Reduction::Corr => 2,
                Reduction::Skew => 3,
                Reduction::Kurt => 4,
                _ => 1,
            });
            if this.present < minimum || (!this.options.skipna && this.gaps != 0) {
                return Ok(Scalar::NA(this.result_dtype));
            }
            if this.nans != 0 {
                return Ok(this.float(f64::NAN));
            }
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
                Accumulator::Sum { total, narrow, exact } => {
                    match this.reduction {
                        Reduction::Sum if this.result_dtype == DType::F32 => Scalar::F32(0.0 + total.total_f32()),
                        Reduction::Sum => Scalar::F64(0.0 + total.total()),
                        Reduction::Mean => {
                            let mean = if narrow.is_exact() {
                                narrow.mean(this.present as f64)
                            } else {
                                exact.mean([this.present, 1])
                            };
                            Scalar::F64(mean)
                        }
                        _ => unreachable!(),
                    }
                }
                Accumulator::Extreme(queue) => queue.front().expect("an eligible window has an extremum").1,
                Accumulator::Variance { narrow, recovery } => Scalar::F64(this.variance(narrow, recovery)?),
                Accumulator::Pair(sums, scratch) => {
                    let statistic = match this.reduction {
                        Reduction::Cov { ddof } => PairStatistic::Covariance(ddof),
                        _ => PairStatistic::Correlation,
                    };
                    let value = if this.rows.len() <= super::moments::DIRECT_ROWS {
                        let DirectScratch { values, normalized } = &mut *scratch.borrow_mut();
                        values.clear();
                        values.extend(this.rows.iter().filter(|entry| entry.class == WindowClass::Finite)
                            .map(|entry| (entry.x, entry.y)));
                        super::pair::direct_present(values, minimum, statistic, normalized, None)
                            .map_err(super::operation::spill_error)?
                    } else {
                        sums.read(statistic)
                    };
                    Scalar::F64(value)
                }
                Accumulator::Power(sums, scratch) => {
                    let kurtosis = this.reduction == Reduction::Kurt;
                    let value = if this.rows.len() <= super::moments::DIRECT_ROWS {
                        let DirectScratch { values, normalized } = &mut *scratch.borrow_mut();
                        values.clear();
                        values.extend(this.rows.iter().filter(|entry| entry.class == WindowClass::Finite)
                            .map(|entry| entry.x));
                        if kurtosis {
                            super::moments::direct_present::<true>(values, normalized, minimum, None)
                        } else {
                            super::moments::direct_present::<false>(values, normalized, minimum, None)
                        }.map_err(super::operation::spill_error)?
                    } else if kurtosis {
                        sums.read::<true>()
                    } else {
                        sums.read::<false>()
                    };
                    Scalar::F64(value)
                }
            })
        }
        }
        current(self)
    }

    fn variance(&self, narrow: &[Csum; 3], recovery: &RefCell<VarianceRecovery>) -> Result<f64> {
        volas_numeric::fma_dispatch! {
        #[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
        fn variance(this: &SlidingReduction, narrow: &[Csum; 3], recovery: &RefCell<VarianceRecovery>) -> Result<f64> {
            let ddof = match this.reduction {
                Reduction::Var { ddof } | Reduction::Std { ddof } | Reduction::Sem { ddof } => ddof,
                _ => unreachable!(),
            };
            let n = this.present;
            let nf = n as f64;
            let moment = comoment(nf, narrow[0].words(), narrow[0].words(), &narrow[1..]);
            let finish = |value: f64| match this.reduction {
                Reduction::Sem { .. } => (value / nf).sqrt(),
                Reduction::Std { .. } => value.sqrt(),
                _ => value,
            };
            if narrow.iter().all(Csum::is_exact) && volas_numeric::ieee::trusted(moment) {
                return Ok(finish(moment / (nf * (n - ddof) as f64)));
            }
            let moment = recovery.borrow_mut().read(&this.rows, this.inserted, this.window)?;
            let (normalize, root) = match this.reduction {
                Reduction::Var { .. } => (2, false),
                _ => (1, true),
            };
            Ok(variance_from_moment(moment, n, ddof, normalize, &|value, count| {
                if matches!(this.reduction, Reduction::Sem { .. }) { return (value / count as f64).sqrt(); }
                if root { value.sqrt() } else { value }
            }))
        }
        }
        variance(self, narrow, recovery)
    }

    fn float(&self, value: f64) -> Scalar {
        if self.result_dtype == DType::F32 { Scalar::F32(value as f32) } else { Scalar::F64(value) }
    }
}

fn numeric(dtype: DType) -> bool { matches!(dtype, DType::F32 | DType::F64 | DType::I32 | DType::I64 | DType::Bool) }
fn integer(dtype: DType) -> bool { matches!(dtype, DType::I32 | DType::I64 | DType::Bool) }

fn reserve<T>(rows: &mut VecDeque<T>, window: usize) -> Result<()> {
    rows.try_reserve_exact(window).map_err(|_| VolasError::Memory("cannot reserve sliding observations".into()))
}

fn left(observation: SlidingObservation) -> Scalar {
    match observation { SlidingObservation::Single(left) | SlidingObservation::Pair(left, _) => left }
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
            return Err(volas_core::numeric::outside_f64_domain(value, "sliding reduction"));
        }
        Scalar::NA(_) => unreachable!("a participating numeric observation"),
        value => as_integer(value) as f64,
    })
}

fn compare(value: Scalar, old: Scalar) -> Ordering {
    if integer(value.dtype()) { return as_integer(value).cmp(&as_integer(old)); }
    project(value).expect("float").partial_cmp(&project(old).expect("float")).expect("ordered numeric observations")
}

#[cfg(test)]
mod tests {
    use super::*;
    use volas_core::{MaterializationPlan, MemoryBudget};

    fn workspace() -> AdmittedWorkspace {
        let mut plan = MaterializationPlan::new("sliding test workspace", 8);
        let slot = plan.push_workspace(0, 65536);
        let mut plan = plan.admit(&mut MemoryBudget::host_default()).unwrap();
        let space = plan.workspace(slot).unwrap();
        plan.finish();
        space
    }

    #[test]
    fn exact_integer_min_and_sum_remove_the_original_scalar() {
        let space = workspace();
        let options = ReductionOptions::default();
        let large = SlidingObservation::Single(Scalar::I64((1 << 54) + 1));
        let next = SlidingObservation::Single(Scalar::I64((1 << 54) + 2));
        let mut min = SlidingReduction::new(Reduction::Min, options, DType::I64, None, 2, &space).unwrap();
        min.insert(1, large).unwrap();
        min.insert(2, next).unwrap();
        assert_eq!(min.current().unwrap(), left(large));
        assert!(min.remove(1, next).is_err());
        assert_eq!(min.current().unwrap(), left(large));
        min.remove(1, large).unwrap();
        assert_eq!(min.current().unwrap(), left(next));
        let mut sum = SlidingReduction::new(Reduction::Sum, options, DType::I64, None, 2, &space).unwrap();
        sum.insert(1, large).unwrap();
        sum.insert(2, next).unwrap();
        assert_eq!(sum.current().unwrap(), Scalar::I64((1 << 55) + 3));
        sum.remove(1, large).unwrap();
        assert_eq!(sum.current().unwrap(), left(next));
    }

    #[test]
    fn pair_admission_raises_only_for_joint_observations_and_rejects_wrong_removal() {
        let space = workspace();
        let options = ReductionOptions { nan_policy: NanPolicy::Raise, ..ReductionOptions::default() };
        let mut cov = SlidingReduction::new(Reduction::Cov { ddof: 1 }, options, DType::F64, Some(DType::F64), 3, &space).unwrap();
        let omitted = SlidingObservation::Pair(Scalar::F64(f64::NAN), Scalar::NA(DType::F64));
        let pair = |a, b| SlidingObservation::Pair(Scalar::F64(a), Scalar::F64(b));
        cov.insert(4, omitted).unwrap();
        cov.insert(5, pair(1.0, 2.0)).unwrap();
        assert!(cov.insert(6, pair(f64::NAN, 2.0)).is_err());
        assert_eq!(cov.current().unwrap(), Scalar::NA(DType::F64));
        cov.insert(6, pair(4.0, 8.0)).unwrap();
        assert_eq!(cov.current().unwrap(), Scalar::F64(9.0));
        assert!(cov.remove(4, pair(1.0, 2.0)).is_err());
        cov.remove(4, omitted).unwrap();
        assert_eq!(cov.current().unwrap(), Scalar::F64(9.0));
        cov.remove(5, pair(1.0, 2.0)).unwrap();
        assert_eq!(cov.current().unwrap(), Scalar::NA(DType::F64));
    }

    #[test]
    fn wide_window_uses_one_insert_and_at_most_one_eviction_per_label() {
        use volas_numeric::exact::work::measure_statistic_work;
        use crate::window::{WindowMetric, WindowRequest};
        use volas_core::Column;

        let column = Column::f64_with((0..2048).map(|row| f64::from(row % 71)).collect(),
            volas_core::Validity::from_valid_iter(2048, (0..2048).map(|row| row != 1024)).unwrap()).unwrap();
        let request = WindowRequest::Trailing {
            window: 513, min_periods: 1, center: false, metric: WindowMetric::Mean,
            options: ReductionOptions::default(),
        };
        let (result, visits) = measure_statistic_work(4096, || request.run(&column, None, &mut MemoryBudget::host_default()));
        assert_eq!(result.unwrap().len(), column.len());
        assert_eq!(visits, 2 * column.len() - 513);
    }

}
