//! Fixed-window reductions over the original typed operands.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::VecDeque;

use crate::missing::WindowClass;
use crate::raw::exact_average::Numerator;
use volas_core::materialization::AdmittedWorkspace;
use volas_core::{Column, DType, NanPolicy, Reduction, ReductionOptions, Result, Scalar, VolasError};
use volas_numeric::exact::{comoment, Csum, SliceSum};
use volas_numeric::wide::Wide;
use volas_numeric::window::{
    variance_from_moment, PairStatistic, SlidingPairState, SlidingPowerState, UnanchoredVariance,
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
    class: WindowClass,
    x: f64,
    y: f64,
}

#[allow(
    clippy::large_enum_variant,
    reason = "retain inline storage without an additional heap allocation"
)]
enum Accumulator<'a> {
    Integer(i128),
    Sum(SliceSum),
    Mean {
        narrow: Csum,
        exact: Numerator,
    },
    Extreme(VecDeque<(usize, Scalar)>),
    Variance {
        narrow: [Csum; 3],
        recovery: RefCell<VarianceRecovery<'a>>,
    },
    Pair(SlidingPairState<'a>, RefCell<DirectScratch<(f64, f64)>>),
    Power(SlidingPowerState<'a>, RefCell<DirectScratch<f64>>),
}

// Retain the scaled moment between consecutive reads. The old first entry
// supplies the departing observation after the deque has removed it.
struct VarianceRecovery<'a> {
    moment: UnanchoredVariance<'a>,
    spill: &'a volas_numeric::SpillBudget,
    base: usize,
    first: usize,
    end: usize,
    removed: Option<Entry>,
}

impl<'a> VarianceRecovery<'a> {
    fn new(spill: &'a volas_numeric::SpillBudget) -> Self {
        Self {
            moment: UnanchoredVariance::with_budget(Some(spill)),
            spill,
            base: 0,
            first: 0,
            end: 0,
            removed: None,
        }
    }

    fn read(
        &mut self,
        rows: &VecDeque<Entry>,
        borrowed: Option<(&Column, &[f64])>,
        active: usize,
        end: usize,
        window: usize,
        workspace: &AdmittedWorkspace,
    ) -> Result<Wide> {
        let first = end - active;
        if self.end != end || self.first != first {
            let continued = self.end.checked_add(1) == Some(end)
                && first == self.base.max(end.saturating_sub(window))
                && (self.first == first
                    || self.first + 1 == first && (borrowed.is_some() || self.removed.is_some()));
            if !continued {
                self.moment = UnanchoredVariance::with_budget(Some(self.spill));
                self.base = first;
            }
            let base = self.base;
            self.moment
                .try_advance(end - base - 1, window, end - base, &|index| {
                    let index = base + index;
                    if let Some((col, data)) = borrowed {
                        if col.is_valid(index) && data[index].is_finite() {
                            data[index]
                        } else {
                            f64::NAN
                        }
                    } else {
                        let entry = if index < first {
                            self.removed
                                .as_ref()
                                .expect("the previous window supplies its departing entry")
                        } else {
                            &rows[index - first]
                        };
                        if entry.class == WindowClass::Finite {
                            entry.x
                        } else {
                            f64::NAN
                        }
                    }
                })
                .map_err(|err| crate::admission::spill_error(workspace, "window expansion scratch", err))?;
            self.first = first;
            self.end = end;
        }
        self.moment
            .try_moment()
            .map_err(|err| crate::admission::spill_error(workspace, "window expansion scratch", err))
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
        let normalized = workspace.alloc_vec(
            capacity,
            resident + values.capacity() as u128 * size_of::<T>() as u128,
        )?;
        Ok(RefCell::new(Self { values, normalized }))
    }
}

pub(super) struct SlidingReduction<'a> {
    reduction: Reduction,
    options: ReductionOptions,
    dtype: DType,
    other: Option<DType>,
    result_dtype: DType,
    window: usize,
    borrowed: Option<(&'a Column, &'a [f64])>,
    rows: VecDeque<Entry>,
    active: usize,
    last: Option<usize>,
    inserted: usize,
    present: usize,
    gaps: usize,
    nans: usize,
    positive: usize,
    negative: usize,
    workspace: &'a AdmittedWorkspace,
    spill: &'a volas_numeric::SpillBudget,
    accumulator: Accumulator<'a>,
}

impl<'a> SlidingReduction<'a> {
    pub(super) fn can_borrow(reduction: Reduction, source: &Column) -> bool {
        matches!(
            reduction,
            Reduction::Var { .. } | Reduction::Std { .. } | Reduction::Sem { .. }
        ) && source.as_f64().is_some()
    }

    pub(super) fn resident_bytes_for(reduction: Reduction, source: &Column, window: usize) -> u128 {
        if Self::can_borrow(reduction, source) {
            return 0;
        }
        Self::resident_bytes(reduction, window)
    }

    pub(super) fn resident_bytes(reduction: Reduction, window: usize) -> u128 {
        let rows = window as u128 * size_of::<Entry>() as u128;
        let scratch = match reduction {
            Reduction::Min | Reduction::Max => {
                window as u128 * size_of::<(usize, Scalar)>() as u128
            }
            Reduction::Cov { .. } | Reduction::Corr => {
                window.min(super::moments::DIRECT_ROWS) as u128
                    * 2
                    * size_of::<(f64, f64)>() as u128
            }
            Reduction::Skew | Reduction::Kurt => {
                window.min(super::moments::DIRECT_ROWS) as u128 * 2 * size_of::<f64>() as u128
            }
            _ => 0,
        };
        rows + scratch
    }

    pub(super) fn workspace_bytes_for(reduction: Reduction, source: &Column, window: usize) -> u128 {
        if Self::can_borrow(reduction, source) {
            return 0;
        }
        Self::workspace_bytes(reduction, window)
    }

    pub(super) fn workspace_bytes(reduction: Reduction, window: usize) -> u128 {
        let rows = window as u128 * size_of::<Entry>() as u128;
        let scratch = match reduction {
            Reduction::Min | Reduction::Max => {
                window as u128 * size_of::<(usize, Scalar)>() as u128
            }
            // Exact expansions use a finite exponent span for degree 2/4 and
            // have scratch that can coexist with the removable accumulators.
            Reduction::Cov { .. }
            | Reduction::Corr
            | Reduction::Skew
            | Reduction::Kurt
            | Reduction::Var { .. }
            | Reduction::Std { .. }
            | Reduction::Sem { .. } => {
                window.min(1024) as u128 * 64 * size_of::<Wide>() as u128
                    + window.min(super::moments::DIRECT_ROWS) as u128
                        * 2
                        * size_of::<(f64, f64)>() as u128
            }
            _ => 0,
        };
        rows + scratch
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        reduction: Reduction,
        options: ReductionOptions,
        dtype: DType,
        other: Option<DType>,
        window: usize,
        workspace: &'a AdmittedWorkspace,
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
        let workspace_needed = if borrowed.is_some() {
            0
        } else {
            Self::workspace_bytes(reduction, window)
        };
        workspace.check(window, workspace_needed)?;
        let mut rows = VecDeque::new();
        if borrowed.is_none() {
            reserve(&mut rows, window)?;
        }
        let resident = rows.capacity() as u128 * size_of::<Entry>() as u128;
        let accumulator = match reduction {
            Reduction::Sum if integer(dtype) => Accumulator::Integer(0),
            Reduction::Sum => Accumulator::Sum(SliceSum::default()),
            Reduction::Mean => Accumulator::Mean {
                narrow: Csum::default(),
                exact: Numerator::default(),
            },
            Reduction::Min | Reduction::Max => {
                let mut queue = VecDeque::new();
                reserve(&mut queue, window)?;
                Accumulator::Extreme(queue)
            }
            Reduction::Cov { .. } | Reduction::Corr => Accumulator::Pair(
                SlidingPairState::with_budget(Some(spill)),
                DirectScratch::new(window, workspace, resident)?,
            ),
            Reduction::Skew | Reduction::Kurt => Accumulator::Power(
                SlidingPowerState::with_budget(Some(spill)),
                DirectScratch::new(window, workspace, resident)?,
            ),
            _ => Accumulator::Variance {
                narrow: [Csum::default(); 3],
                recovery: RefCell::new(VarianceRecovery::new(spill)),
            },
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
            workspace,
            spill,
            accumulator,
        })
    }

    pub(super) fn insert(&mut self, row: usize, observation: SlidingObservation) -> Result<()> {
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
        self.update(entry, true)?;
        if self.borrowed.is_none() {
            self.rows.push_back(entry);
        }
        self.active += 1;
        self.last = Some(row);
        self.inserted += 1;
        Ok(())
    }

    pub(super) fn remove(&mut self, row: usize, observation: SlidingObservation) -> Result<()> {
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
        self.update(entry, false)?;
        if self.borrowed.is_none() {
            if let Accumulator::Variance { recovery, .. } = &mut self.accumulator {
                recovery.get_mut().removed = Some(entry);
            }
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
        let class = WindowClass::joint(
            std::iter::once(WindowClass::scalar(left)).chain(right.map(WindowClass::scalar)),
        );
        if class == WindowClass::Nan && self.options.nan_policy == NanPolicy::Raise {
            return Err(VolasError::Value(
                "NaN in a participating window observation".into(),
            ));
        }
        let (x, y) = if matches!(class, WindowClass::Finite)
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

    fn update(&mut self, entry: Entry, entering: bool) -> Result<()> {
        volas_numeric::fma_dispatch! {
        #[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
        fn update(this: &mut SlidingReduction<'_>, entry: Entry, entering: bool) -> Result<()> {
            #[cfg(all(test, volas_test_work))]
            super::tests::count_statistic_work(1);
            let count = |n: &mut usize| if entering { *n += 1 } else { *n -= 1 };
            match entry.class {
                WindowClass::Gap => { count(&mut this.gaps); return Ok(()); }
                WindowClass::Nan => {
                    if entry.class.row(this.options.nan_policy) != crate::missing::KernelRow::Gap {
                        count(&mut this.present);
                        count(&mut this.nans);
                    }
                    return Ok(());
                }
                class => {
                    count(&mut this.present);
                    if matches!(class, WindowClass::Positive | WindowClass::Mixed) { count(&mut this.positive); }
                    if matches!(class, WindowClass::Negative | WindowClass::Mixed) { count(&mut this.negative); }
                    if class != WindowClass::Finite && !matches!(&this.accumulator, Accumulator::Extreme(_)) {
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
                Accumulator::Pair(sums, _) => sums
                    .try_update((entry.x, entry.y), entering, this.reduction == Reduction::Corr)
                    .map_err(|err| crate::admission::spill_error(this.workspace, "window expansion scratch", err))?,
                Accumulator::Power(sums, _) => {
                    let result = if this.reduction == Reduction::Kurt {
                        sums.try_update::<true>(entry.x, entering)
                    } else {
                        sums.try_update::<false>(entry.x, entering)
                    };
                    result.map_err(|err| crate::admission::spill_error(this.workspace, "window expansion scratch", err))?;
                }
            }
            Ok(())
        }
        }
        update(self, entry, entering)
    }

    pub(super) fn current(&self) -> Result<Scalar> {
        volas_numeric::fma_dispatch! {
        #[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
        fn current(this: &SlidingReduction<'_>) -> Result<Scalar> {
            let minimum = super::classify::reduction_minimum(this.reduction, this.options.min_count);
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
                Accumulator::Variance { narrow, recovery } => Scalar::F64(this.variance(narrow, recovery)?),
                Accumulator::Pair(sums, scratch) => {
                    let statistic = match this.reduction {
                        Reduction::Cov { ddof } => PairStatistic::Covariance(ddof),
                        _ => PairStatistic::Correlation,
                    };
                    let value = if this.rows.len() <= super::moments::DIRECT_ROWS {
                        let DirectScratch { values, .. } = &mut *scratch.borrow_mut();
                        values.clear();
                        values.extend(this.rows.iter().filter(|entry| entry.class == WindowClass::Finite)
                            .map(|entry| (entry.x, entry.y)));
                        super::pair::direct_present(values, minimum, statistic, Some(this.spill))
                            .map_err(|err| crate::admission::spill_error(this.workspace, "window expansion scratch", err))?
                    } else {
                        sums.try_read(statistic)
                            .map_err(|err| crate::admission::spill_error(this.workspace, "window expansion scratch", err))?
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
                            super::moments::direct_present::<true>(values, normalized, minimum, Some(this.spill))
                        } else {
                            super::moments::direct_present::<false>(values, normalized, minimum, Some(this.spill))
                        }.map_err(|err| crate::admission::spill_error(this.workspace, "window expansion scratch", err))?
                    } else if kurtosis {
                        sums.try_read::<true>()
                            .map_err(|err| crate::admission::spill_error(this.workspace, "window expansion scratch", err))?
                    } else {
                        sums.try_read::<false>()
                            .map_err(|err| crate::admission::spill_error(this.workspace, "window expansion scratch", err))?
                    };
                    Scalar::F64(value)
                }
            })
        }
        }
        current(self)
    }

    fn variance(
        &self,
        narrow: &[Csum; 3],
        recovery: &RefCell<VarianceRecovery<'a>>,
    ) -> Result<f64> {
        volas_numeric::fma_dispatch! {
        #[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
        fn variance(this: &SlidingReduction<'_>, narrow: &[Csum; 3], recovery: &RefCell<VarianceRecovery<'_>>) -> Result<f64> {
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
            let moment = recovery.borrow_mut().read(
                &this.rows,
                this.borrowed,
                this.active,
                this.inserted,
                this.window,
                this.workspace,
            )?;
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

fn reserve<T>(rows: &mut VecDeque<T>, window: usize) -> Result<()> {
    rows.try_reserve_exact(window)
        .map_err(|_| VolasError::Memory("cannot reserve sliding observations".into()))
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
    use volas_core::{MaterializationPlan, MemoryBudget};

    fn workspace() -> AdmittedWorkspace {
        let mut plan = MaterializationPlan::new("sliding test workspace", 8);
        let slot = plan.push_workspace(0, 65536);
        let mut _b = MemoryBudget::host_default(); let mut _s = _b.scope();
        let mut plan = plan.admit(&mut _s).unwrap();
        let space = plan.workspace(slot).unwrap();
        plan.finish(); _s.commit();
        space
    }

    #[test]
    fn exact_integer_min_and_sum_remove_the_original_scalar() {
        let space = workspace();
        let spill = crate::admission::admit_wide_spill(2, &space, 0).unwrap();
        let options = ReductionOptions::default();
        let large = SlidingObservation::Single(Scalar::I64((1 << 54) + 1));
        let next = SlidingObservation::Single(Scalar::I64((1 << 54) + 2));
        let mut min =
            SlidingReduction::new(Reduction::Min, options, DType::I64, None, 2, &space, &spill, None)
                .unwrap();
        min.insert(1, large).unwrap();
        min.insert(2, next).unwrap();
        assert_eq!(min.current().unwrap(), left(large));
        assert!(min.remove(1, next).is_err());
        assert_eq!(min.current().unwrap(), left(large));
        min.remove(1, large).unwrap();
        assert_eq!(min.current().unwrap(), left(next));
        let mut sum =
            SlidingReduction::new(Reduction::Sum, options, DType::I64, None, 2, &space, &spill, None)
                .unwrap();
        sum.insert(1, large).unwrap();
        sum.insert(2, next).unwrap();
        assert_eq!(sum.current().unwrap(), Scalar::I64((1 << 55) + 3));
        sum.remove(1, large).unwrap();
        assert_eq!(sum.current().unwrap(), left(next));
    }

    #[test]
    fn pair_admission_raises_only_for_joint_observations_and_rejects_wrong_removal() {
        let space = workspace();
        let spill = crate::admission::admit_wide_spill(3, &space, 0).unwrap();
        let options = ReductionOptions {
            nan_policy: NanPolicy::Raise,
            ..ReductionOptions::default()
        };
        let mut cov = SlidingReduction::new(
            Reduction::Cov { ddof: 1 },
            options,
            DType::F64,
            Some(DType::F64),
            3,
            &space,
            &spill,
            None,
        )
        .unwrap();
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
    fn pair_and_power_respect_spill_budget() {
        let window = super::super::moments::DIRECT_ROWS + 4;
        let mut plan = MaterializationPlan::new("tight spill workspace", window);
        let needed = SlidingReduction::workspace_bytes(Reduction::Corr, window)
            .max(SlidingReduction::workspace_bytes(Reduction::Kurt, window));
        let slot = plan.push_workspace(0, needed);
        let mut _b = MemoryBudget::host_default(); let mut _s = _b.scope();
        let mut admitted = plan.admit(&mut _s).unwrap();
        let space = admitted.workspace(slot).unwrap();
        admitted.finish(); _s.commit();
        let zero_spill = volas_numeric::SpillBudget::new(0);
        let options = ReductionOptions::default();

        let mut corr = SlidingReduction::new(
            Reduction::Corr,
            options,
            DType::F64,
            Some(DType::F64),
            window,
            &space,
            &zero_spill,
            None,
        )
        .unwrap();
        let mut pair_err = None;
        for i in 0..window {
            let exp = -200 + ((i as i32 * 13) % 400);
            let x = 2.0_f64.powi(exp) * (1.0 + (i as f64) * 1e-6);
            let y = 2.0_f64.powi(-exp) * (1.0 + (i as f64) * 2e-6);
            if let Err(err) = corr.insert(i, SlidingObservation::Pair(Scalar::F64(x), Scalar::F64(y))) {
                pair_err = Some(err);
                break;
            }
        }
        let pair_err = pair_err.or_else(|| corr.current().err());
        assert!(
            matches!(pair_err, Some(VolasError::Memory(_))),
            "expected Memory error for Pair with zero spill budget, got {pair_err:?}"
        );

        let mut kurt = SlidingReduction::new(
            Reduction::Kurt,
            options,
            DType::F64,
            None,
            window,
            &space,
            &zero_spill,
            None,
        )
        .unwrap();
        let mut power_err = None;
        for i in 0..window {
            let exp = -70 + ((i as i32 * 11) % 140);
            let x = 2.0_f64.powi(exp) * (1.0 + (i as f64) * 1e-6);
            if let Err(err) = kurt.insert(i, SlidingObservation::Single(Scalar::F64(x))) {
                power_err = Some(err);
                break;
            }
        }
        let power_err = power_err.or_else(|| kurt.current().err());
        assert!(
            matches!(power_err, Some(VolasError::Memory(_))),
            "expected Memory error for Power with zero spill budget, got {power_err:?}"
        );
    }

    #[cfg(volas_test_work)]
    #[test]
    fn wide_window_uses_one_insert_and_at_most_one_eviction_per_label() {
        use crate::window::{WindowMetric, WindowRequest};
        use volas_core::Column;
        use volas_numeric::exact::work::measure_statistic_work;

        let column = Column::f64_with(
            (0..2048).map(|row| f64::from(row % 71)).collect(),
            volas_core::Validity::from_valid_iter(2048, (0..2048).map(|row| row != 1024)).unwrap(),
        )
        .unwrap();
        let request = WindowRequest::Trailing {
            window: 513,
            min_periods: 1,
            center: false,
            metric: WindowMetric::Mean,
            options: ReductionOptions::default(),
        };
        let (result, visits) = measure_statistic_work(4096, || {
            request.run(&column, None, &mut MemoryBudget::host_default())
        });
        assert_eq!(result.unwrap().len(), column.len());
        assert_eq!(visits, 2 * column.len() - 513);
    }
}
