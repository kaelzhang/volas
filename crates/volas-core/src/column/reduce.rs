use std::cmp::Ordering;

use crate::{BufferKind, Column, DType, MemoryBudget, NanPolicy, Result, Scalar, VolasError};
use volas_numeric::{exact::SliceSum, moments, product::ScaledProduct};

use super::{compare_numeric, CmpOp};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReductionOptions {
    pub skipna: bool,
    pub min_count: usize,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QuantileInterpolation {
    Linear,
    Lower,
    Higher,
    Midpoint,
    Nearest,
}

impl Column {
    pub fn reduce(
        &self,
        operation: Reduction,
        other: Option<&Column>,
        options: ReductionOptions,
        budget: &mut MemoryBudget,
    ) -> Result<Scalar> {
        check_operation(operation)?;
        let paired = matches!(operation, Reduction::Corr | Reduction::Cov { .. });
        if paired != other.is_some() {
            return Err(VolasError::Shape("incorrect number of reduction operands".into()));
        }
        if let Some(other) = other {
            self.require_same_len(other)?;
            other.require_numeric()?;
        }
        self.require_numeric()?;
        let dtype = result_dtype(self.dtype(), operation);
        let mut participation = Participation::default();
        for row in 0..self.len() {
            participation.add(classify_row(self, other, row, options.nan_policy)?);
        }
        if let Some(result) = participation.special(dtype, operation, options) {
            return Ok(result);
        }
        if let Some(other) = other {
            let count = participation.count;
            let bytes = count as u128 * 2 * size_of::<f64>() as u128;
            budget.check_transient(count, bytes, "paired reduction values")?;
            let mut left = crate::reserve_rows(count, "paired reduction values")?;
            let mut right = crate::reserve_rows(count, "paired reduction values")?;
            for row in 0..self.len() {
                if matches!(classify_row(self, Some(other), row, options.nan_policy)?, Row::Value | Row::Infinite) {
                    left.push(as_f64(self.numeric_scalar_at(row)?)?);
                    right.push(as_f64(other.numeric_scalar_at(row)?)?);
                }
            }
            let value = match operation {
                // An infinite observation participates. Centering its coordinate produces
                // NaN, whether its mean is infinite or already NaN from opposite signs.
                _ if participation.infinity => f64::NAN,
                Reduction::Corr => moments::corr(&left, &right),
                Reduction::Cov { ddof } => moments::cov(&left, &right, ddof),
                _ => unreachable!(),
            };
            return Ok(Scalar::F64(value));
        }

        // Buffered statistics release their input workspace as soon as the scalar is returned.
        let mut scope = budget.scope();
        let mut fold = NumericFold::new(self.dtype(), operation, options, &mut scope)?;
        for row in 0..self.len() {
            fold.push(self.numeric_scalar_at(row)?, &mut scope)?;
        }
        fold.finish()
    }

    /// Position of the first minimum or maximum among participating rows.
    /// An empty reduction or a propagated NaN has no extreme position.
    pub fn arg_extreme_with_options(
        &self,
        want_max: bool,
        options: ReductionOptions,
        _budget: &mut MemoryBudget,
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
        let mut present = Participation::default();
        let mut masked = false;
        for row in 0..self.len() {
            let class = classify_row(self, None, row, options.nan_policy)?;
            present.add(class);
            masked |= matches!(class, Row::NA | Row::Omitted) || present.empty(operation, options);
        }
        let rows = self.len();
        let kind = BufferKind::FixedColumn {
            dtype, rows, spare: 0,
            validity: if masked { crate::ValiditySpec::Bitmap { rows } } else { crate::ValiditySpec::None },
        };
        if rows == 0 {
            return Column::na_of(dtype, 0);
        }
        let mut scope = budget.scope();
        let mut fold = NumericFold::new(self.dtype(), operation, options, &mut scope)?;
        fold.dtype = dtype;
        let (mut plan, slot) = crate::MaterializationPlan::single("cumulative reduction values", rows, kind);
        let scratch = crate::stats::sum_scratch_bytes(dtype, rows);
        let scratch_slot = plan.push(
            BufferKind::Overhead { bytes: if operation == Reduction::Sum { scratch } else { 0 } },
            crate::SharingMode::Owned,
            crate::Lifetime::Transient { stage: 0 },
        );
        let mut admitted = plan.admit(&mut scope)?;
        admitted.claim_external(scratch_slot, if operation == Reduction::Sum { scratch } else { 0 });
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
                        fold.finish()?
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

    pub(super) fn cumulative_extreme_in_budget(
        &self,
        want_max: bool,
        options: ReductionOptions,
        budget: &mut MemoryBudget,
    ) -> Result<Column> {
        let positions = self.cumulative_extreme_positions(want_max, options);
        let kind = self.optional_gather_kind(positions.clone());
        let (plan, slot) = crate::MaterializationPlan::single("cumulative extreme values", self.len(), kind);
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope)?;
        let out = self.optional_gather_admitted(positions, kind, &mut admitted, slot)?;
        admitted.finish();
        scope.commit();
        Ok(out)
    }

    pub(super) fn cumulative_extreme_positions(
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum Row {
    NA,
    Omitted,
    NaN,
    Infinite,
    Value,
}

fn classify(value: Scalar, policy: NanPolicy) -> Result<Row> {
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
        if !(0.0..=1.0).contains(&q) {
            return Err(VolasError::Value("quantile must be between zero and one".into()));
        }
    }
    Ok(())
}

fn result_dtype(source: DType, operation: Reduction) -> DType {
    match operation {
        Reduction::Sum | Reduction::Prod if matches!(source, DType::I32 | DType::Bool) => DType::I64,
        Reduction::Sum | Reduction::Prod | Reduction::Min | Reduction::Max => source,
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
    if let Some(result) = participation.special(dtype, reduction, options) {
        return Ok(result);
    }
    if participation.undefined_moment(reduction) {
        return Ok(Scalar::F64(f64::NAN));
    }

    let mut scope = budget.scope();
    let mut fold = NumericFold::new(source, reduction, options, &mut scope)?;
    for &value in values {
        if matches!(classify(value, options.nan_policy)?, Row::Value | Row::Infinite) {
            fold.accumulate(value, &mut scope)?;
        }
    }
    fold.participation = participation;
    let result = fold.finish()?;
    // Extrema compare values in their original types, then widen the selected value.
    Ok(match (result, dtype) {
        (Scalar::Bool(value), DType::I32) => Scalar::I32(i32::from(value)),
        (Scalar::Bool(value), DType::I64) => Scalar::I64(i64::from(value)),
        (Scalar::I32(value), DType::I64) => Scalar::I64(i64::from(value)),
        (Scalar::I64(value), DType::F64) => {
            Scalar::F64(crate::numeric::i64_to_f64_exact(value).ok_or_else(|| {
                VolasError::Overflow(format!("reduction: {value} is not exactly representable as float64"))
            })?)
        }
        (value @ (Scalar::Bool(_) | Scalar::I32(_) | Scalar::F32(_)), DType::F64) => {
            Scalar::F64(as_f64(value)?)
        }
        (value, _) => value,
    })
}

fn promote(source: &mut Option<DType>, dtype: DType) {
    *source = Some(match *source {
        Some(previous) if previous != dtype => crate::binary_supertype(previous, dtype),
        _ => dtype,
    });
}

pub struct NumericFold {
    source: DType,
    dtype: DType,
    operation: Reduction,
    options: ReductionOptions,
    participation: Participation,
    state: FoldState,
}

enum FoldState {
    Sum(SliceSum),
    Product(ScaledProduct),
    Integer(Option<i64>),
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
        check_operation(operation)?;
        if !source_dtype.is_numeric() && source_dtype != DType::Bool {
            return Err(VolasError::DType(format!("cannot reduce a {source_dtype} column")));
        }
        if matches!(operation, Reduction::Corr | Reduction::Cov { .. }) {
            return Err(VolasError::Shape("paired reduction requires two operands".into()));
        }
        let dtype = result_dtype(source_dtype, operation);
        if dtype.is_float() && operation == Reduction::Sum {
            budget.check_transient(1, size_of::<SliceSum>() as u128, "exact reduction accumulator")?;
        }
        let state = match operation {
            Reduction::Sum if dtype.is_float() => FoldState::Sum(SliceSum::default()),
            Reduction::Prod if dtype.is_float() => FoldState::Product(ScaledProduct::default()),
            Reduction::Sum => FoldState::Integer(Some(0)),
            Reduction::Prod => FoldState::Integer(Some(1)),
            Reduction::Min | Reduction::Max => FoldState::Extreme(None),
            _ => FoldState::Values(Vec::new()),
        };
        Ok(Self { source: source_dtype, dtype, operation, options, participation: Participation::default(), state })
    }

    /// Copy the current accumulator and reserve budget for the independent state.
    pub fn try_clone_in(&self, budget: &mut MemoryBudget) -> Result<Self> {
        const ROLE: &str = "reduction state copy";
        let buffered = match &self.state {
            FoldState::Values(values) => values.len(),
            _ => 0,
        };
        // Match the buffered fold's admission of the values and its statistics workspace.
        let bytes = size_of::<Self>() as u128 + buffered as u128 * 2 * size_of::<f64>() as u128;
        let mut scope = budget.scope();
        scope.charge_persistent(1, bytes, ROLE)?;
        let state = match &self.state {
            FoldState::Sum(sum) => FoldState::Sum(sum.clone()),
            FoldState::Product(product) => FoldState::Product(product.clone()),
            FoldState::Integer(acc) => FoldState::Integer(*acc),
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
            FoldState::Integer(acc) => {
                let value = match value {
                    Scalar::I64(x) => x,
                    Scalar::I32(x) => i64::from(x),
                    Scalar::Bool(x) => i64::from(x),
                    _ => unreachable!(),
                };
                *acc = acc.and_then(|acc| {
                    if self.operation == Reduction::Sum { acc.checked_add(value) } else { acc.checked_mul(value) }
                }).filter(|&x| self.dtype != DType::I32 || i32::try_from(x).is_ok());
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
                    let bytes = increment as u128 * size_of::<f64>() as u128;
                    let mut scope = budget.scope();
                    // Charge space for the buffered values and the statistics' working copy.
                    scope.charge_persistent(values.len() + 1, bytes * 2, "reduction values")?;
                    values.try_reserve_exact(increment)
                        .map_err(|_| crate::materialization::reservation_error(values.len(), "reduction values"))?;
                    scope.commit();
                }
                values.push(value);
            }
        }
        Ok(())
    }

    pub fn finish(&self) -> Result<Scalar> {
        if let Some(result) = self.participation.special(self.dtype, self.operation, self.options) {
            return Ok(result);
        }
        Ok(match &self.state {
            FoldState::Sum(sum) if self.dtype == DType::F32 => Scalar::F32(sum.total_f32()),
            FoldState::Sum(sum) => Scalar::F64(sum.total()),
            FoldState::Product(product) if self.dtype == DType::F32 => Scalar::F32(product.total_f32()),
            FoldState::Product(product) => Scalar::F64(product.total()),
            FoldState::Integer(acc) => {
                let x = acc.ok_or_else(|| crate::numeric::overflow(self.dtype, "reduction"))?;
                if self.dtype == DType::I32 { Scalar::I32(x as i32) } else { Scalar::I64(x) }
            }
            FoldState::Extreme(best) => best.unwrap_or(Scalar::NA(self.dtype)),
            FoldState::Values(values) => Scalar::F64(self.statistic(values)?),
        })
    }

    fn statistic(&self, values: &[f64]) -> Result<f64> {
        if self.participation.undefined_moment(self.operation) {
            return Ok(f64::NAN);
        }
        let n = values.len();
        let result = match self.operation {
            Reduction::Mean => moments::mean(values),
            Reduction::Var { ddof } => moments::var_ddof(values, ddof),
            Reduction::Std { ddof } => moments::std_ddof(values, ddof),
            Reduction::Sem { ddof } => moments::std_ddof(values, ddof) / (n as f64).sqrt(),
            Reduction::Skew => moments::skew(values),
            Reduction::Kurt => moments::kurt(values),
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
                    QuantileInterpolation::Midpoint => volas_numeric::algebra::midpoint(left, right),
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
