use crate::column::ColumnValues;
use crate::stats;
use crate::{Column, DType, MemoryBudget, NanPolicy, Result, Scalar, VolasError};
use volas_numeric::{exact::SliceSum, moments, QuantileMethod};

use super::{compare_numeric, UnaryOp, Validity};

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
    Quantile { q: f64, interpolation: QuantileMethod },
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
        use crate::materialization::{AllocLayout, AllocPlan, BufferLayout, Utf8BufferLayout};
        if matches!(self.dtype(), DType::Utf8 | DType::Datetime) {
            // M16(a)/(b) / V-15: check the 1-row metadata floor before scanning values.
            {
                let mut floor_plan = AllocPlan::empty();
                if self.dtype() == DType::Utf8 {
                    floor_plan.output(Utf8BufferLayout::new(1, 0))?;
                } else {
                    floor_plan.output(BufferLayout::<i64>::new(1))?;
                }
                let mut floor_scope = budget.scope();
                let floor = floor_plan.fund(&mut floor_scope, "column extreme", 1)?;
                drop(floor);
            }
            let selected = self.arg_extreme_with_options(want_max, options)?;
            let peak = match selected {
                Some(row) => self.slice_with_spare_batch_bytes(row, row + 1, 0)?,
                None => match self.dtype() {
                    DType::Utf8 => Utf8BufferLayout::new(1, 0).exact_bytes()?,
                    _ => BufferLayout::<i64>::new(1).exact_bytes()?,
                },
            };
            struct ExtremeLayout<'a> {
                col: &'a Column,
                selected: Option<usize>,
                peak: u128,
            }
            impl AllocLayout for ExtremeLayout<'_> {
                type Output = Column;
                fn exact_bytes(&self) -> Result<u128> {
                    Ok(self.peak)
                }
                fn allocate(self, sink: &mut crate::AllocSink<'_, '_>) -> Result<Column> {
                    match self.selected {
                        Some(row) => self.col.slice_in(row, row + 1, sink),
                        None => Column::na_of_in(self.col.dtype(), 1, sink),
                    }
                }
            }
            let mut plan = AllocPlan::empty();
            let tok = plan.output(ExtremeLayout { col: self, selected, peak })?;
            let mut scope = budget.scope();
            let funded = plan.fund(&mut scope, "column extreme", 1)?;
            let value = funded.alloc(tok)?;
            drop(funded);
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
        let policy = options.nan_policy;
        if let Some(other) = other {
            use crate::materialization::{AllocPlan, VecLayout};
            let mut scope = budget.scope();
            let valid_pairs = if policy == NanPolicy::Raise {
                (0..self.len())
                    .filter(|&row| self.is_valid_in_bounds(row) && other.is_valid_in_bounds(row))
                    .count()
            } else {
                0
            };
            let classify_paired = || -> Result<(Participation, Option<Scalar>)> {
                let mut participation = Participation::default();
                for row in 0..self.len() {
                    participation.add(classify_row(self, Some(other), row, policy));
                }
                if let Some(result) = participation.special(dtype, operation, options)? {
                    // A missing statistic still requires its participating integers to
                    // be valid inputs to float64 arithmetic.
                    if matches!(result, Scalar::NA(_))
                        && dtype == DType::F64
                        && (self.dtype() == DType::I64 || other.dtype() == DType::I64)
                    {
                        for row in 0..self.len() {
                            if matches!(classify_row(self, Some(other), row, policy), Row::Value | Row::Infinite) {
                                as_f64(self.numeric_scalar_at(row)?)?;
                                as_f64(other.numeric_scalar_at(row)?)?;
                            }
                        }
                    }
                    return Ok((participation, Some(result)));
                }
                Ok((participation, None))
            };
            if valid_pairs > 0 {
                let mut plan = AllocPlan::empty();
                let l_tok = plan.scratch(VecLayout::<f64>::new(valid_pairs))?;
                let r_tok = plan.scratch(VecLayout::<f64>::new(valid_pairs))?;
                let funded = plan.fund(&mut scope, "paired reduction workspace", valid_pairs)?;
                let (participation, special) = classify_paired()?;
                if let Some(result) = special {
                    drop(funded);
                    return Ok(result);
                }
                let mut left = funded.alloc_scratch(l_tok)?;
                let mut right = funded.alloc_scratch(r_tok)?;
                for row in 0..self.len() {
                    if matches!(classify_row(self, Some(other), row, policy), Row::Value | Row::Infinite) {
                        left.push_reserved(as_f64(self.numeric_scalar_at(row)?)?);
                        right.push_reserved(as_f64(other.numeric_scalar_at(row)?)?);
                    }
                }
                let mut spill_sink = funded.growth_sink();
                let spill = spill_sink.admit_wide_spill()?;
                let spill_err = |_| spill_sink.over_budget_for_spill("paired reduction spill");
                let v = match operation {
                    _ if participation.infinity => f64::NAN,
                    Reduction::Corr => moments::try_corr(left.as_slice(), right.as_slice(), &spill).map_err(spill_err)?,
                    Reduction::Cov { ddof } => moments::try_cov(left.as_slice(), right.as_slice(), ddof, &spill).map_err(spill_err)?,
                    _ => unreachable!(),
                };
                drop(spill);
                drop(spill_sink);
                drop(left);
                drop(right);
                drop(funded);
                return Ok(Scalar::F64(v));
            }
            let (participation, special) = classify_paired()?;
            if let Some(result) = special {
                return Ok(result);
            }
            let count = participation.count;
            let mut sink = scope.sink("paired reduction values");
            let mut left = sink.vec::<f64>(count)?;
            let mut right = sink.vec::<f64>(count)?;
            for row in 0..self.len() {
                if matches!(classify_row(self, Some(other), row, policy), Row::Value | Row::Infinite) {
                    left.try_push(as_f64(self.numeric_scalar_at(row)?)?, &mut sink)?;
                    right.try_push(as_f64(other.numeric_scalar_at(row)?)?, &mut sink)?;
                }
            }
            drop(sink);
            let mut spill_sink = scope.sink("paired reduction spill");
            let spill = spill_sink.admit_wide_spill()?;
            let spill_err = |_| spill_sink.over_budget_for_spill("paired reduction spill");
            let value = match operation {
                _ if participation.infinity => f64::NAN,
                Reduction::Corr => moments::try_corr(left.as_slice(), right.as_slice(), &spill).map_err(spill_err)?,
                Reduction::Cov { ddof } => moments::try_cov(left.as_slice(), right.as_slice(), ddof, &spill).map_err(spill_err)?,
                _ => unreachable!(),
            };
            drop(spill);
            drop(spill_sink);
            drop(left);
            drop(right);
            return Ok(Scalar::F64(value));
        }
        let mut participation = Participation::default();
        for row in 0..self.len() {
            participation.add(classify_row(self, None, row, policy));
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
            let class = classify_row(self, None, row, options.nan_policy);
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

    /// Exact peak bytes that [`Self::cumulatively_reduce_in`] reserves from a caller's `AllocSink`.
    #[doc(hidden)]
    pub fn cumulatively_reduce_peak_bytes(
        &self,
        operation: Reduction,
        options: ReductionOptions,
    ) -> Result<u128> {
        let rows = self.len();
        if matches!(self.dtype(), DType::Utf8 | DType::Datetime)
            && matches!(operation, Reduction::Min | Reduction::Max)
        {
            let positions = self.cumulative_extreme_positions(operation == Reduction::Max, options);
            let mut has_missing = false;
            let mut payload = 0u128;
            let str_buf = match &self.data {
                ColumnValues::Str(v) => Some(v),
                _ => None,
            };
            for pos in positions {
                match pos {
                    Some(i) => {
                        if let Some(v) = str_buf {
                            payload = payload.saturating_add(v.get(i).len() as u128);
                        }
                    }
                    None => has_missing = true,
                }
            }
            let text_bytes = usize::try_from(payload)
                .map_err(|_| crate::materialization::capacity_overflow("cumulative reduction values"))?;
            return Ok(super::selection::admitted_peak_bytes(
                self.dtype(),
                rows,
                has_missing,
                false,
                text_bytes as u128,
            ));
        }
        self.require_numeric()?;
        if !matches!(operation, Reduction::Sum | Reduction::Prod | Reduction::Min | Reduction::Max) {
            return Err(VolasError::Value("operation has no cumulative reduction".into()));
        }
        if rows == 0 {
            return Ok(0);
        }
        let dtype = match (self.dtype(), operation) {
            (DType::Bool, Reduction::Sum | Reduction::Prod) => DType::I64,
            (dtype, _) => dtype,
        };
        let masked = self.cumulative_mask(options);
        Ok(super::selection::admitted_peak_bytes(dtype, rows, masked, false, 0))
    }

    #[doc(hidden)]
    pub fn cumulatively_reduce(
        &self,
        operation: Reduction,
        options: ReductionOptions,
        budget: &mut MemoryBudget,
    ) -> Result<Column> {
        use crate::materialization::{AllocLayout, AllocPlan, BufferLayout, Utf8BufferLayout};
        const ROLE: &str = "cumulative reduction values";
        let rows = self.len();
        if matches!(self.dtype(), DType::Utf8 | DType::Datetime)
            && matches!(operation, Reduction::Min | Reduction::Max)
        {
            // M16(a)/(b) / V-15: check metadata floor before scanning values.
            {
                let mut floor_plan = AllocPlan::empty();
                if self.dtype() == DType::Utf8 {
                    floor_plan.output(Utf8BufferLayout::new(rows, 0))?;
                } else {
                    floor_plan.output(BufferLayout::<i64>::new(rows))?;
                }
                let mut floor_scope = budget.scope();
                let floor = floor_plan.fund(&mut floor_scope, ROLE, rows)?;
                drop(floor);
            }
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
        if rows == 0 {
            return Column::na_of_in_budget(dtype, 0, budget);
        }
        // M16(a) / V-15: check fixed-layout numeric buffer floor before any NaN scan.
        {
            let mut floor_plan = AllocPlan::empty();
            match dtype {
                DType::F64 => { floor_plan.output(BufferLayout::<f64>::new(rows))?; }
                DType::F32 => { floor_plan.output(BufferLayout::<f32>::new(rows))?; }
                DType::I64 | DType::Datetime => { floor_plan.output(BufferLayout::<i64>::new(rows))?; }
                DType::I32 => { floor_plan.output(BufferLayout::<i32>::new(rows))?; }
                DType::Bool => { floor_plan.output(BufferLayout::<bool>::new(rows))?; }
                DType::Utf8 => unreachable!(),
            }
            let mut floor_scope = budget.scope();
            let floor = floor_plan.fund(&mut floor_scope, ROLE, rows)?;
            drop(floor);
        }
        let peak = self.cumulatively_reduce_peak_bytes(operation, options)?;
        struct CumReduceLayout<'a> {
            col: &'a Column,
            operation: Reduction,
            options: ReductionOptions,
            peak: u128,
        }
        impl AllocLayout for CumReduceLayout<'_> {
            type Output = Column;
            fn exact_bytes(&self) -> Result<u128> {
                Ok(self.peak)
            }
            fn allocate(self, sink: &mut crate::AllocSink<'_, '_>) -> Result<Column> {
                self.col.cumulatively_reduce_in(self.operation, self.options, sink)
            }
        }
        let mut plan = AllocPlan::empty();
        let tok = plan.output(CumReduceLayout { col: self, operation, options, peak })?;
        let mut scope = budget.scope();
        let funded = plan.fund(&mut scope, ROLE, rows)?;
        let out = funded.alloc(tok)?;
        drop(funded);
        scope.commit();
        Ok(out)
    }

    #[doc(hidden)]
    pub fn cumulatively_reduce_in(
        &self,
        operation: Reduction,
        options: ReductionOptions,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<Column> {
        if matches!(self.dtype(), DType::Utf8 | DType::Datetime)
            && matches!(operation, Reduction::Min | Reduction::Max)
        {
            let positions = self.cumulative_extreme_positions(operation == Reduction::Max, options);
            return self.optional_gather_in_sink(positions, sink);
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
            return Column::na_of_in(dtype, 0, sink);
        }
        let masked = self.cumulative_mask(options);
        let mut sum = SliceSum::default();
        let mut fold = FoldAccumulator::temporary(self.dtype(), operation, options, &mut sum)?;
        fold.dtype = dtype;
        let mut mask_words = if masked {
            let mut words_sink = sink.with_role("validity words");
            let count = crate::validity::words_for(rows);
            let mut words = words_sink.vec(count)?;
            for _ in 0..count {
                words.try_push(0u64, &mut words_sink)?;
            }
            Some(words)
        } else {
            None
        };
        macro_rules! build {
            ($ty:ty, $variant:ident, $col_variant:ident, $convert:expr) => {{
                let mut values = sink.vec::<$ty>(rows)?;
                for row in 0..rows {
                    let value = self.numeric_scalar_at(row)?;
                    let class = classify(value, options.nan_policy);
                    fold.push_in(value, sink)?;
                    let result = if matches!(class, Row::NA | Row::Omitted) {
                        Scalar::NA(dtype)
                    } else {
                        fold.finish_in(sink)?
                    };
                    if let Some(words) = &mut mask_words {
                        if !matches!(result, Scalar::NA(_)) {
                            words.as_mut_slice()[row / 64] |= 1u64 << (row % 64);
                        }
                    }
                    let cell = match result {
                        Scalar::$variant(value) => ($convert)(value),
                        Scalar::NA(_) => <$ty>::default(),
                        _ => unreachable!("cumulative result dtype"),
                    };
                    values.try_push(cell, sink)?;
                }
                let validity = match mask_words.take() {
                    None => crate::Validity::dense(),
                    Some(words) => {
                        let mut words_sink = sink.with_role("validity words");
                        crate::Validity::from_admitted_words(words, rows, &mut words_sink)?
                    }
                };
                Column { data: ColumnValues::$col_variant(sink.buffer(values)?), validity }
            }};
        }
        let out = match dtype {
            DType::F32 => build!(f32, F32, F32, std::convert::identity),
            DType::F64 => build!(f64, F64, F64, std::convert::identity),
            DType::I32 => build!(i32, I32, I32, std::convert::identity),
            DType::I64 => build!(i64, I64, I64, std::convert::identity),
            DType::Bool => build!(bool, Bool, Bool, std::convert::identity),
            _ => unreachable!("numeric input checked above"),
        };
        Ok(out)
    }

    pub(super) fn cumulative_unary_in(
        &self,
        op: UnaryOp,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<Column> {
        let (reduction, dense): (_, fn(&Self, &mut crate::AllocSink<'_, '_>) -> Result<Self>) = match op {
            UnaryOp::CumSum => (Reduction::Sum, Self::cumsum_kernel),
            UnaryOp::CumProd => (Reduction::Prod, Self::cumprod_kernel),
            UnaryOp::CumMin => (Reduction::Min, Self::cummin_kernel),
            UnaryOp::CumMax => (Reduction::Max, Self::cummax_kernel),
            _ => unreachable!("cumulative operation"),
        };
        match self.dtype() {
            DType::Utf8 | DType::Datetime if matches!(reduction, Reduction::Min | Reduction::Max) => {
                return self.cumulatively_reduce_in(reduction, Default::default(), sink);
            }
            dtype if (dtype.is_numeric() || dtype == DType::Bool) && self.has_missing() => {
                return self.cumulatively_reduce_in(reduction, Default::default(), sink);
            }
            dtype if dtype.is_float() && self.has_nan() => {
                return self.cumulatively_reduce_in(reduction, Default::default(), sink);
            }
            _ => {}
        }
        dense(self, sink)
    }

    pub(super) fn cumulative_unary_in_budget(&self, op: UnaryOp, budget: &mut MemoryBudget) -> Result<Column> {
        let (reduction, dense): (_, fn(&Self, &mut crate::AllocSink<'_, '_>) -> Result<Self>) = match op {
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
            dtype if dtype.is_float() && self.has_nan() => {
                return self.cumulatively_reduce(reduction, Default::default(), budget);
            }
            _ => {}
        }
        let mut scope = budget.scope();
        let out = if op == UnaryOp::CumSum && self.dtype().is_float() {
            use crate::materialization::{AllocPlan, BufferLayout};
            let mut plan = AllocPlan::empty();
            match &self.data {
                ColumnValues::F64(values) => {
                    let tok = plan.output(BufferLayout::<f64>::new(values.len()))?;
                    let funded = plan.fund(&mut scope, "cumulative reduction values", values.len())?;
                    let mut builder = funded.alloc(tok)?;
                    stats::cumsum_into(values.as_slice(), &mut builder)?;
                    Column { data: ColumnValues::F64(builder.finish()?), validity: Validity::dense() }
                }
                ColumnValues::F32(values) => {
                    let tok = plan.output(BufferLayout::<f32>::new(values.len()))?;
                    let funded = plan.fund(&mut scope, "cumulative reduction values", values.len())?;
                    let mut builder = funded.alloc(tok)?;
                    stats::cumsum_into(values.as_slice(), &mut builder)?;
                    Column { data: ColumnValues::F32(builder.finish()?), validity: Validity::dense() }
                }
                _ => unreachable!("checked float dtype"),
            }
        } else {
            let mut sink = scope.sink("cumulative reduction values");
            dense(self, &mut sink)?
        };
        out.admit_new_storage_in(self, None, &mut scope)?;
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
        self.optional_gather_in(positions, budget)
    }

    fn cumulative_known_mask(&self, options: ReductionOptions) -> bool {
        self.has_missing() || (!self.is_empty() && options.min_count > 1)
            || (options.nan_policy == NanPolicy::Omit && self.known_has_nan() == Some(true))
    }

    fn cumulative_mask(&self, options: ReductionOptions) -> bool {
        self.cumulative_known_mask(options) || (options.nan_policy == NanPolicy::Omit && self.has_nan())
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
pub use participation::reduction_special;
pub(super) use participation::{classify_row, Participation};

pub(super) fn check_operation(operation: Reduction) -> Result<()> {
    if let Reduction::Quantile { q, .. } = operation {
        volas_numeric::validate_quantile(q)
            .map_err(|_| VolasError::Value("q must be in [0, 1]".into()))?;
    }
    Ok(())
}

pub(super) fn result_dtype(source: DType, operation: Reduction) -> DType {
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

pub(super) fn as_f64(value: Scalar) -> Result<f64> {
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
        let row = classify(value, options.nan_policy);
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
    let _acc_guard = {
        let mut sink = scope.sink("exact reduction accumulator");
        sink.reserve(1, sum_workspace(source, operation))?
    };
    let mut fold = FoldAccumulator::temporary(source, operation, options, &mut sum)?;
    for value in values {
        let value = value?;
        if matches!(classify(value, options.nan_policy), Row::Value | Row::Infinite) {
            fold.accumulate(value, scope.budget_mut())?;
        }
    }
    fold.participation = participation;
    let result = fold.finish_in_budget(scope.budget_mut());
    drop(_acc_guard);
    result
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
