use crate::{Column, DType, MemoryBudget, NanPolicy, Result, Scalar, VolasError};
use volas_numeric::{exact::SliceSum, QuantileMethod};

use super::compare_numeric;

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
            Reduction::Var { ddof }
            | Reduction::Std { ddof }
            | Reduction::Sem { ddof }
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
                if participation
                    .special(self.dtype(), operation, options)
                    .expect("non-numeric extrema have no NaN")
                    .is_none()
                {
                    return best;
                }
            }
            None
        })
    }
}

mod participation;
pub use participation::reduction_special;
pub(super) use participation::{
    accumulate_integer_term, classify, classify_row, eval_moment_funded, eval_order_stat_in_place,
    finish_integer_reduction, sum_workspace, Participation, Row,
};
pub(crate) use participation::FoldAccumulator;
pub use participation::NumericFold;

pub(crate) fn check_operation(operation: Reduction) -> Result<()> {
    if let Reduction::Quantile { q, .. } = operation {
        volas_numeric::validate_quantile(q)
            .map_err(|_| VolasError::Value("q must be in [0, 1]".into()))?;
    }
    Ok(())
}

pub(crate) fn result_dtype(source: DType, operation: Reduction) -> DType {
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

pub(crate) fn as_f64(value: Scalar) -> Result<f64> {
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
pub fn reduce_scalars(
    values: &[Scalar],
    reduction: Reduction,
    options: ReductionOptions,
    budget: &MemoryBudget,
) -> Result<Scalar> {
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
    budget: &MemoryBudget,
) -> Result<Scalar> {
    let dtype = result_dtype(source, operation);
    if let Some(result) = participation.special(dtype, operation, options)? {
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
    let _acc_res = budget.try_reserve(sum_workspace(source, operation), "exact reduction accumulator")?;
    let mut sum = SliceSum::default();
    let mut fold = FoldAccumulator::temporary(source, operation, options, &mut sum)?;
    for value in values {
        let value = value?;
        if matches!(classify(value, options.nan_policy), Row::Value | Row::Infinite) {
            fold.accumulate_funded(value, budget)?;
        }
    }
    fold.participation = participation;
    let result = fold.finish_funded(budget);
    drop(fold);
    drop(_acc_res);
    result
}

pub(crate) fn promote(source: &mut Option<DType>, dtype: DType) {
    *source = Some(match *source {
        Some(previous) if previous != dtype => crate::binary_supertype(previous, dtype),
        _ => dtype,
    });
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
