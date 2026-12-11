//! Shared window sample classification and minimum-observation rules.

use crate::missing::WindowClass;
use volas_core::Reduction;

/// Joint classification of one window row across one or more float operands.
pub(crate) use crate::missing::WindowClass as SampleClass;

/// Classify a joint sample of optional `f64` values with Gap > NaN > Inf > Finite precedence.
#[inline]
pub(crate) fn classify_sample(values: &[Option<f64>]) -> SampleClass {
    WindowClass::joint(values.iter().copied().map(WindowClass::value))
}

/// Minimum finite/present observations required for a reduction before yielding a non-NA value.
#[inline]
pub(crate) fn reduction_minimum(reduction: Reduction, min_count: usize) -> usize {
    min_count.max(match reduction {
        Reduction::Sum => 0,
        Reduction::Cov { ddof } | Reduction::Var { ddof } | Reduction::Std { ddof } | Reduction::Sem { ddof } => {
            ddof.saturating_add(1)
        }
        Reduction::Corr => 2,
        Reduction::Skew => 3,
        Reduction::Kurt => 4,
        _ => 1,
    })
}
