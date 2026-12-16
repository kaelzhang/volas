//! Shared window sample classification and minimum-observation rules.

use crate::missing::WindowClass;

/// Joint classification of one window row across one or more float operands.
pub(crate) use crate::missing::WindowClass as SampleClass;

/// Classify a joint sample of optional `f64` values with Gap > NaN > Inf > Finite precedence.
#[inline]
pub(crate) fn classify_sample(values: &[Option<f64>]) -> SampleClass {
    WindowClass::joint(values.iter().copied().map(WindowClass::value))
}

/// Common participation decision for float-producing windows.
#[inline]
pub(crate) fn float_special(
    present: usize, has_na: bool, has_nan: bool,
    options: volas_core::ReductionOptions, mathematical_minimum: usize,
) -> volas_core::Result<Option<Option<f64>>> {
    use volas_core::{DType, Scalar, column::reduce::reduction_special};
    Ok(reduction_special(DType::F64, present, has_na, has_nan, options, mathematical_minimum)?
        .map(|value| match value {
            Scalar::NA(_) => None,
            Scalar::F64(value) => Some(value),
            _ => unreachable!("F64 reduction decision"),
        }))
}
