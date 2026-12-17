//! Shared window sample classification and minimum-observation rules.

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
