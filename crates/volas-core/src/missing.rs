//! Non-finite numeric inputs: shared policies, indicator options, and SIMD scans.

mod options;
mod scan;

pub use options::{float_key, Clock, FloatFacts, FloatNaNMode, IndicatorOptions, NanPolicy};
pub use scan::{
    any_nan, any_nonfinite, any_nonfinite_f32, input_fact, InputFact, INPUT_MAGNITUDE_FLOOR,
    INPUT_MAGNITUDE_LIMIT,
};
pub(crate) use scan::scan_nan;
