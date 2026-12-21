//! Table-level reduction constants and allocation-free reductions.

use crate::column::reduce::{reduce_bool_scalars, BoolReduction};
use crate::column::Scalar;

use super::DataFrame;

/// Row labels emitted by [`DataFrame::describe_funded`].
#[doc(hidden)]
pub const DESCRIBE_LABELS: [&str; 8] = ["count", "mean", "std", "min", "25%", "50%", "75%", "max"];

impl DataFrame {
    /// Reduce every cell of every numeric (including `bool`) column with
    /// three-valued Kleene `Any` / `All`.
    #[doc(hidden)]
    pub fn reduce_bool_all(&self, operation: BoolReduction, skipna: bool) -> Scalar {
        let col_results: Vec<Scalar> = self
            .columns()
            .iter()
            .filter(|col| col.require_numeric().is_ok())
            .map(|col| col.reduce_bool(operation, skipna))
            .collect();
        reduce_bool_scalars(&col_results, operation, skipna)
    }
}
