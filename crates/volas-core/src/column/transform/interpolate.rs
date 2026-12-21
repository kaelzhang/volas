//! Validity masking helper on [`Column`].

use super::*;

impl Column {
    /// Share the value buffer and intersect the existing validity with a row predicate.
    pub(in crate::column) fn missing_unless(&self, keep: impl Fn(usize) -> bool) -> Result<Column> {
        let n = self.len();
        let valid = |i| keep(i) && self.is_valid_in_bounds(i);
        if (0..n).all(|i| !self.is_valid_in_bounds(i) || keep(i)) {
            return Ok(self.clone());
        }
        let validity = Validity::from_valid_iter(n, (0..n).map(valid))?;
        Ok(self.clone().with_validity(validity))
    }
}
