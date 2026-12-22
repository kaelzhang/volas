//! `Series` text rendering (`__repr__` / `__str__` / `to_string`).


use pyo3::prelude::*;

use crate::format::{render_series_in, repr_row_truncation, NA_REPR};
use crate::parse_ff;
use crate::series::PySeries;

#[pymethods]
impl PySeries {

    /// pandas-style vertical repr (`label   value` rows + a
    /// `Name: <name>, dtype: <dtype>` footer), truncating to 5 head + 5 tail rows
    /// past 60 (`display.max_rows` / `min_rows`). `str` and `repr` are identical.
    pub(crate) fn __repr__(&self) -> PyResult<String> {
        let truncate = repr_row_truncation(self.inner.len());
        let budget = crate::try_tracked()?;
        render_series_in(&self.inner, NA_REPR, None, truncate, true, &budget)
    }

    pub(crate) fn __str__(&self) -> PyResult<String> {
        self.__repr__()
    }

    /// Render the whole series as text (pandas `Series.to_string`): no truncation
    /// by default and no `Name/dtype` footer; `max_rows` truncates.
    #[pyo3(signature = (na_rep = NA_REPR, float_format = None, max_rows = None), text_signature = "($self, /, na_rep='<NA>', float_format=None, max_rows=None)")]
    pub(crate) fn to_string(
        &self,
        na_rep: &str,
        float_format: Option<&str>,
        #[pyo3(from_py_with = crate::convert::extract_optional_count)] max_rows: Option<crate::convert::PyCount>,
    ) -> PyResult<String> {
        let max_rows = max_rows.map(|n| n.into_non_negative("max_rows")).transpose()?;
        let ff = parse_ff(float_format)?;
        let truncate = crate::format::row_truncation(self.inner.len(), max_rows, None);
        let budget = crate::try_tracked()?;
        render_series_in(&self.inner, na_rep, ff, truncate, false, &budget)
    }
}
