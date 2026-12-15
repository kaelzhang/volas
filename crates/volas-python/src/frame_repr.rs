//! `DataFrame` text / HTML rendering (`__repr__` / `to_string` / `_repr_html_`).


use pyo3::prelude::*;

use crate::format::{
    render_frame, render_frame_html, Dimensions,
    DisplayOpts, NA_REPR,
};
use crate::frame::PyDataFrame;
use crate::parse_ff;

#[pymethods]
impl PyDataFrame {

    /// pandas-style aligned-table repr: a left-justified index column + right-
    /// justified data columns, truncating to 5 head + 5 tail rows past 60
    /// (`display.max_rows` / `min_rows`) with a `[N rows x M columns]` footer.
    /// `str` and `repr` are identical.
    pub(crate) fn __repr__(&self) -> PyResult<String> {
        let view = self.data_view(&mut volas_core::MemoryBudget::host_default())?;
        let df = view.as_ref();
        let truncate = crate::format::repr_row_truncation(df.height());
        let opts = DisplayOpts {
            header: true,
            index: true,
            na_rep: NA_REPR,
            float_format: None,
            dimensions: Dimensions::OnTruncate,
            truncate,
        };
        let cols: Vec<usize> = (0..df.width()).collect();
        render_frame(df, &cols, &opts)
    }

    pub(crate) fn __str__(&self) -> PyResult<String> {
        self.__repr__()
    }

    /// Render the whole frame as text (pandas `DataFrame.to_string`), implementing
    /// the core parameters. No truncation by default; `max_rows` truncates to 5
    /// head + 5 tail (or `min_rows`). Legacy / non-applicable pandas params
    /// (`sparsify`, `index_names`, `col_space`, `justify`, `formatters`,
    /// `line_width`, `encoding`, `decimal`, `buf`) are intentionally omitted.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (columns = None, header = true, index = true, na_rep = NA_REPR, float_format = None, max_rows = None, min_rows = None, show_dimensions = false), text_signature = "($self, /, columns=None, header=True, index=True, na_rep='<NA>', float_format=None, max_rows=None, min_rows=None, show_dimensions=False)")]
    pub(crate) fn to_string(
        &self,
        columns: Option<&Bound<'_, PyAny>>,
        header: bool,
        index: bool,
        na_rep: &str,
        float_format: Option<&str>,
        #[pyo3(from_py_with = crate::convert::extract_optional_count)] max_rows: Option<crate::convert::PyCount>,
        #[pyo3(from_py_with = crate::convert::extract_optional_count)] min_rows: Option<crate::convert::PyCount>,
        show_dimensions: bool,
    ) -> PyResult<String> {
        let columns = crate::sequence::optional_argument_strings(columns, "columns", "column labels")?;
        let max_rows = max_rows.map(|n| n.into_non_negative("max_rows")).transpose()?;
        let min_rows = min_rows.map(|n| n.into_non_negative("min_rows")).transpose()?;
        let view = self.data_view(&mut volas_core::MemoryBudget::host_default())?;
        let df = view.as_ref();
        let ff = parse_ff(float_format)?;
        let col_pos: Vec<usize> = match &columns {
            Some(cols) => cols
                .iter()
                .map(|n| Self::column_position(df, n))
                .collect::<PyResult<_>>()?,
            None => (0..df.width()).collect(),
        };
        let truncate = crate::format::row_truncation(df.height(), max_rows, min_rows);
        let opts = DisplayOpts {
            header,
            index,
            na_rep,
            float_format: ff,
            dimensions: if show_dimensions {
                Dimensions::Always
            } else {
                Dimensions::Never
            },
            truncate,
        };
        render_frame(df, &col_pos, &opts)
    }

    /// Rich HTML table for Jupyter (`_repr_html_`). pandas defines this only on
    /// DataFrame — a Series falls back to its text repr — so volas matches and
    /// exposes it on DataFrame alone.
    pub(crate) fn _repr_html_(&self) -> PyResult<String> {
        render_frame_html(self.data_view(&mut volas_core::MemoryBudget::host_default())?.as_ref())
    }
}
