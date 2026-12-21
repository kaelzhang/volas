//! `DataFrame` text / HTML rendering (`__repr__` / `to_string` / `_repr_html_`).


use pyo3::prelude::*;
use volas_core::budget::{try_alloc_exact_vec, MemoryBudget};
use volas_core::DataFrame;

use crate::errors::pyerr;

use crate::format::{
    render_frame_in, render_frame_html, Dimensions,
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
        let mut budget = MemoryBudget::tracked();
        let view = self.data_view(&mut budget)?;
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
        let mut col_res = budget.try_reserve(0, "display columns").map_err(pyerr)?;
        let mut col_pos = try_alloc_exact_vec::<usize>(df.width(), &mut col_res, "display columns")
            .map_err(pyerr)?;
        col_pos.extend(0..df.width());
        let out = render_frame_in(df, col_pos.as_slice(), &opts, &budget);
        drop(col_pos);
        drop(col_res);
        out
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
        let mut budget = MemoryBudget::tracked();
        let columns = columns.map(|columns| {
            crate::sequence::argument_strings_held(columns, "columns", "column labels", &mut budget)
        }).transpose()?;
        let max_rows = max_rows.map(|n| n.into_non_negative("max_rows")).transpose()?;
        let min_rows = min_rows.map(|n| n.into_non_negative("min_rows")).transpose()?;
        let view = self.data_view(&mut budget)?;
        let df = view.as_ref();
        let ff = parse_ff(float_format)?;
        let mut col_res = budget.try_reserve(0, "display columns").map_err(pyerr)?;
        let mut col_pos = try_alloc_exact_vec::<usize>(
            columns.as_ref().map_or(df.width(), |(cols, _)| cols.len()),
            &mut col_res,
            "display columns",
        )
        .map_err(pyerr)?;
        if let Some((columns, _guard)) = columns {
            for name in columns {
                col_pos.push(Self::column_position(df, &name)?);
            }
        } else {
            col_pos.extend(0..df.width());
        }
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
        let out = render_frame_in(df, col_pos.as_slice(), &opts, &budget);
        drop(col_pos);
        drop(col_res);
        out
    }

    /// Rich HTML table for Jupyter (`_repr_html_`). pandas defines this only on
    /// DataFrame — a Series falls back to its text repr — so volas matches and
    /// exposes it on DataFrame alone.
    pub(crate) fn _repr_html_(&self) -> PyResult<String> {
        let mut budget = MemoryBudget::tracked();
        let view = self.data_view(&mut budget)?;
        render_frame_html(&view, &budget)
    }
}

/// The empty-frame placeholder (pandas's `Empty DataFrame\nColumns: [...]\n
/// Index: [...]`), used when the frame has no rows or no selected columns.
pub(crate) fn empty_frame(
    df: &DataFrame,
    col_pos: &[usize],
    opts: &DisplayOpts,
    budget: &MemoryBudget,
) -> PyResult<String> {
    let (head, tail) = crate::format::row_sections(df.height(), opts.truncate);
    let shown = head.len() + tail.len() + usize::from(opts.truncate.is_some());
    let prefix = "Empty DataFrame\nColumns: [";
    let middle = "]\nIndex: [";
    let footer = crate::format::dimensions_footer(opts.dimensions, opts.truncate.is_some(), df.height(), col_pos.len());
    let names = col_pos.iter().map(|&j| df.names()[j].as_str());
    let bytes = prefix.len() + middle.len() + 1 + footer.len() + 2 * col_pos.len().saturating_sub(1)
        + 2 * shown.saturating_sub(1) + if opts.truncate.is_some() { 3 } else { 0 };
    let floor = bytes as u128 + names.clone().map(|name| name.len() as u128).sum::<u128>();
    let _floor_guard = crate::frame_budget::reserve_shared(budget, shown, floor, "rendered text bytes")?;
    let bytes = floor + head.clone().chain(tail.clone())
        .map(|i| volas_io::index_label_csv(df.index(), i).len() as u128).sum::<u128>();
    drop(_floor_guard);
    let mut out = crate::format::admit_rendered_string(shown, bytes, budget)?;
    out.push_str(prefix);
    for (i, name) in names.enumerate() {
        if i != 0 { out.push_str(", "); }
        out.push_str(name);
    }
    out.push_str(middle);
    let separator = out.len();
    let mut push = |label: &str| {
        if out.len() != separator { out.push_str(", "); }
        out.push_str(label);
    };
    for i in head { push(&volas_io::index_label_csv(df.index(), i)); }
    if opts.truncate.is_some() { push("..."); }
    for i in tail { push(&volas_io::index_label_csv(df.index(), i)); }
    out.push(']');
    out.push_str(&footer);
    Ok(out)
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_render_refuses_one_byte_below_the_complete_output() {
        crate::entry_budget::initialize();
        let frame = DataFrame::new(
            vec!["first".into(), "second".into()],
            vec![volas_core::Column::i64(Vec::new()), volas_core::Column::i64(Vec::new())],
            None,
        ).unwrap();
        let expected = "Empty DataFrame\nColumns: [second, first]\nIndex: []";
        let opts = DisplayOpts {
            header: true,
            index: true,
            na_rep: NA_REPR,
            float_format: None,
            dimensions: Dimensions::Never,
            truncate: None,
        };
        let cap = expected.len() as u64;
        Python::attach(|py| {
            let budget = volas_core::test_support::ar7_capped_budget_with_quantum(cap, 1);
            assert_eq!(render_frame_in(&frame, &[1, 0], &opts, &budget).unwrap(), expected);
            let budget = volas_core::test_support::ar7_capped_budget_with_quantum(cap - 1, 1);
            let before = budget.report().reserved_bytes;
            let error = render_frame_in(&frame, &[1, 0], &opts, &budget).unwrap_err();
            assert!(error.is_instance_of::<pyo3::exceptions::PyMemoryError>(py));
            assert_eq!(budget.report().reserved_bytes, before);
        });
    }
}
