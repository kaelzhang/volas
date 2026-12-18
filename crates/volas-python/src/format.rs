//! pandas-compatible text / HTML rendering for `Series` / `DataFrame` / `Row`.
//!
//! The text layout reproduces pandas's console formatting closely (per-column
//! float decimals with scientific-notation fallback for tiny/huge values, a
//! leading sign-space on numeric / bool / string cells, a left-justified index
//! column, right-justified data columns joined by a single space, head/tail
//! truncation, and the `[N rows x M columns]` footer). Rendering runs in two
//! passes — measure widths and exact byte count first, admit the output buffer
//! against `MemoryBudget`, then stream directly into it without materialising
//! intermediate cell tables.

use std::fmt::Write as _;
use std::ops::Range;

use pyo3::PyResult;
use volas_core::datetime::{self, FractionalSeconds};
use volas_core::{Column, ColumnView, DataFrame, Index, IndexKind, MemoryBudget, Series, Tz};
use volas_io::{datetime_precision, index_label_csv, FloatFormat};

/// Default text for the NA singleton across data dtypes.
pub(crate) const NA_REPR: &str = "<NA>";

/// pandas clamps min_rows to max_rows; 0 / None mean no explicit limit.
/// A one-row budget displays the head only (pandas retains max_rows head rows).
pub(crate) fn row_truncation(n: usize, max_rows: Option<usize>, min_rows: Option<usize>) -> Option<(usize, usize)> {
    let max = max_rows.filter(|&m| m > 0 && n > m)?;
    let budget = min_rows.filter(|&m| m > 0).unwrap_or(max).min(max);
    let half = budget / 2;
    Some(if half == 0 { (max, 0) } else { (half, half) })
}

// ===========================================================================
// pandas-style table rendering
// ===========================================================================

/// When to print the `[N rows x M columns]` dimensions footer.
#[derive(Clone, Copy)]
pub(crate) enum Dimensions {
    /// Never (a non-truncated `to_string` with `show_dimensions=False`).
    Never,
    /// Always (`to_string` with `show_dimensions=True`).
    Always,
    /// Only when the table is truncated (the repr default — pandas's
    /// `display.show_dimensions='truncate'`).
    OnTruncate,
}

/// Display options threaded through the table renderer.
pub(crate) struct DisplayOpts<'a> {
    /// Whether to print the column-name header row.
    pub header: bool,
    /// Whether to print the index column.
    pub index: bool,
    /// String used for any missing cell (the `volas.NA` symbol `<NA>` by default).
    pub na_rep: &'a str,
    /// Parsed `float_format` spec; `None` uses the per-column decimal format.
    pub float_format: Option<FloatFormat>,
    /// When to print the dimensions footer.
    pub dimensions: Dimensions,
    /// `Some((head, tail))` → show head and tail rows with an ellipsis row in
    /// between; `None` → no truncation.
    pub truncate: Option<(usize, usize)>,
}

/// Admit `bytes` of rendered text against `budget` and reserve one output
/// buffer fallibly before writing any padded lines.
pub(crate) fn admit_rendered_string(lines: usize, bytes: u128, budget: &MemoryBudget) -> PyResult<String> {
    let _g = budget.workspace("rendered text bytes").reserve(lines, bytes).map_err(crate::pyerr)?;
    let cap = usize::try_from(bytes).unwrap_or(usize::MAX);
    let mut out = String::new();
    out.try_reserve_exact(cap).map_err(|_| crate::pyerr(volas_core::materialization::reservation_error(0, "rendered text bytes")))?;
    Ok(out)
}

fn push_spaces(out: &mut String, mut count: usize) {
    const SPACES: &str = "                                                                ";
    while count >= SPACES.len() {
        out.push_str(SPACES);
        count -= SPACES.len();
    }
    if count > 0 {
        out.push_str(&SPACES[..count]);
    }
}

/// Append `s` left-justified to `w` columns (padding on the right).
fn push_ljust(out: &mut String, s: &str, w: usize) {
    out.push_str(s);
    push_spaces(out, w.saturating_sub(s.chars().count()));
}

/// Append `s` right-justified to `w` columns (padding on the left).
fn push_rjust(out: &mut String, s: &str, w: usize) {
    push_spaces(out, w.saturating_sub(s.chars().count()));
    out.push_str(s);
}

/// Center `s` in `w` columns, matching Python's `str.center` (which biases the
/// extra space left or right via the `marg & width & 1` term). Used for the
/// Series truncation ellipsis.
fn push_py_center(out: &mut String, s: &str, w: usize) {
    let n = s.chars().count();
    if w <= n {
        out.push_str(s);
        return;
    }
    let marg = w - n;
    let left = marg / 2 + (marg & w & 1);
    push_spaces(out, left);
    out.push_str(s);
    push_spaces(out, marg - left);
}

/// Disjoint head and tail row ranges to display, without allocating a row-index `Vec`.
#[derive(Clone)]
struct RowSlice {
    head: Range<usize>,
    tail: Range<usize>,
    truncated: bool,
}

impl RowSlice {
    fn new(n: usize, truncate: Option<(usize, usize)>) -> Self {
        let (head, tail) = row_sections(n, truncate);
        Self { head, tail, truncated: truncate.is_some() }
    }

    fn iter(&self) -> impl Iterator<Item = usize> + Clone {
        self.head.clone().chain(self.tail.clone())
    }

    fn body_rows(&self) -> usize {
        self.head.len() + self.tail.len() + usize::from(self.truncated)
    }
}

/// The displayed row positions and whether truncation occurred. Head and tail
/// positions are disjoint; a head-only selection puts the ellipsis at the end.
pub(crate) fn row_sections(n: usize, truncate: Option<(usize, usize)>) -> (Range<usize>, Range<usize>) {
    match truncate {
        Some((head, tail)) => {
            let head = head.min(n);
            let tail = tail.min(n - head);
            (0..head, n - tail..n)
        }
        None => (0..n, n..n),
    }
}

pub(crate) fn repr_row_truncation(n: usize) -> Option<(usize, usize)> {
    row_truncation(n, Some(60), Some(10))
}

/// Whether a UTC-ns instant falls exactly on midnight in `tz` (so a datetime
/// index of pure dates renders date-only, like pandas).
fn is_midnight(ns: i64, tz: &Tz) -> bool {
    let (_, _, _, h, mi, s) = datetime::civil_parts_tz(ns, tz);
    h == 0 && mi == 0 && s == 0 && ns.rem_euclid(datetime::NS_PER_SEC) == 0
}

/// Write a UTC-ns instant as a `YYYY-MM-DD` date in `tz`.
fn write_date(buf: &mut String, ns: i64, tz: &Tz) {
    let (y, mo, d, _, _, _) = datetime::civil_parts_tz(ns, tz);
    let _ = write!(buf, "{y:04}-{mo:02}-{d:02}");
}

fn frac_digits(precision: FractionalSeconds) -> usize {
    match precision {
        FractionalSeconds::Seconds => 0,
        FractionalSeconds::Milliseconds => 3,
        FractionalSeconds::Microseconds => 6,
        FractionalSeconds::Nanoseconds => 9,
    }
}

/// Format a datetime index instant in `tz` with uniform column `precision`,
/// preserving the aware UTC offset suffix when `tz` is aware.
fn write_ns_offset_with_fraction(buf: &mut String, ns: i64, tz: &Tz, precision: FractionalSeconds) {
    let text = datetime::format_ns_offset(ns, tz);
    let want = frac_digits(precision);
    let have = frac_digits(FractionalSeconds::for_instant(ns));
    if have >= want || ns == datetime::NAT {
        buf.push_str(&text);
        return;
    }
    let suffix_at = if tz.is_aware() {
        text.find(' ')
            .and_then(|sp| text[sp + 1..].find(['+', '-']).map(|p| sp + 1 + p))
            .unwrap_or(text.len())
    } else {
        text.len()
    };
    buf.push_str(&text[..suffix_at]);
    if have == 0 {
        buf.push('.');
    }
    for _ in have..want {
        buf.push('0');
    }
    buf.push_str(&text[suffix_at..]);
}

#[derive(Clone, Copy)]
enum IndexFmt {
    Datetime { all_midnight: bool, precision: FractionalSeconds },
    Other,
}

impl IndexFmt {
    fn plan(index: &Index, rows: &RowSlice) -> Self {
        match index.kind() {
            IndexKind::Datetime(v, tz) => {
                let all_midnight = !tz.is_aware() && rows.iter().all(|i| is_midnight(v[i], tz));
                let precision = if all_midnight {
                    FractionalSeconds::Seconds
                } else {
                    datetime_precision(rows.iter().map(|i| v[i]))
                };
                Self::Datetime { all_midnight, precision }
            }
            _ => Self::Other,
        }
    }

    fn write_cell(self, index: &Index, i: usize, buf: &mut String) {
        buf.clear();
        match (self, index.kind()) {
            (Self::Datetime { all_midnight, precision }, IndexKind::Datetime(v, tz)) => {
                if all_midnight {
                    write_date(buf, v[i], tz);
                } else {
                    write_ns_offset_with_fraction(buf, v[i], tz, precision);
                }
            }
            (_, IndexKind::Range { .. } | IndexKind::IntRange(_)) => {
                let _ = write!(buf, "{}", index.label_at(i).as_i64().unwrap());
            }
            (_, IndexKind::Int64(v)) => {
                let _ = write!(buf, "{}", v[i]);
            }
            (_, IndexKind::Str(v)) => buf.push_str(v.get(i)),
            (_, IndexKind::Datetime(v, tz)) => buf.push_str(&datetime::format_ns_offset(v[i], tz)),
        }
    }
}

/// Column-uniform float formatting decision.
#[derive(Clone, Copy)]
enum FloatColMode {
    Explicit(FloatFormat),
    Fixed(usize),
    Scientific,
}

/// Thresholds below/above which default fixed-point `repr` switches the column
/// to scientific notation so tiny nonzero floats never render as `0.0` and huge
/// magnitudes never expand into hundreds of digits.
const SCI_SMALL_THRESHOLD: f64 = 1e-4;
const SCI_LARGE_THRESHOLD: f64 = 1e16;

fn plan_float_mode(values: impl Iterator<Item = f64>, ff: Option<FloatFormat>) -> FloatColMode {
    if let Some(ff) = ff {
        return FloatColMode::Explicit(ff);
    }
    let mut d = 1usize;
    let mut scratch = String::new();
    for x in values {
        if !x.is_finite() {
            continue;
        }
        let ax = x.abs();
        if ax != 0.0 && !(SCI_SMALL_THRESHOLD..SCI_LARGE_THRESHOLD).contains(&ax) {
            return FloatColMode::Scientific;
        }
        scratch.clear();
        let _ = write!(scratch, "{x:.6}");
        let frac = scratch[scratch.len() - 6..].trim_end_matches('0');
        d = d.max(frac.len().max(1));
    }
    FloatColMode::Fixed(d.min(6))
}

fn write_float_cell(buf: &mut String, x: f64, mode: FloatColMode, leading_space: bool) {
    if x.is_nan() {
        buf.push_str("NaN");
        return;
    }
    if leading_space && !x.is_sign_negative() {
        buf.push(' ');
    }
    match mode {
        FloatColMode::Explicit(ff) => buf.push_str(&ff.format(x)),
        FloatColMode::Fixed(d) => {
            let _ = write!(buf, "{x:.d$}");
        }
        FloatColMode::Scientific => {
            let ff = FloatFormat::new(Some(6), 'e').expect("valid scientific format");
            buf.push_str(&ff.format(x));
        }
    }
}

#[derive(Clone, Copy)]
enum ColFmt {
    Float(FloatColMode),
    Datetime { all_midnight: bool, precision: FractionalSeconds },
    Other,
}

impl ColFmt {
    fn plan(col: &Column, rows: &RowSlice, ff: Option<FloatFormat>) -> Self {
        match col.view() {
            ColumnView::F64(v, valid) => Self::Float(plan_float_mode(
                rows.iter().filter(|&i| valid.is_valid(i)).map(|i| v[i]),
                ff,
            )),
            ColumnView::F32(v, valid) => Self::Float(plan_float_mode(
                rows.iter().filter(|&i| valid.is_valid(i)).map(|i| f64::from(v[i])),
                ff,
            )),
            ColumnView::Datetime(v, valid) => {
                let all_midnight = rows
                    .iter()
                    .filter(|&i| valid.is_valid(i))
                    .all(|i| is_midnight(v[i], &Tz::Utc));
                let precision = if all_midnight {
                    FractionalSeconds::Seconds
                } else {
                    datetime_precision(rows.iter().filter(|&i| valid.is_valid(i)).map(|i| v[i]))
                };
                Self::Datetime { all_midnight, precision }
            }
            _ => Self::Other,
        }
    }

    fn write_cell(self, col: &Column, i: usize, na_rep: &str, leading_space: bool, buf: &mut String) {
        buf.clear();
        if !col.is_valid(i) {
            buf.push_str(na_rep);
            return;
        }
        match col.view() {
            ColumnView::F64(v, _) => {
                let Self::Float(mode) = self else { unreachable!() };
                write_float_cell(buf, v[i], mode, leading_space);
            }
            ColumnView::F32(v, _) => {
                let Self::Float(mode) = self else { unreachable!() };
                write_float_cell(buf, f64::from(v[i]), mode, leading_space);
            }
            ColumnView::I64(v, _) => {
                if leading_space && v[i] >= 0 {
                    buf.push(' ');
                }
                let _ = write!(buf, "{}", v[i]);
            }
            ColumnView::I32(v, _) => {
                if leading_space && v[i] >= 0 {
                    buf.push(' ');
                }
                let _ = write!(buf, "{}", v[i]);
            }
            ColumnView::Bool(v, _) => {
                if leading_space {
                    buf.push(' ');
                }
                buf.push_str(if v[i] { "True" } else { "False" });
            }
            ColumnView::Str(v, _) => {
                if leading_space {
                    buf.push(' ');
                }
                buf.push_str(v.get(i));
            }
            ColumnView::Datetime(v, _) => {
                let Self::Datetime { all_midnight, precision } = self else { unreachable!() };
                if all_midnight {
                    write_date(buf, v[i], &Tz::Utc);
                } else {
                    buf.push_str(&datetime::format_ns_with_fraction(v[i], precision));
                }
            }
        }
    }

    fn measure_cell(
        self, col: &Column, i: usize, na_rep: &str, na_width: &mut Option<usize>, scratch: &mut String,
    ) -> (usize, u128) {
        if !col.is_valid(i) {
            let width = *na_width.get_or_insert_with(|| na_rep.chars().count());
            return (width, (na_rep.len() - width) as u128);
        }
        if let ColumnView::Str(values, _) = col.view() {
            let text = values.get(i);
            let width = text.chars().count();
            return (width + 1, (text.len() - width) as u128);
        }
        self.write_cell(col, i, na_rep, true, scratch);
        let width = scratch.chars().count();
        (width, (scratch.len() - width) as u128)
    }
}

fn frame_label<'a>(fmt: IndexFmt, index: &'a Index, row: usize, scratch: &'a mut String) -> &'a str {
    if let IndexKind::Str(labels) = index.kind() { return labels.get(row); }
    fmt.write_cell(index, row, scratch);
    scratch
}

/// Render a frame as a pandas-style aligned text table. `col_pos` selects which
/// columns to show (in order).
#[cfg(test)]
pub(crate) fn render_frame(df: &DataFrame, col_pos: &[usize], opts: &DisplayOpts) -> PyResult<String> {
    render_frame_in(df, col_pos, opts, &MemoryBudget::host_default())
}

pub(crate) fn render_frame_in(
    df: &DataFrame,
    col_pos: &[usize],
    opts: &DisplayOpts,
    budget: &MemoryBudget,
) -> PyResult<String> {
    let n = df.height();
    if n == 0 || col_pos.is_empty() {
        return crate::frame_repr::empty_frame(df, col_pos, opts, budget);
    }
    let rows = RowSlice::new(n, opts.truncate);
    let idx_fmt = IndexFmt::plan(df.index(), &rows);

    let mut scratch = admit_rendered_string(1, 64, budget)?;
    let mut idx_w = 0usize;
    let mut idx_utf8_extra = 0u128;
    if opts.index {
        for i in rows.iter() {
            let text = frame_label(idx_fmt, df.index(), i, &mut scratch);
            let chars = text.chars().count();
            idx_w = idx_w.max(chars);
            idx_utf8_extra = idx_utf8_extra.saturating_add((text.len() - chars) as u128);
        }
    }
    let ell_idx = if idx_w > 3 { "..." } else { ".." };
    if opts.index && rows.truncated {
        idx_w = idx_w.max(ell_idx.len());
    }

    let metadata_bytes = col_pos.len() as u128 * size_of::<(ColFmt, usize, usize)>() as u128;
    let _prep_guard = budget
        .workspace("text render preparation")
        .reserve(col_pos.len(), metadata_bytes + scratch.capacity() as u128)
        .map_err(crate::errors::pyerr)?;
    let mut columns = Vec::new();
    columns
        .try_reserve_exact(col_pos.len())
        .map_err(|_| crate::errors::pyerr(volas_core::materialization::reservation_error(0, "text render preparation")))?;
    let mut body_utf8_extra = 0u128;
    let mut header_utf8_extra = 0u128;
    let mut na_width = None;
    for &j in col_pos {
        let col = &df.columns()[j];
        let fmt = ColFmt::plan(col, &rows, opts.float_format);
        let mut vw = 0usize;
        for i in rows.iter() {
            let (chars, extra) = fmt.measure_cell(col, i, opts.na_rep, &mut na_width, &mut scratch);
            vw = vw.max(chars);
            body_utf8_extra = body_utf8_extra.saturating_add(extra);
        }
        let name = &df.names()[j];
        let mut width = vw;
        if opts.header {
            let chars = name.chars().count();
            width = width.max(chars + usize::from(col.dtype() != volas_core::DType::Datetime));
            header_utf8_extra += (name.len() - chars) as u128;
        }
        columns.push((fmt, vw, if rows.truncated { width.max(2) } else { width }));
    }
    let iname = df.index().name().unwrap_or("");
    let iname_chars = iname.chars().count();
    if opts.index {
        idx_w = idx_w.max(iname_chars);
    }

    let sep_count = if opts.index { columns.len() } else { columns.len().saturating_sub(1) };
    let row_chars = (if opts.index { idx_w as u128 } else { 0 })
        .saturating_add(columns.iter().map(|&(_, _, width)| width as u128).sum::<u128>())
        .saturating_add(sep_count as u128);
    let body_rows = rows.body_rows();
    let show_iname = opts.header && opts.index && !iname.is_empty();
    let header_lines = usize::from(opts.header) + usize::from(show_iname);
    let total_lines = header_lines + body_rows;
    let iname_utf8_extra = if show_iname { (iname.len() - iname_chars) as u128 } else { 0 };
    let footer = dimensions_footer(opts.dimensions, rows.truncated, n, col_pos.len());
    let total_bytes = (total_lines as u128)
        .saturating_mul(row_chars)
        .saturating_add(header_utf8_extra)
        .saturating_add(iname_utf8_extra)
        .saturating_add(idx_utf8_extra)
        .saturating_add(body_utf8_extra)
        .saturating_add(total_lines.saturating_sub(1) as u128)
        .saturating_add(footer.len() as u128);

    drop(_prep_guard);
    let _render_guard = budget
        .workspace("rendered text bytes")
        .reserve(total_lines, total_bytes + metadata_bytes + scratch.capacity() as u128 + footer.capacity() as u128)
        .map_err(crate::errors::pyerr)?;
    drop(_render_guard);
    let mut out = admit_rendered_string(total_lines, total_bytes, budget)?;
    let mut wrote_line = false;
    if opts.header {
        if opts.index {
            push_spaces(&mut out, idx_w);
        }
        for (j, (&pos, &(_, _, width))) in col_pos.iter().zip(&columns).enumerate() {
            if opts.index || j > 0 { out.push(' '); }
            let name = &df.names()[pos];
            let width = if df.columns()[pos].dtype() == volas_core::DType::Datetime { width } else {
                out.push(' ');
                width - 1
            };
            push_rjust(&mut out, name, width);
        }
        wrote_line = true;
        if show_iname {
            out.push('\n');
            push_ljust(&mut out, iname, idx_w);
            for &(_, _, w) in &columns {
                out.push(' ');
                push_spaces(&mut out, w);
            }
        }
    }

    let write_data_row = |out: &mut String, wrote_line: &mut bool, row_idx: usize, scratch: &mut String| {
        if *wrote_line {
            out.push('\n');
        }
        *wrote_line = true;
        if opts.index {
            push_ljust(out, frame_label(idx_fmt, df.index(), row_idx, scratch), idx_w);
        }
        for (k, (&j, &(fmt, _, width))) in col_pos.iter().zip(&columns).enumerate() {
            if opts.index || k > 0 { out.push(' '); }
            let col = &df.columns()[j];
            if !col.is_valid(row_idx) {
                push_rjust(out, opts.na_rep, width);
            } else if let ColumnView::Str(values, _) = col.view() {
                out.push(' ');
                push_rjust(out, values.get(row_idx), width - 1);
            } else {
                fmt.write_cell(col, row_idx, opts.na_rep, true, scratch);
                push_rjust(out, scratch, width);
            }
        }
    };

    for row_idx in rows.head.clone() {
        write_data_row(&mut out, &mut wrote_line, row_idx, &mut scratch);
    }
    if rows.truncated {
        if wrote_line {
            out.push('\n');
        }
        wrote_line = true;
        if opts.index {
            push_ljust(&mut out, ell_idx, idx_w);
        }
        for (k, &(_, vw, width)) in columns.iter().enumerate() {
            if opts.index || k > 0 {
                out.push(' ');
            }
            push_rjust(&mut out, if vw > 3 { "..." } else { ".." }, width);
        }
    }
    for row_idx in rows.tail.clone() {
        write_data_row(&mut out, &mut wrote_line, row_idx, &mut scratch);
    }
    out.push_str(&footer);
    debug_assert_eq!(out.len() as u128, total_bytes);
    Ok(out)
}

pub(crate) fn dimensions_footer(dimensions: Dimensions, truncated: bool, rows: usize, cols: usize) -> String {
    let show_footer = match dimensions {
        Dimensions::Always => true,
        Dimensions::OnTruncate => truncated,
        Dimensions::Never => false,
    };
    if show_footer {
        format!("\n\n[{rows} rows x {cols} columns]")
    } else {
        String::new()
    }
}


// --- vertical (Series / Row) rendering -------------------------------------

/// Render a `Series` as pandas does: a vertical `label   value` table, with a
/// `Name: <name>, [Length: <n>,] dtype: <dtype>` footer when `footer` is set
/// (repr / str) and omitted for `to_string`.
pub(crate) fn render_series(
    s: &Series,
    na_rep: &str,
    ff: Option<FloatFormat>,
    truncate: Option<(usize, usize)>,
    footer: bool,
) -> PyResult<String> {
    render_series_in(s, na_rep, ff, truncate, footer, &MemoryBudget::host_default())
}

pub(crate) fn render_series_in(
    s: &Series,
    na_rep: &str,
    ff: Option<FloatFormat>,
    truncate: Option<(usize, usize)>,
    footer: bool,
    budget: &MemoryBudget,
) -> PyResult<String> {
    let n = s.len();
    let dtype = s.data().dtype().name();
    if n == 0 {
        return Ok(match &s.name() {
            Some(name) => format!("Series([], Name: {name}, dtype: {dtype})"),
            None => format!("Series([], dtype: {dtype})"),
        });
    }
    let rows = RowSlice::new(n, truncate);
    let idx_fmt = IndexFmt::plan(s.index(), &rows);
    let col_fmt = ColFmt::plan(s.data(), &rows, ff);
    let mut scratch = String::with_capacity(64);
    let mut lw = 0usize;
    let mut l_extra = 0u128;
    let mut vw = 0usize;
    let mut v_extra = 0u128;
    let mut na_width = None;
    for i in rows.iter() {
        idx_fmt.write_cell(s.index(), i, &mut scratch);
        let lc = scratch.chars().count();
        lw = lw.max(lc);
        l_extra = l_extra.saturating_add((scratch.len() - lc) as u128);
        let (vc, extra) = col_fmt.measure_cell(s.data(), i, na_rep, &mut na_width, &mut scratch);
        vw = vw.max(vc);
        v_extra = v_extra.saturating_add(extra);
    }
    let ell = if vw > 3 { "..." } else { ".." };
    let ell_w = vw.max(ell.len());
    let final_vw = if rows.truncated { ell_w } else { vw };

    let prefix = match s.index().name() {
        Some(name) => format!("{name}\n"),
        None => String::new(),
    };
    let suffix = if footer {
        let mut parts: Vec<String> = Vec::new();
        if let Some(name) = &s.name() {
            parts.push(format!("Name: {name}"));
        }
        if rows.truncated {
            parts.push(format!("Length: {n}"));
        }
        parts.push(format!("dtype: {dtype}"));
        format!("\n{}", parts.join(", "))
    } else {
        String::new()
    };

    let body_rows = rows.body_rows();
    let row_chars = (lw as u128).saturating_add(3).saturating_add(final_vw as u128);
    let total_bytes = (prefix.len() as u128)
        .saturating_add((body_rows as u128).saturating_mul(row_chars))
        .saturating_add(l_extra)
        .saturating_add(v_extra)
        .saturating_add(body_rows.saturating_sub(1) as u128)
        .saturating_add(suffix.len() as u128);
    let mut out = admit_rendered_string(body_rows, total_bytes, budget)?;
    out.push_str(&prefix);
    let mut first = true;
    let write_row = |out: &mut String, first: &mut bool, row_idx: usize, scratch: &mut String| {
        if !*first {
            out.push('\n');
        }
        *first = false;
        idx_fmt.write_cell(s.index(), row_idx, scratch);
        push_ljust(out, scratch, lw);
        out.push_str("   ");
        col_fmt.write_cell(s.data(), row_idx, na_rep, true, scratch);
        push_rjust(out, scratch, final_vw);
    };
    for row_idx in rows.head.clone() {
        write_row(&mut out, &mut first, row_idx, &mut scratch);
    }
    if rows.truncated {
        if !first {
            out.push('\n');
        }
        first = false;
        push_spaces(&mut out, lw);
        out.push_str("   ");
        push_py_center(&mut out, ell, vw);
    }
    for row_idx in rows.tail.clone() {
        write_row(&mut out, &mut first, row_idx, &mut scratch);
    }
    out.push_str(&suffix);
    debug_assert_eq!(out.len() as u128, total_bytes);
    Ok(out)
}

/// Render a `Row` (a 1-row frame) vertically — `column   value` lines with a
/// `Name: <row label>` footer. Unlike pandas (whose row IS an object Series and
/// prints `dtype: object`), a volas Row is a typed record with no single dtype,
/// so the footer never claims one.
pub(crate) fn render_row(df: &DataFrame, footer: bool) -> PyResult<String> {
    let budget = MemoryBudget::host_default();
    let labels = df.names();
    let first = df.columns().first().map(|c| c.dtype());
    let uniform_float = first
        .filter(|d| matches!(d, volas_core::DType::F64 | volas_core::DType::F32))
        .filter(|d0| df.columns().iter().all(|c| c.dtype() == *d0))
        .map(|_| {
            plan_float_mode(
                df.columns()
                    .iter()
                    .filter(|c| c.is_valid(0))
                    .map(|c| c.get_f64(0)),
                None,
            )
        });
    let one = RowSlice::new(1, None);
    let mut scratch = String::with_capacity(64);
    let mut lw = 0usize;
    let mut l_extra = 0u128;
    let mut vw = 0usize;
    let mut v_extra = 0u128;
    for (label, col) in labels.iter().zip(df.columns()) {
        let lc = label.chars().count();
        lw = lw.max(lc);
        l_extra = l_extra.saturating_add((label.len() - lc) as u128);
        write_row_value(col, uniform_float, &one, &mut scratch);
        let vc = scratch.chars().count();
        vw = vw.max(vc);
        v_extra = v_extra.saturating_add((scratch.len() - vc) as u128);
    }
    let suffix = if footer {
        let label = index_label_csv(df.index(), 0);
        format!("\nName: {label}")
    } else {
        String::new()
    };
    let n = labels.len();
    let row_chars = (lw as u128).saturating_add(3).saturating_add(vw as u128);
    let total_bytes = (n as u128)
        .saturating_mul(row_chars)
        .saturating_add(l_extra)
        .saturating_add(v_extra)
        .saturating_add(n.saturating_sub(1) as u128)
        .saturating_add(suffix.len() as u128);
    let mut out = admit_rendered_string(n, total_bytes, &budget)?;
    for (i, (label, col)) in labels.iter().zip(df.columns()).enumerate() {
        if i > 0 {
            out.push('\n');
        }
        push_ljust(&mut out, label, lw);
        out.push_str("   ");
        write_row_value(col, uniform_float, &one, &mut scratch);
        push_rjust(&mut out, &scratch, vw);
    }
    out.push_str(&suffix);
    debug_assert_eq!(out.len() as u128, total_bytes);
    Ok(out)
}

fn write_row_value(col: &Column, uniform_float: Option<FloatColMode>, one: &RowSlice, buf: &mut String) {
    buf.clear();
    if let Some(mode) = uniform_float {
        if !col.is_valid(0) {
            buf.push_str(NA_REPR);
        } else {
            write_float_cell(buf, col.get_f64(0), mode, true);
        }
        return;
    }
    let fmt = ColFmt::plan(col, one, None);
    fmt.write_cell(col, 0, NA_REPR, true, buf);
}

// --- HTML (Jupyter) --------------------------------------------------------

/// Exact UTF-8 byte length after HTML-escaping the five XML special characters.
fn html_escaped_len(s: &str) -> u128 {
    let mut extra = 0u128;
    for b in s.bytes() {
        extra += match b {
            b'&' => 4,
            b'<' | b'>' => 3,
            b'"' | b'\'' => 5,
            _ => 0,
        };
    }
    (s.len() as u128).saturating_add(extra)
}

/// Write `s` with XML special characters escaped directly into a pre-reserved buffer.
fn push_html_escaped(out: &mut String, s: &str) {
    let mut start = 0usize;
    for (i, b) in s.bytes().enumerate() {
        let esc = match b {
            b'&' => "&amp;",
            b'<' => "&lt;",
            b'>' => "&gt;",
            b'"' => "&quot;",
            b'\'' => "&#x27;",
            _ => continue,
        };
        out.push_str(&s[start..i]);
        out.push_str(esc);
        start = i + 1;
    }
    out.push_str(&s[start..]);
}

/// Render a frame as the Jupyter HTML table pandas emits (`_repr_html_`). Cell
/// text uses the same per-column float / datetime formatting as the text table,
/// but without the leading sign-space (HTML right-aligns via CSS).
pub(crate) fn render_frame_html(df: &DataFrame, budget: &MemoryBudget) -> PyResult<String> {
    const HTML_PREFIX: &str = "<div>\n<style scoped>\n    .dataframe tbody tr th:only-of-type {\n        vertical-align: middle;\n    }\n\n    .dataframe tbody tr th {\n        vertical-align: top;\n    }\n\n    .dataframe thead th {\n        text-align: right;\n    }\n</style>\n<table border=\"1\" class=\"dataframe\">\n  <thead>\n    <tr style=\"text-align: right;\">\n      <th></th>\n";
    let n = df.height();
    let width = df.width();
    let rows = RowSlice::new(n, repr_row_truncation(n));
    let idx_fmt = IndexFmt::plan(df.index(), &rows);
    let metadata_bytes = width as u128 * size_of::<ColFmt>() as u128;
    let _prep_guard = budget
        .workspace("HTML render preparation")
        .reserve(width, metadata_bytes + 64)
        .map_err(crate::errors::pyerr)?;
    let mut col_fmts = Vec::new();
    col_fmts
        .try_reserve_exact(width)
        .map_err(|_| crate::errors::pyerr(volas_core::materialization::reservation_error(0, "HTML render preparation")))?;
    col_fmts.extend(df.columns().iter().map(|col| ColFmt::plan(col, &rows, None)));
    drop(_prep_guard);
    let mut scratch = admit_rendered_string(1, 64, budget)?;

    let mut total = HTML_PREFIX.len() as u128;
    for name in df.names() {
        total = total.saturating_add(16).saturating_add(html_escaped_len(name));
    }
    total = total.saturating_add(10);
    if let Some(name) = df.index().name() {
        total = total
            .saturating_add(25)
            .saturating_add(html_escaped_len(name))
            .saturating_add((width as u128).saturating_mul(16))
            .saturating_add(10);
    }
    total = total.saturating_add(21);
    // Fast O(rows * width) raw-byte lower bound before scanning every string byte
    // for HTML escaping, so oversized shared-column frames refuse immediately.
    let mut raw_lower = total;
    for i in rows.iter() {
        raw_lower = raw_lower.saturating_add(35);
        for col in df.columns() {
            let cell_min = match col.view() {
                ColumnView::Str(buf, valid) if valid.is_valid(i) => buf.get(i).len() as u128,
                _ => 0,
            };
            raw_lower = raw_lower.saturating_add(16).saturating_add(cell_min);
            if raw_lower > budget.limit() {
                let _ = budget
                    .workspace("formatted HTML")
                    .reserve(rows.body_rows(), raw_lower)
                    .map_err(crate::errors::pyerr)?;
            }
        }
    }
    let mut last_text = None;
    for i in rows.iter() {
        let text = frame_label(idx_fmt, df.index(), i, &mut scratch);
        total = total
            .saturating_add(25)
            .saturating_add(html_escaped_len(text))
            .saturating_add(10);
        for (col, &fmt) in df.columns().iter().zip(&col_fmts) {
            let cell_bytes = match col.view() {
                ColumnView::Str(buf, valid) if valid.is_valid(i) => {
                    let text = buf.get(i);
                    // Adjacent columns can share the same immutable string buffer.
                    match last_text {
                        Some((previous, bytes)) if std::ptr::eq(previous, text) => bytes,
                        _ => {
                            let bytes = html_escaped_len(text);
                            last_text = Some((text, bytes));
                            bytes
                        }
                    }
                }
                _ => {
                    fmt.write_cell(col, i, NA_REPR, false, &mut scratch);
                    html_escaped_len(&scratch)
                }
            };
            total = total.saturating_add(16).saturating_add(cell_bytes);
            if total > budget.limit() {
                let _ = budget
                    .workspace("formatted HTML")
                    .reserve(rows.body_rows(), total)
                    .map_err(crate::errors::pyerr)?;
            }
        }
    }
    if rows.truncated {
        total = total
            .saturating_add(25 + 3 + 10)
            .saturating_add((width as u128).saturating_mul(16 + 3));
    }
    let footer = if rows.truncated {
        format!("<p>{n} rows × {width} columns</p>\n")
    } else {
        String::new()
    };
    total = total
        .saturating_add(20)
        .saturating_add(footer.len() as u128)
        .saturating_add(6);

    let _ = budget
        .workspace("formatted HTML")
        .reserve(rows.body_rows(), total + metadata_bytes + scratch.capacity() as u128 + footer.capacity() as u128)
        .map_err(crate::errors::pyerr)?;
    let mut s = admit_rendered_string(rows.body_rows(), total, budget)?;
    s.push_str(HTML_PREFIX);
    for name in df.names() {
        s.push_str("      <th>");
        push_html_escaped(&mut s, name);
        s.push_str("</th>\n");
    }
    s.push_str("    </tr>\n");
    if let Some(name) = df.index().name() {
        s.push_str("    <tr>\n      <th>");
        push_html_escaped(&mut s, name);
        s.push_str("</th>\n");
        for _ in 0..width {
            s.push_str("      <th></th>\n");
        }
        s.push_str("    </tr>\n");
    }
    s.push_str("  </thead>\n  <tbody>\n");
    let write_html_row = |s: &mut String, i: usize, scratch: &mut String| {
        s.push_str("    <tr>\n      <th>");
        push_html_escaped(s, frame_label(idx_fmt, df.index(), i, scratch));
        s.push_str("</th>\n");
        for (col, &fmt) in df.columns().iter().zip(&col_fmts) {
            s.push_str("      <td>");
            if !col.is_valid(i) {
                push_html_escaped(s, NA_REPR);
            } else if let ColumnView::Str(values, _) = col.view() {
                push_html_escaped(s, values.get(i));
            } else {
                fmt.write_cell(col, i, NA_REPR, false, scratch);
                push_html_escaped(s, scratch);
            }
            s.push_str("</td>\n");
        }
        s.push_str("    </tr>\n");
    };
    for i in rows.head.clone() {
        write_html_row(&mut s, i, &mut scratch);
    }
    if rows.truncated {
        s.push_str("    <tr>\n      <th>...</th>\n");
        for _ in 0..width {
            s.push_str("      <td>...</td>\n");
        }
        s.push_str("    </tr>\n");
    }
    for i in rows.tail.clone() {
        write_html_row(&mut s, i, &mut scratch);
    }
    s.push_str("  </tbody>\n</table>\n");
    s.push_str(&footer);
    s.push_str("</div>");
    debug_assert_eq!(s.len() as u128, total);
    Ok(s)
}

#[cfg(test)]
mod tests;
