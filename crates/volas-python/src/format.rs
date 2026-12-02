//! pandas-compatible text / HTML rendering for `Series` / `DataFrame` / `Row`,
//! plus the lower-level CSV cell formatting shared with `to_csv`.
//!
//! The text layout reproduces pandas's console formatting closely (per-column
//! float decimals, a leading sign-space on numeric / bool / string cells, a
//! left-justified index column, right-justified data columns joined by a single
//! space, head/tail truncation, and the `[N rows x M columns]` footer). It is
//! kept out of `lib.rs` so the binding layer stays a thin set of `#[pymethods]`
//! that delegate here.

use pyo3::PyResult;
use volas_core::ColumnView;
use volas_core::{datetime, Column, DataFrame, Index, IndexKind, Series, Tz};

/// The console display for *any* missing value, regardless of dtype — the single
/// `volas.NA` symbol. A float `NaN`, an int / bool / str NA, and a datetime `NaT`
/// all render identically here; only storage and element access stay dtype-specific.
/// It is the default `na_rep` for every text/HTML renderer (CSV keeps its own).
pub(crate) const NA_REPR: &str = "<NA>";

// ===========================================================================
// CSV cell formatting (shared with `DataFrame.to_csv`)
// ===========================================================================

/// Format the `i`-th cell of a column as a CSV field (`na_rep` for any missing cell).
pub(crate) fn cell_to_csv(
    col: &Column,
    i: usize,
    na_rep: &str,
    ff: Option<(Option<usize>, char)>,
) -> String {
    // A missing cell (float NaN, int/bool NA, datetime NaT) renders as `na_rep`.
    if !col.is_valid(i) {
        return na_rep.to_string();
    }
    match col.view() {
        ColumnView::F64(v) => match ff {
            Some((prec, kind)) => fmt_f64_with(prec, kind, v[i]),
            // Default: the shortest round-trippable form that keeps the decimal
            // point, so `1.0` writes as "1.0" (Rust's `to_string` drops it to "1").
            None => format!("{:?}", v[i]),
        },
        ColumnView::F32(v) => match ff {
            Some((prec, kind)) => fmt_f64_with(prec, kind, v[i] as f64),
            None => format!("{:?}", v[i]),
        },
        ColumnView::Bool(v, _) => if v[i] { "True" } else { "False" }.to_string(),
        ColumnView::I64(v, _) => v[i].to_string(),
        ColumnView::I32(v, _) => v[i].to_string(),
        ColumnView::Str(v, _) => v.get(i).to_string(),
        ColumnView::Datetime(v) => datetime::format_ns(v[i]),
    }
}

/// RFC-4180-escape a CSV field: a field containing the separator, a
/// double-quote, or a line break is wrapped in double quotes with inner quotes
/// doubled — otherwise volas's own read_csv (or any CSV reader) cannot parse
/// the file back (silent structural corruption).
fn csv_escape<'a>(field: &'a str, sep: &str) -> std::borrow::Cow<'a, str> {
    if field.contains(sep) || field.contains('"') || field.contains('\n') || field.contains('\r') {
        format!("\"{}\"", field.replace('"', "\"\"")).into()
    } else {
        field.into()
    }
}

/// Append one CSV record to `out`: its fields escaped ([`csv_escape`]) and joined by
/// `sep`, then a line break. A record of a single empty field is written `""`: an
/// empty line is no record to a CSV reader (volas's and pandas's skip it), so the row
/// would vanish on reading back. A record needs at least one field.
pub(crate) fn push_csv_record<S: AsRef<str>>(out: &mut String, fields: &[S], sep: &str) -> PyResult<()> {
    debug_assert!(!fields.is_empty(), "a CSV record has a field");
    if let [only] = fields {
        if only.as_ref().is_empty() {
            reserve_text(out, 3, "CSV bytes")?;
            out.push_str("\"\"\n");
            return Ok(());
        }
    }
    for (k, field) in fields.iter().enumerate() {
        let field = csv_escape(field.as_ref(), sep);
        reserve_text(out, field.len() + sep.len() + 1, "CSV bytes")?;
        if k > 0 {
            out.push_str(sep);
        }
        out.push_str(&field);
    }
    out.push('\n');
    Ok(())
}

pub(crate) fn reserve_text(out: &mut String, bytes: usize, role: &'static str) -> PyResult<()> {
    volas_core::reserve_row_storage(bytes, role, |n| out.try_reserve(n)).map_err(crate::pyerr)
}

/// Format the `i`-th index label as a CSV field. An aware datetime label carries
/// its UTC offset, so every row names its instant (a DST-repeated wall clock stays
/// two distinct labels) and the file parses back to the same instants.
pub(crate) fn index_label_csv(index: &Index, i: usize) -> String {
    match index.kind() {
        IndexKind::Range { .. } | IndexKind::IntRange(_) => index.label_at(i).as_i64().unwrap().to_string(),
        IndexKind::Int64(v) => v[i].to_string(),
        IndexKind::Datetime(v, tz) => datetime::format_ns_offset(v[i], tz),
        IndexKind::Str(v) => v.get(i).to_owned(),
    }
}

/// The most digits after the decimal point a `float_format` may ask for: the count the
/// smallest float64 (2^-1074) needs to be written exactly, so no value has a digit past
/// it. A longer field is zero padding only — and one row of it has no bound.
pub(crate) const MAX_FLOAT_PRECISION: usize = 1074;

/// Parse a printf-style float format `%[.prec](f|e|g)` (the common pandas
/// `float_format` forms) into `(precision, kind)`; `None` if unrecognized.
pub(crate) fn parse_float_format(fmt: &str) -> Option<(Option<usize>, char)> {
    let body = fmt.strip_prefix('%')?;
    let kind = body.chars().last()?;
    if !matches!(kind, 'f' | 'e' | 'g') {
        return None;
    }
    let prec = match body.strip_prefix('.') {
        Some(rest) => Some(rest[..rest.len() - 1].parse().ok().filter(|p| *p <= MAX_FLOAT_PRECISION)?),
        None if body.len() == 1 => None,
        None => return None,
    };
    Some((prec, kind))
}

/// Apply a parsed [`parse_float_format`] spec to `x`.
fn fmt_f64_with(prec: Option<usize>, kind: char, x: f64) -> String {
    if !x.is_finite() {
        return x.to_string();
    }
    let p = prec.unwrap_or(6);
    match kind {
        'e' => scientific(x, p),
        'g' => {
            // printf chooses notation using the exponent AFTER rounding to p
            // significant digits (e.g. 999.9 at p=3 becomes 1e+03).
            let p = p.max(1);
            let rounded = format!("{x:.digits$e}", digits = p - 1);
            let (mantissa, exponent) = rounded.split_once('e').expect("scientific form");
            let exponent: i32 = exponent.parse().expect("decimal exponent");
            if exponent < -4 || exponent >= p as i32 {
                format!("{}e{exponent:+03}", trim_fraction(mantissa))
            } else {
                let decimals = (p as i64 - 1 - i64::from(exponent)).max(0) as usize;
                trim_fraction(&format!("{x:.decimals$}")).to_string()
            }
        }
        _ => format!("{x:.p$}"),
    }
}

/// printf exponents have a sign and at least two digits.
fn scientific(x: f64, precision: usize) -> String {
    let raw = format!("{x:.precision$e}");
    let (mantissa, exponent) = raw.split_once('e').expect("scientific form");
    let exponent: i32 = exponent.parse().expect("decimal exponent");
    format!("{mantissa}e{exponent:+03}")
}

fn trim_fraction(s: &str) -> &str {
    if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.') } else { s }
}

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
    pub float_format: Option<(Option<usize>, char)>,
    /// When to print the dimensions footer.
    pub dimensions: Dimensions,
    /// `Some((head, tail))` → show head and tail rows with an ellipsis row in
    /// between; `None` → no truncation.
    pub truncate: Option<(usize, usize)>,
}

/// Left-justify `s` to `w` columns (padding on the right).
fn ljust(s: &str, w: usize) -> String {
    let pad = w.saturating_sub(s.chars().count());
    format!("{s}{}", " ".repeat(pad))
}

/// Right-justify `s` to `w` columns (padding on the left).
fn rjust(s: &str, w: usize) -> String {
    let pad = w.saturating_sub(s.chars().count());
    format!("{}{s}", " ".repeat(pad))
}

/// Center `s` in `w` columns, matching Python's `str.center` (which biases the
/// extra space left or right via the `marg & width & 1` term). Used for the
/// Series truncation ellipsis.
fn py_center(s: &str, w: usize) -> String {
    let n = s.chars().count();
    if w <= n {
        return s.to_string();
    }
    let marg = w - n;
    let left = marg / 2 + (marg & w & 1);
    format!("{}{s}{}", " ".repeat(left), " ".repeat(marg - left))
}

/// The displayed row positions and whether truncation occurred. Head and tail
/// positions are disjoint; a head-only selection puts the ellipsis at the end.
fn row_sections(n: usize, truncate: Option<(usize, usize)>) -> (std::ops::Range<usize>, std::ops::Range<usize>) {
    match truncate {
        Some((head, tail)) => {
            // Keep the selection valid even if an internal caller supplies an
            // oversized budget: head and tail never overlap.
            let head = head.min(n);
            let tail = tail.min(n - head);
            (0..head, n - tail..n)
        }
        None => (0..n, n..n),
    }
}

fn displayed_rows(n: usize, truncate: Option<(usize, usize)>) -> (Vec<usize>, bool) {
    let (head, tail) = row_sections(n, truncate);
    let mut positions: Vec<_> = head.collect();
    positions.extend(tail);
    (positions, truncate.is_some())
}

pub(crate) fn repr_row_truncation(n: usize) -> Option<(usize, usize)> {
    row_truncation(n, Some(60), Some(10))
}

/// Whether a UTC-ns instant falls exactly on midnight in `tz` (so a datetime
/// index of pure dates renders date-only, like pandas).
fn is_midnight(ns: i64, tz: &Tz) -> bool {
    let (_, _, _, h, mi, s) = datetime::civil_parts_tz(ns, tz);
    h == 0 && mi == 0 && s == 0 && ns.rem_euclid(1_000_000_000) == 0
}

/// Format a UTC-ns instant as a `YYYY-MM-DD` date in `tz`.
fn fmt_date(ns: i64, tz: &Tz) -> String {
    let (y, mo, d, _, _, _) = datetime::civil_parts_tz(ns, tz);
    format!("{y:04}-{mo:02}-{d:02}")
}

/// Format the index labels at `rows` (a datetime index renders date-only when
/// every displayed instant is midnight, else the full timestamp).
fn index_cells(index: &Index, rows: &[usize]) -> Vec<String> {
    match index.kind() {
        IndexKind::Range { .. } | IndexKind::IntRange(_) =>
            rows.iter().map(|&i| index.label_at(i).as_i64().unwrap().to_string()).collect(),
        IndexKind::Int64(v) => rows.iter().map(|&i| v[i].to_string()).collect(),
        IndexKind::Str(v) => rows.iter().map(|&i| v.get(i).to_owned()).collect(),
        IndexKind::Datetime(v, tz) => {
            let all_midnight = rows.iter().all(|&i| is_midnight(v[i], tz));
            rows.iter()
                .map(|&i| {
                    if all_midnight {
                        fmt_date(v[i], tz)
                    } else {
                        datetime::format_ns_tz(v[i], tz)
                    }
                })
                .collect()
        }
    }
}

/// The number of fractional digits to show for a float column: the max needed
/// (after rounding to 6 places and trimming trailing zeros) over the finite
/// values, clamped to `[1, 6]` — pandas's default column-uniform float format.
fn float_decimals(vals: &[f64]) -> usize {
    let mut d = 1usize;
    for &x in vals {
        if x.is_finite() {
            // "{:.6}" always emits exactly six fractional digits.
            let s = format!("{x:.6}");
            let frac = s[s.len() - 6..].trim_end_matches('0');
            d = d.max(frac.len().max(1));
        }
    }
    d.min(6)
}

/// Prepend a leading sign-space to a non-negative numeric string (pandas's
/// `leading_space`, reserving the slot a `-` would occupy).
fn lead_num(neg: bool, s: String) -> String {
    if neg {
        s
    } else {
        format!(" {s}")
    }
}

/// Format a data column's cells at `rows`, pandas-style: per-column float
/// decimals (or `float_format`), a leading sign-space on numeric / bool / string
/// cells, `na_rep` for any missing cell, and date-or-full datetimes. Datetime
/// cells get no leading space (matching pandas).
fn data_cells(
    col: &Column,
    rows: &[usize],
    na_rep: &str,
    ff: Option<(Option<usize>, char)>,
) -> Vec<String> {
    match col.view() {
        ColumnView::F64(v) => {
            let d = float_decimals(v);
            rows.iter()
                .map(|&i| {
                    let x = v[i];
                    if x.is_nan() {
                        na_rep.to_string()
                    } else {
                        let s = match ff {
                            Some((prec, kind)) => fmt_f64_with(prec, kind, x),
                            None => format!("{x:.d$}"),
                        };
                        lead_num(x.is_sign_negative(), s)
                    }
                })
                .collect()
        }
        ColumnView::F32(v) => {
            let asf: Vec<f64> = v.iter().map(|&x| x as f64).collect();
            let d = float_decimals(&asf);
            rows.iter()
                .map(|&i| {
                    let x = v[i] as f64;
                    if x.is_nan() {
                        na_rep.to_string()
                    } else {
                        let s = match ff {
                            Some((prec, kind)) => fmt_f64_with(prec, kind, x),
                            None => format!("{x:.d$}"),
                        };
                        lead_num(x.is_sign_negative(), s)
                    }
                })
                .collect()
        }
        // Every dtype renders a missing cell as `na_rep` (the `volas.NA` symbol
        // `<NA>` by default), uniform with the float arms above.
        ColumnView::I64(v, val) => rows
            .iter()
            .map(|&i| if val.is_valid(i) { lead_num(v[i] < 0, v[i].to_string()) } else { na_rep.to_string() })
            .collect(),
        ColumnView::I32(v, val) => rows
            .iter()
            .map(|&i| if val.is_valid(i) { lead_num(v[i] < 0, v[i].to_string()) } else { na_rep.to_string() })
            .collect(),
        ColumnView::Bool(v, val) => rows
            .iter()
            .map(|&i| {
                if val.is_valid(i) {
                    format!(" {}", if v[i] { "True" } else { "False" })
                } else {
                    na_rep.to_string()
                }
            })
            .collect(),
        ColumnView::Str(v, val) => rows
            .iter()
            .map(|&i| if val.is_valid(i) { format!(" {}", v.get(i)) } else { na_rep.to_string() })
            .collect(),
        ColumnView::Datetime(v) => {
            // A `NaT` (i64::MIN) renders as `na_rep`; the date-vs-timestamp choice
            // looks only at the present instants (a NaT is neither midnight nor a date).
            let all_midnight = rows
                .iter()
                .filter(|&&i| v[i] != i64::MIN)
                .all(|&i| is_midnight(v[i], &Tz::Utc));
            rows.iter()
                .map(|&i| {
                    if v[i] == i64::MIN {
                        na_rep.to_string()
                    } else if all_midnight {
                        fmt_date(v[i], &Tz::Utc)
                    } else {
                        datetime::format_ns(v[i])
                    }
                })
                .collect()
        }
    }
}

/// The empty-frame placeholder (pandas's `Empty DataFrame\nColumns: [...]\n
/// Index: [...]`), used when the frame has no rows or no selected columns.
fn empty_frame(df: &DataFrame, col_pos: &[usize], opts: &DisplayOpts) -> PyResult<String> {
    let names: Vec<&str> = col_pos.iter().map(|&j| df.names()[j].as_str()).collect();
    let mut out = format!("Empty DataFrame\nColumns: [{}]\nIndex: [", names.join(", "));
    let (head, tail) = row_sections(df.height(), opts.truncate);
    // Even single-character labels take space with separators. Refuse the
    // untruncated output before iterating an index that may have no buffer.
    reserve_text(&mut out, (head.len() + tail.len()) * 2, "index text bytes")?;
    let separator = out.len();
    let mut push = |label: &str| -> PyResult<()> {
        reserve_text(&mut out, label.len() + 3, "index text bytes")?;
        if out.len() != separator { out.push_str(", "); }
        out.push_str(label);
        Ok(())
    };
    for i in head { push(&index_label_csv(df.index(), i))?; }
    if opts.truncate.is_some() { push("...")?; }
    for i in tail { push(&index_label_csv(df.index(), i))?; }
    out.push(']');
    frame_dimensions(&mut out, opts.dimensions, opts.truncate.is_some(), df.height(), df.width());
    Ok(out)
}

/// Render a frame as a pandas-style aligned text table. `col_pos` selects which
/// columns to show (in order).
pub(crate) fn render_frame(df: &DataFrame, col_pos: &[usize], opts: &DisplayOpts) -> PyResult<String> {
    let n = df.height();
    if n == 0 || col_pos.is_empty() {
        return empty_frame(df, col_pos, opts);
    }
    let (rows, truncated) = displayed_rows(n, opts.truncate);

    // Index column (left-justified). Its header is blank; the index name, if
    // any, occupies a second header row.
    let mut idx = index_cells(df.index(), &rows);
    // Data columns. The header is leading-spaced exactly like the cells (so a
    // non-datetime column reserves the same sign slot), and a datetime column —
    // which has no leading space — keeps its bare name.
    let mut headers: Vec<String> = Vec::with_capacity(col_pos.len());
    let mut bodies: Vec<Vec<String>> = Vec::with_capacity(col_pos.len());
    for &j in col_pos {
        let col = &df.columns()[j];
        let name = &df.names()[j];
        headers.push(if matches!(col.view(), ColumnView::Datetime(_)) {
            name.clone()
        } else {
            format!(" {name}")
        });
        bodies.push(data_cells(col, &rows, opts.na_rep, opts.float_format));
    }
    // Per-column value width (cells only), measured before the ellipsis row is
    // inserted — the ellipsis never widens a column.
    let vws: Vec<usize> = bodies
        .iter()
        .map(|cells| cells.iter().map(|s| s.chars().count()).max().unwrap_or(0))
        .collect();
    if truncated {
        let k = opts.truncate.unwrap().0.min(rows.len());
        // pandas uses "..." for a wide column/index, ".." for a narrow one.
        let iw = idx.iter().map(|s| s.chars().count()).max().unwrap_or(0);
        idx.insert(k, if iw > 3 { "..." } else { ".." }.to_string());
        for (cells, &vw) in bodies.iter_mut().zip(&vws) {
            cells.insert(k, if vw > 3 { "..." } else { ".." }.to_string());
        }
    }

    // Final widths: a data column also covers its leading-spaced header (when a
    // header row is shown); the index column covers its labels (incl. the `..`
    // ellipsis) and its name.
    let widths: Vec<usize> = headers
        .iter()
        .zip(&vws)
        .map(|(h, &vw)| {
            if opts.header {
                vw.max(h.chars().count())
            } else {
                vw
            }
        })
        .collect();
    let iname = df.index().name().unwrap_or("");
    let idx_w = idx
        .iter()
        .map(|s| s.chars().count())
        .chain(std::iter::once(iname.chars().count()))
        .max()
        .unwrap_or(0);

    let mut lines: Vec<String> = Vec::new();
    if opts.header {
        let mut h = String::new();
        if opts.index {
            h.push_str(&" ".repeat(idx_w));
        }
        for (j, name) in headers.iter().enumerate() {
            if opts.index || j > 0 {
                h.push(' ');
            }
            h.push_str(&rjust(name, widths[j]));
        }
        lines.push(h);
        // The index-name row (only when the index is named and shown).
        if opts.index && !iname.is_empty() {
            let mut h2 = ljust(iname, idx_w);
            for &w in &widths {
                h2.push(' ');
                h2.push_str(&" ".repeat(w));
            }
            lines.push(h2);
        }
    }
    for r in 0..idx.len() {
        let mut line = String::new();
        if opts.index {
            line.push_str(&ljust(&idx[r], idx_w));
        }
        for (j, cells) in bodies.iter().enumerate() {
            if opts.index || j > 0 {
                line.push(' ');
            }
            line.push_str(&rjust(&cells[r], widths[j]));
        }
        lines.push(line);
    }

    let mut out = lines.join("\n");
    frame_dimensions(&mut out, opts.dimensions, truncated, n, df.width());
    Ok(out)
}

fn frame_dimensions(out: &mut String, dimensions: Dimensions, truncated: bool, rows: usize, cols: usize) {
    let show_footer = match dimensions {
        Dimensions::Always => true,
        Dimensions::OnTruncate => truncated,
        Dimensions::Never => false,
    };
    if show_footer {
        out.push_str(&format!("\n\n[{rows} rows x {cols} columns]"));
    }
}

// --- vertical (Series / Row) rendering -------------------------------------

/// Assemble the vertical body shared by `Series` and `Row`: each row is
/// `<label>   <value>` with the labels left-justified and the leading-spaced
/// values right-justified.
fn vertical_body(labels: &[String], values: &[String]) -> String {
    let lw = labels.iter().map(|s| s.chars().count()).max().unwrap_or(0);
    let vw = values.iter().map(|s| s.chars().count()).max().unwrap_or(0);
    labels
        .iter()
        .zip(values)
        .map(|(l, v)| format!("{}   {}", ljust(l, lw), rjust(v, vw)))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Render a `Series` as pandas does: a vertical `label   value` table, with a
/// `Name: <name>, [Length: <n>,] dtype: <dtype>` footer when `footer` is set
/// (repr / str) and omitted for `to_string`.
pub(crate) fn render_series(
    s: &Series,
    na_rep: &str,
    ff: Option<(Option<usize>, char)>,
    truncate: Option<(usize, usize)>,
    footer: bool,
) -> String {
    let n = s.len();
    let dtype = s.data().dtype().name();
    if n == 0 {
        return match &s.name() {
            Some(name) => format!("Series([], Name: {name}, dtype: {dtype})"),
            None => format!("Series([], dtype: {dtype})"),
        };
    }
    let (rows, truncated) = displayed_rows(n, truncate);
    let mut labels = index_cells(s.index(), &rows);
    let mut values = data_cells(s.data(), &rows, na_rep, ff);
    if truncated {
        let k = truncate.unwrap().0.min(rows.len());
        let vw = values.iter().map(|s| s.chars().count()).max().unwrap_or(0);
        labels.insert(k, String::new());
        // pandas center-justifies the Series ellipsis within the value width.
        values.insert(k, py_center(if vw > 3 { "..." } else { ".." }, vw));
    }
    let mut out = String::new();
    // A named index prints its name on a leading line (pandas).
    if let Some(name) = s.index().name() {
        out.push_str(name);
        out.push('\n');
    }
    out.push_str(&vertical_body(&labels, &values));
    if footer {
        let mut parts: Vec<String> = Vec::new();
        if let Some(name) = &s.name() {
            parts.push(format!("Name: {name}"));
        }
        if truncated {
            parts.push(format!("Length: {n}"));
        }
        parts.push(format!("dtype: {dtype}"));
        out.push('\n');
        out.push_str(&parts.join(", "));
    }
    out
}

/// Render a `Row` (a 1-row frame) vertically — `column   value` lines with a
/// `Name: <row label>` footer. Unlike pandas (whose row IS an object Series and
/// prints `dtype: object`), a volas Row is a typed record with no single dtype,
/// so the footer never claims one.
pub(crate) fn render_row(df: &DataFrame, footer: bool) -> String {
    let labels: Vec<String> = df.names().to_vec();
    // A uniform row formats its values in that one dtype (floats share decimals);
    // a mixed row formats each value in its own dtype.
    let first = df.columns().first().map(|c| c.dtype());
    let uniform = first.filter(|d0| df.columns().iter().all(|c| c.dtype() == *d0));
    let values: Vec<String> = df
        .columns()
        .iter()
        .map(|c| data_cells(c, &[0], NA_REPR, None).pop().unwrap())
        .collect();
    // When uniform-float, re-derive decimals across the whole row for alignment.
    let values = match uniform {
        Some(volas_core::DType::F64) => {
            let xs: Vec<f64> = df
                .columns()
                .iter()
                .map(|c| c.as_f64().unwrap()[0])
                .collect();
            let d = float_decimals(&xs);
            xs.iter()
                .map(|&x| {
                    if x.is_nan() {
                        NA_REPR.to_string()
                    } else {
                        lead_num(x < 0.0, format!("{x:.d$}"))
                    }
                })
                .collect()
        }
        _ => values,
    };
    let mut out = vertical_body(&labels, &values);
    if footer {
        let label = index_label_csv(df.index(), 0);
        out.push_str(&format!("\nName: {label}"));
    }
    out
}

// --- HTML (Jupyter) --------------------------------------------------------

/// HTML-escape the five XML special characters.
fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#x27;")
}

/// Render a frame as the Jupyter HTML table pandas emits (`_repr_html_`). Cell
/// text uses the same per-column float / datetime formatting as the text table,
/// but without the leading sign-space (HTML right-aligns via CSS).
pub(crate) fn render_frame_html(df: &DataFrame) -> String {
    let n = df.height();
    let cols: Vec<usize> = (0..df.width()).collect();
    // Truncation in HTML mirrors the text repr (max_rows = 60, min_rows = 10).
    let truncate = repr_row_truncation(n);
    let (rows, truncated) = displayed_rows(n, truncate);

    let mut idx = index_cells(df.index(), &rows);
    let mut body: Vec<Vec<String>> = cols
        .iter()
        .map(|&j| {
            data_cells(&df.columns()[j], &rows, NA_REPR, None)
                .into_iter()
                // strip the leading sign-space; HTML aligns via CSS, not padding
                .map(|s| s.trim_start().to_string())
                .collect()
        })
        .collect();
    if truncated {
        let k = truncate.unwrap().0.min(rows.len());
        idx.insert(k, "...".to_string());
        for col in &mut body {
            col.insert(k, "...".to_string());
        }
    }

    let mut s = String::from(
        "<div>\n<style scoped>\n    .dataframe tbody tr th:only-of-type {\n        vertical-align: middle;\n    }\n\n    .dataframe tbody tr th {\n        vertical-align: top;\n    }\n\n    .dataframe thead th {\n        text-align: right;\n    }\n</style>\n<table border=\"1\" class=\"dataframe\">\n  <thead>\n    <tr style=\"text-align: right;\">\n      <th></th>\n",
    );
    for &j in &cols {
        s.push_str(&format!("      <th>{}</th>\n", html_escape(&df.names()[j])));
    }
    s.push_str("    </tr>\n");
    if let Some(name) = df.index().name() {
        s.push_str(&format!("    <tr>\n      <th>{}</th>\n", html_escape(name)));
        for _ in &cols {
            s.push_str("      <th></th>\n");
        }
        s.push_str("    </tr>\n");
    }
    s.push_str("  </thead>\n  <tbody>\n");
    for r in 0..idx.len() {
        s.push_str(&format!(
            "    <tr>\n      <th>{}</th>\n",
            html_escape(&idx[r])
        ));
        for col in &body {
            s.push_str(&format!("      <td>{}</td>\n", html_escape(&col[r])));
        }
        s.push_str("    </tr>\n");
    }
    s.push_str("  </tbody>\n</table>\n");
    if truncated {
        s.push_str(&format!("<p>{} rows × {} columns</p>\n", n, df.width()));
    }
    s.push_str("</div>");
    s
}
