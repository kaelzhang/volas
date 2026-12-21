use super::*;

/// Render a `Row` (a 1-row frame) vertically — `column   value` lines with a
/// `Name: <row label>` footer. Unlike pandas (whose row IS an object Series and
/// prints `dtype: object`), a volas Row is a typed record with no single dtype,
/// so the footer never claims one.
pub(crate) fn render_row(df: &DataFrame, footer: bool) -> PyResult<String> {
    let budget = MemoryBudget::tracked();
    let mut res = budget
        .try_reserve(0, "rendered text bytes")
        .map_err(crate::pyerr)?;
    let labels = df.names();
    let n = labels.len();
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
    let na_chars = NA_REPR.chars().count();
    let na_extra = (NA_REPR.len() - na_chars) as u128;
    let mut last_str: Option<(*const u8, usize, usize, u128)> = None;
    let mut admitted_floor = 0u128;
    for (label, col) in labels.iter().zip(df.columns()) {
        let lc = label.chars().count();
        let prev_lw = lw;
        lw = lw.max(lc);
        l_extra = l_extra.saturating_add((label.len() - lc) as u128);
        let (vc, extra) = match col.view() {
            ColumnView::Str(values, valid) => {
                if !valid.is_valid(0) {
                    (na_chars, na_extra)
                } else {
                    let text = values.get(0);
                    let (chars, extra) = match last_str {
                        Some((ptr, len, c, e)) if ptr == text.as_ptr() && len == text.len() => {
                            (c, e)
                        }
                        _ => {
                            let c = text.chars().count();
                            let e = (text.len() - c) as u128;
                            last_str = Some((text.as_ptr(), text.len(), c, e));
                            (c, e)
                        }
                    };
                    (chars + 1, extra)
                }
            }
            _ => {
                write_row_value(col, uniform_float, &one, &mut scratch, &mut res)?;
                let vc = scratch.chars().count();
                (vc, (scratch.len() - vc) as u128)
            }
        };
        let prev_vw = vw;
        vw = vw.max(vc);
        v_extra = v_extra.saturating_add(extra);
        if vw > prev_vw || lw > prev_lw {
            let row_chars = (lw as u128).saturating_add(3).saturating_add(vw as u128);
            let floor = (n as u128)
                .saturating_mul(row_chars)
                .saturating_add(l_extra)
                .saturating_add(v_extra)
                .saturating_add(n.saturating_sub(1) as u128);
            if floor > admitted_floor {
                res.try_resize(floor, "rendered text bytes")
                    .map_err(crate::pyerr)?;
                admitted_floor = floor;
            }
        }
    }
    let suffix = if footer {
        let label = index_label_csv(df.index(), 0);
        format!("\nName: {label}")
    } else {
        String::new()
    };
    let row_chars = (lw as u128).saturating_add(3).saturating_add(vw as u128);
    let total_bytes = (n as u128)
        .saturating_mul(row_chars)
        .saturating_add(l_extra)
        .saturating_add(v_extra)
        .saturating_add(n.saturating_sub(1) as u128)
        .saturating_add(suffix.len() as u128);
    res.try_resize(total_bytes, "rendered text bytes")
        .map_err(crate::pyerr)?;
    let cap = usize::try_from(total_bytes).unwrap_or(usize::MAX);
    let mut out = String::new();
    crate::errors::reserve_exact_string(&mut out, cap, "rendered text bytes")?;
    for (i, (label, col)) in labels.iter().zip(df.columns()).enumerate() {
        if i > 0 {
            out.push('\n');
        }
        push_ljust(&mut out, label, lw);
        out.push_str("   ");
        if let ColumnView::Str(values, valid) = col.view() {
            if !valid.is_valid(0) {
                push_rjust(&mut out, NA_REPR, vw);
            } else {
                let text = values.get(0);
                let chars = text.chars().count();
                push_spaces(&mut out, vw.saturating_sub(chars));
                out.push_str(text);
            }
        } else {
            write_row_value(col, uniform_float, &one, &mut scratch, &mut res)?;
            push_rjust(&mut out, &scratch, vw);
        }
    }
    out.push_str(&suffix);
    debug_assert_eq!(out.len() as u128, total_bytes);
    Ok(out)
}

pub(super) fn write_row_value(
    col: &Column,
    uniform_float: Option<FloatColMode>,
    one: &RowSlice,
    buf: &mut String,
    res: &mut MemoryReservation,
) -> PyResult<()> {
    buf.clear();
    if let Some(mode) = uniform_float {
        if !col.is_valid(0) {
            buf.push_str(NA_REPR);
        } else {
            write_float_cell(buf, col.get_f64(0), mode, true, res)?;
        }
        return Ok(());
    }
    let fmt = ColFmt::plan(col, one, None);
    fmt.write_cell(col, 0, NA_REPR, true, buf, res)
}

// --- HTML (Jupyter) --------------------------------------------------------

/// Exact UTF-8 byte length after HTML-escaping the five XML special characters.
pub(super) fn html_escaped_len(s: &str) -> u128 {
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
pub(super) fn push_html_escaped(out: &mut String, s: &str) {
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
    let prep_bytes = metadata_bytes.saturating_add(64);
    let mut res = budget
        .try_reserve(prep_bytes, "HTML render preparation")
        .map_err(crate::pyerr)?;
    let mut col_fmts = Vec::new();
    crate::errors::reserve_exact_vec(&mut col_fmts, width, "HTML render preparation")?;
    col_fmts.extend(df.columns().iter().map(|col| ColFmt::plan(col, &rows, None)));
    let mut scratch = String::new();
    crate::errors::reserve_exact_string(&mut scratch, 64, "rendered text bytes")?;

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
    // Hold one live reservation covering prep + growing HTML output bound so
    // reserved + pending HTML bytes never exceed the active cap.
    let mut html_reserved = 0u128;
    let reserve_html = |needed: u128, html_reserved: &mut u128, res: &mut MemoryReservation| -> PyResult<()> {
        if needed > *html_reserved {
            res.try_resize(prep_bytes.saturating_add(needed), "formatted HTML")
                .map_err(crate::pyerr)?;
            *html_reserved = needed;
        }
        Ok(())
    };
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
            if cell_min >= 4096 {
                reserve_html(raw_lower, &mut html_reserved, &mut res)?;
            }
        }
        reserve_html(raw_lower, &mut html_reserved, &mut res)?;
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
                    fmt.write_cell(col, i, NA_REPR, false, &mut scratch, &mut res)?;
                    html_escaped_len(&scratch)
                }
            };
            total = total.saturating_add(16).saturating_add(cell_bytes);
            if cell_bytes >= 4096 {
                reserve_html(total, &mut html_reserved, &mut res)?;
            }
        }
        reserve_html(total, &mut html_reserved, &mut res)?;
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

    res.try_resize(
        total
            .saturating_add(metadata_bytes)
            .saturating_add(scratch.capacity() as u128)
            .saturating_add(footer.capacity() as u128),
        "formatted HTML",
    )
    .map_err(crate::pyerr)?;
    let cap = usize::try_from(total).unwrap_or(usize::MAX);
    let mut s = String::new();
    crate::errors::reserve_exact_string(&mut s, cap, "rendered text bytes")?;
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
    let mut write_html_row = |s: &mut String, i: usize, scratch: &mut String| {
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
                fmt.write_cell(col, i, NA_REPR, false, scratch, &mut res)?;
                push_html_escaped(s, scratch);
            }
            s.push_str("</td>\n");
        }
        s.push_str("    </tr>\n");
        Ok::<_, pyo3::PyErr>(())
    };
    for i in rows.head.clone() {
        write_html_row(&mut s, i, &mut scratch)?;
    }
    if rows.truncated {
        s.push_str("    <tr>\n      <th>...</th>\n");
        for _ in 0..width {
            s.push_str("      <td>...</td>\n");
        }
        s.push_str("    </tr>\n");
    }
    for i in rows.tail.clone() {
        write_html_row(&mut s, i, &mut scratch)?;
    }
    s.push_str("  </tbody>\n</table>\n");
    s.push_str(&footer);
    s.push_str("</div>");
    debug_assert_eq!(s.len() as u128, total);
    Ok(s)
}

