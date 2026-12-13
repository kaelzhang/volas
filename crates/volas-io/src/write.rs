//! Streaming CSV writer for `volas_core::DataFrame`.

use std::borrow::Cow;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

use volas_core::datetime::{self, FractionalSeconds};
use volas_core::{
    reserve_row_storage, reserve_rows, Column, ColumnView, DataFrame, Index, IndexKind,
    MemoryBudget, Result, VolasError,
};

use crate::read::check_delimiter;

/// Maximum fractional precision accepted by `float_format` (matches the exact
/// decimal expansion length of the smallest finite `f64`, `2^-1074`).
pub const MAX_FLOAT_PRECISION: usize = 1074;

/// Validated printf-style float format specification (`%[.N](f|e|g)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FloatFormat {
    precision: Option<usize>,
    kind: char,
}

impl FloatFormat {
    /// Validate and construct a `FloatFormat` from `(precision, kind)`.
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::Value`] if `kind` is not `'f'`, `'e'`, or `'g'`, or if
    /// `precision` exceeds `1074`.
    pub fn new(precision: Option<usize>, kind: char) -> Result<Self> {
        if !matches!(kind, 'f' | 'e' | 'g') || precision.is_some_and(|p| p > MAX_FLOAT_PRECISION) {
            return Err(VolasError::Value(format!(
                "invalid float_format specification: ({precision:?}, {kind:?})"
            )));
        }
        Ok(Self { precision, kind })
    }

    /// Parse a printf-style float format `%[.prec](f|e|g)` (the common pandas
    /// `float_format` forms).
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::Value`] if `fmt` is not a valid `%[.N](f|e|g)` specifier or
    /// its precision exceeds `1074`.
    pub fn parse(fmt: &str) -> Result<Self> {
        let invalid = || {
            VolasError::Value(format!(
                "unsupported float_format \"{fmt}\": expected %[.N]f, %[.N]e or %[.N]g with N <= {MAX_FLOAT_PRECISION}"
            ))
        };
        let body = fmt.strip_prefix('%').ok_or_else(invalid)?;
        let kind = body.chars().last().ok_or_else(invalid)?;
        if !matches!(kind, 'f' | 'e' | 'g') {
            return Err(invalid());
        }
        let precision = match body.strip_prefix('.') {
            Some(rest) => {
                let digits = &rest[..rest.len() - 1];
                if !digits.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(invalid());
                }
                Some(
                    digits
                        .parse::<usize>()
                        .ok()
                        .filter(|p| *p <= MAX_FLOAT_PRECISION)
                        .ok_or_else(invalid)?,
                )
            }
            None if body.len() == 1 => None,
            None => return Err(invalid()),
        };
        Ok(Self { precision, kind })
    }

    /// Apply this float format specification to `x`.
    pub fn format(self, x: f64) -> String {
        fmt_f64_with(self.precision, self.kind, x)
    }
}

/// Options controlling CSV serialization.
#[derive(Clone, Copy, Debug)]
pub struct WriteCsvOptions<'a> {
    /// Single-byte field delimiter (default `b','`; cannot be `b'"'`, `b'\r'`, or `b'\n'`).
    pub sep: u8,
    /// Text emitted for missing (`NA`) cells (default `""`).
    pub na_rep: &'a str,
    /// Optional printf-style format specifier for finite floating-point cells.
    pub float_format: Option<FloatFormat>,
    /// Whether to write the column-name header row (default `true`).
    pub header: bool,
    /// Whether to write the frame index as the leading column (default `true`).
    pub index: bool,
    /// Optional column positions to emit, in order (positions may repeat).
    /// `None` writes every column in frame order.
    pub columns: Option<&'a [usize]>,
}

impl Default for WriteCsvOptions<'static> {
    fn default() -> Self {
        Self {
            sep: b',',
            na_rep: "",
            float_format: None,
            header: true,
            index: true,
            columns: None,
        }
    }
}

/// Stream `frame` as RFC-4180 CSV into `writer` without buffering the full output.
///
/// # Errors
///
/// Returns [`VolasError::Value`] if `opts.sep` is a reserved byte (`"`, `\r`, `\n`) or no
/// fields are selected (`!opts.index` with zero columns), [`VolasError::Index`] if
/// `opts.columns` contains an out-of-bounds position, or [`VolasError::Io`] on write failure.
pub fn write_csv(
    frame: &DataFrame,
    writer: &mut dyn Write,
    opts: &WriteCsvOptions<'_>,
) -> Result<()> {
    validate_write_options(frame, opts)?;
    write_csv_rows(frame, writer, opts, Path::new("<CSV stream>"))
}

/// Stream `frame` as RFC-4180 CSV directly to `path` via a buffered file writer.
///
/// # Errors
///
/// Returns [`VolasError::Value`] if `opts.sep` is a reserved byte (`"`, `\r`, `\n`) or no
/// fields are selected (`!opts.index` with zero columns), [`VolasError::Index`] if
/// `opts.columns` contains an out-of-bounds position, or [`VolasError::Io`] if creating or
/// writing `path` fails.
pub fn write_csv_path(frame: &DataFrame, path: &Path, opts: &WriteCsvOptions<'_>) -> Result<()> {
    validate_write_options(frame, opts)?;
    let file = File::create(path).map_err(|error| VolasError::io(&error, path))?;
    let mut writer = BufWriter::new(file);
    write_csv_rows(frame, &mut writer, opts, path)?;
    writer.flush().map_err(|error| VolasError::io(&error, path))
}

/// Serialize `frame` into a CSV `String` admitted against `budget`.
pub fn frame_to_csv_string(
    frame: &DataFrame,
    opts: &WriteCsvOptions<'_>,
    budget: &mut MemoryBudget,
) -> Result<String> {
    validate_write_options(frame, opts)?;
    if !opts.sep.is_ascii() {
        return Err(VolasError::Value(
            "CSV string delimiter must be an ASCII byte".into(),
        ));
    }
    let col_count = opts.columns.map_or(frame.width(), |cols| cols.len());
    let field_count = col_count + usize::from(opts.index);
    let prec_bytes = (col_count as u128).saturating_mul(size_of::<FractionalSeconds>() as u128);
    let minimum = (frame.height() as u128).saturating_mul(field_count as u128);
    budget.check_transient(frame.height(), prec_bytes.saturating_add(minimum), "CSV bytes")?;
    let mut out = String::new();
    let initial = minimum.min(usize::MAX as u128) as usize;
    if initial > 0 {
        reserve_row_storage(initial, "CSV bytes", |n| out.try_reserve_exact(n))?;
    }
    let mut writer = BudgetedStringWriter {
        out,
        budget,
        overhead: prec_bytes,
        error: None,
    };
    let res = write_csv_rows(frame, &mut writer, opts, Path::new("<CSV string>"));
    if let Some(err) = writer.error {
        return Err(err);
    }
    res?;
    let out = writer.out;
    let bytes = out.capacity() as u128;
    if bytes > 0 {
        let mut scope = budget.scope();
        scope.charge_persistent(frame.height(), bytes, "CSV bytes")?;
        scope.commit();
    }
    Ok(out)
}

fn validate_write_options(frame: &DataFrame, opts: &WriteCsvOptions<'_>) -> Result<()> {
    check_delimiter(opts.sep)?;
    if let Some(cols) = opts.columns {
        for &pos in cols {
            if pos >= frame.width() {
                return Err(VolasError::Index(format!(
                    "column position {pos} out of bounds for frame with {} columns",
                    frame.width()
                )));
            }
        }
    }
    let col_count = opts.columns.map_or(frame.width(), |cols| cols.len());
    if !opts.index && col_count == 0 {
        return Err(VolasError::Value(
            "to_csv: a record with no field cannot be read back; select a column or write the index"
                .into(),
        ));
    }
    Ok(())
}

fn write_csv_rows(
    frame: &DataFrame,
    writer: &mut dyn Write,
    opts: &WriteCsvOptions<'_>,
    path: &Path,
) -> Result<()> {
    let selected_count = opts.columns.map_or(frame.width(), |cols| cols.len());
    let pos_at = |k: usize| opts.columns.map_or(k, |cols| cols[k]);
    let field_count = selected_count + usize::from(opts.index);
    let mut precisions =
        reserve_rows::<FractionalSeconds>(selected_count, "CSV column precisions")?;
    for k in 0..selected_count {
        let col = &frame.columns()[pos_at(k)];
        let precision = match col.view() {
            ColumnView::Datetime(values, valid) => datetime_precision(
                (0..values.len())
                    .filter(|&row| valid.is_valid(row))
                    .map(|row| values[row]),
            ),
            _ => FractionalSeconds::Seconds,
        };
        precisions.push(precision);
    }

    let map_io = |err: io::Error| VolasError::io(&err, path);
    if opts.header {
        if opts.index {
            let name = frame.index().name().unwrap_or("");
            if field_count == 1 && name.is_empty() {
                writer.write_all(b"\"\"\n").map_err(map_io)?;
            } else {
                write_escaped_field(writer, name, opts.sep).map_err(map_io)?;
                for k in 0..selected_count {
                    writer.write_all(&[opts.sep]).map_err(map_io)?;
                    write_escaped_field(writer, &frame.names()[pos_at(k)], opts.sep)
                        .map_err(map_io)?;
                }
                writer.write_all(b"\n").map_err(map_io)?;
            }
        } else if field_count == 1 && frame.names()[pos_at(0)].is_empty() {
            writer.write_all(b"\"\"\n").map_err(map_io)?;
        } else {
            for k in 0..selected_count {
                if k > 0 {
                    writer.write_all(&[opts.sep]).map_err(map_io)?;
                }
                write_escaped_field(writer, &frame.names()[pos_at(k)], opts.sep).map_err(map_io)?;
            }
            writer.write_all(b"\n").map_err(map_io)?;
        }
    }

    let columns = frame.columns();
    let index = frame.index();
    for row in 0..frame.height() {
        if field_count == 1 {
            let field = if opts.index {
                index_label_csv(index, row)
            } else {
                cell_to_csv(
                    &columns[pos_at(0)],
                    row,
                    opts.na_rep,
                    opts.float_format,
                    precisions[0],
                )
            };
            if field.is_empty() {
                writer.write_all(b"\"\"\n").map_err(map_io)?;
            } else {
                write_escaped_field(writer, &field, opts.sep).map_err(map_io)?;
                writer.write_all(b"\n").map_err(map_io)?;
            }
            continue;
        }
        let mut first = true;
        if opts.index {
            let label = index_label_csv(index, row);
            write_escaped_field(writer, &label, opts.sep).map_err(map_io)?;
            first = false;
        }
        for (k, &precision) in precisions.iter().enumerate() {
            if !first {
                writer.write_all(&[opts.sep]).map_err(map_io)?;
            }
            first = false;
            let cell = cell_to_csv(
                &columns[pos_at(k)],
                row,
                opts.na_rep,
                opts.float_format,
                precision,
            );
            write_escaped_field(writer, &cell, opts.sep).map_err(map_io)?;
        }
        writer.write_all(b"\n").map_err(map_io)?;
    }
    Ok(())
}

fn write_escaped_field(writer: &mut dyn Write, field: &str, sep: u8) -> io::Result<()> {
    let bytes = field.as_bytes();
    let needs_quotes = bytes
        .iter()
        .any(|&b| b == sep || b == b'"' || b == b'\n' || b == b'\r');
    if !needs_quotes {
        return writer.write_all(bytes);
    }
    writer.write_all(b"\"")?;
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'"' {
            writer.write_all(&bytes[start..=i])?;
            writer.write_all(b"\"")?;
            start = i + 1;
        }
    }
    writer.write_all(&bytes[start..])?;
    writer.write_all(b"\"")
}

/// Common fractional precision for a sequence of datetime instants.
pub fn datetime_precision(values: impl Iterator<Item = i64>) -> FractionalSeconds {
    let mut precision = FractionalSeconds::Seconds;
    for ns in values {
        precision = precision.max(FractionalSeconds::for_instant(ns));
        if precision == FractionalSeconds::Nanoseconds {
            break;
        }
    }
    precision
}

/// Format the `i`-th index label as text. An aware datetime label carries its UTC offset.
pub fn index_label_csv<'a>(index: &'a Index, i: usize) -> Cow<'a, str> {
    match index.kind() {
        IndexKind::Range { .. } | IndexKind::IntRange(_) => {
            Cow::Owned(index.label_at(i).as_i64().unwrap().to_string())
        }
        IndexKind::Int64(v) => Cow::Owned(v[i].to_string()),
        IndexKind::Datetime(v, tz) => Cow::Owned(datetime::format_ns_offset(v[i], tz)),
        IndexKind::Str(v) => Cow::Borrowed(v.get(i)),
    }
}

fn cell_to_csv<'a>(
    col: &'a Column,
    i: usize,
    na_rep: &'a str,
    ff: Option<FloatFormat>,
    precision: FractionalSeconds,
) -> Cow<'a, str> {
    if !col.is_valid(i) {
        return Cow::Borrowed(na_rep);
    }
    match col.view() {
        ColumnView::F64(v, _) if v[i].is_nan() => Cow::Borrowed("NaN"),
        ColumnView::F64(v, _) => Cow::Owned(match ff {
            Some(ff) => ff.format(v[i]),
            None => format!("{:?}", v[i]),
        }),
        ColumnView::F32(v, _) if v[i].is_nan() => Cow::Borrowed("NaN"),
        ColumnView::F32(v, _) => Cow::Owned(match ff {
            Some(ff) => ff.format(v[i] as f64),
            None => format!("{:?}", v[i]),
        }),
        ColumnView::Bool(v, _) => Cow::Borrowed(if v[i] { "True" } else { "False" }),
        ColumnView::I64(v, _) => Cow::Owned(v[i].to_string()),
        ColumnView::I32(v, _) => Cow::Owned(v[i].to_string()),
        ColumnView::Str(v, _) => Cow::Borrowed(v.get(i)),
        ColumnView::Datetime(v, _) => {
            Cow::Owned(datetime::format_ns_with_fraction(v[i], precision))
        }
    }
}

/// Apply a parsed printf-style float format `(precision, kind)` to `x`.
fn fmt_f64_with(prec: Option<usize>, kind: char, x: f64) -> String {
    if !x.is_finite() {
        return x.to_string();
    }
    let p = prec.unwrap_or(6);
    match kind {
        'e' => scientific(x, p),
        'g' => {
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

fn scientific(x: f64, precision: usize) -> String {
    let raw = format!("{x:.precision$e}");
    let (mantissa, exponent) = raw.split_once('e').expect("scientific form");
    let exponent: i32 = exponent.parse().expect("decimal exponent");
    format!("{mantissa}e{exponent:+03}")
}

fn trim_fraction(s: &str) -> &str {
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.')
    } else {
        s
    }
}

struct BudgetedStringWriter<'a> {
    out: String,
    budget: &'a mut MemoryBudget,
    overhead: u128,
    error: Option<VolasError>,
}

impl Write for BudgetedStringWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let Ok(text) = std::str::from_utf8(buf) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "non-UTF-8 CSV output",
            ));
        };
        let bytes = text.len();
        if let Err(err) = self
            .budget
            .reserve_text(&mut self.out, bytes, self.overhead, "CSV bytes")
        {
            self.error = Some(err);
            return Err(io::Error::other("CSV budget exceeded"));
        }
        self.out.push_str(text);
        Ok(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_to_csv_string_caps_growth_to_remaining_budget() {
        let df = DataFrame::new(
            vec!["x".into()],
            vec![Column::i64(vec![1_000_000_000; 13])],
            None,
        )
        .unwrap();
        let opts = WriteCsvOptions::default();

        let mut budget = MemoryBudget::with_cap(Some(1100));
        { let mut scope = budget.scope(); scope.charge_persistent(1, 800, "preexisting").unwrap(); scope.commit(); }
        assert_eq!(budget.remaining(), 300);

        let csv = frame_to_csv_string(&df, &opts, &mut budget).unwrap();
        assert!(
            csv.len() > 160 && csv.len() <= 200,
            "unexpected csv len {}",
            csv.len()
        );
        assert_eq!(
            budget.committed(),
            800 + csv.capacity() as u128,
            "frame_to_csv_string must commit the returned CSV buffer capacity to the caller budget",
        );
        assert!(
            csv.capacity() as u128 <= 300,
            "CSV buffer capacity {} exceeded initial remaining budget 300",
            csv.capacity(),
        );
        // Holding the first CSV string leaves too little remaining budget for a second copy.
        let second = frame_to_csv_string(&df, &opts, &mut budget);
        assert!(
            matches!(second, Err(VolasError::Memory(_))),
            "second CSV string must be refused once the first is committed: {second:?}",
        );
        assert_eq!(
            budget.committed(),
            800 + csv.capacity() as u128,
            "refused second CSV string must leave committed bytes unchanged",
        );
    }

    #[test]
    fn write_csv_supports_repeated_reordered_and_empty_column_positions() {
        let df = DataFrame::new(
            vec!["a".into(), "b".into()],
            vec![
                Column::i64(vec![1, 2]),
                Column::str(vec!["x".into(), "y".into()]),
            ],
            None,
        )
        .unwrap();
        let mut budget = MemoryBudget::host_default();

        // Repeated and reordered positions with index=false
        let repeated = frame_to_csv_string(
            &df,
            &WriteCsvOptions {
                index: false,
                columns: Some(&[0, 1, 0]),
                ..WriteCsvOptions::default()
            },
            &mut budget,
        )
        .unwrap();
        assert_eq!(repeated, "a,b,a\n1,x,1\n2,y,2\n");

        // Repeated positions with index=true
        let with_index = frame_to_csv_string(
            &df,
            &WriteCsvOptions {
                columns: Some(&[0, 0]),
                ..WriteCsvOptions::default()
            },
            &mut budget,
        )
        .unwrap();
        assert_eq!(with_index, ",a,a\n0,1,1\n1,2,2\n");

        // Empty selection with index=false is rejected
        let empty_err = frame_to_csv_string(
            &df,
            &WriteCsvOptions {
                index: false,
                columns: Some(&[]),
                ..WriteCsvOptions::default()
            },
            &mut budget,
        )
        .unwrap_err();
        assert!(matches!(empty_err, VolasError::Value(_)), "{empty_err:?}");

        // Out-of-bounds position is rejected
        let oob_err = frame_to_csv_string(
            &df,
            &WriteCsvOptions {
                columns: Some(&[2]),
                ..WriteCsvOptions::default()
            },
            &mut budget,
        )
        .unwrap_err();
        assert!(matches!(oob_err, VolasError::Index(_)), "{oob_err:?}");
    }

    #[test]
    fn budgeted_string_writer_rejects_reallocation_peak_over_budget() {
        let mut budget = MemoryBudget::with_cap(Some(100));
        let mut out = String::new();
        out.try_reserve_exact(60).unwrap();
        out.push_str(&"a".repeat(60));
        let mut writer = BudgetedStringWriter {
            out,
            budget: &mut budget,
            overhead: 0,
            error: None,
        };
        // Writing 1 more byte needs 61 bytes, so reallocating from 60 -> >=61
        // transiently holds 60 + 61 = 121 bytes, exceeding the 100-byte budget.
        let err = writer.write(b"b");
        assert!(err.is_err(), "expected reallocation peak to exceed budget");
        assert!(
            matches!(writer.error, Some(VolasError::Memory(_))),
            "expected Memory error, got {:?}",
            writer.error
        );
    }
}
