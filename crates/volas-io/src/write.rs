//! Streaming CSV writer for `volas_core::DataFrame`.

use std::borrow::Cow;
use std::fs::File;
use std::fmt::Write as _;
use std::io::{self, Write};
use std::path::Path;

use volas_core::datetime::{self, FractionalSeconds};
use volas_core::materialization::{AdmittedVec, AdmittedWorkspace, AllocationOwner, BudgetScope};
use volas_core::{
    reserve_row_storage, Column, ColumnView, DataFrame, Index, IndexKind,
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
        let [field, rounded] = self.workspace();
        let mut field = String::with_capacity(field);
        let mut rounded = String::with_capacity(rounded);
        self.write(x, &mut field, &mut rounded);
        field
    }

    fn workspace(self) -> [usize; 2] {
        let p = self.precision.unwrap_or(6);
        match self.kind {
            'e' => [p + 8, p + 8],
            'g' => [p + 8, p + 8],
            _ => [p + 311, 0],
        }
    }

    fn write(self, x: f64, field: &mut String, rounded: &mut String) {
        if !x.is_finite() {
            write!(field, "{x}").unwrap();
            return;
        }
        let p = self.precision.unwrap_or(6);
        if self.kind == 'f' {
            write!(field, "{x:.p$}").unwrap();
            return;
        }
        let digits = if self.kind == 'g' { p.saturating_sub(1) } else { p };
        rounded.clear();
        write!(rounded, "{x:.digits$e}").unwrap();
        let (mantissa, exponent) = rounded.split_once('e').expect("scientific form");
        let exponent: i32 = exponent.parse().expect("decimal exponent");
        if self.kind == 'e' {
            write!(field, "{mantissa}e{exponent:+03}").unwrap();
        } else if exponent < -4 || exponent >= p.max(1) as i32 {
            write!(field, "{}e{exponent:+03}", trim_fraction(mantissa)).unwrap();
        } else {
            let decimals = (p.max(1) as i64 - 1 - i64::from(exponent)).max(0) as usize;
            write!(field, "{x:.decimals$}").unwrap();
            field.truncate(trim_fraction(field).len());
        }
    }
}

/// Options controlling CSV serialization.
#[derive(Clone, Copy, Debug)]
pub struct WriteCsvOptions<'a> {
    /// Single-byte field delimiter (default `b','`; cannot be `b'"'`, `b'\r'`, or `b'\n'`).
    pub sep: u8,
    /// Text emitted for missing (`NA`) cells (default `""`).
    /// To read missing cells back, use an empty field, an enabled default NA
    /// token, or a token listed in `na_values` on [`crate::ReadCsvOptions`].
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
    frame: &DataFrame, writer: impl std::io::Write, opts: &WriteCsvOptions<'_>,
) -> Result<()> {
    write_csv_in(frame, writer, opts, &mut MemoryBudget::host_default())
}

pub fn write_csv_in(
    frame: &DataFrame, writer: impl std::io::Write, opts: &WriteCsvOptions<'_>,
    budget: &mut MemoryBudget,
) -> Result<()> {
    let mut writer = writer;
    let mut scope = budget.scope();
    let mut workspace = CsvWorkspace::prepare(frame, opts, &mut scope, false)?;
    write_csv_rows(frame, &mut writer, opts, &mut workspace, Path::new("<CSV stream>"))
}

/// Stream `frame` as RFC-4180 CSV directly to `path` via a buffered file writer.
///
/// # Errors
///
/// Returns [`VolasError::Value`] if `opts.sep` is a reserved byte (`"`, `\r`, `\n`) or no
/// fields are selected (`!opts.index` with zero columns), [`VolasError::Index`] if
/// `opts.columns` contains an out-of-bounds position, or [`VolasError::Io`] if creating or
/// writing `path` fails.
pub fn write_csv_path(
    frame: &DataFrame, path: &std::path::Path, opts: &WriteCsvOptions<'_>,
) -> Result<()> {
    write_csv_path_in(frame, path, opts, &mut MemoryBudget::host_default())
}

pub fn write_csv_path_in(
    frame: &DataFrame, path: &std::path::Path, opts: &WriteCsvOptions<'_>,
    budget: &mut MemoryBudget,
) -> Result<()> {
    let mut scope = budget.scope();
    let mut workspace = CsvWorkspace::prepare(frame, opts, &mut scope, false)?;
    let (buffer, owner) = scope.workspace("CSV writer buffer").vec(FILE_BUFFER_BYTES)?.into_parts();
    let file = File::create(path).map_err(|error| VolasError::io(&error, path))?;
    let mut writer = CsvFileWriter { file, buffer, _owner: owner };
    write_csv_rows(frame, &mut writer, opts, &mut workspace, path)?;
    writer.flush().map_err(|error| VolasError::io(&error, path))
}

/// Serialize `frame` into a CSV `String` admitted against `budget`.
pub fn frame_to_csv_string(
    frame: &DataFrame, opts: &WriteCsvOptions<'_>, budget: &mut MemoryBudget,
) -> Result<String> {
    let mut scope = budget.scope();
    let mut workspace = CsvWorkspace::prepare(frame, opts, &mut scope, true)?;
    let fields = workspace.precisions.len() + usize::from(opts.index);
    let minimum = frame.height().checked_mul(fields)
        .ok_or_else(|| volas_core::materialization::capacity_overflow("CSV bytes"))?;
    let output = scope.workspace("CSV bytes");
    let mut writer = BudgetedStringWriter { bytes: output.vec(minimum)?, workspace: output, error: None };
    let result = write_csv_rows(frame, &mut writer, opts, &mut workspace, Path::new("<CSV string>"));
    if let Some(error) = writer.error {
        return Err(error);
    }
    result?;
    let (bytes, owner) = writer.bytes.into_parts();
    let output = String::from_utf8(bytes).map_err(|_| VolasError::Value("non-UTF-8 CSV output".into()))?;
    let capacity = owner.bytes();
    drop(workspace);
    drop(owner);
    // The plain String leaves this writer with its capacity charged to the request.
    scope.charge_persistent(frame.height(), capacity, "CSV bytes")?;
    scope.commit();
    Ok(output)
}

const FILE_BUFFER_BYTES: usize = 8 * 1024;

struct CsvFileWriter {
    file: File,
    buffer: Vec<u8>,
    _owner: AllocationOwner,
}

impl Write for CsvFileWriter {
    fn write(&mut self, mut bytes: &[u8]) -> io::Result<usize> {
        let len = bytes.len();
        if len > FILE_BUFFER_BYTES - self.buffer.len() {
            self.flush()?;
        }
        if len >= FILE_BUFFER_BYTES {
            self.file.write_all(bytes)?;
            bytes = &[];
        }
        self.buffer.extend_from_slice(bytes);
        Ok(len)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.write_all(&self.buffer)?;
        self.buffer.clear();
        self.file.flush()
    }
}

struct CsvWorkspace {
    precisions: AdmittedVec<FractionalSeconds>,
    field: String,
    rounded: String,
    index_format: Option<datetime::Strftime<'static>>,
    _field_owner: AllocationOwner,
    _rounded_owner: AllocationOwner,
    _index_owner: Option<AllocationOwner>,
}

impl CsvWorkspace {
    fn prepare(
        frame: &DataFrame,
        opts: &WriteCsvOptions<'_>,
        scope: &mut BudgetScope<'_>,
        string_output: bool,
    ) -> Result<Self> {
        validate_write_options(frame, opts)?;
        if string_output && !opts.sep.is_ascii() {
            return Err(VolasError::Value("CSV string delimiter must be an ASCII byte".into()));
        }

        let selected = opts.columns.map_or(frame.width(), |cols| cols.len());
        let pos_at = |k: usize| opts.columns.map_or(k, |cols| cols[k]);
        let mut field = 0;
        let mut rounded = 0;
        let datetime_index = frame.height() != 0 && opts.index
            && matches!(frame.index().kind(), IndexKind::Datetime(..));
        // This format has thirteen tokens. Bound their representation beside
        // the output scratch while compiling and using the formatter.
        let index_tokens = if datetime_index { 13 * 64 } else { 0 };
        if frame.height() != 0 {
            if opts.index {
                match frame.index().kind() {
                    IndexKind::Datetime(..) => field = 38,
                    IndexKind::Str(_) => {}
                    _ => field = 20,
                }
            }
            for k in 0..selected {
                match frame.columns()[pos_at(k)].view() {
                    ColumnView::F64(..) | ColumnView::F32(..) => {
                        let [formatted, scientific] = opts.float_format.map_or([32, 0], FloatFormat::workspace);
                        field = field.max(formatted);
                        rounded = rounded.max(scientific);
                    }
                    ColumnView::I64(..) | ColumnView::I32(..) => field = field.max(20),
                    ColumnView::Datetime(..) => field = field.max(29),
                    _ => {}
                }
            }
        }
        let allocation = scope.workspace("CSV workspace");
        let mut precisions = allocation.with_role("CSV column precisions").vec(selected)?;
        for k in 0..selected {
            let precision = match frame.columns()[pos_at(k)].view() {
                ColumnView::Datetime(values, valid) => datetime_precision(
                    (0..values.len())
                        .filter(|&row| valid.is_valid(row))
                        .map(|row| values[row]),
                ),
                _ => FractionalSeconds::Seconds,
            };
            precisions.try_push(precision, &allocation)?;
        }
        let (field, field_owner) = formatting_buffer(field, scope, "CSV field formatting")?;
        let (rounded, rounded_owner) = formatting_buffer(rounded, scope, "CSV float rounding")?;
        let (index_format, index_owner) = if datetime_index {
            let formatter = scope.workspace("CSV index format");
            let format_budget = MemoryBudget::with_cap(Some(index_tokens));
            let available = formatter.reserve(1, index_tokens as u128)?;
            let format = datetime::Strftime::new_in_budget("%Y-%m-%d %H:%M:%S%.f%:z", &format_budget)?;
            let owner = available.publish_from_scope(scope, index_tokens as u128)?;
            (Some(format), Some(owner))
        } else {
            (None, None)
        };
        Ok(Self {
            precisions, field, rounded, index_format,
            _field_owner: field_owner, _rounded_owner: rounded_owner, _index_owner: index_owner,
        })
    }
}

fn formatting_buffer(
    capacity: usize, scope: &mut BudgetScope<'_>, role: &'static str,
) -> Result<(String, AllocationOwner)> {
    let reservation = scope.workspace(role).reserve(capacity, capacity as u128)?;
    let mut buffer = String::new();
    reserve_row_storage(capacity, role, |n| buffer.try_reserve_exact(n))?;
    let owner = reservation.publish_from_scope(scope, buffer.capacity() as u128)?;
    Ok((buffer, owner))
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
    workspace: &mut CsvWorkspace,
    path: &Path,
) -> Result<()> {
    let selected_count = workspace.precisions.len();
    let pos_at = |k: usize| opts.columns.map_or(k, |cols| cols[k]);

    let map_io = |err: io::Error| VolasError::io(&err, path);
    let field_count = selected_count + usize::from(opts.index);
    if opts.header {
        let index_name = opts.index.then(|| frame.index().name().unwrap_or(""));
        let names = (0..selected_count).map(|k| frame.names()[pos_at(k)].as_str());
        write_csv_row(
            writer,
            index_name.into_iter().chain(names),
            opts.sep,
            field_count,
            true,
        )
        .map_err(map_io)?;
    }

    for row in 0..frame.height() {
        let first_row = row == 0 && !opts.header;
        if opts.index {
            workspace.field.clear();
            let label = match frame.index().kind() {
                IndexKind::Range { .. } | IndexKind::IntRange(_) | IndexKind::Int64(_) => {
                    let value = frame.index().label_at(row).as_i64().unwrap();
                    write!(&mut workspace.field, "{value}").unwrap();
                    Cow::Borrowed(workspace.field.as_str())
                }
                IndexKind::Datetime(values, tz) => {
                    workspace.index_format.as_ref().expect("prepared datetime index format")
                        .format_into(values[row], tz, &mut workspace.field)?;
                    Cow::Borrowed(workspace.field.as_str())
                }
                IndexKind::Str(values) => Cow::Borrowed(values.get(row)),
            };
            write_row_field(writer, &label, opts.sep, field_count, 0, first_row).map_err(map_io)?;
        }
        for k in 0..selected_count {
            workspace.field.clear();
            let cell = cell_to_csv(
                &frame.columns()[pos_at(k)],
                row,
                opts.na_rep,
                opts.float_format,
                workspace.precisions.as_slice()[k],
                &mut workspace.field,
                &mut workspace.rounded,
            );
            write_row_field(writer, &cell, opts.sep, field_count, k + usize::from(opts.index), first_row)
                .map_err(map_io)?;
        }
        writer.write_all(b"\n").map_err(map_io)?;
    }
    Ok(())
}

fn write_csv_row(
    writer: &mut dyn Write,
    fields: impl Iterator<Item = impl AsRef<str>>,
    sep: u8,
    field_count: usize,
    first_row: bool,
) -> io::Result<()> {
    for (position, field) in fields.enumerate() {
        write_row_field(writer, field.as_ref(), sep, field_count, position, first_row)?;
    }
    writer.write_all(b"\n")
}

fn write_row_field(
    writer: &mut dyn Write,
    field: &str,
    sep: u8,
    field_count: usize,
    position: usize,
    first_row: bool,
) -> io::Result<()> {
    if position != 0 {
        writer.write_all(&[sep])?;
    }
    // A singleton empty field resembles a blank line. U+FEFF at byte zero
    // resembles a stream BOM.
    let force_quotes = (field_count == 1 && field.is_empty())
        || (first_row && position == 0 && field.starts_with('\u{feff}'));
    write_escaped_field(writer, field, sep, force_quotes)
}

fn write_escaped_field(
    writer: &mut dyn Write,
    field: &str,
    sep: u8,
    force_quotes: bool,
) -> io::Result<()> {
    let bytes = field.as_bytes();
    let needs_quotes = force_quotes
        || bytes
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
    field: &'a mut String,
    rounded: &mut String,
) -> Cow<'a, str> {
    if !col.is_valid(i) {
        return Cow::Borrowed(na_rep);
    }
    match col.view() {
        ColumnView::F64(v, _) if v[i].is_nan() => return Cow::Borrowed("NaN"),
        ColumnView::F64(v, _) => match ff {
            Some(ff) => ff.write(v[i], field, rounded),
            None => write!(field, "{:?}", v[i]).unwrap(),
        },
        ColumnView::F32(v, _) if v[i].is_nan() => return Cow::Borrowed("NaN"),
        ColumnView::F32(v, _) => match ff {
            Some(ff) => ff.write(v[i] as f64, field, rounded),
            None => write!(field, "{:?}", v[i]).unwrap(),
        },
        ColumnView::Bool(v, _) => return Cow::Borrowed(if v[i] { "True" } else { "False" }),
        ColumnView::I64(v, _) => write!(field, "{}", v[i]).unwrap(),
        ColumnView::I32(v, _) => write!(field, "{}", v[i]).unwrap(),
        ColumnView::Str(v, _) => return Cow::Borrowed(v.get(i)),
        ColumnView::Datetime(v, _) => {
            datetime::write_ns(field, v[i]).unwrap();
            let digits = datetime::FractionalSeconds::for_instant(v[i]) as usize * 3;
            let wanted = precision as usize * 3;
            if digits < wanted {
                if digits == 0 {
                    field.push('.');
                }
                field.extend(std::iter::repeat_n('0', wanted - digits));
            }
        }
    }
    Cow::Borrowed(field)
}

fn trim_fraction(s: &str) -> &str {
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.')
    } else {
        s
    }
}

struct BudgetedStringWriter {
    bytes: AdmittedVec<u8>,
    workspace: AdmittedWorkspace,
    error: Option<VolasError>,
}

impl Write for BudgetedStringWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if let Err(error) = self.bytes.try_extend_from_slice(buf, &self.workspace) {
            self.error = Some(error);
            return Err(io::Error::other("CSV budget exceeded"));
        }
        Ok(buf.len())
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
    fn csv_string_refuses_a_move_when_both_buffers_exceed_the_cap() {
        let text = "a".repeat(60);
        let frame = DataFrame::from_columns(vec!["x".into()], vec![Column::str(vec![text.clone()])], 1).unwrap();
        let options = WriteCsvOptions { index: false, header: false, ..Default::default() };
        let mut budget = MemoryBudget::with_cap(Some(100));
        let failure = frame_to_csv_string(&frame, &options, &mut budget);
        assert!(matches!(failure, Err(VolasError::Memory(_))));
        assert_eq!(budget.committed(), 0);
        let output = frame_to_csv_string(&frame, &options, &mut MemoryBudget::with_cap(Some(128))).unwrap();
        assert_eq!(output, format!("{text}\n"));
    }
}
