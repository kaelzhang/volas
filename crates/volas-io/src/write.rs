//! Streaming CSV writer for `volas_core::DataFrame`.

use std::borrow::Cow;
use std::fmt::{self, Write as _};
use std::fs::File;
use std::io::{self, Write};
use std::path::Path;

use volas_core::datetime::{self, FractionalSeconds};
use volas_core::materialization::{
    capacity_overflow, vec_bytes, AdmittedString, AdmittedVec, AdmittedWorkspace, AllocationOwner,
    BudgetScope,
};
use volas_core::{
    Column, ColumnView, DataFrame, Index, IndexKind, InstantNs, MemoryBudget, Result, VolasError,
};

use crate::error::IoError;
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
        let [field_cap, rounded_cap] = self.workspace();
        let budget = MemoryBudget::host_default();
        let ws = budget.workspace("CSV float format");
        let mut field = ws.string(field_cap).expect("host budget admits float scratch");
        let mut rounded = ws
            .string(rounded_cap)
            .expect("host budget admits float scratch");
        self.write_admitted(x, &mut field, &mut rounded, &ws)
            .expect("host budget admits float format");
        field.into_parts().0
    }

    fn workspace(self) -> [usize; 2] {
        let p = self.precision.unwrap_or(6);
        match self.kind {
            'e' => [p + 8, p + 8],
            'g' => [p + 8, p + 8],
            _ => [p + 311, 0],
        }
    }

    fn write_admitted(
        self,
        x: f64,
        field: &mut AdmittedString,
        rounded: &mut AdmittedString,
        ws: &AdmittedWorkspace,
    ) -> Result<()> {
        if !x.is_finite() {
            return fmt_into(field, ws, format_args!("{x}"));
        }
        let p = self.precision.unwrap_or(6);
        if self.kind == 'f' {
            return fmt_into(field, ws, format_args!("{x:.p$}"));
        }
        let digits = if self.kind == 'g' {
            p.saturating_sub(1)
        } else {
            p
        };
        rounded.clear();
        fmt_into(rounded, ws, format_args!("{x:.digits$e}"))?;
        let (mantissa, exponent) = rounded
            .as_str()
            .split_once('e')
            .expect("scientific form");
        let exponent: i32 = exponent.parse().expect("decimal exponent");
        if self.kind == 'e' {
            fmt_into(field, ws, format_args!("{mantissa}e{exponent:+03}"))
        } else if exponent < -4 || exponent >= p.max(1) as i32 {
            fmt_into(
                field,
                ws,
                format_args!("{}e{exponent:+03}", trim_fraction(mantissa)),
            )
        } else {
            let decimals = (p.max(1) as i64 - 1 - i64::from(exponent)).max(0) as usize;
            rounded.clear();
            fmt_into(rounded, ws, format_args!("{x:.decimals$}"))?;
            let trimmed = trim_fraction(rounded.as_str());
            field.try_push_str(trimmed, ws)
        }
    }
}

struct AdmittedFmt<'a> {
    out: &'a mut AdmittedString,
    ws: &'a AdmittedWorkspace,
    err: Option<VolasError>,
}

impl fmt::Write for AdmittedFmt<'_> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        if let Err(err) = self.out.try_push_str(s, self.ws) {
            self.err = Some(err);
            return Err(fmt::Error);
        }
        Ok(())
    }
}

fn fmt_into(
    out: &mut AdmittedString,
    ws: &AdmittedWorkspace,
    args: fmt::Arguments<'_>,
) -> Result<()> {
    let mut writer = AdmittedFmt {
        out,
        ws,
        err: None,
    };
    if writer.write_fmt(args).is_err() {
        return Err(writer
            .err
            .unwrap_or_else(|| VolasError::Value("CSV formatting failed".into())));
    }
    Ok(())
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

impl WriteCsvOptions<'_> {
    /// Exact scratch buffer bytes (column precisions, field formatter, and float
    /// rounding workspace) allocated when serializing `frame` with these options.
    pub fn scratch_bytes(&self, frame: &DataFrame) -> u128 {
        let plan = CsvScratchPlan::for_frame(frame, self);
        vec_bytes::<FractionalSeconds>(plan.selected)
            .saturating_add(vec_bytes::<u8>(plan.field_cap))
            .saturating_add(vec_bytes::<u8>(plan.rounded_cap))
    }
}

/// Stream `frame` as RFC-4180 CSV into `writer` without buffering the full output.
///
/// # Errors
///
/// Returns [`IoError::Core`] if `opts.sep` is a reserved byte (`"`, `\r`, `\n`), no
/// fields are selected (`!opts.index` with zero columns), `opts.columns` contains an
/// out-of-bounds position, or the host memory budget is exceeded; returns
/// [`IoError::Io`] on write failure.
pub fn write_csv(
    frame: &DataFrame,
    writer: impl std::io::Write,
    opts: &WriteCsvOptions<'_>,
) -> std::result::Result<(), IoError> {
    write_csv_in(frame, writer, opts, &mut MemoryBudget::ephemeral_host())
}

pub fn write_csv_in(
    frame: &DataFrame,
    writer: impl std::io::Write,
    opts: &WriteCsvOptions<'_>,
    budget: &mut MemoryBudget,
) -> std::result::Result<(), IoError> {
    let mut writer = writer;
    let mut scope = budget.scope();
    let mut workspace = CsvWorkspace::prepare(frame, opts, &mut scope, false)?;
    write_csv_rows(frame, &mut writer, opts, &mut workspace, None)
}

/// Stream `frame` as RFC-4180 CSV directly to `path` via a buffered file writer.
///
/// # Errors
///
/// Returns [`IoError::Core`] on invalid options or budget refusal, or [`IoError::Io`]
/// if creating or writing `path` fails.
pub fn write_csv_path(
    frame: &DataFrame,
    path: &std::path::Path,
    opts: &WriteCsvOptions<'_>,
) -> std::result::Result<(), IoError> {
    write_csv_path_in(frame, path, opts, &mut MemoryBudget::ephemeral_host())
}

pub fn write_csv_path_in(
    frame: &DataFrame,
    path: &std::path::Path,
    opts: &WriteCsvOptions<'_>,
    budget: &mut MemoryBudget,
) -> std::result::Result<(), IoError> {
    let mut scope = budget.scope();
    let mut workspace = CsvWorkspace::prepare(frame, opts, &mut scope, false)?;
    let (buffer, owner) = scope
        .workspace("CSV writer buffer")
        .vec(FILE_BUFFER_BYTES)?
        .into_parts();
    let file =
        File::create(path).map_err(|error| IoError::io(error, Some(path.to_path_buf())))?;
    let mut writer = CsvFileWriter {
        file,
        buffer,
        _owner: owner,
    };
    write_csv_rows(frame, &mut writer, opts, &mut workspace, Some(path))?;
    writer
        .flush()
        .map_err(|error| IoError::io(error, Some(path.to_path_buf())))
}

/// Serialize `frame` into a CSV `String` admitted against `budget`.
pub fn frame_to_csv_string(
    frame: &DataFrame,
    opts: &WriteCsvOptions<'_>,
    budget: &mut MemoryBudget,
) -> Result<String> {
    let mut scope = budget.scope();
    let mut workspace = CsvWorkspace::prepare(frame, opts, &mut scope, true)?;
    let fields = workspace.precisions.len() + usize::from(opts.index);
    let minimum = frame
        .height()
        .checked_mul(fields)
        .ok_or_else(|| capacity_overflow("CSV bytes"))?;
    let output = scope.workspace("CSV bytes");
    let mut writer = BudgetedStringWriter {
        bytes: output.string(minimum)?,
        workspace: output,
        error: None,
    };
    let result = write_csv_rows(frame, &mut writer, opts, &mut workspace, None);
    if let Some(error) = writer.error {
        return Err(error);
    }
    if let Err(err) = result {
        return Err(match err {
            IoError::Core(core) => core,
            IoError::Io { source, .. } => VolasError::Value(source.to_string()),
        });
    }
    let (output, owner) = writer.bytes.into_parts();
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

struct CsvScratchPlan {
    selected: usize,
    field_cap: usize,
    rounded_cap: usize,
    datetime_index: bool,
}

impl CsvScratchPlan {
    fn for_frame(frame: &DataFrame, opts: &WriteCsvOptions<'_>) -> Self {
        let selected = opts.columns.map_or(frame.width(), |cols| cols.len());
        let mut field_cap = 0;
        let mut rounded_cap = 0;
        let datetime_index = frame.height() != 0
            && opts.index
            && matches!(frame.index().kind(), IndexKind::Datetime(..));
        if frame.height() != 0 {
            if opts.index {
                match frame.index().kind() {
                    IndexKind::Datetime(..) => field_cap = 38,
                    IndexKind::Str(_) => {}
                    _ => field_cap = 20,
                }
            }
            for k in 0..selected {
                let pos = opts.columns.map_or(k, |cols| cols[k]);
                let Some(col) = frame.columns().get(pos) else {
                    continue;
                };
                match col.view() {
                    ColumnView::F64(..) | ColumnView::F32(..) => {
                        let [formatted, scientific] =
                            opts.float_format.map_or([32, 0], FloatFormat::workspace);
                        field_cap = field_cap.max(formatted);
                        rounded_cap = rounded_cap.max(scientific);
                    }
                    ColumnView::I64(..) | ColumnView::I32(..) => field_cap = field_cap.max(20),
                    ColumnView::Datetime(..) => field_cap = field_cap.max(29),
                    _ => {}
                }
            }
        }
        Self {
            selected,
            field_cap,
            rounded_cap,
            datetime_index,
        }
    }
}

struct CsvWorkspace {
    precisions: AdmittedVec<FractionalSeconds>,
    field: AdmittedString,
    rounded: AdmittedString,
    index_format: Option<datetime::Strftime<'static>>,
    workspace: AdmittedWorkspace,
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
            return Err(VolasError::Value(
                "CSV string delimiter must be an ASCII byte".into(),
            ));
        }

        let plan = CsvScratchPlan::for_frame(frame, opts);
        let pos_at = |k: usize| opts.columns.map_or(k, |cols| cols[k]);
        let allocation = scope.workspace("CSV workspace");
        let prec_ws = allocation.with_role("CSV column precisions");
        let mut precisions = prec_ws.vec(plan.selected)?;
        for k in 0..plan.selected {
            let precision = match frame.columns()[pos_at(k)].view() {
                ColumnView::Datetime(values, valid) => datetime_precision(
                    (0..values.len())
                        .filter(|&row| valid.is_valid(row))
                        .map(|row| values[row]),
                ),
                _ => FractionalSeconds::Seconds,
            };
            precisions.try_push(precision, &prec_ws)?;
        }
        let field = allocation
            .with_role("CSV field formatting")
            .string(plan.field_cap)?;
        let rounded = allocation
            .with_role("CSV float rounding")
            .string(plan.rounded_cap)?;
        let index_format = if plan.datetime_index {
            let formatter_ws = allocation.with_role("CSV index format");
            Some(datetime::Strftime::new_in_budget(
                "%Y-%m-%d %H:%M:%S%.f%:z",
                &formatter_ws,
            )?)
        } else {
            None
        };
        Ok(Self {
            precisions,
            field,
            rounded,
            index_format,
            workspace: allocation,
        })
    }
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
    path: Option<&Path>,
) -> std::result::Result<(), IoError> {
    let selected_count = workspace.precisions.len();
    let pos_at = |k: usize| opts.columns.map_or(k, |cols| cols[k]);

    let map_io = |err: io::Error| IoError::io(err, path.map(Path::to_path_buf));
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
                    fmt_into(
                        &mut workspace.field,
                        &workspace.workspace,
                        format_args!("{value}"),
                    )?;
                    Cow::Borrowed(workspace.field.as_str())
                }
                IndexKind::Datetime(values, tz) => {
                    workspace
                        .index_format
                        .as_ref()
                        .expect("prepared datetime index format")
                        .format_into(
                            InstantNs(values[row]),
                            tz,
                            &mut workspace.field,
                            &workspace.workspace,
                        )?;
                    Cow::Borrowed(workspace.field.as_str())
                }
                IndexKind::Str(values) => Cow::Borrowed(values.get(row)),
            };
            write_row_field(writer, &label, opts.sep, field_count, 0, first_row)
                .map_err(map_io)?;
        }
        for k in 0..selected_count {
            workspace.field.clear();
            let precision = workspace.precisions.as_slice()[k];
            let cell = cell_to_csv(
                &frame.columns()[pos_at(k)],
                row,
                opts.na_rep,
                opts.float_format,
                precision,
                &mut workspace.field,
                &mut workspace.rounded,
                &workspace.workspace,
            )?;
            write_row_field(
                writer,
                &cell,
                opts.sep,
                field_count,
                k + usize::from(opts.index),
                first_row,
            )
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

#[allow(clippy::too_many_arguments)]
fn cell_to_csv<'a>(
    col: &'a Column,
    i: usize,
    na_rep: &'a str,
    ff: Option<FloatFormat>,
    precision: FractionalSeconds,
    field: &'a mut AdmittedString,
    rounded: &mut AdmittedString,
    ws: &AdmittedWorkspace,
) -> Result<Cow<'a, str>> {
    if !col.is_valid(i) {
        return Ok(Cow::Borrowed(na_rep));
    }
    match col.view() {
        ColumnView::F64(v, _) if v[i].is_nan() => return Ok(Cow::Borrowed("NaN")),
        ColumnView::F64(v, _) => match ff {
            Some(ff) => ff.write_admitted(v[i], field, rounded, ws)?,
            None => fmt_into(field, ws, format_args!("{:?}", v[i]))?,
        },
        ColumnView::F32(v, _) if v[i].is_nan() => return Ok(Cow::Borrowed("NaN")),
        ColumnView::F32(v, _) => match ff {
            Some(ff) => ff.write_admitted(v[i] as f64, field, rounded, ws)?,
            None => fmt_into(field, ws, format_args!("{:?}", v[i]))?,
        },
        ColumnView::Bool(v, _) => return Ok(Cow::Borrowed(if v[i] { "True" } else { "False" })),
        ColumnView::I64(v, _) => fmt_into(field, ws, format_args!("{}", v[i]))?,
        ColumnView::I32(v, _) => fmt_into(field, ws, format_args!("{}", v[i]))?,
        ColumnView::Str(v, _) => return Ok(Cow::Borrowed(v.get(i))),
        ColumnView::Datetime(v, _) => {
            {
                let mut writer = AdmittedFmt {
                    out: field,
                    ws,
                    err: None,
                };
                if datetime::write_ns(&mut writer, v[i]).is_err() {
                    return Err(writer
                        .err
                        .unwrap_or_else(|| VolasError::Value("CSV datetime formatting failed".into())));
                }
            }
            let digits = datetime::FractionalSeconds::for_instant(v[i]) as usize * 3;
            let wanted = precision as usize * 3;
            if digits < wanted {
                if digits == 0 {
                    field.try_push('.', ws)?;
                }
                for _ in 0..(wanted - digits) {
                    field.try_push('0', ws)?;
                }
            }
        }
    }
    Ok(Cow::Borrowed(field.as_str()))
}

fn trim_fraction(s: &str) -> &str {
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.')
    } else {
        s
    }
}

struct BudgetedStringWriter {
    bytes: AdmittedString,
    workspace: AdmittedWorkspace,
    error: Option<VolasError>,
}

impl Write for BudgetedStringWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let text = match std::str::from_utf8(buf) {
            Ok(text) => text,
            Err(_) => {
                self.error = Some(VolasError::Value("non-UTF-8 CSV output".into()));
                return Err(io::Error::other("non-UTF-8 CSV output"));
            }
        };
        if let Err(error) = self.bytes.try_push_str(text, &self.workspace) {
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
        {
            let mut scope = budget.scope();
            scope
                .charge_persistent(1, 800, "preexisting")
                .unwrap();
            scope.commit();
        }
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
        let frame = DataFrame::from_columns(
            vec!["x".into()],
            vec![Column::str(vec![text.clone()])],
            1,
        )
        .unwrap();
        let options = WriteCsvOptions {
            index: false,
            header: false,
            ..Default::default()
        };
        let mut budget = MemoryBudget::with_cap(Some(100));
        let failure = frame_to_csv_string(&frame, &options, &mut budget);
        assert!(matches!(failure, Err(VolasError::Memory(_))));
        assert_eq!(budget.committed(), 0);
        let output =
            frame_to_csv_string(&frame, &options, &mut MemoryBudget::with_cap(Some(128))).unwrap();
        assert_eq!(output, format!("{text}\n"));
    }
}
