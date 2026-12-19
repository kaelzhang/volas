//! Streaming CSV writer for `volas_core::DataFrame`.

use std::borrow::Cow;
use std::fmt::{self, Write as _};
use std::fs::File;
use std::io::{self, Write};
use std::path::Path;

use volas_core::datetime::{self, FractionalSeconds};
use volas_core::materialization::{
    capacity_overflow, vec_bytes, AdmittedString, AdmittedVec, AllocSink, AllocationOwner,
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
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::Memory`] if scratch allocation fails under an unbounded
    /// (host-memory-capped) budget or if the allocator refuses the request.
    pub fn try_format(self, x: f64) -> Result<String> {
        let [field_cap, rounded_cap] = self.scratch_caps();
        let mut budget = MemoryBudget::unbounded();
        let mut scope = budget.scope();
        let mut sink = scope.sink("CSV float format");
        let mut field = sink.string(field_cap)?;
        let mut rounded = sink.string(rounded_cap)?;
        self.write_admitted(x, &mut field, &mut rounded, &mut sink)?;
        drop(sink);
        scope.commit();
        Ok(field.into_parts().0)
    }

    fn scratch_caps(self) -> [usize; 2] {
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
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<()> {
        if !x.is_finite() {
            return fmt_into(field, sink, format_args!("{x}"));
        }
        let p = self.precision.unwrap_or(6);
        if self.kind == 'f' {
            return fmt_into(field, sink, format_args!("{x:.p$}"));
        }
        let digits = if self.kind == 'g' {
            p.saturating_sub(1)
        } else {
            p
        };
        rounded.clear();
        fmt_into(rounded, sink, format_args!("{x:.digits$e}"))?;
        let (mantissa, exponent) = rounded
            .as_str()
            .split_once('e')
            .expect("scientific form");
        let exponent: i32 = exponent.parse().expect("decimal exponent");
        if self.kind == 'e' {
            fmt_into(field, sink, format_args!("{mantissa}e{exponent:+03}"))
        } else if exponent < -4 || exponent >= p.max(1) as i32 {
            fmt_into(
                field,
                sink,
                format_args!("{}e{exponent:+03}", trim_fraction(mantissa)),
            )
        } else {
            let decimals = (p.max(1) as i64 - 1 - i64::from(exponent)).max(0) as usize;
            rounded.clear();
            fmt_into(rounded, sink, format_args!("{x:.decimals$}"))?;
            let trimmed = trim_fraction(rounded.as_str());
            field.try_push_str(trimmed, sink)
        }
    }
}

struct AdmittedFmt<'a, 's, 'b> {
    out: &'a mut AdmittedString,
    sink: &'a mut AllocSink<'s, 'b>,
    err: Option<VolasError>,
}

impl fmt::Write for AdmittedFmt<'_, '_, '_> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        if let Err(err) = self.out.try_push_str(s, self.sink) {
            self.err = Some(err);
            return Err(fmt::Error);
        }
        Ok(())
    }
}

fn fmt_into(
    out: &mut AdmittedString,
    sink: &mut AllocSink<'_, '_>,
    args: fmt::Arguments<'_>,
) -> Result<()> {
    let mut writer = AdmittedFmt {
        out,
        sink,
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

const INDEX_DATETIME_FORMAT: &str = "%Y-%m-%d %H:%M:%S%.f%:z";

fn index_format_scratch_bytes() -> u128 {
    static BYTES: std::sync::OnceLock<u128> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        let handle = volas_core::BudgetLedgerHandle::tracked();
        let mut budget = handle.open_budget();
        let fmt = datetime::Strftime::new_in_budget(INDEX_DATETIME_FORMAT, &mut budget)
            .expect("constant CSV index strftime format is valid");
        let bytes = handle.committed();
        drop(fmt);
        bytes
    })
}

impl WriteCsvOptions<'_> {
    /// Exact scratch buffer bytes (column precisions, field formatter, float
    /// rounding workspace, and datetime-index `Strftime` tokens) allocated when
    /// serializing `frame` with these options.
    pub fn scratch_bytes(&self, frame: &DataFrame) -> u128 {
        let plan = CsvScratchPlan::for_frame(frame, self);
        let format_bytes = if plan.datetime_index {
            index_format_scratch_bytes()
        } else {
            0
        };
        vec_bytes::<FractionalSeconds>(plan.selected)
            .saturating_add(vec_bytes::<u8>(plan.field_cap))
            .saturating_add(vec_bytes::<u8>(plan.rounded_cap))
            .saturating_add(format_bytes)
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
    write_csv_in(frame, writer, opts, &mut MemoryBudget::unbounded())
}

pub fn write_csv_in(
    frame: &DataFrame,
    writer: impl std::io::Write,
    opts: &WriteCsvOptions<'_>,
    budget: &mut MemoryBudget,
) -> std::result::Result<(), IoError> {
    let mut scope = budget.scope();
    let mut sink = scope.sink("CSV workspace");
    let mut workspace = CsvWorkspace::prepare(frame, opts, &mut sink, false)?;
    let mut out = IoOutput { writer, path: None };
    write_csv_rows(frame, &mut out, opts, &mut workspace, &mut sink)?;
    drop(workspace);
    drop(sink);
    scope.commit();
    Ok(())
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
    write_csv_path_in(frame, path, opts, &mut MemoryBudget::unbounded())
}

pub fn write_csv_path_in(
    frame: &DataFrame,
    path: &std::path::Path,
    opts: &WriteCsvOptions<'_>,
    budget: &mut MemoryBudget,
) -> std::result::Result<(), IoError> {
    let mut scope = budget.scope();
    let mut sink = scope.sink("CSV workspace");
    let mut workspace = CsvWorkspace::prepare(frame, opts, &mut sink, false)?;
    let (buffer, owner) = sink
        .with_role("CSV writer buffer")
        .vec(FILE_BUFFER_BYTES)?
        .into_parts();
    let file =
        File::create(path).map_err(|error| IoError::io(error, Some(path.to_path_buf())))?;
    let mut writer = CsvFileWriter {
        file,
        buffer,
        _owner: owner,
    };
    {
        let mut out = IoOutput {
            writer: &mut writer,
            path: Some(path),
        };
        write_csv_rows(frame, &mut out, opts, &mut workspace, &mut sink)?;
    }
    writer
        .flush()
        .map_err(|error| IoError::io(error, Some(path.to_path_buf())))?;
    drop(writer);
    drop(workspace);
    drop(sink);
    scope.commit();
    Ok(())
}

/// Serialize `frame` into a budget-admitted CSV string whose charge is released when dropped.
pub fn frame_to_csv_string(
    frame: &DataFrame,
    opts: &WriteCsvOptions<'_>,
    budget: &mut MemoryBudget,
) -> Result<AdmittedString> {
    let mut scope = budget.scope();
    let mut sink = scope.sink("CSV workspace");
    let mut workspace = CsvWorkspace::prepare(frame, opts, &mut sink, true)?;
    let fields = workspace.precisions.len() + usize::from(opts.index);
    let minimum = frame
        .height()
        .checked_mul(fields)
        .ok_or_else(|| capacity_overflow("CSV bytes"))?;
    let mut output = sink.with_role("CSV bytes").string(minimum)?;
    let result = {
        let mut writer = StringOutput { bytes: &mut output };
        write_csv_rows(frame, &mut writer, opts, &mut workspace, &mut sink)
    };
    if let Err(err) = result {
        return Err(match err {
            IoError::Core(core) => core,
            IoError::Io { source, .. } => VolasError::Value(source.to_string()),
        });
    }
    drop(workspace);
    drop(sink);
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
                            opts.float_format.map_or([32, 0], FloatFormat::scratch_caps);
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
}

impl CsvWorkspace {
    fn prepare(
        frame: &DataFrame,
        opts: &WriteCsvOptions<'_>,
        sink: &mut AllocSink<'_, '_>,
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
        let mut prec_sink = sink.with_role("CSV column precisions");
        let mut precisions = prec_sink.vec(plan.selected)?;
        for k in 0..plan.selected {
            let precision = match frame.columns()[pos_at(k)].view() {
                ColumnView::Datetime(values, valid) => datetime_precision(
                    (0..values.len())
                        .filter(|&row| valid.is_valid(row))
                        .map(|row| values[row]),
                ),
                _ => FractionalSeconds::Seconds,
            };
            precisions.try_push(precision, &mut prec_sink)?;
        }
        drop(prec_sink);
        let field = sink
            .with_role("CSV field formatting")
            .string(plan.field_cap)?;
        let rounded = sink
            .with_role("CSV float rounding")
            .string(plan.rounded_cap)?;
        let index_format = if plan.datetime_index {
            Some(datetime::Strftime::new_in(
                INDEX_DATETIME_FORMAT,
                &mut sink.with_role("CSV index format"),
            )?)
        } else {
            None
        };
        Ok(Self {
            precisions,
            field,
            rounded,
            index_format,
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

trait CsvOutput {
    fn write_bytes(
        &mut self,
        bytes: &[u8],
        sink: &mut AllocSink<'_, '_>,
    ) -> std::result::Result<(), IoError>;
}

struct IoOutput<'a, W> {
    writer: W,
    path: Option<&'a Path>,
}

impl<W: Write> CsvOutput for IoOutput<'_, W> {
    fn write_bytes(
        &mut self,
        bytes: &[u8],
        _sink: &mut AllocSink<'_, '_>,
    ) -> std::result::Result<(), IoError> {
        self.writer
            .write_all(bytes)
            .map_err(|err| IoError::io(err, self.path.map(Path::to_path_buf)))
    }
}

struct StringOutput<'a> {
    bytes: &'a mut AdmittedString,
}

impl CsvOutput for StringOutput<'_> {
    fn write_bytes(
        &mut self,
        bytes: &[u8],
        sink: &mut AllocSink<'_, '_>,
    ) -> std::result::Result<(), IoError> {
        let text = std::str::from_utf8(bytes)
            .map_err(|_| VolasError::Value("non-UTF-8 CSV output".into()))?;
        self.bytes
            .try_push_str(text, &mut sink.with_role("CSV bytes"))?;
        Ok(())
    }
}

fn write_csv_rows(
    frame: &DataFrame,
    writer: &mut impl CsvOutput,
    opts: &WriteCsvOptions<'_>,
    workspace: &mut CsvWorkspace,
    sink: &mut AllocSink<'_, '_>,
) -> std::result::Result<(), IoError> {
    let selected_count = workspace.precisions.len();
    let pos_at = |k: usize| opts.columns.map_or(k, |cols| cols[k]);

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
            sink,
        )?;
    }

    for row in 0..frame.height() {
        let first_row = row == 0 && !opts.header;
        if opts.index {
            workspace.field.clear();
            let label = match frame.index().kind() {
                IndexKind::Range { .. } | IndexKind::IntRange(_) | IndexKind::Int64(_) => {
                    let value = frame.index().label_at(row).as_i64().unwrap();
                    fmt_into(&mut workspace.field, sink, format_args!("{value}"))?;
                    Cow::Borrowed(workspace.field.as_str())
                }
                IndexKind::Datetime(values, tz) => {
                    workspace
                        .index_format
                        .as_ref()
                        .expect("prepared datetime index format")
                        .format_into(InstantNs(values[row]), tz, &mut workspace.field, sink)?;
                    Cow::Borrowed(workspace.field.as_str())
                }
                IndexKind::Str(values) => Cow::Borrowed(values.get(row)),
            };
            write_row_field(writer, &label, opts.sep, field_count, 0, first_row, sink)?;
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
                sink,
            )?;
            write_row_field(
                writer,
                &cell,
                opts.sep,
                field_count,
                k + usize::from(opts.index),
                first_row,
                sink,
            )?;
        }
        writer.write_bytes(b"\n", sink)?;
    }
    Ok(())
}

fn write_csv_row(
    writer: &mut impl CsvOutput,
    fields: impl Iterator<Item = impl AsRef<str>>,
    sep: u8,
    field_count: usize,
    first_row: bool,
    sink: &mut AllocSink<'_, '_>,
) -> std::result::Result<(), IoError> {
    for (position, field) in fields.enumerate() {
        write_row_field(
            writer,
            field.as_ref(),
            sep,
            field_count,
            position,
            first_row,
            sink,
        )?;
    }
    writer.write_bytes(b"\n", sink)
}

fn write_row_field(
    writer: &mut impl CsvOutput,
    field: &str,
    sep: u8,
    field_count: usize,
    position: usize,
    first_row: bool,
    sink: &mut AllocSink<'_, '_>,
) -> std::result::Result<(), IoError> {
    if position != 0 {
        writer.write_bytes(&[sep], sink)?;
    }
    // A singleton empty field resembles a blank line. U+FEFF at byte zero
    // resembles a stream BOM.
    let force_quotes = (field_count == 1 && field.is_empty())
        || (first_row && position == 0 && field.starts_with('\u{feff}'));
    write_escaped_field(writer, field, sep, force_quotes, sink)
}

fn write_escaped_field(
    writer: &mut impl CsvOutput,
    field: &str,
    sep: u8,
    force_quotes: bool,
    sink: &mut AllocSink<'_, '_>,
) -> std::result::Result<(), IoError> {
    let bytes = field.as_bytes();
    let needs_quotes = force_quotes
        || bytes
            .iter()
            .any(|&b| b == sep || b == b'"' || b == b'\n' || b == b'\r');
    if !needs_quotes {
        return writer.write_bytes(bytes, sink);
    }
    writer.write_bytes(b"\"", sink)?;
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'"' {
            writer.write_bytes(&bytes[start..=i], sink)?;
            writer.write_bytes(b"\"", sink)?;
            start = i + 1;
        }
    }
    writer.write_bytes(&bytes[start..], sink)?;
    writer.write_bytes(b"\"", sink)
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
    sink: &mut AllocSink<'_, '_>,
) -> Result<Cow<'a, str>> {
    if !col.is_valid(i) {
        return Ok(Cow::Borrowed(na_rep));
    }
    match col.view() {
        ColumnView::F64(v, _) if v[i].is_nan() => return Ok(Cow::Borrowed("NaN")),
        ColumnView::F64(v, _) => match ff {
            Some(ff) => ff.write_admitted(v[i], field, rounded, sink)?,
            None => fmt_into(field, sink, format_args!("{:?}", v[i]))?,
        },
        ColumnView::F32(v, _) if v[i].is_nan() => return Ok(Cow::Borrowed("NaN")),
        ColumnView::F32(v, _) => match ff {
            Some(ff) => ff.write_admitted(v[i] as f64, field, rounded, sink)?,
            None => fmt_into(field, sink, format_args!("{:?}", v[i]))?,
        },
        ColumnView::Bool(v, _) => return Ok(Cow::Borrowed(if v[i] { "True" } else { "False" })),
        ColumnView::I64(v, _) => fmt_into(field, sink, format_args!("{}", v[i]))?,
        ColumnView::I32(v, _) => fmt_into(field, sink, format_args!("{}", v[i]))?,
        ColumnView::Str(v, _) => return Ok(Cow::Borrowed(v.get(i))),
        ColumnView::Datetime(v, _) => {
            {
                let mut writer = AdmittedFmt {
                    out: field,
                    sink,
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
                    field.try_push('.', sink)?;
                }
                for _ in 0..(wanted - digits) {
                    field.try_push('0', sink)?;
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

        let handle = volas_core::BudgetLedgerHandle::with_cap(1100);
        let mut budget = handle.open_budget();
        let preexisting = {
            let mut scope = budget.scope();
            let mut sink = scope.sink("preexisting");
            let held = sink.vec::<u8>(800).unwrap();
            drop(sink);
            scope.commit();
            held
        };
        assert_eq!(handle.limit() - handle.committed(), 300);

        let csv = frame_to_csv_string(&df, &opts, &mut budget).unwrap();
        assert!(
            csv.len() > 160 && csv.len() <= 200,
            "unexpected csv len {}",
            csv.len()
        );
        assert_eq!(
            handle.committed(),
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
            handle.committed(),
            800 + csv.capacity() as u128,
            "refused second CSV string must leave committed bytes unchanged",
        );
        drop(csv);
        assert_eq!(handle.committed(), 800);
        drop(preexisting);
        assert_eq!(handle.committed(), 0);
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
        let mut budget = MemoryBudget::unbounded();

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
        assert_eq!(repeated.as_str(), "a,b,a\n1,x,1\n2,y,2\n");

        let with_index = frame_to_csv_string(
            &df,
            &WriteCsvOptions {
                columns: Some(&[0, 0]),
                ..WriteCsvOptions::default()
            },
            &mut budget,
        )
        .unwrap();
        assert_eq!(with_index.as_str(), ",a,a\n0,1,1\n1,2,2\n");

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
        let handle = volas_core::BudgetLedgerHandle::with_cap(100);
        let mut budget = handle.open_budget();
        let failure = frame_to_csv_string(&frame, &options, &mut budget);
        assert!(matches!(failure, Err(VolasError::Memory(_))));
        assert_eq!(handle.committed(), 0);
        let exact_handle = volas_core::BudgetLedgerHandle::with_cap(128);
        let mut exact = exact_handle.open_budget();
        let output = frame_to_csv_string(&frame, &options, &mut exact).unwrap();
        assert_eq!(output.as_str(), format!("{text}\n"));
        drop(output);
        assert_eq!(exact_handle.committed(), 0);
    }
}
