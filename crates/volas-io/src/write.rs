//! Streaming CSV writer for `volas_core::DataFrame`.

use std::borrow::Cow;
use std::fs::File;
use std::io::{self, Write};
use std::path::Path;
use std::sync::OnceLock;

use volas_core::budget::{
    capacity_overflow, try_alloc_exact_string, try_alloc_exact_vec, BudgetArg, HeldString,
    MemoryBudget, MemoryHold, MemoryReservation,
};
use volas_core::datetime::{self, FractionalSeconds, StrftimeFunded};
use volas_core::{Column, ColumnView, DataFrame, Index, IndexKind, Result, VolasError};

use crate::error::IoError;
use crate::float_format::{fmt_into_funded, CtxFmt, FloatFormat, FundedCtx};
use crate::read::check_delimiter;
use crate::records::try_push_str_bounded;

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

fn index_datetime_token_bytes() -> u128 {
    static BYTES: OnceLock<u128> = OnceLock::new();
    *BYTES.get_or_init(|| {
        let budget = MemoryBudget::tracked_with_quantum(1);
        let mut res = budget
            .try_reserve(0, "CSV index format probe")
            .expect("tracked budget");
        let fmt = datetime::Strftime::new_funded(INDEX_DATETIME_FORMAT, &mut res)
            .expect("valid constant datetime index format");
        let bytes = u128::from(budget.report().peak_reserved_bytes);
        drop(fmt);
        drop(res);
        bytes
    })
}

impl WriteCsvOptions<'_> {
    /// Logical scratch buffer bytes (column precisions, field formatter, float
    /// rounding workspace, and datetime-index `Strftime` tokens) allocated when
    /// serializing `frame` with these options.
    pub fn scratch_bytes(&self, frame: &DataFrame) -> u128 {
        CsvScratchPlan::for_frame(frame, self).scratch_bytes()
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
    write_csv_in(frame, writer, opts, &mut MemoryBudget::tracked())
}

pub fn write_csv_in(
    frame: &DataFrame,
    writer: impl std::io::Write,
    opts: &WriteCsvOptions<'_>,
    budget: &mut impl BudgetArg,
) -> std::result::Result<(), IoError> {
    let ar7 = budget.ar7_budget();
    let mut res = ar7.try_reserve(0, "CSV workspace")?;
    let mut workspace = CsvWorkspace::prepare(frame, opts, &mut res, false)?;
    let mut out = IoOutput { writer, path: None };
    write_csv_rows(frame, &mut out, opts, &mut workspace, &mut res)?;
    drop(workspace);
    drop(res);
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
    write_csv_path_in(frame, path, opts, &mut MemoryBudget::tracked())
}

pub fn write_csv_path_in(
    frame: &DataFrame,
    path: &std::path::Path,
    opts: &WriteCsvOptions<'_>,
    budget: &mut impl BudgetArg,
) -> std::result::Result<(), IoError> {
    let ar7 = budget.ar7_budget();
    let mut res = ar7.try_reserve(0, "CSV workspace")?;
    // AR7 §6.3: fund and allocate ALL fallible writer preparation (workspace
    // precisions/buffers AND the FILE_BUFFER_BYTES writer buffer) strictly
    // BEFORE calling `File::create(path)` so destinations remain untouched on
    // both cap refusal and OS allocator OOM.
    let mut workspace = CsvWorkspace::prepare(frame, opts, &mut res, false)?;
    let prepared_buf = PreparedFileBuffer::try_new(&mut res)?;
    let file =
        File::create(path).map_err(|error| IoError::io(error, Some(path.to_path_buf())))?;
    let mut writer = CsvFileWriter {
        file,
        buf: prepared_buf,
    };
    {
        let mut out = IoOutput {
            writer: &mut writer,
            path: Some(path),
        };
        write_csv_rows(frame, &mut out, opts, &mut workspace, &mut res)?;
    }
    writer
        .flush()
        .map_err(|error| IoError::io(error, Some(path.to_path_buf())))?;
    drop(writer);
    drop(workspace);
    drop(res);
    Ok(())
}

/// Serialize `frame` into an AR7 budget-backed [`HeldString`] whose storage
/// drops strictly before its [`MemoryHold`] refunds the ledger (AR7 §6.3).
pub fn frame_to_csv_string_funded(
    frame: &DataFrame,
    opts: &WriteCsvOptions<'_>,
    budget: &MemoryBudget,
) -> Result<HeldString> {
    validate_write_options(frame, opts)?;
    if !opts.sep.is_ascii() {
        return Err(VolasError::Value(
            "CSV string delimiter must be an ASCII byte".into(),
        ));
    }
    let selected = opts.columns.map_or(frame.width(), |cols| cols.len());
    let fields = selected + usize::from(opts.index);
    let minimum = frame
        .height()
        .checked_mul(fields)
        .ok_or_else(|| capacity_overflow("CSV bytes"))?;
    let mut res = budget.try_reserve(0, "CSV workspace")?;
    // Reserve the metadata floor before scanning datetime columns in `CsvWorkspace::prepare`.
    let mut output = try_alloc_exact_string(minimum, &mut res, "CSV bytes")?;
    let mut workspace = CsvWorkspace::prepare(frame, opts, &mut res, true)?;
    let result = {
        let mut writer = StringOutput { bytes: &mut output };
        write_csv_rows(frame, &mut writer, opts, &mut workspace, &mut res)
    };
    if let Err(err) = result {
        drop(workspace);
        drop(output);
        return Err(match err {
            IoError::Core(core) => core,
            IoError::Io { source, .. } => VolasError::Value(source.to_string()),
        });
    }
    let scratch_bytes = workspace.scratch_capacity_bytes();
    drop(workspace);
    res.shrink(scratch_bytes);
    let out_bytes = output.capacity() as u64;
    let out_res = match res.carve_retained(out_bytes, "CSV bytes") {
        Ok(carved) => carved,
        Err(err) => {
            drop(output);
            return Err(err);
        }
    };
    drop(res);
    HeldString::try_from_reservation(output, out_res)
}

// M26 compat: replaced by frame_to_csv_string_funded / try_format_funded in Step 10 Contract
/// Serialize `frame` into a budget-admitted CSV string whose charge is released when dropped.
pub fn frame_to_csv_string(
    frame: &DataFrame,
    opts: &WriteCsvOptions<'_>,
    budget: &mut volas_core::materialization::MemoryBudget,
) -> Result<volas_core::materialization::AdmittedString> {
    let ar7 = budget.ar7_mirror();
    let held = frame_to_csv_string_funded(frame, opts, &ar7)?;
    let mut scope = budget.scope();
    let mut sink = scope.sink("CSV bytes");
    let mut out = sink.string(held.len())?;
    out.try_push_str(held.as_str(), &mut sink)?;
    drop(sink);
    scope.commit();
    Ok(out)
}

const FILE_BUFFER_BYTES: usize = 8 * 1024;

struct PreparedFileBuffer {
    // Field order is load-bearing (AR7 §5.2): `buffer` drops strictly before `_hold`.
    buffer: Vec<u8>,
    _hold: MemoryHold,
}

impl PreparedFileBuffer {
    fn try_new(res: &mut MemoryReservation) -> Result<Self> {
        let buffer = try_alloc_exact_vec::<u8>(FILE_BUFFER_BYTES, res, "CSV writer buffer")?;
        let bytes = buffer.capacity() as u64;
        let hold = match res.carve_retained(bytes, "CSV writer buffer") {
            Ok(carved) => carved.into_hold()?,
            Err(err) => {
                drop(buffer);
                res.shrink(bytes);
                return Err(err);
            }
        };
        Ok(Self {
            buffer,
            _hold: hold,
        })
    }
}

struct CsvFileWriter {
    file: File,
    buf: PreparedFileBuffer,
}

impl Write for CsvFileWriter {
    fn write(&mut self, mut bytes: &[u8]) -> io::Result<usize> {
        let len = bytes.len();
        if len > FILE_BUFFER_BYTES - self.buf.buffer.len() {
            self.flush()?;
        }
        if len >= FILE_BUFFER_BYTES {
            self.file.write_all(bytes)?;
            bytes = &[];
        }
        self.buf.buffer.extend_from_slice(bytes);
        Ok(len)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.write_all(&self.buf.buffer)?;
        self.buf.buffer.clear();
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

    fn scratch_bytes(&self) -> u128 {
        let precisions = (self.selected as u128)
            .saturating_mul(std::mem::size_of::<FractionalSeconds>() as u128);
        let tokens = if self.datetime_index {
            index_datetime_token_bytes()
        } else {
            0
        };
        precisions
            .saturating_add(self.field_cap as u128)
            .saturating_add(self.rounded_cap as u128)
            .saturating_add(tokens)
    }
}

struct CsvWorkspace {
    precisions: Vec<FractionalSeconds>,
    field: String,
    rounded: String,
    index_format: Option<StrftimeFunded<'static>>,
}

impl CsvWorkspace {
    fn prepare(
        frame: &DataFrame,
        opts: &WriteCsvOptions<'_>,
        res: &mut MemoryReservation,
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
        let mut precisions =
            try_alloc_exact_vec::<FractionalSeconds>(plan.selected, res, "CSV column precisions")?;
        let field = try_alloc_exact_string(plan.field_cap, res, "CSV field formatting")?;
        let rounded = try_alloc_exact_string(plan.rounded_cap, res, "CSV float rounding")?;
        let index_format = if plan.datetime_index {
            Some(datetime::Strftime::new_funded(INDEX_DATETIME_FORMAT, res)?)
        } else {
            None
        };
        for k in 0..plan.selected {
            let precision = match frame.columns()[pos_at(k)].view() {
                ColumnView::Datetime(values, valid) => datetime_precision(
                    (0..values.len())
                        .filter(|&row| valid.is_valid(row))
                        .map(|row| values[row]),
                ),
                _ => FractionalSeconds::Seconds,
            };
            precisions.push(precision);
        }
        Ok(Self {
            precisions,
            field,
            rounded,
            index_format,
        })
    }

    /// Bytes currently held on the caller's `MemoryReservation` by this workspace
    /// (excluding `index_format`, which already owns its own carved `MemoryHold`).
    fn scratch_capacity_bytes(&self) -> u64 {
        let prec = (self.precisions.capacity() as u64)
            .saturating_mul(std::mem::size_of::<FractionalSeconds>() as u64);
        prec.saturating_add(self.field.capacity() as u64)
            .saturating_add(self.rounded.capacity() as u64)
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
        res: &mut MemoryReservation,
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
        _res: &mut MemoryReservation,
    ) -> std::result::Result<(), IoError> {
        self.writer
            .write_all(bytes)
            .map_err(|err| IoError::io(err, self.path.map(Path::to_path_buf)))
    }
}

struct StringOutput<'a> {
    bytes: &'a mut String,
}

impl CsvOutput for StringOutput<'_> {
    fn write_bytes(
        &mut self,
        bytes: &[u8],
        res: &mut MemoryReservation,
    ) -> std::result::Result<(), IoError> {
        let text = std::str::from_utf8(bytes)
            .map_err(|_| VolasError::Value("non-UTF-8 CSV output".into()))?;
        try_push_str_bounded(self.bytes, text, res, "CSV bytes")?;
        Ok(())
    }
}

fn write_csv_rows(
    frame: &DataFrame,
    writer: &mut impl CsvOutput,
    opts: &WriteCsvOptions<'_>,
    workspace: &mut CsvWorkspace,
    res: &mut MemoryReservation,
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
            res,
        )?;
    }

    for row in 0..frame.height() {
        let first_row = row == 0 && !opts.header;
        if opts.index {
            workspace.field.clear();
            let label = match frame.index().kind() {
                IndexKind::Range { .. } | IndexKind::IntRange(_) | IndexKind::Int64(_) => {
                    let value = frame.index().label_at(row).as_i64().unwrap();
                    fmt_into_funded(
                        &mut workspace.field,
                        res,
                        "CSV field formatting",
                        format_args!("{value}"),
                    )?;
                    Cow::Borrowed(workspace.field.as_str())
                }
                IndexKind::Datetime(values, tz) => {
                    workspace
                        .index_format
                        .as_ref()
                        .expect("prepared datetime index format")
                        .format_into_funded(values[row], tz, &mut workspace.field, res)?;
                    Cow::Borrowed(workspace.field.as_str())
                }
                IndexKind::Str(values) => Cow::Borrowed(values.get(row)),
            };
            write_row_field(writer, &label, opts.sep, field_count, 0, first_row, res)?;
        }
        for k in 0..selected_count {
            workspace.field.clear();
            let precision = workspace.precisions[k];
            let cell = cell_to_csv(
                &frame.columns()[pos_at(k)],
                row,
                opts.na_rep,
                opts.float_format,
                precision,
                &mut workspace.field,
                &mut workspace.rounded,
                res,
            )?;
            write_row_field(
                writer,
                &cell,
                opts.sep,
                field_count,
                k + usize::from(opts.index),
                first_row,
                res,
            )?;
        }
        writer.write_bytes(b"\n", res)?;
    }
    Ok(())
}

fn write_csv_row(
    writer: &mut impl CsvOutput,
    fields: impl Iterator<Item = impl AsRef<str>>,
    sep: u8,
    field_count: usize,
    first_row: bool,
    res: &mut MemoryReservation,
) -> std::result::Result<(), IoError> {
    for (position, field) in fields.enumerate() {
        write_row_field(
            writer,
            field.as_ref(),
            sep,
            field_count,
            position,
            first_row,
            res,
        )?;
    }
    writer.write_bytes(b"\n", res)
}

fn write_row_field(
    writer: &mut impl CsvOutput,
    field: &str,
    sep: u8,
    field_count: usize,
    position: usize,
    first_row: bool,
    res: &mut MemoryReservation,
) -> std::result::Result<(), IoError> {
    if position != 0 {
        writer.write_bytes(&[sep], res)?;
    }
    // A singleton empty field resembles a blank line. U+FEFF at byte zero
    // resembles a stream BOM.
    let force_quotes = (field_count == 1 && field.is_empty())
        || (first_row && position == 0 && field.starts_with('\u{feff}'));
    write_escaped_field(writer, field, sep, force_quotes, res)
}

fn write_escaped_field(
    writer: &mut impl CsvOutput,
    field: &str,
    sep: u8,
    force_quotes: bool,
    res: &mut MemoryReservation,
) -> std::result::Result<(), IoError> {
    let bytes = field.as_bytes();
    let needs_quotes = force_quotes
        || bytes
            .iter()
            .any(|&b| b == sep || b == b'"' || b == b'\n' || b == b'\r');
    if !needs_quotes {
        return writer.write_bytes(bytes, res);
    }
    writer.write_bytes(b"\"", res)?;
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'"' {
            writer.write_bytes(&bytes[start..=i], res)?;
            writer.write_bytes(b"\"", res)?;
            start = i + 1;
        }
    }
    writer.write_bytes(&bytes[start..], res)?;
    writer.write_bytes(b"\"", res)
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
    field: &'a mut String,
    rounded: &mut String,
    res: &mut MemoryReservation,
) -> Result<Cow<'a, str>> {
    if !col.is_valid(i) {
        return Ok(Cow::Borrowed(na_rep));
    }
    match col.view() {
        ColumnView::F64(v, _) if v[i].is_nan() => return Ok(Cow::Borrowed("NaN")),
        ColumnView::F64(v, _) => match ff {
            Some(ff) => {
                let mut ctx = FundedCtx {
                    res,
                    role: "CSV field formatting",
                };
                ff.write_formatted(v[i], field, rounded, &mut ctx)?;
            }
            None => fmt_into_funded(field, res, "CSV field formatting", format_args!("{:?}", v[i]))?,
        },
        ColumnView::F32(v, _) if v[i].is_nan() => return Ok(Cow::Borrowed("NaN")),
        ColumnView::F32(v, _) => match ff {
            Some(ff) => {
                let mut ctx = FundedCtx {
                    res,
                    role: "CSV field formatting",
                };
                ff.write_formatted(v[i] as f64, field, rounded, &mut ctx)?;
            }
            None => fmt_into_funded(field, res, "CSV field formatting", format_args!("{:?}", v[i]))?,
        },
        ColumnView::Bool(v, _) => return Ok(Cow::Borrowed(if v[i] { "True" } else { "False" })),
        ColumnView::I64(v, _) => {
            fmt_into_funded(field, res, "CSV field formatting", format_args!("{}", v[i]))?
        }
        ColumnView::I32(v, _) => {
            fmt_into_funded(field, res, "CSV field formatting", format_args!("{}", v[i]))?
        }
        ColumnView::Str(v, _) => return Ok(Cow::Borrowed(v.get(i))),
        ColumnView::Datetime(v, _) => {
            {
                let mut ctx = FundedCtx {
                    res,
                    role: "CSV field formatting",
                };
                let mut writer = CtxFmt {
                    out: field,
                    ctx: &mut ctx,
                    err: None,
                };
                if datetime::write_ns(&mut writer, v[i]).is_err() {
                    return Err(writer.err.unwrap_or_else(|| {
                        VolasError::Value("CSV datetime formatting failed".into())
                    }));
                }
            }
            let digits = datetime::FractionalSeconds::for_instant(v[i]) as usize * 3;
            let wanted = precision as usize * 3;
            if digits < wanted {
                if digits == 0 {
                    try_push_str_bounded(field, ".", res, "CSV field formatting")?;
                }
                for _ in 0..(wanted - digits) {
                    try_push_str_bounded(field, "0", res, "CSV field formatting")?;
                }
            }
        }
    }
    Ok(Cow::Borrowed(field.as_str()))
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

        let budget = MemoryBudget::with_cap_and_quantum(1100, 1);
        let preexisting = budget.try_reserve(800, "preexisting").unwrap();
        assert_eq!(budget.limit() - budget.report().reserved_bytes, 300);

        let csv = frame_to_csv_string_funded(&df, &opts, &budget).unwrap();
        assert!(
            csv.len() > 160 && csv.len() <= 200,
            "unexpected csv len {}",
            csv.len()
        );
        assert_eq!(
            budget.report().reserved_bytes,
            800 + csv.capacity() as u64,
            "frame_to_csv_string_funded must hold the returned CSV buffer capacity on the caller budget",
        );
        assert!(
            csv.capacity() <= 300,
            "CSV buffer capacity {} exceeded initial remaining budget 300",
            csv.capacity(),
        );
        let second = frame_to_csv_string_funded(&df, &opts, &budget);
        assert!(
            matches!(second, Err(VolasError::Memory(_))),
            "second CSV string must be refused once the first is held: {second:?}",
        );
        assert_eq!(
            budget.report().reserved_bytes,
            800 + csv.capacity() as u64,
            "refused second CSV string must leave reserved bytes unchanged",
        );
        drop(csv);
        assert_eq!(budget.report().reserved_bytes, 800);
        drop(preexisting);
        assert_eq!(budget.report().reserved_bytes, 0);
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
        let budget = MemoryBudget::tracked();

        let repeated = frame_to_csv_string_funded(
            &df,
            &WriteCsvOptions {
                index: false,
                columns: Some(&[0, 1, 0]),
                ..WriteCsvOptions::default()
            },
            &budget,
        )
        .unwrap();
        assert_eq!(repeated.as_str(), "a,b,a\n1,x,1\n2,y,2\n");
        drop(repeated);

        let with_index = frame_to_csv_string_funded(
            &df,
            &WriteCsvOptions {
                columns: Some(&[0, 0]),
                ..WriteCsvOptions::default()
            },
            &budget,
        )
        .unwrap();
        assert_eq!(with_index.as_str(), ",a,a\n0,1,1\n1,2,2\n");
        drop(with_index);

        let empty_err = frame_to_csv_string_funded(
            &df,
            &WriteCsvOptions {
                index: false,
                columns: Some(&[]),
                ..WriteCsvOptions::default()
            },
            &budget,
        )
        .unwrap_err();
        assert!(matches!(empty_err, VolasError::Value(_)), "{empty_err:?}");

        let oob_err = frame_to_csv_string_funded(
            &df,
            &WriteCsvOptions {
                columns: Some(&[2]),
                ..WriteCsvOptions::default()
            },
            &budget,
        )
        .unwrap_err();
        assert!(matches!(oob_err, VolasError::Index(_)), "{oob_err:?}");
        assert_eq!(budget.report().reserved_bytes, 0);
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
        let tight = MemoryBudget::with_cap_and_quantum(100, 1);
        let failure = frame_to_csv_string_funded(&frame, &options, &tight);
        assert!(matches!(failure, Err(VolasError::Memory(_))));
        assert_eq!(tight.report().reserved_bytes, 0);
        let exact = MemoryBudget::with_cap_and_quantum(128, 1);
        let output = frame_to_csv_string_funded(&frame, &options, &exact).unwrap();
        assert_eq!(output.as_str(), format!("{text}\n"));
        assert!(exact.report().reserved_bytes >= output.capacity() as u64);
        drop(output);
        assert_eq!(exact.report().reserved_bytes, 0);
    }
}
