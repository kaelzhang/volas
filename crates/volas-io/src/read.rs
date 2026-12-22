//! Streaming CSV reader with per-column type inference.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use volas_core::budget::{
    capacity_overflow, try_alloc_exact_vec, HeldString, MemoryBudget, MemoryReservation,
    ReservationHashSet,
};
use volas_core::datetime::EpochUnit;
use volas_core::index::SharedIndex;
use volas_core::{
    datetime, Buffer, Column, DataFrame, FloatNaNMode, Index, Result, StrBuffer, Tz, Validity,
    VolasError,
};

use crate::error::IoError;
use crate::inference::{infer_column_in, input_validity, token_is_missing, NaVocabulary};
use crate::records::{
    column_names, copy_string, positional_names, try_extend_vec_bounded, try_push_vec_bounded,
    Record, Records,
};

/// Default text tokens treated as missing before type inference. Empty fields
/// are always missing, and floating-point NaN spellings are parsed as values.
pub const DEFAULT_NA_VALUES: &[&str] = &[
    "", "#N/A", "#N/A N/A", "#NA", "<NA>", "N/A", "NA", "NULL", "None", "n/a", "null",
];

/// Options controlling [`read_csv`].
pub struct ReadCsvOptions {
    /// Field delimiter (default `b','`). A quote or line break is invalid.
    pub delimiter: u8,
    /// Whether the first row is a header. When `false`, columns are named
    /// `"0".."n-1"` by position.
    pub has_header: bool,
    /// Custom missing markers matched against the decoded field, without trimming.
    /// They apply regardless of `keep_default_na`.
    pub na_values: Vec<String>,
    /// Include the built-in missing markers alongside `na_values` (default `true`).
    /// Empty fields, including quoted empty strings, are always missing.
    pub keep_default_na: bool,
    /// Whether parsed floating-point NaNs become missing.
    pub nan_to_na: FloatNaNMode,
}

/// Whether this byte can separate fields in a CSV file.
pub fn is_csv_delimiter(delimiter: u8) -> bool {
    !matches!(delimiter, b'"' | b'\r' | b'\n')
}

impl Default for ReadCsvOptions {
    fn default() -> Self {
        ReadCsvOptions {
            delimiter: b',',
            has_header: true,
            na_values: Vec::new(),
            keep_default_na: true,
            nan_to_na: FloatNaNMode::Preserve,
        }
    }
}

/// Read a CSV file into a [`DataFrame`], inferring each column's dtype
/// (`i64` -> `f64` -> `bool` -> `str`).
///
/// # Errors
///
/// Returns [`IoError::Core`] if `opts.delimiter` is a reserved byte (`"`, `\r`, `\n`),
/// the CSV is malformed, or the file exceeds the host memory budget; returns
/// [`IoError::Io`] on file read failure.
pub fn read_csv(
    path: impl AsRef<std::path::Path>,
    opts: &ReadCsvOptions,
) -> std::result::Result<DataFrame, IoError> {
    read_csv_path_in(
        path.as_ref(),
        opts,
        CsvReadSelection {
            dates: &[],
            index: None,
        },
        &mut MemoryBudget::tracked(),
    )
}

/// How a declared date column is read. Both modes recognize case-insensitive
/// `NaT` as missing independently of the default NA vocabulary.
#[derive(Debug, Clone, PartialEq)]
pub enum DateParse {
    /// Datetime text; a naive token is a wall clock in the zone, an offset-aware
    /// token is absolute.
    Text(Tz),
    /// A decimal epoch number in a validated [`EpochUnit`], read
    /// exactly from the token.
    Epoch(EpochUnit),
}

struct CsvTextColumn {
    offsets: Vec<i64>,
    data: Vec<u8>,
}

impl CsvTextColumn {
    fn new(res: &mut MemoryReservation) -> Result<Self> {
        let mut offsets = try_alloc_exact_vec::<i64>(1, res, "CSV initial string offsets")?;
        offsets.push(0);
        let data = try_alloc_exact_vec::<u8>(0, res, "CSV string bytes")?;
        Ok(Self { offsets, data })
    }

    fn try_push(&mut self, token: &str, res: &mut MemoryReservation) -> Result<()> {
        if !token.is_empty() {
            try_extend_vec_bounded(&mut self.data, token.as_bytes(), res, "CSV string bytes")?;
        }
        let offset = i64::try_from(self.data.len())
            .map_err(|_| capacity_overflow("CSV string offsets"))?;
        try_push_vec_bounded(&mut self.offsets, offset, res, "CSV string offsets")
    }

    fn finish(self, res: &mut MemoryReservation) -> Result<StrBuffer> {
        let off_bytes = (self.offsets.capacity() as u128)
            .saturating_mul(std::mem::size_of::<i64>() as u128)
            .min(u64::MAX as u128) as u64;
        let data_bytes = (self.data.capacity() as u128).min(u64::MAX as u128) as u64;
        let off_res = match res.carve_retained(off_bytes, "CSV string offsets") {
            Ok(c) => c,
            Err(err) => {
                drop(self);
                return Err(err);
            }
        };
        let data_res = match res.carve_retained(data_bytes, "CSV string bytes") {
            Ok(c) => c,
            Err(err) => {
                drop(self);
                drop(off_res);
                return Err(err);
            }
        };
        StrBuffer::try_from_vecs_with_reservations(self.offsets, off_res, self.data, data_res)
    }
}

/// A parsed CSV file before typing: its (deduplicated) header and every column's
/// raw text tokens.
struct CsvTable {
    // Field order is load-bearing (AR7 §5.2): all owned buffers drop strictly before `res`.
    headers: Vec<String>,
    blank_headers: Vec<bool>,
    cells: Vec<CsvTextColumn>,
    na: NaVocabulary,
    res: MemoryReservation,
    mode: FloatNaNMode,
    height: usize,
}

/// How the CSV field supplying the index is selected.
pub enum CsvIndexSelector<'a> {
    Name(&'a str),
    Position(isize),
}

pub struct CsvIndexOptions<'a> {
    pub selector: CsvIndexSelector<'a>,
    pub tz: Tz,
    pub parse: Option<DateParse>,
}

pub struct CsvReadSelection<'a> {
    pub dates: &'a [(String, DateParse)],
    pub index: Option<CsvIndexOptions<'a>>,
}

impl CsvTable {
    fn into_frame(
        self,
        selection: CsvReadSelection<'_>,
        budget: &MemoryBudget,
    ) -> Result<DataFrame> {
        // Declare `res` first so every owned local drops strictly before `res` refunds on unwind/error.
        let mut res = self.res;
        let headers = self.headers;
        let blank_headers = self.blank_headers;
        let cells = self.cells;
        let na = self.na;
        let mode = self.mode;
        let height = self.height;

        for (name, _) in selection.dates {
            if !headers.iter().any(|h| h.as_str() == name.as_str()) {
                let copy = copy_string(name, &mut res, "CSV date label")?;
                return Err(VolasError::ColumnNotFound(copy));
            }
        }
        let index = selection
            .index
            .map(|options| {
                let width = headers.len();
                let pos = match options.selector {
                    CsvIndexSelector::Name(name) => {
                        match headers.iter().position(|h| h.as_str() == name) {
                            Some(pos) => pos,
                            None => {
                                let copy = copy_string(name, &mut res, "CSV index label")?;
                                return Err(VolasError::ColumnNotFound(copy));
                            }
                        }
                    }
                    CsvIndexSelector::Position(position) => {
                        let normalized = if position < 0 {
                            width.checked_add_signed(position)
                        } else {
                            usize::try_from(position).ok()
                        };
                        normalized.filter(|&pos| pos < width).ok_or_else(|| {
                            VolasError::Index(format!(
                                "CSV index column position {position} is out of bounds"
                            ))
                        })?
                    }
                };
                Ok((pos, options.tz, options.parse))
            })
            .transpose()?;
        let index_pos = index.as_ref().map(|(pos, _, _)| *pos);

        let mut columns =
            try_alloc_exact_vec::<Column>(headers.len(), &mut res, "CSV typed columns")?;
        let cells_dir_bytes = (cells.capacity() as u64)
            .saturating_mul(std::mem::size_of::<CsvTextColumn>() as u64);
        for (pos, (header, builder)) in headers.iter().zip(cells).enumerate() {
            let raw_cells = builder.finish(&mut res)?;
            let date = index
                .as_ref()
                .filter(|(idx, _, _)| *idx == pos)
                .and_then(|(_, _, parse)| parse.as_ref())
                .or_else(|| {
                    selection
                        .dates
                        .iter()
                        .find(|(n, _)| n.as_str() == header.as_str())
                        .map(|(_, parse)| parse)
                });
            let column = match date {
                Some(parse) => {
                    let column = date_column(&raw_cells, parse, &na, &mut res)?;
                    drop(raw_cells);
                    column
                }
                None if raw_cells.is_empty() && index_pos == Some(pos) => {
                    drop(raw_cells);
                    Column::from_i64_buffer(Buffer::empty(), Validity::dense())?
                }
                None => infer_column_in(raw_cells, &na, mode, &mut res)?,
            };
            columns.push(column);
        }
        // `cells` outer Vec buffer has been dropped by the iterator above.
        res.shrink(cells_dir_bytes);
        drop(na);

        let blanks_bytes = (blank_headers.capacity() as u64)
            .saturating_mul(std::mem::size_of::<bool>() as u64);
        let (index_spec, remaining_names, remaining_cols) = if let Some((pos, tz, _)) = index {
            let keep_name = blank_headers.get(pos) != Some(&true);
            drop(blank_headers);
            res.shrink(blanks_bytes);

            let keep_count = headers.len().saturating_sub(1);
            let old_headers_dir = (headers.capacity() as u64)
                .saturating_mul(std::mem::size_of::<String>() as u64);
            let old_cols_dir = (columns.capacity() as u64)
                .saturating_mul(std::mem::size_of::<Column>() as u64);
            let mut out_names =
                try_alloc_exact_vec::<String>(keep_count, &mut res, "CSV header names")?;
            let mut out_cols =
                try_alloc_exact_vec::<Column>(keep_count, &mut res, "CSV typed columns")?;
            let mut labels_col = None;
            let mut index_header = None;
            for (i, (header, col)) in headers.into_iter().zip(columns).enumerate() {
                if i == pos {
                    index_header = Some(header);
                    labels_col = Some(col);
                } else {
                    out_names.push(header);
                    out_cols.push(col);
                }
            }
            res.shrink(old_headers_dir.saturating_add(old_cols_dir));

            let labels = labels_col.expect("validated index position exists");
            // AR7 §6.3: transfer header string into `HeldString` -> `Index::with_held_name`
            // with zero extra copy and zero double charge.
            let held_name = match index_header {
                Some(header) if keep_name => {
                    let cap = header.capacity() as u64;
                    let carved = match res.carve_retained(cap, "CSV index name") {
                        Ok(c) => c,
                        Err(err) => {
                            drop(header);
                            res.shrink(cap);
                            return Err(err);
                        }
                    };
                    Some(HeldString::try_from_reservation(header, carved)?)
                }
                Some(header) => {
                    let cap = header.capacity() as u64;
                    drop(header);
                    res.shrink(cap);
                    None
                }
                None => None,
            };
            (Some((labels, tz, held_name)), out_names, out_cols)
        } else {
            drop(blank_headers);
            res.shrink(blanks_bytes);
            (None, headers, columns)
        };

        let built_index = if let Some((labels, tz, held_name)) = index_spec {
            let built = Index::from_column_tz_funded(&labels, tz, budget)?;
            drop(labels);
            match held_name {
                Some(name) => built.with_held_name(Some(name))?,
                None => built,
            }
        } else {
            Index::positional(height)?
        };

        let shared_index = SharedIndex::try_new_funded(built_index)?;
        let cols_bytes = (remaining_cols.capacity() as u64)
            .saturating_mul(std::mem::size_of::<Column>() as u64);
        let cols_hold = match res.carve_retained(cols_bytes, "CSV typed columns") {
            Ok(carved) => carved.into_hold()?,
            Err(err) => {
                drop(remaining_cols);
                return Err(err);
            }
        };
        let frame = DataFrame::try_from_funded_parts(
            remaining_names,
            remaining_cols,
            cols_hold,
            shared_index,
            Some(height),
            &mut res,
            budget,
        )?;
        drop(res);
        Ok(frame)
    }
}

/// A declared date column from its raw tokens (see [`CsvTable::into_frame`]).
fn date_column(
    cells: &StrBuffer,
    parse: &DateParse,
    na: &NaVocabulary,
    res: &mut MemoryReservation,
) -> Result<Column> {
    let mut values = try_alloc_exact_vec::<i64>(cells.len(), res, "CSV datetime values")?;
    let is_missing = |cell: &str| token_is_missing(cell, na) || datetime::is_nat_text(cell);
    let valid = input_validity(
        cells.len(),
        cells.iter().any(is_missing),
        res,
        cells.iter().map(|cell| !is_missing(cell)),
    )?;
    for cell in cells.iter() {
        let ns = if is_missing(cell) {
            0
        } else {
            let t = cell.trim();
            match parse {
                DateParse::Text(tz) => datetime::parse_cell_ns_in_tz(t, tz)?,
                DateParse::Epoch(unit) => datetime::epoch_text_to_ns(t, *unit)?,
            }
        };
        values.push(ns);
    }
    let bytes = (values.capacity() as u128)
        .saturating_mul(std::mem::size_of::<i64>() as u128)
        .min(u64::MAX as u128) as u64;
    let carved = match res.carve_retained(bytes, "CSV datetime values") {
        Ok(c) => c,
        Err(err) => {
            drop(values);
            res.shrink(bytes);
            return Err(err);
        }
    };
    let buf = Buffer::try_from_vec_with_reservation(values, carved)?;
    Column::from_datetime_buffer(buf, valid)
}

/// Decode and type a CSV file on the caller's budget.
pub fn read_csv_path_in(
    path: &std::path::Path,
    opts: &ReadCsvOptions,
    selection: CsvReadSelection<'_>,
    budget: &mut MemoryBudget,
) -> std::result::Result<DataFrame, IoError> {
    check_delimiter(opts.delimiter)?;
    let reader = File::open(path).map_err(|error| IoError::io(error, Some(path.to_path_buf())))?;
    read_csv_at(reader, Some(path), opts, selection, budget)
}

/// Decode and type CSV directly from a reader on the caller's budget.
pub fn read_csv_reader_in(
    reader: impl std::io::Read,
    opts: &ReadCsvOptions,
    selection: CsvReadSelection<'_>,
    budget: &mut MemoryBudget,
) -> std::result::Result<DataFrame, IoError> {
    check_delimiter(opts.delimiter)?;
    read_csv_at(reader, None, opts, selection, budget)
}

fn read_csv_at(
    reader: impl Read,
    path: Option<&Path>,
    opts: &ReadCsvOptions,
    selection: CsvReadSelection<'_>,
    budget: &MemoryBudget,
) -> std::result::Result<DataFrame, IoError> {
    let table = read_table(reader, path, opts, budget)?;
    let frame = table.into_frame(selection, budget)?;
    Ok(frame)
}

pub(crate) fn check_delimiter(delimiter: u8) -> Result<()> {
    if is_csv_delimiter(delimiter) {
        return Ok(());
    }
    Err(VolasError::Value(
        "CSV delimiter must be a byte other than a quote or a line break".into(),
    ))
}

fn na_tokens(
    opts: &ReadCsvOptions,
    res: &mut MemoryReservation,
    budget: &MemoryBudget,
) -> Result<NaVocabulary> {
    let defaults = if opts.keep_default_na {
        DEFAULT_NA_VALUES
    } else {
        &[]
    };
    let mut tokens =
        ReservationHashSet::<String>::try_with_capacity(0, budget, "CSV missing-value lookup")?;
    let mut string_bytes = 0u64;
    for token in defaults
        .iter()
        .copied()
        .chain(opts.na_values.iter().map(String::as_str))
    {
        if tokens.contains(token) {
            continue;
        }
        let copied = copy_string(token, res, "CSV missing-value text")?;
        let cap = copied.capacity() as u64;
        if let Err(err) = tokens.try_insert(copied) {
            res.shrink(cap);
            return Err(err);
        }
        string_bytes = string_bytes.saturating_add(cap);
    }
    let strings_hold = match res.carve_retained(string_bytes, "CSV missing-value text") {
        Ok(carved) => carved.into_hold()?,
        Err(err) => {
            drop(tokens);
            res.shrink(string_bytes);
            return Err(err);
        }
    };
    Ok(NaVocabulary::new(tokens, strings_hold))
}

fn read_table(
    reader: impl Read,
    path: Option<&Path>,
    opts: &ReadCsvOptions,
    budget: &MemoryBudget,
) -> std::result::Result<CsvTable, IoError> {
    // Declare `res` first so `records`, `headers`, `blanks`, `cells` drop strictly before `res`.
    let mut res = budget.try_reserve(0, "CSV table")?;
    let na = na_tokens(opts, &mut res, budget)?;
    let mut records = Records::new(reader, path, opts.delimiter, &mut res)?;
    let mut height = 0usize;
    let context = if opts.has_header {
        "bad CSV header"
    } else {
        "bad CSV record"
    };
    let first = records.next(context, &mut res)?;
    let (headers, blank_headers, cells) = if let Some(first) = first {
        let width = first.len();
        let (headers, blanks) = if opts.has_header {
            column_names(&first, &mut res, budget)?
        } else {
            (
                positional_names(width, &mut res)?,
                try_alloc_exact_vec::<bool>(0, &mut res, "CSV blank headers")?,
            )
        };
        let mut cells = try_alloc_exact_vec::<CsvTextColumn>(width, &mut res, "CSV raw columns")?;
        for _ in 0..width {
            let col = CsvTextColumn::new(&mut res)?;
            cells.push(col);
        }
        if !opts.has_header {
            append_record(&first, cells.as_mut_slice(), &mut res, &mut height)?;
        }
        while let Some(record) = records.next("bad CSV record", &mut res)? {
            append_record(&record, cells.as_mut_slice(), &mut res, &mut height)?;
        }
        (headers, blanks, cells)
    } else {
        (
            try_alloc_exact_vec::<String>(0, &mut res, "CSV header names")?,
            try_alloc_exact_vec::<bool>(0, &mut res, "CSV blank headers")?,
            try_alloc_exact_vec::<CsvTextColumn>(0, &mut res, "CSV raw columns")?,
        )
    };
    records.release(&mut res);
    Ok(CsvTable {
        headers,
        blank_headers,
        cells,
        na,
        res,
        mode: opts.nan_to_na,
        height,
    })
}

fn append_record(
    record: &Record<'_>,
    cells: &mut [CsvTextColumn],
    res: &mut MemoryReservation,
    height: &mut usize,
) -> Result<()> {
    if record.len() != cells.len() {
        return Err(record.wrong_width(cells.len()));
    }
    *height = height
        .checked_add(1)
        .ok_or_else(|| capacity_overflow("CSV row count"))?;
    volas_core::admit_rows(*height)?;
    for (builder, token) in cells.iter_mut().zip(record.iter()) {
        builder.try_push(token, res)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use volas_core::ColumnView;

    #[test]
    fn both_csv_readers_reject_quote_and_line_break_delimiters() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
        for delimiter in [b'"', b'\r', b'\n'] {
            let opts = ReadCsvOptions {
                delimiter,
                ..Default::default()
            };
            let selection = CsvReadSelection {
                dates: &[],
                index: None,
            };
            assert!(matches!(
                read_csv_reader_in(&b""[..], &opts, selection, &mut MemoryBudget::tracked()),
                Err(IoError::Core(VolasError::Value(message))) if message.contains("delimiter")
            ));
            assert!(matches!(
                read_csv(&path, &opts),
                Err(IoError::Core(VolasError::Value(message))) if message.contains("delimiter")
            ));
        }
    }

    fn infer_with(cells: &[&str], opts: &ReadCsvOptions) -> Column {
        let mut csv = String::from("v\n");
        for &cell in cells {
            if cell.is_empty()
                || cell.contains(',')
                || cell.contains('"')
                || cell.contains('\n')
                || cell.contains('\r')
            {
                csv.push('"');
                for ch in cell.chars() {
                    if ch == '"' {
                        csv.push_str("\"\"");
                    } else {
                        csv.push(ch);
                    }
                }
                csv.push('"');
            } else {
                csv.push_str(cell);
            }
            csv.push('\n');
        }
        let df = read_csv_reader_in(
            csv.as_bytes(),
            opts,
            CsvReadSelection {
                dates: &[],
                index: None,
            },
            &mut MemoryBudget::tracked(),
        )
        .unwrap();
        df.column("v").unwrap().clone()
    }

    fn infer(cells: &[&str]) -> Column {
        infer_with(cells, &ReadCsvOptions::default())
    }

    #[test]
    fn late_type_changes_keep_tokens_missing_and_signed_zero() {
        let c = infer(&["NA", "-000", " +007 ", "1.25", "-0", "null"]);
        let v = c.as_f64().unwrap();
        assert!(!c.is_valid(0) && !c.is_valid(5));
        assert_eq!(
            (v[1].to_bits(), v[4].to_bits()),
            ((-0f64).to_bits(), (-0f64).to_bits())
        );
        assert_eq!((v[2], v[3]), (7., 1.25));
        for tokens in [
            vec![" 003 ", "-0", "NA", "1.25", " late text "],
            vec![" 9007199254740993 ", "NA", "1.25"],
            vec!["1.25", "NA", "9007199254740993"],
            vec!["NA", "TRUE", "false", " late text "],
            vec!["NA", "1", "true"],
        ] {
            let c = infer(&tokens);
            let ColumnView::Str(text, val) = c.view() else {
                panic!("expected text");
            };
            for (i, token) in tokens.iter().enumerate() {
                if *token == "NA" {
                    assert!(!val.is_valid(i));
                    assert_eq!(text.get(i), "");
                } else {
                    assert!(val.is_valid(i));
                    assert_eq!(text.get(i), *token);
                }
            }
        }
        let b = infer(&["NA", "false", "NA", "TRUE"]);
        assert_eq!(b.as_bool().unwrap(), &[false, false, false, true]);
        assert!(!b.is_valid(0) && !b.is_valid(2));
        assert_eq!(infer(&["-0", "+000"]).as_i64().unwrap(), &[0, 0]);
        let c = infer(&["NA", "-9223372036854775808", "1.25"]);
        assert_eq!(c.as_f64().unwrap()[1], i64::MIN as f64);
    }

    #[test]
    fn infers_i64() {
        assert_eq!(infer(&["1", "2", "3"]), Column::i64(vec![1, 2, 3]));
    }

    #[test]
    fn blank_or_na_keeps_int_with_validity() {
        for cells in [&["1", "", "3"][..], &["1", "NA", "null"][..]] {
            match infer(cells).view() {
                ColumnView::I64(v, val) => {
                    assert_eq!(v[0], 1);
                    assert!(!val.is_valid(1));
                }
                other => panic!("expected I64, got {other:?}"),
            }
        }
    }

    #[test]
    fn str_column_na_tokens_are_missing() {
        let c = infer(&["x", "", "z", "NA"]);
        assert!(matches!(c.view(), ColumnView::Str(..)));
        assert!(c.is_valid(0) && !c.is_valid(1) && c.is_valid(2) && !c.is_valid(3));
    }

    #[test]
    fn all_na_column_is_f64_with_no_valid_values() {
        match infer(&["NA", "null", ""]).view() {
            ColumnView::F64(v, validity) => assert!(v.len() == 3 && validity.null_count() == 3),
            other => panic!("expected F64, got {other:?}"),
        }
    }

    #[test]
    fn scientific_and_negative_are_f64() {
        match infer(&["-1.5", "1e3"]).view() {
            ColumnView::F64(v, _) => assert_eq!(v.to_vec(), vec![-1.5, 1000.0]),
            other => panic!("expected F64, got {other:?}"),
        }
    }

    #[test]
    fn infers_bool_any_case() {
        assert_eq!(
            infer(&["True", "false", "TRUE"]),
            Column::bool(vec![true, false, true])
        );
    }

    #[test]
    fn bool_inference_honors_na_tokens() {
        let col = infer(&["true", "", "FALSE"]);
        assert_eq!(col.dtype(), volas_core::DType::Bool);
        assert!(
            col.is_valid(0) && !col.is_valid(1) && col.as_bool().unwrap() == [true, false, false]
        );
        let col = infer_with(
            &["True", "False"],
            &ReadCsvOptions {
                keep_default_na: false,
                na_values: vec!["True".to_string()],
                ..Default::default()
            },
        );
        assert!(!col.is_valid(0) && !col.as_bool().unwrap()[1]);
    }

    #[test]
    fn integers_float64_cannot_hold_stay_text() {
        assert!(matches!(
            infer(&["9223372036854775809"]).view(),
            ColumnView::Str(..)
        ));
        assert!(matches!(
            infer(&["9007199254740993", "1.5"]).view(),
            ColumnView::Str(..)
        ));
        assert!(infer(&[
            "9007199254740992",
            "-007",
            "+0",
            "1.5",
            "18446744073709551616"
        ])
        .equals(&Column::f64(vec![
            9007199254740992.0,
            -7.0,
            0.0,
            1.5,
            18446744073709551616.0
        ])));
        let with_nan = infer_with(
            &["1", "nan"],
            &ReadCsvOptions {
                keep_default_na: false,
                ..Default::default()
            },
        );
        assert!(with_nan.equals_exact(&Column::f64(vec![1.0, f64::NAN])));
        let dash = read_csv_reader_in(
            &b"v\n-\n"[..],
            &ReadCsvOptions::default(),
            CsvReadSelection {
                dates: &[],
                index: None,
            },
            &mut MemoryBudget::tracked(),
        )
        .unwrap();
        assert_eq!(dash.column("v").unwrap(), &Column::str(vec!["-".into()]));
        let sci = read_csv_reader_in(
            &b"v\n1e3\n"[..],
            &ReadCsvOptions::default(),
            CsvReadSelection {
                dates: &[],
                index: None,
            },
            &mut MemoryBudget::tracked(),
        )
        .unwrap();
        assert_eq!(sci.column("v").unwrap(), &Column::f64(vec![1000.0]));
    }

    #[test]
    fn non_numeric_is_str() {
        assert_eq!(
            infer(&["a", "b"]),
            Column::str(vec!["a".into(), "b".into()])
        );
    }

    #[test]
    fn empty_column_is_str() {
        assert_eq!(infer(&[]), Column::str(Vec::new()));
    }

    #[test]
    fn na_disabled_keeps_tokens_as_str() {
        match infer_with(
            &["1", "NA"],
            &ReadCsvOptions {
                keep_default_na: false,
                ..Default::default()
            },
        )
        .view()
        {
            ColumnView::Str(v, _) => {
                assert_eq!(v.to_vec(), vec!["1".to_string(), "NA".to_string()])
            }
            other => panic!("expected Str, got {other:?}"),
        }
    }

    #[test]
    fn custom_na_value_upcasts() {
        match infer_with(
            &["1", "MISSING"],
            &ReadCsvOptions {
                na_values: vec!["MISSING".into()],
                ..Default::default()
            },
        )
        .view()
        {
            ColumnView::I64(v, val) => {
                assert_eq!(v[0], 1);
                assert!(!val.is_valid(1));
            }
            other => panic!("expected I64, got {other:?}"),
        }
    }

    #[test]
    fn reads_csv_file_with_mixed_dtypes() {
        let path = std::env::temp_dir().join("volas_io_read_csv_mixed.csv");
        {
            let mut f = std::fs::File::create(&path).unwrap();
            writeln!(f, "a,b,c").unwrap();
            writeln!(f, "1,1.5,x").unwrap();
            writeln!(f, "2,,y").unwrap();
        }
        let df = read_csv(path.to_str().unwrap(), &ReadCsvOptions::default()).unwrap();
        assert_eq!((df.height(), df.width()), (2, 3));
        assert_eq!(df.column("a").unwrap().as_i64().unwrap(), &[1, 2]);
        let b = df.column("b").unwrap();
        assert_eq!(b.as_f64().unwrap()[0], 1.5);
        assert!(!b.is_valid(1));
        let c = df.column("c").unwrap();
        assert_eq!((c.str_at(0).unwrap(), c.str_at(1).unwrap()), ("x", "y"));
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn declared_date_columns_parse_from_their_tokens() {
        let path = std::env::temp_dir().join("volas_io_declared_dates.csv");
        {
            let mut f = std::fs::File::create(&path).unwrap();
            writeln!(f, "t,e,x").unwrap();
            writeln!(f, "NA,1704067200000000001,1").unwrap();
            writeln!(f, ",1704067200000000500.0,2").unwrap();
        }
        let dates = [
            ("t".to_string(), DateParse::Text(Tz::Naive)),
            ("e".to_string(), DateParse::Epoch(EpochUnit::Nanoseconds)),
        ];
        let read = |dates: &[(String, DateParse)]| {
            read_csv_path_in(
                &path,
                &ReadCsvOptions::default(),
                CsvReadSelection { dates, index: None },
                &mut MemoryBudget::tracked(),
            )
        };
        let df = read(&dates[..]).unwrap();
        assert_eq!(df.names(), &["t", "e", "x"]);
        let dates = df.column("t").unwrap();
        assert_eq!(dates.as_datetime().unwrap().len(), 2);
        assert_eq!(dates.null_count(), 2);
        assert_eq!(
            df.column("e").unwrap().as_datetime().unwrap(),
            &[1_704_067_200_000_000_001, 1_704_067_200_000_000_500]
        );
        let missing = [("nope".to_string(), DateParse::Text(Tz::Utc))];
        let err = read(&missing[..]);
        assert!(matches!(
            err,
            Err(IoError::Core(VolasError::ColumnNotFound(_)))
        ));
        let text = [("x".to_string(), DateParse::Text(Tz::Utc))];
        assert!(read(&text[..]).is_err());
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn reads_headerless_and_tab_delimited() {
        let path = std::env::temp_dir().join("volas_io_read_csv_headerless.tsv");
        {
            let mut f = std::fs::File::create(&path).unwrap();
            writeln!(f, "1\t2\t3").unwrap();
            writeln!(f, "4\t5\t6").unwrap();
        }
        let opts = ReadCsvOptions {
            delimiter: b'\t',
            has_header: false,
            ..Default::default()
        };
        let df = read_csv(path.to_str().unwrap(), &opts).unwrap();
        assert_eq!((df.height(), df.width()), (2, 3));
        assert_eq!(
            df.names(),
            &["0".to_string(), "1".to_string(), "2".to_string()]
        );
        assert_eq!(df.column("0").unwrap().as_i64().unwrap(), &[1, 4]);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn missing_path_errors() {
        assert!(matches!(
            read_csv(
                "/no/such/dir/volas_io_missing.csv",
                &ReadCsvOptions::default()
            ),
            Err(IoError::Io { path: Some(_), .. })
        ));
    }
}
