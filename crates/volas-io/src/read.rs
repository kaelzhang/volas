//! Streaming CSV reader with per-column type inference.

use std::collections::HashSet;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use volas_core::datetime::EpochUnit;
use volas_core::{
    datetime, hashtable_bytes, reserve_row_storage, Column, DataFrame, FloatNaNMode, Index,
    MemoryBudget, Result, StrBuffer, StrBufferBuilder, Tz, VolasError, BUFFER_OWNER_BYTES,
};

use crate::inference::{infer_column_in_budget, input_validity, token_is_missing};
use crate::records::{vec_bytes, Live, Records};

/// Default text tokens treated as missing before type inference. Empty fields
/// are always missing, and floating-point NaN spellings are parsed as values.
pub const DEFAULT_NA_VALUES: &[&str] = &[
    "", "#N/A", "#N/A N/A", "#NA",
    "<NA>", "N/A", "NA", "NULL", "None", "n/a", "null",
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
/// The result has a zero-based positional index. The default
/// [`crate::WriteCsvOptions`] writes index labels as the first field of each row.
/// The reader infers that field as a data column like any other. To recover the
/// original index, reconstruct it from that column, parsing timestamp labels
/// when needed.
///
/// # Errors
///
/// Returns [`VolasError::Value`] if `opts.delimiter` is a reserved byte (`"`, `\r`, `\n`) or
/// the CSV is malformed, [`VolasError::Io`] on file read failure, or
/// [`VolasError::Memory`] if the file exceeds the host memory budget.
pub fn read_csv(path: impl AsRef<Path>, opts: &ReadCsvOptions) -> Result<DataFrame> {
    read_csv_table(path, opts)?.into_frame(&[], None)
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

/// A parsed CSV file before typing: its (deduplicated) header and every column's
/// raw text tokens. [`CsvTable::into_frame`] types it — declared date columns
/// from their own tokens, every other column by inference.
pub struct CsvTable {
    headers: Vec<String>,
    blank_headers: Vec<bool>,
    cells: Vec<StrBufferBuilder>,
    na: HashSet<String>,
    mode: FloatNaNMode,
    live: Live,
}

/// The column that supplies a CSV table's index labels.
pub enum CsvIndex<'a> {
    Name(&'a str),
    Position(usize),
}

impl CsvTable {
    /// The column names, in file order.
    pub fn names(&self) -> &[String] {
        &self.headers
    }

    /// Type the table into a frame: each `(name, parse)` in `dates` is a datetime
    /// column parsed from its tokens (an empty field or NA token is missing) before
    /// inference. An optional index selects a column as labels. A blank header
    /// gives the index no name.
    pub fn into_frame(
        self,
        dates: &[(String, DateParse)],
        index: Option<(&str, Tz)>,
    ) -> Result<DataFrame> {
        self.into_frame_with_index(dates, index.map(|(name, tz)| (CsvIndex::Name(name), tz)), None)
    }

    /// Type a table with a named or positional index and an optional parser for it.
    pub fn into_frame_with_index(
        mut self,
        dates: &[(String, DateParse)],
        index: Option<(CsvIndex<'_>, Tz)>,
        index_parse: Option<&DateParse>,
    ) -> Result<DataFrame> {
        let live = &mut self.live;
        for (name, _) in dates {
            if !self.headers.contains(name) {
                return Err(VolasError::ColumnNotFound(live.copy(name, "CSV date label")?));
            }
        }
        let index = match index {
            Some((CsvIndex::Name(name), tz)) => {
                let pos = match self.headers.iter().position(|header| header == name) {
                    Some(pos) => pos,
                    None => return Err(VolasError::ColumnNotFound(live.copy(name, "CSV index label")?)),
                };
                Some((pos, tz))
            }
            Some((CsvIndex::Position(pos), _)) if pos >= self.headers.len() => {
                return Err(VolasError::Index(format!("CSV index column position {pos} is out of bounds")));
            }
            Some((CsvIndex::Position(pos), tz)) => Some((pos, tz)),
            None => None,
        };
        let index_pos = index.as_ref().map(|(pos, _)| *pos);
        let mut columns = live.vec(self.headers.len(), "CSV typed columns")?;
        let builders_bytes = vec_bytes(&self.cells);
        for (pos, (name, builder)) in self.headers.iter().zip(self.cells).enumerate() {
            live.retain(2, 2 * BUFFER_OWNER_BYTES, "CSV string buffer owners")?;
            let raw_bytes = builder.capacity_bytes() + 2 * BUFFER_OWNER_BYTES;
            let cells = builder.finish();
            let date = index_parse.filter(|_| index_pos == Some(pos))
                .or_else(|| dates.iter().find(|(n, _)| n == name).map(|(_, parse)| parse));
            let column = match date {
                Some(parse) => {
                    let column = date_column(&cells, parse, &self.na, live)?;
                    drop(cells);
                    live.release(raw_bytes)?;
                    column
                }
                None if cells.is_empty() && index_pos == Some(pos) => {
                    drop(cells);
                    live.release(raw_bytes)?;
                    live.retain(1, BUFFER_OWNER_BYTES, "CSV empty index labels")?;
                    Column::i64(Vec::new())
                }
                None => infer_column_in_budget(cells, &self.na, self.mode, live, raw_bytes)?,
            };
            columns.push(column);
        }
        let vocabulary_bytes = na_bytes(&self.na);
        drop(self.na);
        live.release(builders_bytes + vocabulary_bytes)?;

        let index = if let Some((pos, tz)) = index {
            let header = self.headers.remove(pos);
            let labels = columns.remove(pos);
            let index_budget = live
                .budget
                .workspace("CSV index construction")
                .sub_budget(labels.len(), live.bytes)?;
            let mut index = Index::from_column_tz_in_budget(&labels, tz, &index_budget)?;
            if self.blank_headers.get(pos) == Some(&true) {
                live.release(header.capacity() as u128)?;
            } else {
                index = index.with_name(Some(header));
            }
            Some(index)
        } else {
            None
        };
        live.release(vec_bytes(&self.blank_headers))?;
        drop(self.blank_headers);

        // DataFrame::new takes the existing vectors and index; price the frame shell via volas-core.
        let width = self.headers.len();
        let name_bytes = self.headers.iter().map(String::len).fold(0usize, usize::saturating_add);
        live.check(width, volas_core::frame_shell_bytes(width, name_bytes), "CSV frame schema")?;
        DataFrame::new(self.headers, columns, index)
    }
}

/// A declared date column from its raw tokens (see [`CsvTable::into_frame`]).
fn date_column(cells: &StrBuffer, parse: &DateParse, na: &HashSet<String>, live: &mut Live) -> Result<Column> {
    let mut values = live.vec(cells.len(), "CSV datetime values")?;
    let is_missing = |cell: &str| token_is_missing(cell, na) || datetime::is_nat_text(cell);
    let valid = input_validity(
        cells.len(), cells.iter().any(is_missing), live, cells.iter().map(|cell| !is_missing(cell)),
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
    live.retain(1, BUFFER_OWNER_BYTES, "CSV datetime buffer owner")?;
    Column::datetime_with(values, valid)
}

/// Read a CSV file into a [`CsvTable`] (header + raw tokens), to be typed by
/// [`CsvTable::into_frame`].
pub fn read_csv_table(path: impl AsRef<Path>, opts: &ReadCsvOptions) -> Result<CsvTable> {
    read_csv_table_in(path, opts, MemoryBudget::host_default())
}

/// Read a CSV file into a [`CsvTable`] using the caller's [`MemoryBudget`].
pub fn read_csv_table_in(
    path: impl AsRef<Path>,
    opts: &ReadCsvOptions,
    budget: MemoryBudget,
) -> Result<CsvTable> {
    check_delimiter(opts.delimiter)?;
    let path = path.as_ref();
    let reader = File::open(path).map_err(|error| VolasError::io(&error, path))?;
    read_csv_table_at(reader, path, opts, budget)
}

/// Read CSV from a stream using the same budget for decoding and typing.
pub fn read_csv_table_from_reader(reader: impl std::io::Read, opts: &ReadCsvOptions, budget: MemoryBudget) -> Result<CsvTable> {
    check_delimiter(opts.delimiter)?;
    read_csv_table_at(reader, Path::new("<CSV stream>"), opts, budget)
}

pub(crate) fn check_delimiter(delimiter: u8) -> Result<()> {
    if is_csv_delimiter(delimiter) {
        return Ok(());
    }
    Err(VolasError::Value("CSV delimiter must be a byte other than a quote or a line break".into()))
}

fn na_lookup_bytes(capacity: usize) -> u128 {
    hashtable_bytes(capacity, size_of::<String>())
}

fn na_tokens(opts: &ReadCsvOptions, live: &mut Live) -> Result<HashSet<String>> {
    let defaults = if opts.keep_default_na { DEFAULT_NA_VALUES } else { &[] };
    let mut tokens = HashSet::new();
    let mut lookup_bytes = 0;
    for token in defaults.iter().copied().chain(opts.na_values.iter().map(String::as_str)) {
        if tokens.contains(token) {
            continue;
        }
        if tokens.len() == tokens.capacity() {
            let count = tokens.len() + 1;
            live.check(count, na_lookup_bytes(count), "CSV missing-value lookup")?;
            reserve_row_storage(1, "CSV missing-value lookup", |n| tokens.try_reserve(n))?;
            let new_bytes = na_lookup_bytes(tokens.capacity());
            live.bytes += new_bytes - lookup_bytes;
            lookup_bytes = new_bytes;
        }
        tokens.insert(live.copy(token, "CSV missing-value text")?);
    }
    Ok(tokens)
}

fn na_bytes(tokens: &HashSet<String>) -> u128 {
    na_lookup_bytes(tokens.capacity()) + tokens.iter().map(|token| token.capacity() as u128).sum::<u128>()
}

fn read_csv_table_at(
    reader: impl Read,
    path: &Path,
    opts: &ReadCsvOptions,
    budget: MemoryBudget,
) -> Result<CsvTable> {
    let mut live = Live { budget, bytes: 0 };
    let na = na_tokens(opts, &mut live)?;
    let mut records = Records::new(reader, path, opts.delimiter, &mut live)?;
    let context = if opts.has_header { "bad CSV header" } else { "bad CSV record" };
    let (headers, blank_headers, cells) = if let Some(first) = records.next(&mut live, context)? {
        let width = first.len();
        let (headers, blanks) = if opts.has_header {
            crate::records::column_names(&first, &mut live)?
        } else {
            (crate::records::positional_names(width, &mut live)?, Vec::new())
        };
        let mut cells = live.vec(width, "CSV raw columns")?;
        live.check(width, width as u128 * size_of::<i64>() as u128, "CSV initial string offsets")?;
        for _ in 0..width {
            let builder = StrBufferBuilder::try_with_capacities(0, 0)?;
            live.bytes += builder.capacity_bytes();
            cells.push(builder);
        }
        if !opts.has_header {
            append_record(&first, &mut cells, &mut live)?;
        }
        while let Some(record) = records.next(&mut live, "bad CSV record")? {
            append_record(&record, &mut cells, &mut live)?;
        }
        (headers, blanks, cells)
    } else {
        (Vec::new(), Vec::new(), Vec::new())
    };
    records.finish(&mut live)?;
    Ok(CsvTable { headers, blank_headers, cells, na, mode: opts.nan_to_na, live })
}

fn append_record(record: &crate::records::Record<'_>, cells: &mut [StrBufferBuilder], live: &mut Live) -> Result<()> {
    if record.len() != cells.len() {
        return Err(record.wrong_width(cells.len()));
    }
    for (builder, token) in cells.iter_mut().zip(record.iter()) {
        let before = builder.capacity_bytes();
        builder.try_push_in_budget(token, &live.budget, live.bytes)?;
        live.bytes += builder.capacity_bytes() - before;
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn build_na_set(opts: &ReadCsvOptions) -> HashSet<String> {
    na_tokens(opts, &mut Live { budget: MemoryBudget::host_default(), bytes: 0 }).unwrap()
}

#[cfg(test)]
pub(crate) fn infer_column(cells: StrBuffer, na: &HashSet<String>) -> Result<Column> {
    let raw_bytes = cells.storage_bytes() + 2 * BUFFER_OWNER_BYTES;
    let mut live = Live { budget: MemoryBudget::host_default(), bytes: raw_bytes + na_bytes(na) };
    infer_column_in_budget(cells, na, FloatNaNMode::Preserve, &mut live, raw_bytes)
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
            let opts = ReadCsvOptions { delimiter, ..Default::default() };
            assert!(matches!(read_csv_table(&path, &opts), Err(VolasError::Value(message))
                if message.contains("delimiter")));
            assert!(matches!(read_csv(&path, &opts), Err(VolasError::Value(message))
                if message.contains("delimiter")));
        }
    }

    fn default_na() -> HashSet<String> {
        build_na_set(&ReadCsvOptions::default())
    }

    fn infer(cells: &[&str]) -> Column {
        infer_column(cells.iter().copied().collect(), &default_na()).unwrap()
    }

    #[test]
    fn late_type_changes_keep_tokens_missing_and_signed_zero() {
        let c = infer(&["NA", "-000", " +007 ", "1.25", "-0", "null"]);
        let v = c.as_f64().unwrap();
        assert!(!c.is_valid(0) && !c.is_valid(5));
        assert_eq!((v[1].to_bits(), v[4].to_bits()), ((-0f64).to_bits(), (-0f64).to_bits()));
        assert_eq!((v[2], v[3]), (7., 1.25));
        for tokens in [
            vec![" 003 ", "-0", "NA", "1.25", " late text "],
            vec![" 9007199254740993 ", "NA", "1.25"],
            vec!["1.25", "NA", "9007199254740993"],
            vec!["NA", "TRUE", "false", " late text "],
            vec!["NA", "1", "true"],
        ] {
            let c = infer(&tokens);
            let ColumnView::Str(text, val) = c.view() else { panic!("expected text") };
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
                other => panic!("expected I64, got {other:?}"), // LCOV_EXCL_LINE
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
            other => panic!("expected F64, got {other:?}"), // LCOV_EXCL_LINE
        }
    }

    #[test]
    fn scientific_and_negative_are_f64() {
        match infer(&["-1.5", "1e3"]).view() {
            ColumnView::F64(v, _) => assert_eq!(v.to_vec(), vec![-1.5, 1000.0]),
            other => panic!("expected F64, got {other:?}"), // LCOV_EXCL_LINE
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
        assert!(col.is_valid(0) && !col.is_valid(1) && col.as_bool().unwrap() == [true, false, false]);
        let na: HashSet<String> = ["True".to_string()].into();
        let col = infer_column(["True", "False"].into_iter().collect(), &na).unwrap();
        assert!(!col.is_valid(0) && !col.as_bool().unwrap()[1]);
    }

    #[test]
    fn integers_float64_cannot_hold_stay_text() {
        assert!(matches!(infer(&["9223372036854775809"]).view(), ColumnView::Str(..)));
        assert!(matches!(infer(&["9007199254740993", "1.5"]).view(), ColumnView::Str(..)));
        assert!(infer(&["9007199254740992", "-007", "+0", "1.5", "18446744073709551616"])
            .equals(&Column::f64(vec![9007199254740992.0, -7.0, 0.0, 1.5, 18446744073709551616.0])));
        let na: HashSet<String> = HashSet::new();
        let with_nan = infer_column(["1", "nan"].into_iter().collect(), &na).unwrap();
        assert!(with_nan.equals_exact(&Column::f64(vec![1.0, f64::NAN])));
        assert_eq!(crate::inference::parse_float("-"), None);
        assert_eq!(crate::inference::parse_float("1e3"), Some(1000.0));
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
        assert_eq!(
            infer_column(StrBuffer::from_vec(Vec::new()), &default_na()).unwrap(),
            Column::str(Vec::new())
        );
    }

    #[test]
    fn na_disabled_keeps_tokens_as_str() {
        let na = build_na_set(&ReadCsvOptions {
            keep_default_na: false,
            ..Default::default()
        });
        match infer_column(["1", "NA"].into_iter().collect(), &na).unwrap().view() {
            ColumnView::Str(v, _) => assert_eq!(v.to_vec(), vec!["1".to_string(), "NA".to_string()]),
            other => panic!("expected Str, got {other:?}"), // LCOV_EXCL_LINE
        }
    }

    #[test]
    fn custom_na_value_upcasts() {
        let na = build_na_set(&ReadCsvOptions {
            na_values: vec!["MISSING".into()],
            ..Default::default()
        });
        match infer_column(["1", "MISSING"].into_iter().collect(), &na).unwrap().view() {
            ColumnView::I64(v, val) => {
                assert_eq!(v[0], 1);
                assert!(!val.is_valid(1));
            }
            other => panic!("expected I64, got {other:?}"), // LCOV_EXCL_LINE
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
        let table = read_csv_table(&path, &ReadCsvOptions::default()).unwrap();
        assert_eq!(table.names(), &["t", "e", "x"]);
        let dates = [
            ("t".to_string(), DateParse::Text(Tz::Naive)),
            ("e".to_string(), DateParse::Epoch(EpochUnit::Nanoseconds)),
        ];
        let df = table.into_frame(&dates, None).unwrap();
        let dates = df.column("t").unwrap();
        assert_eq!(dates.as_datetime().unwrap().len(), 2);
        assert_eq!(dates.null_count(), 2);
        assert_eq!(
            df.column("e").unwrap().as_datetime().unwrap(),
            &[1_704_067_200_000_000_001, 1_704_067_200_000_000_500]
        );
        let missing = [("nope".to_string(), DateParse::Text(Tz::Utc))];
        let err = read_csv_table(&path, &ReadCsvOptions::default()).unwrap().into_frame(&missing, None);
        assert!(matches!(err, Err(VolasError::ColumnNotFound(_))));
        let text = [("x".to_string(), DateParse::Text(Tz::Utc))];
        assert!(read_csv_table(&path, &ReadCsvOptions::default()).unwrap().into_frame(&text, None).is_err());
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
        assert!(read_csv(
            "/no/such/dir/volas_io_missing.csv",
            &ReadCsvOptions::default()
        )
        .is_err());
    }
}
