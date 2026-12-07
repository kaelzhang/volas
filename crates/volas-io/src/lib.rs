//! Streaming CSV reader with per-column type inference.

mod records;

use std::collections::{HashMap, HashSet};
use std::fmt::Write;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use volas_core::numeric::i64_to_f64_exact;
use volas_core::{
    datetime, Column, ColumnView, DataFrame, Index, MemoryBudget, Result, StrBuffer,
    StrBufferBuilder, Tz, Validity, VolasError,
};

use records::{map_bytes, na_bytes, na_tokens, set_bytes, vec_bytes, Live, Records};

// Each shared Buffer wraps its Vec allocation with ownership and tail metadata.
const BUFFER_OWNER: u128 = (6 * size_of::<usize>()) as u128;
// The nullable layout holds a shared bitmap in addition to its word buffer.
const VALIDITY_OWNER: u128 = (16 * size_of::<usize>()) as u128;

/// pandas's default missing-value tokens (`STR_NA_VALUES`). A numeric column
/// with any of these (trimmed) entries upcasts to `f64` with `NaN`, exactly as
/// `pandas.read_csv` does.
pub const DEFAULT_NA_VALUES: &[&str] = &[
    "", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN",
    "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null",
];

/// Options controlling [`read_csv`].
pub struct ReadCsvOptions {
    /// Field delimiter (default `b','`). A quote or line break is invalid.
    pub delimiter: u8,
    /// Whether the first row is a header. When `false`, columns are named
    /// `"0".."n-1"` by position.
    pub has_header: bool,
    /// Additional strings to treat as missing (beyond [`DEFAULT_NA_VALUES`]).
    pub na_values: Vec<String>,
    /// Whether [`DEFAULT_NA_VALUES`] are recognized at all.
    pub keep_default_na: bool,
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
        }
    }
}

/// Read a CSV file into a [`DataFrame`], inferring each column's dtype
/// (`i64` -> `f64` -> `bool` -> `str`).
pub fn read_csv(path: impl AsRef<Path>, opts: &ReadCsvOptions) -> Result<DataFrame> {
    read_csv_table(path, opts)?.into_frame(&[], None)
}

/// How a column declared as dates is read from its text tokens.
#[derive(Debug, Clone, PartialEq)]
pub enum DateParse {
    /// Datetime text; a naive token is a wall clock in the zone, an offset-aware
    /// token is absolute.
    Text(Tz),
    /// A decimal epoch number in the unit (`"s"` / `"ms"` / `"us"` / `"ns"`), read
    /// exactly from the token.
    Epoch(String),
}

/// A parsed CSV file before typing: its (deduplicated) header and every column's
/// raw text tokens. [`CsvTable::into_frame`] types it — declared date columns
/// from their own tokens, every other column by inference.
pub struct CsvTable {
    headers: Vec<String>,
    blank_headers: Vec<bool>,
    cells: Vec<StrBufferBuilder>,
    na: HashSet<String>,
    live: Live,
}

impl CsvTable {
    /// The column names, in file order.
    pub fn names(&self) -> &[String] {
        &self.headers
    }

    /// Charge a caller-owned option that will remain live through typing.
    #[doc(hidden)]
    pub fn charge_option_bytes(&mut self, count: usize, bytes: u128, role: &'static str) -> Result<()> {
        self.live.check(count, bytes, role)?;
        self.live.budget.charge_persistent(count, bytes, role)
    }

    /// Type the table into a frame: each `(name, parse)` in `dates` is a datetime
    /// column parsed from its tokens (an NA or blank token is `NaT`) before
    /// inference. An optional index selects a column as labels. A blank header
    /// gives the index no name.
    pub fn into_frame(
        mut self,
        dates: &[(String, DateParse)],
        index: Option<(&str, Tz)>,
    ) -> Result<DataFrame> {
        let live = &mut self.live;
        for (name, _) in dates {
            if !self.headers.contains(name) {
                return Err(VolasError::ColumnNotFound(live.copy(name, "CSV date label")?));
            }
        }
        let mut columns = live.vec(self.headers.len(), "CSV typed columns")?;
        let builders_bytes = vec_bytes(&self.cells);
        for (name, builder) in self.headers.iter().zip(self.cells) {
            live.retain(2, 2 * BUFFER_OWNER, "CSV string buffer owners")?;
            let raw_bytes = builder.capacity_bytes() + 2 * BUFFER_OWNER;
            let cells = builder.finish();
            let column = match dates.iter().find(|(n, _)| n == name) {
                Some((_, parse)) => {
                    let column = date_column(&cells, parse, &self.na, live)?;
                    drop(cells);
                    live.release(raw_bytes);
                    column
                }
                None if cells.is_empty() && index.as_ref().is_some_and(|(n, _)| *n == name.as_str()) => {
                    drop(cells);
                    live.release(raw_bytes);
                    live.retain(1, BUFFER_OWNER, "CSV empty index labels")?;
                    Column::i64(Vec::new())
                }
                None => infer_column_in_budget(cells, &self.na, live, raw_bytes)?,
            };
            columns.push(column);
        }
        live.release(builders_bytes + na_bytes(&self.na));
        drop(self.na);

        let index = if let Some((name, tz)) = index {
            let pos = match self.headers.iter().position(|header| header == name) {
                Some(pos) => pos,
                None => return Err(VolasError::ColumnNotFound(live.copy(name, "CSV index label")?)),
            };
            let header = self.headers.remove(pos);
            let labels = columns.remove(pos);
            admit_index(&labels, live)?;
            let mut index = Index::from_column_tz(&labels, tz)?;
            if self.blank_headers.get(pos) == Some(&true) {
                live.release(header.capacity() as u128);
            } else {
                index = index.with_name(Some(header));
            }
            Some(index)
        } else {
            None
        };
        live.release(vec_bytes(&self.blank_headers));
        drop(self.blank_headers);

        // DataFrame::new takes the existing vectors and index. Its fresh
        // allocations are the schema lookup, copies of its keys, and Arc owners.
        let width = self.headers.len();
        let key_bytes = self.headers.iter().map(|name| name.len() as u128).sum::<u128>();
        let owners = size_of::<Vec<String>>() + size_of::<HashMap<String, usize>>()
            + size_of::<Index>() + 6 * size_of::<usize>();
        live.check(width, map_bytes::<String, usize>(width) + key_bytes + owners as u128, "CSV frame schema")?;
        DataFrame::new(self.headers, columns, index)
    }
}

/// An unordered index needs both the current uniqueness table and the next
/// table during a rehash. Ordered labels share the admitted column storage.
fn admit_index(labels: &Column, live: &Live) -> Result<()> {
    fn unordered<T: Ord>(mut pairs: impl Iterator<Item = (T, T)> + Clone) -> bool {
        !pairs.clone().all(|(a, b)| a < b) && !pairs.all(|(a, b)| a > b)
    }

    let n = labels.len();
    let bytes = match labels.view() {
        ColumnView::I64(values, validity) if !validity.has_nulls() => {
            unordered(values.windows(2).map(|w| (w[0], w[1]))).then(|| set_bytes::<&i64>(n))
        }
        ColumnView::Str(values, validity) if !validity.has_nulls() => {
            let pairs = (1..n).map(|i| (values.get(i - 1), values.get(i)));
            unordered(pairs).then(|| set_bytes::<&str>(n))
        }
        ColumnView::Datetime(values) if !values.contains(&datetime::NAT) => {
            unordered(values.windows(2).map(|w| (w[0], w[1]))).then(|| set_bytes::<&i64>(n))
        }
        _ => None,
    };
    if let Some(bytes) = bytes {
        live.check(n, bytes + bytes / 2 + 16, "CSV index label uniqueness")?;
    }
    Ok(())
}

/// A declared date column from its raw tokens (see [`CsvTable::into_frame`]).
fn date_column(cells: &StrBuffer, parse: &DateParse, na: &HashSet<String>, live: &mut Live) -> Result<Column> {
    if let DateParse::Epoch(unit) = parse {
        datetime::validate_epoch_unit(unit)?;
    }
    let mut values = live.vec(cells.len(), "CSV datetime values")?;
    for cell in cells.iter() {
        // Missing markers match the cell as written. Blank cells are also NaT.
        let t = cell.trim();
        let ns = if t.is_empty() || na.contains(cell) {
            datetime::NAT
        } else {
            match parse {
                DateParse::Text(tz) => datetime::parse_cell_ns_in_tz(t, tz)?,
                DateParse::Epoch(unit) => datetime::epoch_text_to_ns(t, unit)?,
            }
        };
        values.push(ns);
    }
    live.retain(1, BUFFER_OWNER, "CSV datetime buffer owner")?;
    Ok(Column::datetime(values))
}

/// Read a CSV file into a [`CsvTable`] (header + raw tokens), to be typed by
/// [`CsvTable::into_frame`].
pub fn read_csv_table(path: impl AsRef<Path>, opts: &ReadCsvOptions) -> Result<CsvTable> {
    check_delimiter(opts.delimiter)?;
    let path = path.as_ref();
    let reader = File::open(path).map_err(|error| VolasError::io(&error, path))?;
    read_csv_table_at(reader, path, opts, MemoryBudget::host_default())
}

/// Read CSV from a stream using the same budget for decoding and typing.
pub fn read_csv_table_from_reader(reader: impl std::io::Read, opts: &ReadCsvOptions, budget: MemoryBudget) -> Result<CsvTable> {
    check_delimiter(opts.delimiter)?;
    read_csv_table_at(reader, Path::new("<CSV stream>"), opts, budget)
}

fn check_delimiter(delimiter: u8) -> Result<()> {
    if is_csv_delimiter(delimiter) {
        return Ok(());
    }
    Err(VolasError::Value("CSV delimiter must be a byte other than a quote or a line break".into()))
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
            records::column_names(&first, &mut live)?
        } else {
            (records::positional_names(width, &mut live)?, Vec::new())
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
    records.finish(&mut live);
    Ok(CsvTable { headers, blank_headers, cells, na, live })
}

fn append_record(record: &records::Record<'_>, cells: &mut [StrBufferBuilder], live: &mut Live) -> Result<()> {
    if record.len() != cells.len() {
        return Err(VolasError::Value(format!(
            "bad CSV record: found {} fields, expected {}", record.len(), cells.len()
        )));
    }
    for (builder, token) in cells.iter_mut().zip(record.iter()) {
        let before = builder.capacity_bytes();
        builder.try_push_in_budget(token, &live.budget, live.bytes)?;
        live.bytes += builder.capacity_bytes() - before;
    }
    Ok(())
}

enum Inferred {
    Pending,
    Int { float_exact: bool },
    Float,
    Bool,
    Text,
}

fn decide_type(cells: &StrBuffer, na: &HashSet<String>, live: &mut Live) -> Result<(Inferred, bool, usize)> {
    // The integer spelling of any finite f64 is at most 309 decimal digits.
    let mut exact = live.string(309, "CSV float token scratch")?;
    let mut inferred = Inferred::Pending;
    let mut missing = false;
    let mut dropped_bytes = 0;
    for cell in cells.iter() {
        if na.contains(cell) {
            missing = true;
            dropped_bytes += cell.len();
            continue;
        }
        let t = cell.trim();
        inferred = match inferred {
            Inferred::Pending | Inferred::Int { .. } => {
                let prefix_exact = !matches!(inferred, Inferred::Int { float_exact: false });
                if let Ok(value) = t.parse::<i64>() {
                    Inferred::Int { float_exact: prefix_exact && i64_to_f64_exact(value).is_some() }
                } else if prefix_exact && float_token(t, &mut exact).is_some() {
                    Inferred::Float
                } else if matches!(inferred, Inferred::Pending) && boolean_token(t).is_some() {
                    Inferred::Bool
                } else {
                    Inferred::Text
                }
            }
            Inferred::Float if float_token(t, &mut exact).is_some() => Inferred::Float,
            Inferred::Bool if boolean_token(t).is_some() => Inferred::Bool,
            _ => Inferred::Text,
        };
    }
    live.release(exact.capacity() as u128);
    Ok((inferred, missing, dropped_bytes))
}

fn boolean_token(t: &str) -> Option<bool> {
    if t.eq_ignore_ascii_case("true") {
        Some(true)
    } else if t.eq_ignore_ascii_case("false") {
        Some(false)
    } else {
        None
    }
}

fn token_validity(cells: &StrBuffer, na: &HashSet<String>, missing: bool, live: &mut Live) -> Result<Validity> {
    if !missing {
        return Ok(Validity::dense());
    }
    let n = cells.len();
    let bytes = n.div_ceil(64) as u128 * size_of::<u64>() as u128 + BUFFER_OWNER + VALIDITY_OWNER;
    live.retain(n, bytes, "CSV validity")?;
    Validity::from_valid_iter(n, cells.iter().map(|cell| !na.contains(cell)))
}

/// Decide from the raw tokens before allocating the winning buffer. Text is
/// transferred unchanged unless missing tokens have payloads to remove.
fn infer_column_in_budget(
    cells: StrBuffer, na: &HashSet<String>, live: &mut Live, raw_bytes: u128,
) -> Result<Column> {
    let n = cells.len();
    if n == 0 {
        return Column::from_str_buffer(cells, Validity::dense());
    }
    let (inferred, missing, dropped_bytes) = decide_type(&cells, na, live)?;
    let column = match inferred {
        Inferred::Int { .. } => {
            let valid = token_validity(&cells, na, missing, live)?;
            let mut values = live.vec(n, "CSV integer values")?;
            values.extend(cells.iter().enumerate().map(|(i, cell)| {
                if valid.is_valid(i) { cell.trim().parse().expect("classified integer") } else { 0 }
            }));
            live.retain(1, BUFFER_OWNER, "CSV integer buffer owner")?;
            Column::i64_with(values, valid)?
        }
        Inferred::Float | Inferred::Pending => {
            let mut values = live.vec(n, "CSV float values")?;
            values.extend(cells.iter().map(|cell| {
                if na.contains(cell) { f64::NAN } else { cell.trim().parse().expect("classified float") }
            }));
            live.retain(1, BUFFER_OWNER, "CSV float buffer owner")?;
            Column::f64(values)
        }
        Inferred::Bool => {
            let valid = token_validity(&cells, na, missing, live)?;
            let mut values = live.vec(n, "CSV boolean values")?;
            values.extend(cells.iter().enumerate().map(|(i, cell)| {
                valid.is_valid(i) && boolean_token(cell.trim()).expect("classified boolean")
            }));
            live.retain(1, BUFFER_OWNER, "CSV boolean buffer owner")?;
            Column::bool_with(values, valid)?
        }
        Inferred::Text => {
            let valid = token_validity(&cells, na, missing, live)?;
            if dropped_bytes == 0 {
                return Column::from_str_buffer(cells, valid);
            }
            let payload = cells.buffers().1.len() - dropped_bytes;
            let bytes = (n as u128 + 1) * size_of::<i64>() as u128 + payload as u128 + 2 * BUFFER_OWNER;
            live.retain(n, bytes, "CSV rewritten text")?;
            let mut rewritten = StrBufferBuilder::try_with_capacities(n, payload)?;
            for (i, cell) in cells.iter().enumerate() {
                rewritten.push(if valid.is_valid(i) { cell } else { "" });
            }
            Column::from_str_buffer(rewritten.finish(), valid)?
        }
    };
    drop(cells);
    live.release(raw_bytes);
    Ok(column)
}

#[cfg(test)]
fn build_na_set(opts: &ReadCsvOptions) -> HashSet<String> {
    na_tokens(opts, &mut Live { budget: MemoryBudget::host_default(), bytes: 0 }).unwrap()
}

#[cfg(test)]
fn infer_column(cells: StrBuffer, na: &HashSet<String>) -> Result<Column> {
    let raw_bytes = cells.storage_bytes() + 2 * BUFFER_OWNER;
    let mut live = Live { budget: MemoryBudget::host_default(), bytes: raw_bytes + na_bytes(na) };
    infer_column_in_budget(cells, na, &mut live, raw_bytes)
}

/// A present cell as the float64 it denotes, or `None` when it is not a number
/// float64 holds faithfully: not float-parseable, a `nan` spelling (only an NA
/// token is missing), or an integer literal float64 cannot hold exactly
/// (`9007199254740993`, `9223372036854775809`). An integer literal is exact when
/// the float's exact decimal expansion equals it.
fn float_token(t: &str, exact: &mut String) -> Option<f64> {
    let x = t.parse::<f64>().ok().filter(|x| !x.is_nan())?;
    let digits = t.strip_prefix(['+', '-']).unwrap_or(t);
    if !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Some(x); // a decimal / exponent / inf literal: float precision applies
    }
    let magnitude = digits.trim_start_matches('0');
    exact.clear();
    write!(exact, "{:.0}", x.abs()).expect("writing to a String cannot fail");
    (exact == if magnitude.is_empty() { "0" } else { magnitude }).then_some(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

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
        assert!(v[0].is_nan() && v[5].is_nan());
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
        // an integral column with NA tokens stays int64 + validity (the
        // native-NA model, matching the constructor) — no legacy float demotion.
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
        // a str column marks NA tokens (blank / NA / null) as missing via validity,
        // keeping present cells — so a parse_dates column with blanks -> NaT.
        let c = infer(&["x", "", "z", "NA"]);
        assert!(matches!(c.view(), ColumnView::Str(..)));
        assert!(c.is_valid(0) && !c.is_valid(1) && c.is_valid(2) && !c.is_valid(3));
    }

    #[test]
    fn all_na_column_is_f64_all_nan() {
        match infer(&["NA", "null", ""]).view() {
            ColumnView::F64(v) => assert!(v.iter().all(|x| x.is_nan())),
            other => panic!("expected F64, got {other:?}"), // LCOV_EXCL_LINE
        }
    }

    #[test]
    fn scientific_and_negative_are_f64() {
        match infer(&["-1.5", "1e3"]).view() {
            ColumnView::F64(v) => assert_eq!(v.to_vec(), vec![-1.5, 1000.0]),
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
        // past int64, and past 2^53 next to a float: never rounded
        assert!(matches!(infer(&["9223372036854775809"]).view(), ColumnView::Str(..)));
        assert!(matches!(infer(&["9007199254740993", "1.5"]).view(), ColumnView::Str(..)));
        // exact integer literals (any spelling) next to a float are float64
        assert!(infer(&["9007199254740992", "-007", "+0", "1.5", "18446744073709551616"])
            .equals(&Column::f64(vec![9007199254740992.0, -7.0, 0.0, 1.5, 18446744073709551616.0])));
        // a `nan` spelling that is not an NA token is text
        let na: HashSet<String> = HashSet::new();
        assert!(matches!(infer_column(["1", "nan"].into_iter().collect(), &na).unwrap().view(), ColumnView::Str(..)));
        assert_eq!(float_token("-", &mut String::new()), None);
        assert_eq!(float_token("1e3", &mut String::new()), Some(1000.0));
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
        // "NA" is no longer missing -> the column is object/string, not float.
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
                assert!(!val.is_valid(1));          // custom NA token -> int64 + NA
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
        let b = df.column("b").unwrap().as_f64().unwrap();
        assert_eq!(b[0], 1.5);
        assert!(b[1].is_nan());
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
            ("e".to_string(), DateParse::Epoch("ns".into())),
        ];
        let df = table.into_frame(&dates, None).unwrap();
        // an all-missing date column is NaT, epoch tokens are exact
        assert_eq!(df.column("t").unwrap().as_datetime().unwrap(), &[datetime::NAT; 2]);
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
