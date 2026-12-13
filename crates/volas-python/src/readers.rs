//! `volas.read_csv` — the CSV reader binding.

use pyo3::prelude::*;
use pyo3::types::{PyString, PyTuple};

use volas_core::{reserve_row_storage, FloatNaNMode, MemoryBudget, Tz};
use volas_io::{CsvTable, DateParse};

use crate::convert::norm_idx;
use crate::errors::pyerr;
use crate::frame::PyDataFrame;
use crate::sequence::string_items_in_budget;

/// The one CSV field separator rule `read_csv` and `to_csv` share: a single-byte
/// character that is not the quote or a line break — what a written file can be read
/// back with.
pub(crate) fn csv_delimiter(sep: &str) -> PyResult<u8> {
    match sep.as_bytes() {
        &[b] if volas_io::is_csv_delimiter(b) => Ok(b),
        _ => Err(crate::errors::val_err(format!(
            "sep / delimiter must be a single-byte character other than a quote or a line break, got {sep:?}"
        ))),
    }
}

/// Read a CSV file into a ``DataFrame``, inferring per-column dtypes.
///
/// Args:
///     path (str | os.PathLike): path to the CSV file (a ``str`` or any
///         ``os.PathLike``, e.g. ``pathlib.Path``).
///     sep (str, optional): field delimiter (default ``','``): one single-byte
///         character other than a quote or a line break, else ``ValueError``.
///     delimiter (str, optional): alias for ``sep``.
///     header (bool, optional): ``True`` / omitted = the first row is the header;
///         ``None`` / ``False`` = no header (columns named ``"0".."n-1"``).
///     parse_dates (list[str], optional): column names to parse into datetime
///         columns, from their text tokens (an all-missing column retains its datetime dtype).
///     index_col (str | int, optional): a column name or integer position to
///         move into the row index; applied after ``parse_dates``, so naming a
///         parsed date column yields a DatetimeIndex. ``False`` (like ``None``)
///         keeps every column as data; ``True`` raises ``ValueError``. A file with
///         no data row gives an empty integer index (datetime when parsed as dates).
///         Selecting a blank CSV header leaves the index unnamed.
///     na_values (str | list[str], optional): extra missing-value tokens. A token
///         matches a cell exactly as written: surrounding whitespace is data, so a
///         ``" "`` cell is the string ``" "`` unless ``" "`` is listed here.
///     keep_default_na (bool): also treat the default tokens as missing
///         (default True). Empty fields are always missing.
///     tz (str | tzinfo, optional): timezone for the ``index_col`` datetime — a *naive*
///         date string is interpreted in ``tz`` (stored UTC, the index tagged
///         with ``tz``, ``'UTC'`` included);
///         accepts a fixed offset (``'+08:00'``), an exact-case canonical IANA
///         key (``'America/New_York'``), a ``zoneinfo.ZoneInfo`` or any ``tzinfo``.
///         The column may also be listed in ``parse_dates``.
///     date_unit (str, optional): read ``index_col`` as an epoch number in this
///         unit, exactly from its text (``'s'`` / ``'ms'`` / ``'us'`` / ``'ns'``,
///         absolute UTC; non-zero fractional digits beyond nanosecond precision
///         raise ``PrecisionLossError``, while trailing zeros are accepted); ``tz``
///         then only sets the display zone.
///
///     nan_to_na (bool, optional): convert parsed floating-point NaNs to NA.
///         The default preserves NaN.
///
/// Usage::
///
///     df = volas.read_csv('ohlcv.csv')
///     df = volas.read_csv('ohlcv.csv', index_col='time', tz='America/New_York')
///
/// Returns:
///     DataFrame
#[pyfunction]
#[pyo3(signature = (
    path,
    sep = None,
    delimiter = None,
    header = Some(true),
    parse_dates = None,
    index_col = None,
    na_values = None,
    keep_default_na = true,
    tz = None,
    date_unit = None,
    *,
    nan_to_na = None,
), text_signature = "(path, sep=None, delimiter=None, header=True, parse_dates=None, index_col=None, na_values=None, keep_default_na=True, tz=None, date_unit=None, *, nan_to_na=None)")]
#[allow(clippy::too_many_arguments)]
pub fn read_csv(
    py: Python<'_>,
    path: std::path::PathBuf,
    sep: Option<&str>,
    delimiter: Option<&str>,
    header: Option<bool>,
    parse_dates: Option<&Bound<'_, PyAny>>,
    index_col: Option<Bound<'_, PyAny>>,
    na_values: Option<Bound<'_, PyAny>>,
    keep_default_na: bool,
    tz: Option<Bound<'_, PyAny>>,
    date_unit: Option<&str>,
    nan_to_na: Option<bool>,
) -> PyResult<PyDataFrame> {
    let mut budget = MemoryBudget::host_default();
    let reserve_date = usize::from(tz.is_some() || date_unit.is_some());
    let as_date = |name| (name, DateParse::Text(Tz::Naive));
    // Every option string is counted from its code points, admitted against the reader's
    // budget beside the slots it reserves, and copied once — the one string intake.
    let mut dates = match parse_dates {
        // a column label list, never one label's characters
        Some(obj) if obj.is_instance_of::<PyString>() => {
            let error = crate::errors::type_err("Can't extract `str` to `Vec`");
            let _ = error
                .value(py)
                .call_method1("add_note", ("while processing 'parse_dates'",));
            return Err(error);
        }
        Some(obj) => {
            string_items_in_budget(obj, &mut budget, reserve_date, "column labels", as_date)
                .inspect_err(|error| {
                    let _ = error
                        .value(obj.py())
                        .call_method1("add_note", ("while processing 'parse_dates'",));
                })?
        }
        None => string_items_in_budget(
            &PyTuple::empty(py).into_any(),
            &mut budget,
            reserve_date,
            "column labels",
            as_date,
        )?,
    };
    let delim = csv_delimiter(delimiter.or(sep).unwrap_or(","))?;
    let na_list = match na_values {
        None => Vec::new(),
        Some(obj) => crate::sequence::probe(string_items_in_budget(
            &obj,
            &mut budget,
            0,
            "missing-value markers",
            |s| s,
        ))?
        .ok_or_else(|| {
            crate::errors::type_err("na_values must be a string or a list of strings")
        })?,
    };
    // The path stays live with the reader. Each argument sequence is refused
    // before by its own items, as every argument sequence is.
    let mut scope = budget.scope();
    scope
        .charge_persistent(1, path.capacity() as u128, "CSV path")
        .map_err(pyerr)?;
    scope.commit();

    // Validate static options before reading the file from disk.
    // A bool is not a position (Python's `bool` is an `int`): `False` asks for no
    // index column, as in pandas, and `True` names nothing.
    let index_col = match index_col {
        Some(ic) if crate::convert::is_bool_scalar(&ic) => {
            if ic.is_truthy()? {
                return Err(crate::errors::val_err(
                    "The value of index_col couldn't be 'True'",
                ));
            }
            None
        }
        Some(ic) => Some(parse_index_col_option(&ic)?),
        None => None,
    };
    let tzv = tz
        .as_ref()
        .map(|obj| {
            if let Ok(text) = obj.cast::<PyString>() {
                crate::timezone::parse(obj.py(), text.to_str()?)
            } else {
                crate::scalar::tz_from_py(obj)
            }
        })
        .transpose()?;
    if index_col.is_none() && (tzv.is_some() || date_unit.is_some()) {
        return Err(crate::errors::val_err(
            "tz / date_unit require index_col (the column to use as the datetime index)",
        ));
    }
    if let Some(unit) = date_unit {
        volas_core::datetime::validate_epoch_unit(unit).map_err(pyerr)?;
    }

    // `header`: omitted / `True` -> the first row is the header; `None` / `False`
    // -> no header (columns named "0".."n-1"). This matches pandas for the
    // `None` / bool forms (the integer `header=N` position form is not supported;
    // `header=0`, pandas's default, is the omitted / `True` case).
    let opts = volas_io::ReadCsvOptions {
        delimiter: delim,
        has_header: matches!(header, Some(true)),
        na_values: na_list,
        keep_default_na,
        nan_to_na: crate::reduction::nan_mode(nan_to_na).unwrap_or(FloatNaNMode::Preserve),
    };
    let table = py.detach(|| volas_io::read_csv_table_in(&path, &opts, budget).map_err(pyerr))?;

    // index_col: a column name or position (resolved against the header).
    let index_name = index_col
        .map(|arg| resolve_index_option(arg, &table))
        .transpose()?;

    // Declared date columns are parsed from their own tokens, before inference:
    // parse_dates as datetime text, and the index column with tz (naive text read
    // in tz) or date_unit (an exact epoch number).
    if let Some(name) = index_name
        .as_ref()
        .filter(|_| tzv.is_some() || date_unit.is_some())
    {
        let parse = match date_unit {
            Some(unit) => DateParse::Epoch(copy_option(unit, "CSV date unit")?),
            None => DateParse::Text(tzv.clone().unwrap_or_default()),
        };
        if let Some((_, entry)) = dates.iter_mut().find(|(label, _)| label == name) {
            *entry = parse;
        } else {
            dates.push((copy_option(name, "CSV date label")?, parse));
        }
    }
    // Date parsing already produces UTC instants. The zone on the labels is
    // their display zone, while the header's origin determines the index name.
    let index = index_name
        .as_deref()
        .map(|name| (name, tzv.unwrap_or_default()));
    let frame = py.detach(|| table.into_frame(&dates, index).map_err(pyerr))?;
    PyDataFrame::plain(frame)
}

fn copy_option(text: &str, role: &'static str) -> PyResult<String> {
    let mut out = String::new();
    reserve_row_storage(text.len(), role, |n| out.try_reserve_exact(n)).map_err(pyerr)?;
    out.push_str(text);
    Ok(out)
}

enum IndexColArg {
    Name(String),
    Position(isize),
}

fn parse_index_col_option(obj: &Bound<'_, PyAny>) -> PyResult<IndexColArg> {
    const ROLE: &str = "CSV index label";
    if let Ok(value) = obj.cast::<PyString>() {
        return Ok(IndexColArg::Name(copy_option(value.to_str()?, ROLE)?));
    }
    if let Some(i) = crate::convert::position_key(obj)? {
        return Ok(IndexColArg::Position(i));
    }
    Err(crate::errors::type_err(
        "index_col must be a column name or an integer position",
    ))
}

fn resolve_index_option(arg: IndexColArg, table: &CsvTable) -> PyResult<String> {
    const ROLE: &str = "CSV index label";
    match arg {
        IndexColArg::Name(name) => Ok(name),
        IndexColArg::Position(i) => {
            let pos = norm_idx(i, table.names().len())?;
            copy_option(&table.names()[pos], ROLE)
        }
    }
}
