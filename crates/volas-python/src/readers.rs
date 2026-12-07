//! `volas.read_csv` — the CSV reader binding.

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyString, PyTuple};

use volas_core::{reserve_row_storage, MemoryBudget, Tz, VolasError};
use volas_io::{CsvTable, DateParse};

use crate::{norm_idx, pyerr, PyDataFrame};

/// The one CSV field separator rule `read_csv` and `to_csv` share: a single-byte
/// character that is not the quote or a line break — what a written file can be read
/// back with.
pub(crate) fn csv_delimiter(sep: &str) -> PyResult<u8> {
    match sep.as_bytes() {
        &[b] if volas_io::is_csv_delimiter(b) => Ok(b),
        _ => Err(PyValueError::new_err(format!(
            "sep / delimiter must be a single-byte character other than a quote or a line break, got {sep:?}"
        ))),
    }
}

/// Read a CSV file into a ``DataFrame``, inferring per-column dtypes.
///
/// A pandas-subset of ``pandas.read_csv``.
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
///         columns, from their text tokens (an all-missing column is all NaT).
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
///         (default True).
///     tz (str | tzinfo, optional): timezone for the ``index_col`` datetime — a *naive*
///         date string is interpreted in ``tz`` (stored UTC, the index tagged
///         with ``tz``, ``'UTC'`` included);
///         accepts a fixed offset (``'+08:00'``), an exact-case canonical IANA
///         key (``'America/New_York'``), a ``zoneinfo.ZoneInfo`` or any ``tzinfo``.
///         The column may also be listed in ``parse_dates``.
///     date_unit (str, optional): read ``index_col`` as an epoch number in this
///         unit, exactly from its text (``'s'`` / ``'ms'`` / ``'us'`` / ``'ns'``,
///         absolute UTC; a
///         fractional epoch is kept to the nearest nanosecond); ``tz`` then only
///         sets the display zone.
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
), text_signature = "(path, sep=None, delimiter=None, header=True, parse_dates=None, index_col=None, na_values=None, keep_default_na=True, tz=None, date_unit=None)")]
#[allow(clippy::too_many_arguments)]
pub fn read_csv(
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
) -> PyResult<PyDataFrame> {
    let mut budget = MemoryBudget::host_default();
    let reserve_date = usize::from(tz.is_some() || date_unit.is_some());
    let as_date = |name| (name, DateParse::Text(Tz::Naive));
    let mut dates = match parse_dates {
        Some(obj) => option_sequence(obj, &mut budget, reserve_date, "column labels", as_date)
            .inspect_err(|error| {
                let _ = error.value(obj.py()).call_method1("add_note", ("while processing 'parse_dates'",));
            })?,
        None => collect_options(&mut budget, reserve_date, 0, "column labels", std::iter::empty, as_date)?,
    };
    let delim = csv_delimiter(delimiter.or(sep).unwrap_or(","))?;
    let na_list = match na_values {
        None => Vec::new(),
        Some(obj) => {
            const ROLE: &str = "missing-value markers";
            if obj.is_instance_of::<PyString>() {
                collect_options(&mut budget, 1, 0, ROLE, || std::iter::once(obj.clone()), |s| s)?
            } else {
                crate::sequence::probe(option_sequence(&obj, &mut budget, 0, ROLE, |s| s))?
                    .ok_or_else(|| PyTypeError::new_err("na_values must be a string or a list of strings"))?
            }
        }
    };
    // The path stays live with the reader. Each argument sequence is refused
    // before by its own items, as every argument sequence is.
    budget.charge_persistent(1, path.capacity() as u128, "CSV path").map_err(pyerr)?;

    // `header`: omitted / `True` -> the first row is the header; `None` / `False`
    // -> no header (columns named "0".."n-1"). This matches pandas for the
    // `None` / bool forms (the integer `header=N` position form is not supported;
    // `header=0`, pandas's default, is the omitted / `True` case).
    let opts = volas_io::ReadCsvOptions {
        delimiter: delim,
        has_header: matches!(header, Some(true)),
        na_values: na_list,
        keep_default_na,
    };
    let reader = std::fs::File::open(&path).map_err(|error| pyerr(VolasError::io(&error, &path)))?;
    let mut table = volas_io::read_csv_table_from_reader(reader, &opts, budget).map_err(|mut error| {
        if let VolasError::Io(failure) = &mut error {
            failure.path = path.display().to_string();
        }
        pyerr(error)
    })?;

    // index_col: a column name or position (resolved against the header).
    // A bool is not a position (Python's `bool` is an `int`): `False` asks for no
    // index column, as in pandas, and `True` names nothing.
    let index_col = match index_col {
        Some(ic) if crate::convert::is_bool_scalar(&ic) => {
            if ic.is_truthy()? {
                return Err(PyValueError::new_err("The value of index_col couldn't be 'True'"));
            }
            None
        }
        other => other,
    };
    let index_name = index_col.as_ref().map(|obj| index_option(obj, &mut table)).transpose()?;
    let tzv = tz.as_ref().map(|obj| {
        if let Ok(text) = obj.cast::<PyString>() {
            crate::timezone::parse(obj.py(), text.to_str()?)
        } else {
            crate::scalar::tz_from_py(obj)
        }
    }).transpose()?;
    if index_name.is_none() && (tzv.is_some() || date_unit.is_some()) {
        return Err(PyValueError::new_err(
            "tz / date_unit require index_col (the column to use as the datetime index)",
        ));
    }

    // Declared date columns are parsed from their own tokens, before inference:
    // parse_dates as datetime text, and the index column with tz (naive text read
    // in tz) or date_unit (an exact epoch number).
    if let Some(name) = index_name.as_ref().filter(|_| tzv.is_some() || date_unit.is_some()) {
        let parse = match date_unit {
            Some(unit) => {
                table.charge_option_bytes(1, unit.len() as u128, "CSV date unit").map_err(pyerr)?;
                DateParse::Epoch(copy_option(unit, "CSV date unit")?)
            }
            None => DateParse::Text(tzv.clone().unwrap_or_default()),
        };
        if let Some((_, entry)) = dates.iter_mut().find(|(label, _)| label == name) {
            *entry = parse;
        } else {
            table.charge_option_bytes(1, name.len() as u128, "CSV date label").map_err(pyerr)?;
            dates.push((copy_option(name, "CSV date label")?, parse));
        }
    }
    // Date parsing already produces UTC instants. The zone on the labels is
    // their display zone, while the header's origin determines the index name.
    let index = index_name.as_deref().map(|name| (name, tzv.unwrap_or_default()));
    PyDataFrame::plain(table.into_frame(&dates, index).map_err(pyerr)?)
}

fn copy_option(text: &str, role: &'static str) -> PyResult<String> {
    let mut out = String::new();
    reserve_row_storage(text.len(), role, |n| out.try_reserve_exact(n)).map_err(pyerr)?;
    out.push_str(text);
    Ok(out)
}

fn index_option(obj: &Bound<'_, PyAny>, table: &mut CsvTable) -> PyResult<String> {
    const ROLE: &str = "CSV index label";
    if let Ok(value) = obj.cast::<PyString>() {
        let text = value.to_str()?;
        table.charge_option_bytes(1, text.len() as u128, ROLE).map_err(pyerr)?;
        return copy_option(text, ROLE);
    }
    if let Some(i) = crate::convert::position_key(obj)? {
        let pos = norm_idx(i, table.names().len())?;
        table.charge_option_bytes(1, table.names()[pos].len() as u128, ROLE).map_err(pyerr)?;
        return copy_option(&table.names()[pos], ROLE);
    }
    Err(PyTypeError::new_err("index_col must be a column name or an integer position"))
}

/// Admit every copy of an aliased Python string before reserving the owned
/// Rust options. Exact lists and tuples can be scanned without retaining items.
fn collect_options<'py, T, I>(
    budget: &mut MemoryBudget,
    capacity: usize,
    temporary: u128,
    role: &'static str,
    items: impl Fn() -> I,
    convert: impl Fn(String) -> T,
) -> PyResult<Vec<T>>
where
    I: Iterator<Item = Bound<'py, PyAny>>,
{
    let mut bytes = capacity as u128 * size_of::<T>() as u128;
    for item in items() {
        bytes += item.cast::<PyString>()?.to_str()?.len() as u128;
    }
    budget.check_transient(capacity, bytes + temporary, role).map_err(pyerr)?;
    budget.charge_persistent(capacity, bytes, role).map_err(pyerr)?;
    let mut out = Vec::new();
    reserve_row_storage(capacity, role, |n| out.try_reserve_exact(n)).map_err(pyerr)?;
    for item in items() {
        out.push(convert(copy_option(item.cast::<PyString>()?.to_str()?, role)?));
    }
    Ok(out)
}

fn option_sequence<'py, T>(
    obj: &Bound<'py, PyAny>,
    budget: &mut MemoryBudget,
    spare: usize,
    role: &'static str,
    convert: impl Fn(String) -> T,
) -> PyResult<Vec<T>> {
    if let Ok(list) = obj.cast_exact::<PyList>() {
        return collect_options(budget, list.len() + spare, 0, role, || list.iter(), convert);
    }
    if let Ok(tuple) = obj.cast_exact::<PyTuple>() {
        return collect_options(budget, tuple.len() + spare, 0, role, || tuple.iter(), convert);
    }
    let items = crate::sequence::sequence_iter(obj)?;
    let declared = crate::sequence::declared_len(obj)?.unwrap_or(0);
    let slot = size_of::<T>() as u128;
    let handle = size_of::<Bound<'_, PyAny>>() as u128;
    let mut held = 0;
    let mut handles = Vec::new();
    for item in items {
        let item = item?;
        let len = item.cast::<PyString>()?.to_str()?.len() as u128;
        held += len;
        if handles.is_empty() {
            let repeated = obj.cast::<numpy::PyUntypedArray>().ok().map_or(1, |array| {
                use numpy::PyUntypedArrayMethods;
                if array.len() > 1 && array.strides()[0] == 0 { array.len() } else { 1 }
            });
            // The declared length is refused at the shared string-slot price of
            // every argument sequence; each read item is then charged in full below.
            let declared_slot = size_of::<String>() as u128;
            budget.check_transient(declared, declared as u128 * declared_slot + len * repeated as u128, role)
                .map_err(pyerr)?;
        }
        let count = handles.len() + 1;
        let output = (count + spare) as u128 * slot + held;
        let resident = handles.capacity() as u128 * handle;
        if count > handles.capacity() {
            let capacity = count.max(handles.capacity().saturating_mul(2));
            budget.check_transient(count, resident + capacity as u128 * handle, role).map_err(pyerr)?;
            let peak = output + capacity as u128 * handle;
            budget.check_transient(count, peak, role).map_err(pyerr)?;
            reserve_row_storage(capacity - handles.len(), role, |n| handles.try_reserve_exact(n)).map_err(pyerr)?;
        } else {
            budget.check_transient(count, resident + output, role).map_err(pyerr)?;
        }
        handles.push(item);
    }
    let temporary = handles.capacity() as u128 * handle;
    collect_options(budget, handles.len() + spare, temporary, role, || handles.iter().cloned(), convert)
}
