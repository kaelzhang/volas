use super::*;

/// The UTF-8 text of `s`, encoded from its code points straight into one exactly sized,
/// fallibly reserved `String`: no UTF-8 copy is made or cached on the Python string. A
/// lone surrogate, which no UTF-8 holds, raises the error encoding it raises.
pub(crate) fn code_point_copy(s: &Bound<'_, PyString>, role: &'static str) -> PyResult<String> {
    // SAFETY: `s` is a live `str`, borrowed for the call; its code points are read in
    // place and nothing runs Python (or changes the immutable string) meanwhile.
    let data = unsafe { s.data() }?;
    let mut out = String::new();
    crate::errors::reserve_exact_string(&mut out, utf8_bytes(data), role)?;
    let mut push = |unit: u32| char::from_u32(unit).map(|c| out.push(c));
    let encoded = match data {
        PyStringData::Ucs1(units) => units.iter().all(|&unit| push(u32::from(unit)).is_some()),
        PyStringData::Ucs2(units) => units.iter().all(|&unit| push(u32::from(unit)).is_some()),
        PyStringData::Ucs4(units) => units.iter().all(|&unit| push(unit).is_some()),
    };
    if encoded {
        Ok(out)
    } else {
        s.to_str().map(str::to_owned)
    }
}

/// Exact physical byte footprint of a `len`-cell string column holding `data_bytes`
/// of UTF-8 text and an optional validity bitmap.
pub(crate) fn str_column_bytes(len: usize, data_bytes: u128, has_nulls: bool) -> u128 {
    use volas_core::materialization::buffer_bytes;
    let offsets = buffer_bytes::<i64>(len.saturating_add(1));
    let payload = if data_bytes == 0 {
        0
    } else {
        data_bytes.saturating_add(volas_core::Buffer::<u8>::VEC_OWNER_BYTES as u128)
    };
    let validity = if has_nulls { crate::frame_input::mask_bytes(len) } else { 0 };
    offsets.saturating_add(payload).saturating_add(validity)
}

/// Counts the UTF-8 bytes of Python strings from their code points: exact for any string
/// `str.encode()` accepts (a lone surrogate, which no column holds, counts the 3 bytes
/// of its code point). Unlike [`PyStringMethods::to_str`], it makes no UTF-8 copy —
/// which CPython would keep on the string as long as it lives — so a price read before
/// admission holds no memory past the strings themselves; a build copies the text once
/// it was admitted.
///
/// A count costs no more than the text priced: a short string's code points are read;
/// a long ASCII one's count is its length (`str.isascii`); a long other one is read
/// from its code points, with a bounded identity cache for repeated strings.
#[derive(Default)]
pub(crate) struct Utf8Counter<'py> {
    long: [Option<(Bound<'py, PyString>, usize)>; 16],
    next: usize,
}

/// The code points past which a string is not read once more for every occurrence.
pub(super) const SHORT: usize = 256;

impl<'py> Utf8Counter<'py> {
    /// The UTF-8 bytes of `s`.
    pub(crate) fn count(&mut self, s: &Bound<'py, PyString>) -> PyResult<usize> {
        // SAFETY: `s` is a live `str`, borrowed for the call; its code points are read
        // in place, and nothing runs Python (or can change the immutable string) while
        // the borrowed `data` is read.
        let data = unsafe { s.data() }?;
        let units = match data {
            PyStringData::Ucs1(units) => units.len(),
            PyStringData::Ucs2(units) => units.len(),
            PyStringData::Ucs4(units) => units.len(),
        };
        if units <= SHORT {
            return Ok(utf8_bytes(data));
        }
        if matches!(data, PyStringData::Ucs1(_)) && is_ascii(s)? {
            return Ok(units);
        }
        if let Some((_, bytes)) = self.long.iter().flatten().find(|(text, _)| {
            text.as_ptr() == s.as_ptr()
        }) {
            return Ok(*bytes);
        }
        // SAFETY: as above; `is_ascii` ran no Python code of the string's own.
        let bytes = utf8_bytes(unsafe { s.data() }?);
        // the string is kept with its count: no other string takes its address meanwhile
        self.long[self.next] = Some((s.clone(), bytes));
        self.next = (self.next + 1) % self.long.len();
        Ok(bytes)
    }
}

/// The UTF-8 bytes of the code points `data`.
pub(super) fn utf8_bytes(data: PyStringData<'_>) -> usize {
    match data {
        PyStringData::Ucs1(units) => units.len() + units.iter().filter(|&&unit| unit >= 0x80).count(),
        PyStringData::Ucs2(units) => units.iter().map(|&unit| utf8_width(u32::from(unit))).sum(),
        PyStringData::Ucs4(units) => units.iter().map(|&unit| utf8_width(unit)).sum(),
    }
}

/// Whether `s` holds only ASCII: CPython's own flag, read by `str.isascii` (the base
/// class's method: a `str` subclass's override never runs).
pub(super) fn is_ascii(s: &Bound<'_, PyString>) -> PyResult<bool> {
    static ISASCII: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    let py = s.py();
    let isascii = ISASCII.get_or_try_init(py, || PyString::type_object(py).getattr("isascii").map(Bound::unbind))?;
    isascii.bind(py).call1((s,))?.extract()
}

/// The UTF-8 bytes of the code point `c`.
pub(super) fn utf8_width(c: u32) -> usize {
    match c {
        0..0x80 => 1,
        0x80..0x800 => 2,
        0x800..0x1_0000 => 3,
        _ => 4,
    }
}

/// The text of cells a column is built from, read from the cells themselves: what a
/// string column built from them holds. Aliased `str` objects count per occurrence.
#[derive(Clone, Copy)]
pub(crate) struct TextCells {
    /// UTF-8 bytes of the `str` cells (at most, for a 0-d NumPy text array).
    data: u128,
    /// Whether a cell is not `str` (missing in a string column built from them).
    nulls: bool,
    /// Whether every cell's text was read (a 0-d NumPy `StringDType` array's is not).
    read: bool,
}

impl TextCells {
    /// Read `cells` as [`list_to_column`](crate::coerce::list_to_column) reads them,
    /// running no Python code: `None` when no cell is `str`, or when one is a number
    /// which prevents string inference. This prices potential missing cells and leaves
    /// scalar classification to the checked reader. A 0-d NumPy array (which a build reads as its scalar, or as
    /// missing when masked) is counted missing too, with the text it may hold: a `<U`
    /// array's item size, an `object` array's `str`.
    pub(crate) fn read<'py>(
        cells: impl Iterator<Item = PyResult<Bound<'py, PyAny>>>, mode: volas_core::FloatNaNMode,
    ) -> PyResult<Option<Self>> {
        let mut text = Self { data: 0, nulls: false, read: true };
        let mut utf8 = Utf8Counter::default();
        let mut saw_str = false;
        for cell in cells {
            let cell = cell?;
            if let Ok(array) = cell.cast::<numpy::PyUntypedArray>() {
                saw_str |= text.array_cell(array, &mut utf8)?;
                continue;
            }
            if let Ok(s) = cell.cast::<PyString>() {
                saw_str = true;
                text.data = text.data.saturating_add(utf8.count(s)? as u128);
                continue;
            }
            let number = cell.is_exact_instance_of::<PyInt>()
                || cell.is_exact_instance_of::<PyBool>()
                || cell.cast::<PyFloat>().is_ok_and(|x| !mode.is_na(x.value()));
            if number {
                return Ok(None);
            }
            text.nulls = true;
        }
        Ok(saw_str.then_some(text))
    }

    /// Count the NumPy array cell `array` (a 0-d one is a scalar), missing, with the
    /// text it may hold; whether it may hold text.
    fn array_cell<'py>(
        &mut self,
        array: &Bound<'py, numpy::PyUntypedArray>,
        utf8: &mut Utf8Counter<'py>,
    ) -> PyResult<bool> {
        use numpy::{PyArrayDescrMethods, PyArrayMethods, PyUntypedArrayMethods};
        use crate::array_like::NumpyKind;
        self.nulls = true;
        let dtype = array.dtype();
        match NumpyKind::of_dtype(&dtype) {
            NumpyKind::FixedText => self.data = self.data.saturating_add(dtype.itemsize() as u128),
            NumpyKind::VarText => self.read = false,
            NumpyKind::Object if array.ndim() == 0 => {
                let cell = array.cast::<numpy::PyArray0<Py<PyAny>>>()?.get_owned([]);
                match cell.as_ref().map(|cell| cell.bind(array.py()).cast::<PyString>()) {
                    Some(Ok(s)) => self.data = self.data.saturating_add(utf8.count(s)? as u128),
                    Some(Err(_)) | None => return Ok(false),
                }
            }
            NumpyKind::Object
            | NumpyKind::Bool
            | NumpyKind::Signed
            | NumpyKind::Unsigned
            | NumpyKind::Float
            | NumpyKind::Complex
            | NumpyKind::Instant
            | NumpyKind::Duration
            | NumpyKind::Bytes
            | NumpyKind::Void
            | NumpyKind::Other => return Ok(false),
        }
        Ok(true)
    }

    /// Whether every cell's text was read: the cells priced the column built from them.
    pub(crate) fn priced(self) -> bool {
        self.read
    }

    /// The cells read `count` times over (a zero-stride array's one cell).
    pub(crate) fn repeated(self, count: usize) -> Self {
        Self { data: self.data.saturating_mul(count as u128), ..self }
    }

    /// The bytes a `rows`-row string column of these cells holds ([`str_column_bytes`]).
    pub(crate) fn column_bytes(self, rows: usize) -> u128 {
        str_column_bytes(rows, self.data, self.nulls)
    }
}

/// Admit a string column's total offset, UTF-8 payload and optional validity bytes —
/// against what the `planned` source was admitted at ([`PlannedSource::admit_text`]),
/// and against host physical memory — then reserve its [`StrBufferBuilder`] fallibly so
/// the column's text is copied once.
///
/// [`PlannedSource::admit_text`]: crate::frame_input::PlannedSource::admit_text
pub(super) fn admit_str_column_builder(
    len: usize,
    data_bytes: u128,
    has_nulls: bool,
    planned: Planned,
    budget: &volas_core::MemoryBudget,
) -> PyResult<StrBufferBuilder> {
    let limit = isize::MAX as u128;
    let offsets_ok = (len as u128)
        .checked_add(1)
        .and_then(|n| n.checked_mul(std::mem::size_of::<i64>() as u128))
        .is_some_and(|bytes| bytes <= limit);
    let validity_ok = !has_nulls || crate::frame_input::mask_bytes(len) <= limit;
    if !offsets_ok || data_bytes > limit || !validity_ok {
        return Err(crate::pyerr(volas_core::materialization::capacity_overflow("string bytes")));
    }
    let total = str_column_bytes(len, data_bytes, has_nulls);
    let _guard = match planned.and_then(|p| p.admit_text(len, total).transpose()).transpose()? {
        Some(guard) => guard,
        None => crate::frame_budget::reserve_shared(budget, len, total, "str values")?,
    };
    StrBufferBuilder::try_with_total(len, data_bytes).map_err(crate::pyerr)
}

/// Read NumPy Unicode storage with its declared StringDType missing sentinel.
pub(crate) fn numpy_str_column(array: &Bound<'_, numpy::PyUntypedArray>, planned: Planned) -> PyResult<Column> {
    use numpy::PyUntypedArrayMethods;
    use crate::array_like::ndarray_method;
    use crate::coerce::expect_list;

    let rows = array.len();
    let _admitted = if planned.is_none() {
        Some(admit_cells(Some(rows), LIST_SLOT, "NumPy values", &volas_core::MemoryBudget::tracked())?)
    } else {
        None
    };
    let sentinel = crate::array_like::NaSentinel::from_attr(array.dtype().as_any(), "na_object")?;
    let raw = ndarray_method(array.as_any(), "tolist", &[], None)?;
    let list = expect_list(&raw, "tolist()")?;
    if list.len() != rows {
        return Err(crate::errors::val_err("NumPy string values changed length during conversion"));
    }
    let present = |cell: &Bound<'_, PyAny>| !sentinel.matches(cell);
    let mut data_bytes = 0u128;
    let mut missing = false;
    let mut utf8 = Utf8Counter::default();
    for cell in list.iter() {
        if present(&cell) {
            data_bytes = data_bytes.saturating_add(utf8.count(cell.cast::<PyString>()?)? as u128);
        } else {
            missing = true;
        }
    }
    let mut builder = admit_str_column_builder(rows, data_bytes, missing, planned, &volas_core::MemoryBudget::tracked())?;
    for cell in list.iter() {
        builder.push(if present(&cell) { cell.cast::<PyString>()?.to_str()? } else { "" });
    }
    let validity = if missing {
        Validity::from_valid_iter(rows, list.iter().map(|cell| present(&cell))).map_err(crate::pyerr)?
    } else {
        Validity::dense()
    };
    Column::from_str_buffer(builder.finish(), validity).map_err(crate::pyerr)
}

/// Build a dense `count`-row UTF-8 [`Column`] repeating `s`, admitting total offset +
/// UTF-8 bytes (as [`numpy_str_column`] admits them) before copying once into a
/// fallibly reserved `StrBuffer`.
pub(crate) fn repeated_str_column(s: &Bound<'_, PyString>, count: usize, planned: Planned) -> PyResult<Column> {
    repeated_str_column_in(s, count, planned, &volas_core::MemoryBudget::tracked())
}

pub(crate) fn repeated_str_column_in(
    s: &Bound<'_, PyString>, count: usize, planned: Planned, budget: &volas_core::MemoryBudget,
) -> PyResult<Column> {
    let data_bytes = (Utf8Counter::default().count(s)? as u128).saturating_mul(count as u128);
    let mut builder = admit_str_column_builder(count, data_bytes, false, planned, budget)?;
    let text = s.to_str()?;
    for _ in 0..count {
        builder.push(text);
    }
    Column::from_str_buffer(builder.finish(), Validity::dense()).map_err(crate::pyerr)
}

/// Broadcast one native cell while admitting the live input and result together.
pub(crate) fn repeat_column_cell_in(
    one: &Column, rows: usize, budget: &volas_core::MemoryBudget,
) -> PyResult<Column> {
    let nullable = !one.is_valid(0);
    let output = if one.dtype() == DType::Utf8 {
        str_column_bytes(rows, 0, nullable)
    } else {
        crate::frame_input::fixed_bytes(one.dtype(), rows, nullable)
    };
    let _guard = crate::frame_budget::reserve_shared(
        budget,
        rows,
        one.allocated_bytes().saturating_add(output),
        "broadcast values",
    )?;
    one.repeat_first(rows).map_err(crate::pyerr)
}

/// [`string_items`] of the method argument `argument`, its error noted the way PyO3
/// notes an argument it could not extract (`while processing 'columns'`).
pub(crate) fn argument_strings(obj: &Bound<'_, PyAny>, argument: &str, storage: &'static str) -> PyResult<Vec<String>> {
    argument_strings_in(obj, argument, storage, &mut volas_core::MemoryBudget::tracked())
}

/// [`sequence_with`] of the method argument `argument`, noted as [`argument_strings`]
/// notes it; `read` keeps or skips each item (it never finds the argument no such sequence).
pub(crate) fn argument_with_in<'py, T: Copy>(
    obj: &Bound<'py, PyAny>,
    argument: &str,
    storage: &'static str,
    budget: &volas_core::MemoryBudget,
    read: impl FnMut(Bound<'py, PyAny>) -> PyResult<ControlFlow<(), Option<T>>>,
) -> PyResult<Vec<T>> {
    noted(sequence_with_in(obj, storage, budget, read).map(Option::unwrap_or_default), obj, argument)
}

pub(crate) fn argument_strings_in(
    obj: &Bound<'_, PyAny>,
    argument: &str,
    storage: &'static str,
    budget: &mut volas_core::MemoryBudget,
) -> PyResult<Vec<String>> {
    argument_strings_held(obj, argument, storage, budget).map(|(values, _guard)| values)
}

pub(crate) fn argument_strings_held(
    obj: &Bound<'_, PyAny>,
    argument: &str,
    storage: &'static str,
    budget: &mut volas_core::MemoryBudget,
) -> PyResult<(Vec<String>, volas_core::MemoryReservation)> {
    noted((|| {
        if obj.is_instance_of::<PyString>() {
            sequence_check(obj)?;
        }
        string_items_held(obj, budget, 0, storage, |text| text)
    })(), obj, argument)
}

pub(super) fn noted<T>(read: PyResult<T>, obj: &Bound<'_, PyAny>, argument: &str) -> PyResult<T> {
    read.inspect_err(|error| {
        let _ = error.value(obj.py()).call_method1("add_note", (format!("while processing '{argument}'"),));
    })
}

/// [`argument_strings`] of an optional argument: `None` stays `None`.
pub(crate) fn optional_argument_strings(
    obj: Option<&Bound<'_, PyAny>>,
    argument: &str,
    storage: &'static str,
) -> PyResult<Option<Vec<String>>> {
    obj.map(|obj| argument_strings(obj, argument, storage)).transpose()
}

/// Iterate a single-instant snapshot of a Python `dict` as `(key, value)` pairs.
///
/// PyO3's `PyDict::iter()` panics (`PanicException`) if Python code or another thread
/// mutates the dict mid-iteration. `PyDict_Items` (`dict.items()`) copies the entries
/// in C under the GIL without running Python code, producing a private list nothing
/// outside this call can mutate.
pub(crate) fn dict_items<'py>(
    dict: &Bound<'py, PyDict>,
) -> impl ExactSizeIterator<Item = PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)>> + 'py {
    dict.items().into_iter().map(|entry| entry.extract())
}

#[cfg(test)]
mod budgeted_strings_tests {
    use super::*;

    #[test]
    fn lone_surrogate_copy_failure_rolls_back_budgeted_strings_charge() {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let list = py.eval(c"['ok', '\\ud800']", None, None).unwrap();
            let handle = volas_core::BudgetLedgerHandle::with_cap(1024 * 1024);
            let mut budget = handle.open_budget();
            let before = handle.committed();
            let res = string_items_in_budget(&list, &mut budget, 0, "test strings", |s| s);
            assert!(res.is_err(), "lone surrogate must fail string copy");
            assert_eq!(
                handle.committed(),
                before,
                "failed budgeted_strings must not leak persistent bytes into budget",
            );
        });
    }
}
