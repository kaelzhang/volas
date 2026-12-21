//! Export targets: the family a requested NumPy dtype belongs to, the two
//! native targets (`float64`, `datetime64[ns]`) whose cells volas writes itself,
//! and the fixed-width text cells (`U`, `S`) volas writes straight from a text
//! column.
//!
//! For a native target the explicit-dtype export owner
//! (`numpy_export::columns_to_numpy_with`) reads every column once, in one typed
//! pass, straight into its slice of the output its admitted plan allocates. The
//! Validity determines which cells receive the target's missing representation.
//!
//! A text column written to a fixed-width Unicode or byte-string descriptor
//! ([`TextCells`]) takes no Python object: each present cell's code points (or
//! ASCII bytes) are written into its slot, truncated and zero-padded exactly as
//! NumPy's own conversion of the str object would. Every other target converts
//! through NumPy. [`flexible`] routes its columns, resolves flexible width and
//! generic units from the kept cells, and plans the conversion before the owner
//! prepares any row-sized array.
pub(crate) mod flexible;

use numpy::datetime::{units::Nanoseconds, Datetime};
use numpy::{Element, PyArrayDescr, PyArrayDescrMethods, PyArrayMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::prelude::*;
use volas_core::numeric::{exact_into, ExactTarget, ExactValue};
use volas_core::{datetime::NAT, Column, ColumnView, DType, StrBuffer, Validity, VolasError};

use crate::array_like::NumpyKind;
use crate::errors::pyerr;
use crate::export_plan::Build;

type Instant = Datetime<Nanoseconds>;

/// Target dtype family for explicit export (`to_numpy(dtype=)`, `fill_into`, `exec(dtype=)`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub(crate) enum ExportFamily {
    Float,
    Integer,
    Bool,
    Instant,
    Duration,
    Text,
    Object,
}

/// Single owner of dtype-level explicit export admission before any row is read.
/// Refuses incompatible `(source dtype, target family)` pairs with `VolasError::DType`.
pub(crate) fn check_export(dtype: DType, target: ExportFamily) -> volas_core::Result<()> {
    match (dtype, target) {
        (DType::Utf8, ExportFamily::Float | ExportFamily::Integer | ExportFamily::Bool) => {
            Err(VolasError::DType("cannot export str values to non-text dtype".into()))
        }
        (DType::Utf8, ExportFamily::Instant | ExportFamily::Duration) => {
            Err(VolasError::DType("cannot export str values to temporal dtype".into()))
        }
        (DType::F32 | DType::F64, ExportFamily::Instant | ExportFamily::Duration) => {
            Err(VolasError::DType(
                "floating values cannot be exported as datetime or timedelta".into(),
            ))
        }
        (DType::Bool, ExportFamily::Instant | ExportFamily::Duration) => Err(VolasError::DType(
            "boolean values cannot be exported as datetime or timedelta".into(),
        )),
        (DType::Datetime, ExportFamily::Duration) => Err(VolasError::DType(
            "datetime values cannot be exported as timedelta".into(),
        )),
        (DType::Datetime, ExportFamily::Bool) => Err(VolasError::DType(
            "cannot convert datetime to bool".into(),
        )),
        _ => Ok(()),
    }
}

/// The export target category of a requested NumPy `dtype`, used by `numpy_export`
/// and `flexible` to decide missing-value support and flexible-width resolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ExportTarget {
    /// `kind` `f` / `c`: floating or complex (has native NaN).
    Float,
    /// `kind` `M` / `m`: datetime64 / timedelta64 (has native NaT).
    Temporal,
    /// `kind` `O`: Python object array (holds `volas.NA`).
    Object,
    /// Text or byte strings (`U` / `S`) with zero itemsize: sized from exported cells.
    UnsizedText,
    /// Any other fixed target (integer, bool, fixed-width text/bytes, custom)
    /// that has no native missing representation.
    Fixed,
}

/// Unwrap a subarray descriptor (`(shape,)base`) to its scalar element
/// descriptor (`.base`), matching `__array__` (`numpy_export::array_dtype`).
/// Non-subarray descriptors (including plain and structured void) are returned as is.
pub(crate) fn element_dtype<'py>(
    dtype: &Bound<'py, PyArrayDescr>,
) -> PyResult<Bound<'py, PyArrayDescr>> {
    if dtype.has_subarray() {
        Ok(dtype.as_any().getattr("base")?.cast_into::<PyArrayDescr>()?)
    } else {
        Ok(dtype.clone())
    }
}

/// Refuse any NumPy void descriptor (plain `V` / `V0` / sized void, structured /
/// record void with `fields`, and subarray wrappers around them) across all
/// export entries.
pub(crate) fn reject_void_dtype(dtype: &Bound<'_, PyArrayDescr>) -> PyResult<()> {
    let elem = element_dtype(dtype)?;
    if NumpyKind::of_dtype(&elem) == NumpyKind::Void || !elem.as_any().getattr("fields")?.is_none() {
        return Err(pyerr(VolasError::UnsupportedDType(format!(
            "NumPy void dtype {dtype} is not supported for export; raw bytes are available via .to_numpy().view(...)"
        ))));
    }
    Ok(())
}

impl ExportTarget {
    pub(crate) fn of(dt: &Bound<'_, PyArrayDescr>) -> PyResult<Self> {
        reject_void_dtype(dt)?;
        let elem = element_dtype(dt)?;
        Ok(match NumpyKind::of_dtype(&elem) {
            NumpyKind::Float | NumpyKind::Complex => ExportTarget::Float,
            NumpyKind::Instant | NumpyKind::Duration => ExportTarget::Temporal,
            NumpyKind::Object => ExportTarget::Object,
            NumpyKind::FixedText | NumpyKind::Bytes if elem.itemsize() == 0 => {
                ExportTarget::UnsizedText
            }
            NumpyKind::Signed
            | NumpyKind::Unsigned
            | NumpyKind::Bool
            | NumpyKind::FixedText
            | NumpyKind::VarText
            | NumpyKind::Bytes
            | NumpyKind::Other => ExportTarget::Fixed,
            NumpyKind::Void => unreachable!("reject_void_dtype refused void descriptors"),
        })
    }

    /// Whether the target has no representation for a missing value.
    pub(crate) fn has_no_na(self) -> bool {
        !matches!(self, ExportTarget::Float | ExportTarget::Temporal | ExportTarget::Object)
    }
}

/// The two targets whose cells volas writes itself.
#[derive(Clone, Copy)]
pub(crate) enum NativeTarget {
    Float64,
    DatetimeNs,
}

impl NativeTarget {
    /// The native target `requested` is exactly: same kind, size, byte order and
    /// unit. Every other descriptor converts through NumPy.
    pub(crate) fn of(requested: &Bound<'_, PyArrayDescr>) -> Option<Self> {
        let py = requested.py();
        if requested.is_equiv_to(&numpy::dtype::<f64>(py)) {
            Some(Self::Float64)
        } else if requested.is_equiv_to(&numpy::dtype::<Instant>(py)) {
            Some(Self::DatetimeNs)
        } else {
            None
        }
    }
}

/// Whether the typed pass reads this column. Text has no native cell: NumPy
/// parses it.
pub(crate) fn reads(col: &Column) -> bool {
    !matches!(col.view(), ColumnView::Str(..))
}

/// The columns as one `target` array, `shape` `(height, columns)` for a frame or
/// `(height,)` for the single column of a Series, the output `build` lists. Each
/// column is read once.
pub(crate) fn export<'py>(
    py: Python<'py>,
    build: &mut Build,
    target: NativeTarget,
    cols: &[Column],
    shape: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    match target {
        NativeTarget::Float64 => assemble(py, build, shape, cols, float_cells),
        NativeTarget::DatetimeNs => assemble(py, build, shape, cols, instant_cells),
    }
}

/// The destination of one column inside the row-major output.
struct Slots<'a, T> {
    cells: &'a mut [T],
    column: usize,
    width: usize,
}

impl<T> Slots<'_, T> {
    #[inline]
    fn write(self, values: impl Iterator<Item = T>) {
        if self.width == 1 {
            // A single column owns the whole buffer: a contiguous pass.
            for (slot, value) in self.cells.iter_mut().zip(values) {
                *slot = value;
            }
        } else {
            for (slot, value) in self.cells.iter_mut().skip(self.column).step_by(self.width).zip(values) {
                *slot = value;
            }
        }
    }
}

fn assemble<'py, T: Element>(
    py: Python<'py>,
    build: &mut Build,
    shape: &[usize],
    cols: &[Column],
    write: impl Fn(&Column, Slots<'_, T>),
) -> PyResult<Bound<'py, PyAny>> {
    let output = build.zeros::<T>(py, shape)?;
    {
        let mut owned = output.readwrite();
        let cells = owned.as_slice_mut()?;
        for (column, col) in cols.iter().enumerate() {
            write(col, Slots { cells: &mut *cells, column, width: cols.len() });
        }
    }
    Ok(output.into_any())
}

/// Cells of a nullable column: `cell` of each present value, `missing` elsewhere.
#[inline]
fn masked<S: Copy, T: Copy>(slots: Slots<'_, T>, values: &[S], valid: &Validity, missing: T, cell: impl Fn(S) -> T) {
    if valid.has_nulls() {
        slots.write((0..values.len()).map(|i| if valid.is_valid(i) { cell(values[i]) } else { missing }));
    } else {
        slots.write(values.iter().map(|&x| cell(x)));
    }
}

fn float_cells(col: &Column, slots: Slots<'_, f64>) {
    match col.view() {
        ColumnView::F64(v, valid) => masked(slots, v, valid, f64::NAN, |x| x),
        ColumnView::F32(v, valid) => masked(slots, v, valid, f64::NAN, f64::from),
        ColumnView::I64(v, valid) | ColumnView::Datetime(v, valid) => masked(slots, v, valid, f64::NAN, |x| x as f64),
        ColumnView::I32(v, valid) => masked(slots, v, valid, f64::NAN, f64::from),
        ColumnView::Bool(v, valid) => masked(slots, v, valid, f64::NAN, |x| f64::from(u8::from(x))),
        ColumnView::Str(..) => unreachable!("text converts through NumPy"),
    }
}

fn instant_cells(col: &Column, slots: Slots<'_, Instant>) {
    let at = Instant::from;
    match col.view() {
        ColumnView::Datetime(v, valid) | ColumnView::I64(v, valid) => masked(slots, v, valid, at(NAT), at),
        ColumnView::I32(v, valid) => masked(slots, v, valid, at(NAT), |x| at(i64::from(x))),
        ColumnView::Bool(..) | ColumnView::F64(..) | ColumnView::F32(..) | ColumnView::Str(..) => {
            unreachable!("unsupported instant conversion")
        }
    }
}

pub(crate) fn float_value(col: &Column, row: usize) -> f64 {
    match col.view() {
        ColumnView::Datetime(values, _) => values[row] as f64,
        _ => col.get_f64(row),
    }
}

pub(crate) fn exact_target(dtype: &Bound<'_, PyArrayDescr>) -> PyResult<Option<ExactTarget>> {
    let elem = element_dtype(dtype)?;
    let itemsize = elem.itemsize();
    Ok(match NumpyKind::of_dtype(&elem) {
        NumpyKind::Signed => Some(ExactTarget::Signed { bits: (itemsize * 8) as u16 }),
        NumpyKind::Unsigned => Some(ExactTarget::Unsigned { bits: (itemsize * 8) as u16 }),
        NumpyKind::Float => Some(float_target_from_bytes(itemsize)),
        NumpyKind::Complex => Some(float_target_from_bytes(itemsize / 2)),
        NumpyKind::Bool
        | NumpyKind::Instant
        | NumpyKind::Duration
        | NumpyKind::FixedText
        | NumpyKind::VarText
        | NumpyKind::Bytes
        | NumpyKind::Void
        | NumpyKind::Object
        | NumpyKind::Other => None,
    })
}

fn float_target_from_bytes(bytes: usize) -> ExactTarget {
    match bytes {
        2 => ExactTarget::Float16,
        4 => ExactTarget::F32,
        8 => ExactTarget::F64,
        _ => ExactTarget::FloatWide,
    }
}

fn export_family(requested: &Bound<'_, PyArrayDescr>) -> PyResult<ExportFamily> {
    reject_void_dtype(requested)?;
    let elem = element_dtype(requested)?;
    Ok(match NumpyKind::of_dtype(&elem) {
        NumpyKind::Float | NumpyKind::Complex => ExportFamily::Float,
        NumpyKind::Signed | NumpyKind::Unsigned => ExportFamily::Integer,
        NumpyKind::Bool => ExportFamily::Bool,
        NumpyKind::Instant => ExportFamily::Instant,
        NumpyKind::Duration => ExportFamily::Duration,
        NumpyKind::Object => ExportFamily::Object,
        NumpyKind::FixedText | NumpyKind::VarText | NumpyKind::Bytes | NumpyKind::Other => {
            ExportFamily::Text
        }
        NumpyKind::Void => unreachable!("reject_void_dtype refused void descriptors"),
    })
}

/// Delegate dtype-level export admission to [`check_export`],
/// attaching caller-specific text context when a string column is rejected.
pub(crate) fn admit_dtypes<'a>(
    requested: &Bound<'_, PyArrayDescr>,
    dtypes: impl IntoIterator<Item = (DType, Option<&'a str>)>,
    refuse_text: impl FnOnce(Option<&'a str>) -> String,
) -> PyResult<()> {
    let family = export_family(requested)?;
    let mut first_err: Option<VolasError> = None;
    for (dtype, name) in dtypes {
        if let Err(err) = check_export(dtype, family) {
            if dtype == DType::Utf8 {
                return Err(pyerr(err.with_message(refuse_text(name))));
            }
            if first_err.is_none() {
                first_err = Some(err);
            }
        }
    }
    if let Some(err) = first_err {
        return Err(pyerr(err));
    }
    Ok(())
}

/// Admit a fill before any row is read. A flexible descriptor defers conversion
/// to its resolved width or unit but can already reject an incompatible scalar type.
pub(crate) fn prepare_fill<'py>(
    dtype: &Bound<'py, PyArrayDescr>,
    fill: Option<&Bound<'py, PyAny>>,
    infer: bool,
    budget: &volas_core::budget::MemoryBudget,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Some(fill) = fill else { return Ok(None) };
    if infer {
        flexible::admit_static_fill(fill, dtype)?;
        Ok(None)
    } else if !dtype.has_subarray() && ExportTarget::of(dtype)? == ExportTarget::Object {
        Ok(Some(fill.clone()))
    } else {
        flexible::admit_fill(fill, dtype, budget).map(Some)
    }
}

pub(crate) fn check_float(
    col: &Column,
    rows: std::ops::Range<usize>,
    target: ExactTarget,
    column_name: Option<&str>,
) -> PyResult<()> {
    let map_err = |err: VolasError| crate::pyerr(err.with_optional_column(column_name));
    match col.view() {
        ColumnView::Datetime(values, _) | ColumnView::I64(values, _) => {
            for row in rows.filter(|&row| col.is_valid(row)) {
                exact_into(ExactValue::Int(i128::from(values[row])), target).map_err(&map_err)?;
            }
            Ok(())
        }
        ColumnView::I32(values, _) => {
            if matches!(target, ExactTarget::F64 | ExactTarget::FloatWide) {
                return Ok(());
            }
            for row in rows.filter(|&row| col.is_valid(row)) {
                exact_into(ExactValue::Int(i128::from(values[row])), target).map_err(&map_err)?;
            }
            Ok(())
        }
        ColumnView::F64(values, _) => {
            if matches!(target, ExactTarget::Float16 | ExactTarget::F32) {
                for row in rows.filter(|&row| col.is_valid(row)) {
                    exact_into(ExactValue::Float(values[row]), target).map_err(&map_err)?;
                }
            }
            Ok(())
        }
        ColumnView::F32(values, _) => {
            if matches!(target, ExactTarget::Float16) {
                for row in rows.filter(|&row| col.is_valid(row)) {
                    exact_into(ExactValue::Float(f64::from(values[row])), target).map_err(&map_err)?;
                }
            }
            Ok(())
        }
        ColumnView::Bool(..) => Ok(()),
        ColumnView::Str(..) => check_export(col.dtype(), ExportFamily::Float)
            .map_err(|err| crate::pyerr(err.with_optional_column(column_name))),
    }
}

/// Validate that `text` is pure ASCII for a NumPy byte-string (`S`) target.
/// Single owner of the ASCII-only bytes-target rule for both column values and `na_value`.
pub(crate) fn check_ascii_bytes(
    text: &str,
    row: Option<usize>,
    dtype: &Bound<'_, PyArrayDescr>,
    column_name: Option<&str>,
) -> PyResult<()> {
    if text.is_ascii() {
        Ok(())
    } else {
        let what = match row {
            Some(row) => format!("value at row {row}"),
            None => "na_value".to_string(),
        };
        Err(crate::pyerr(
            VolasError::InvalidCastValue(format!(
                "{what} contains non-ASCII text and cannot be encoded as {dtype}"
            ))
            .with_optional_column(column_name),
        ))
    }
}

/// Convert `na_value` for a boolean target (`dtype='?'` / `'bool'`):
/// `bool` as is, `int`/`float` by truthiness (`0` → `False`, nonzero → `True`),
/// every other type (including `str`) refused with `DTypeError`.
pub(crate) fn bool_na_value(fill: &Bound<'_, PyAny>) -> PyResult<bool> {
    if crate::convert::is_bool_scalar(fill) {
        return fill.extract::<bool>();
    }
    if let Ok(array) = fill.cast::<PyUntypedArray>() {
        if array.ndim() == 0 && NumpyKind::of_dtype(&array.dtype()) == NumpyKind::Bool {
            return crate::cell_scalar::normalize_numpy_scalar(array)?.extract::<bool>();
        }
    }
    if let Some(int) = crate::convert::index_integer(fill)? {
        return Ok(!matches!(
            crate::array_like::py_int_range(&int),
            crate::array_like::PyIntRange::Exact(0)
        ));
    }
    match crate::convert::try_extract_real(fill)? {
        Some(value) => exact_into(ExactValue::Float(value), ExactTarget::Bool)
            .map(volas_core::numeric::ExactConverted::as_bool)
            .map_err(crate::pyerr),
        None => Err(crate::pyerr(VolasError::DType(
            "na_value for bool target must be a bool, int, or float".into(),
        ))),
    }
}

pub(crate) fn admit_values(
    col: &Column,
    requested: &Bound<'_, PyArrayDescr>,
    column_name: Option<&str>,
) -> PyResult<()> {
    let elem = element_dtype(requested)?;
    let kind = NumpyKind::of_dtype(&elem);
    match kind {
        NumpyKind::Float | NumpyKind::Complex => {
            let target = exact_target(&elem)?.expect("float/complex target has an ExactTarget");
            check_float(col, 0..col.len(), target, column_name)
        }
        NumpyKind::Bool => match col.view() {
            ColumnView::I64(..) | ColumnView::I32(..) | ColumnView::Bool(..) => Ok(()),
            ColumnView::F64(..) | ColumnView::F32(..) => col
                .check_float_to_bool()
                .map_err(|err| crate::pyerr(err.with_optional_column(column_name))),
            ColumnView::Datetime(..) | ColumnView::Str(..) => {
                check_export(col.dtype(), ExportFamily::Bool)
                    .map_err(|err| crate::pyerr(err.with_optional_column(column_name)))
            }
        },
        NumpyKind::Signed | NumpyKind::Unsigned => {
            let target = exact_target(&elem)?.expect("integer target has an ExactTarget");
            for row in (0..col.len()).filter(|&row| col.is_valid(row)) {
                let value = match col.view() {
                    ColumnView::Datetime(values, _) | ColumnView::I64(values, _) => {
                        ExactValue::Int(i128::from(values[row]))
                    }
                    ColumnView::I32(values, _) => ExactValue::Int(i128::from(values[row])),
                    ColumnView::Bool(values, _) => ExactValue::Int(i128::from(values[row])),
                    ColumnView::F64(values, _) => ExactValue::Float(values[row]),
                    ColumnView::F32(values, _) => ExactValue::Float(f64::from(values[row])),
                    ColumnView::Str(..) => {
                        return check_export(col.dtype(), ExportFamily::Integer)
                            .map_err(|err| crate::pyerr(err.with_optional_column(column_name)));
                    }
                };
                exact_into(value, target).map_err(|err| crate::pyerr(err.with_optional_column(column_name)))?;
            }
            Ok(())
        }
        NumpyKind::Instant | NumpyKind::Duration => {
            if let ColumnView::I64(values, valid) = col.view() {
                for row in (0..values.len()).filter(|&row| valid.is_valid(row)) {
                    if values[row] == NAT {
                        return Err(crate::pyerr(
                            VolasError::Overflow("an integer value would become NaT".into())
                                .with_optional_column(column_name),
                        ));
                    }
                }
            }
            Ok(())
        }
        NumpyKind::Bytes => {
            if let ColumnView::Str(text, valid) = col.view() {
                for row in (0..text.len()).filter(|&row| valid.is_valid(row)) {
                    check_ascii_bytes(text.get(row), Some(row), requested, column_name)?;
                }
            }
            Ok(())
        }
        NumpyKind::Void => reject_void_dtype(requested),
        NumpyKind::FixedText | NumpyKind::VarText
        | NumpyKind::Object | NumpyKind::Other => Ok(()),
    }
}

/// A fixed-width text descriptor whose cells volas writes from a text column
/// itself, with no Python object: NumPy's own conversion of a str object to it
/// is reproduced cell by cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TextCells {
    /// `U<n>` in native byte order: each cell's first `n` code points, one
    /// UCS-4 unit each, zero-padded.
    Unicode { width: usize },
    /// `S<n>`: each cell's first `n` bytes, zero-padded. NumPy encodes a str
    /// object to bytes as ASCII, so only a column whose kept cells are ASCII
    /// is written here; any other converts through NumPy, which refuses it.
    Bytes { width: usize },
}

impl TextCells {
    /// The direct write of the kept cells of `col` (its present ones when
    /// `masked`) into `resolved`, when they are text and the descriptor is a
    /// plain fixed-width `U` in native byte order or `S`. A subarray or a
    /// swapped descriptor converts through NumPy.
    pub(crate) fn of(col: &Column, masked: bool, resolved: &Bound<'_, PyArrayDescr>) -> Option<Self> {
        let ColumnView::Str(text, valid) = col.view() else { return None };
        if resolved.has_subarray() || resolved.is_native_byteorder() == Some(false) {
            return None;
        }
        match NumpyKind::of_dtype(resolved) {
            NumpyKind::FixedText => Some(Self::Unicode { width: resolved.itemsize() / 4 }),
            NumpyKind::Bytes => {
                let ascii = (0..text.len()).filter(|&i| !masked || valid.is_valid(i)).all(|i| text.get(i).is_ascii());
                ascii.then_some(Self::Bytes { width: resolved.itemsize() })
            }
            NumpyKind::Bool | NumpyKind::Signed | NumpyKind::Unsigned | NumpyKind::Float | NumpyKind::Complex
            | NumpyKind::Instant | NumpyKind::Duration | NumpyKind::VarText | NumpyKind::Void
            | NumpyKind::Object | NumpyKind::Other => None,
        }
    }

    /// Bytes of one written cell.
    fn itemsize(self) -> usize {
        match self {
            Self::Unicode { width } => 4 * width,
            Self::Bytes { width } => width,
        }
    }

    /// Write column `column` of the `width`-column C-contiguous `output`
    /// (1-D when `width` is 1) from `text`: each present cell, and zeros at a
    /// missing one (which the owner then fills).
    pub(crate) fn write(self, output: &Bound<'_, PyAny>, text: &StrBuffer, valid: &Validity, column: usize, width: usize) -> PyResult<()> {
        let array = output.cast::<PyUntypedArray>()?;
        let item = self.itemsize();
        let rows = text.len();
        // SAFETY: `array` is a valid `PyUntypedArray` bound to the current GIL lifetime.
        let writeable = unsafe { ((*array.as_array_ptr()).fields.flags & numpy::npyffi::NPY_ARRAY_WRITEABLE) != 0 };
        if array.dtype().itemsize() != item
            || !array.is_c_contiguous()
            || !writeable
            || width == 0
            || column >= width
            || rows.checked_mul(width) != Some(array.len())
        {
            return Err(crate::errors::runtime_err(
                "export departs from its admitted plan: a text write misses its output",
            ));
        }
        if item == 0 || rows == 0 {
            return Ok(());
        }
        // SAFETY: `output` is a C-contiguous array of `rows * width` cells of
        // `item` bytes (checked above). The caller owns the output and creates
        // its column view after the write. No Rust borrow of its data is live,
        // the GIL is held, and the write loop makes no Python calls.
        // Cell `(row, column)` starts at `(row * width + column) * item`.
        let data = unsafe { (*array.as_array_ptr()).fields.data.cast::<u8>() };
        for row in 0..rows {
            // SAFETY: the cell lies inside the checked buffer (see above).
            let cell = unsafe { std::slice::from_raw_parts_mut(data.add((row * width + column) * item), item) };
            cell.fill(0);
            if !valid.is_valid(row) {
                continue;
            }
            let s = text.get(row);
            match self {
                Self::Unicode { width: chars } => {
                    for (slot, c) in cell.chunks_exact_mut(4).zip(s.chars().take(chars)) {
                        slot.copy_from_slice(&(c as u32).to_ne_bytes());
                    }
                }
                Self::Bytes { width: bytes } => {
                    let kept = &s.as_bytes()[..s.len().min(bytes)];
                    cell[..kept.len()].copy_from_slice(kept);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::types::PyAnyMethods;
    use pyo3::Python;

    #[test]
    fn text_cells_write_rejects_zero_width_and_readonly_output() {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let np = py.import("numpy").unwrap();
            let empty_out = np.call_method1("empty", (0usize, "S1")).unwrap();
            let empty_text = StrBuffer::from_vec(Vec::new());
            let err = TextCells::Bytes { width: 1 }
                .write(&empty_out, &empty_text, &Validity::dense(), 0, 0)
                .expect_err("width == 0 must be rejected");
            assert!(
                err.to_string().contains("export departs from its admitted plan"),
                "unexpected error: {err}"
            );

            let readonly_out = np.call_method1("zeros", (1usize, "S1")).unwrap();
            readonly_out
                .getattr("flags")
                .unwrap()
                .setattr("writeable", false)
                .unwrap();
            let one_text = StrBuffer::from_vec(vec!["a".to_string()]);
            let err = TextCells::Bytes { width: 1 }
                .write(&readonly_out, &one_text, &Validity::dense(), 0, 1)
                .expect_err("read-only output must be rejected");
            assert!(
                err.to_string().contains("export departs from its admitted plan"),
                "unexpected error: {err}"
            );
        });
    }
}
