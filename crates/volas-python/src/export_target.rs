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
use pyo3::exceptions::{PyOverflowError, PyTypeError};
use pyo3::prelude::*;
use volas_core::{datetime::NAT, Column, ColumnView, Scalar, StrBuffer, Validity};

use crate::array_like::NumpyKind;
use crate::export_plan::Build;

type Instant = Datetime<Nanoseconds>;

/// The family of a NumPy export `dtype`, decided by the kind of NumPy's own
/// resolution of the spelling ([`NumpyKind`] of `numpy.dtype(dtype)`) — so `'f8'`,
/// `'d'`, `'<f8'` and `'float64'` all land in one family, never by matching the
/// spelling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ExportTarget {
    /// `kind` `f` / `c`: floating or complex.
    Float,
    /// `kind` `i` / `u`: signed / unsigned integer.
    Integer,
    /// `kind` `b`.
    Bool,
    /// `kind` `M` / `m`: datetime64 / timedelta64.
    Temporal,
    /// `kind` `O`.
    Object,
    /// Text or byte strings (`U` / `S`) with zero itemsize: sized from the exported
    /// cells. An unsized void (`V`) is a record, never sized from cells.
    UnsizedText,
    /// Any other kind (including fixed-width text, records and custom dtypes).
    Other,
}

impl ExportTarget {
    pub(crate) fn of(dt: &Bound<'_, PyArrayDescr>) -> Self {
        match NumpyKind::of_dtype(dt) {
            NumpyKind::Float | NumpyKind::Complex => ExportTarget::Float,
            NumpyKind::Signed | NumpyKind::Unsigned => ExportTarget::Integer,
            NumpyKind::Bool => ExportTarget::Bool,
            NumpyKind::Instant | NumpyKind::Duration => ExportTarget::Temporal,
            NumpyKind::Object => ExportTarget::Object,
            NumpyKind::FixedText | NumpyKind::Bytes if dt.itemsize() == 0 => {
                ExportTarget::UnsizedText
            }
            NumpyKind::FixedText | NumpyKind::VarText | NumpyKind::Bytes | NumpyKind::Void | NumpyKind::Other => ExportTarget::Other,
        }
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
        ColumnView::Bool(v, valid) => masked(slots, v, valid, at(NAT), |x| at(i64::from(x))),
        ColumnView::F64(..) | ColumnView::F32(..) | ColumnView::Str(..) => unreachable!("unsupported instant conversion"),
    }
}

pub(crate) fn float_value(col: &Column, row: usize) -> f64 {
    match col.view() {
        ColumnView::Datetime(values, _) => values[row] as f64,
        _ => col.get_f64(row),
    }
}

fn int_bits(value: i128) -> u32 {
    let bits = value.unsigned_abs();
    if bits == 0 { 0 } else { u128::BITS - bits.leading_zeros() - bits.trailing_zeros() }
}

fn float_exact(value: f64, digits: u32) -> bool {
    if !value.is_finite() || digits >= 53 {
        return true;
    }
    if digits >= 24 {
        return f64::from(value as f32) == value;
    }
    if value == 0.0 {
        return true;
    }
    // Half precision has 11 significant bits and a smallest subnormal of 2^-24.
    let bits = value.abs().to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32 - 1023;
    let mantissa = (bits & ((1_u64 << 52) - 1)) | (1_u64 << 52);
    (-24..=15).contains(&exponent)
        && 53 - mantissa.trailing_zeros() <= (exponent + 25).min(11) as u32
}

pub(crate) fn check_float(col: &Column, rows: std::ops::Range<usize>, digits: u32) -> PyResult<()> {
    if matches!(col.view(), ColumnView::Str(..)) {
        return Err(PyTypeError::new_err("cannot convert text to a floating dtype"));
    }
    if matches!(col.view(), ColumnView::F32(..)) && digits >= 24
        || matches!(col.view(), ColumnView::F64(..)) && digits >= 53
        || matches!(col.view(), ColumnView::Bool(..))
    {
        return Ok(());
    }
    for row in rows.filter(|&row| col.is_valid(row)) {
        let exact = match col.view() {
            ColumnView::Datetime(v, _) | ColumnView::I64(v, _) => int_bits(i128::from(v[row])) <= digits,
            ColumnView::I32(v, _) => int_bits(i128::from(v[row])) <= digits,
            ColumnView::F64(v, _) => float_exact(v[row], digits),
            ColumnView::F32(v, _) => float_exact(f64::from(v[row]), digits),
            ColumnView::Bool(..) => true,
            ColumnView::Str(..) => unreachable!("text was refused before numeric admission"),
        };
        if !exact || (digits == 11 && float_value(col, row).is_finite() && float_value(col, row).abs() > 65504.0) {
            return Err(PyOverflowError::new_err(format!("value at row {row} is not exactly representable in the floating dtype")));
        }
    }
    Ok(())
}

fn integer_value(col: &Column, row: usize) -> PyResult<i128> {
    if let ColumnView::Datetime(values, _) = col.view() {
        return Ok(i128::from(values[row]));
    }
    let value = match col.numeric_scalar_at(row).map_err(crate::pyerr)? {
        Scalar::I64(x) => return Ok(i128::from(x)),
        Scalar::I32(x) => return Ok(i128::from(x)),
        Scalar::Bool(x) => return Ok(i128::from(x)),
        Scalar::F64(x) => x,
        Scalar::F32(x) => f64::from(x),
        Scalar::NA(_) => unreachable!("conversion reads only valid cells"),
    };
    if !value.is_finite() {
        return Err(PyTypeError::new_err(format!("the integer dtype cannot represent the value at row {row}")));
    }
    if value.fract() != 0.0 || (value == 0.0 && value.is_sign_negative()) {
        return Err(PyOverflowError::new_err(format!("value at row {row} is not an exact integer")));
    }
    if value < i64::MIN as f64 || value >= 2_f64.powi(64) {
        return Err(PyOverflowError::new_err(format!("value at row {row} is outside the integer dtype range")));
    }
    Ok(value as i128)
}

pub(crate) fn admit_values(col: &Column, requested: &Bound<'_, PyArrayDescr>) -> PyResult<()> {
    let kind = NumpyKind::of_dtype(requested);
    let width = requested.itemsize() * 8;
    match kind {
        NumpyKind::Float | NumpyKind::Complex => {
            if col.dtype() == volas_core::DType::Utf8 {
                return Ok(());
            }
            let real = if kind == NumpyKind::Complex { width / 2 } else { width };
            let digits = match real { 16 => 11, 32 => 24, 64 => 53, _ => 53 };
            check_float(col, 0..col.len(), digits)
        }
        NumpyKind::Bool | NumpyKind::Signed | NumpyKind::Unsigned => {
            if col.dtype() == volas_core::DType::Utf8 {
                return Ok(());
            }
            let (min, max) = if kind == NumpyKind::Bool {
                (0, 1)
            } else if kind == NumpyKind::Unsigned {
                (0, (1_i128 << width) - 1)
            } else {
                (-(1_i128 << (width - 1)), (1_i128 << (width - 1)) - 1)
            };
            for row in (0..col.len()).filter(|&row| col.is_valid(row)) {
                let value = integer_value(col, row)?;
                if !(min..=max).contains(&value) {
                    return Err(PyOverflowError::new_err(format!("value at row {row} is outside the range of {requested}")));
                }
            }
            Ok(())
        }
        NumpyKind::Instant | NumpyKind::Duration => {
            if col.dtype().is_float() {
                return Err(PyTypeError::new_err("floating values cannot be exported as datetime or timedelta"));
            }
            if matches!(col.view(), ColumnView::I64(..)) {
                for row in (0..col.len()).filter(|&row| col.is_valid(row)) {
                    if integer_value(col, row)? == i128::from(NAT) {
                        return Err(PyOverflowError::new_err("an integer value would become NaT"));
                    }
                }
            }
            Ok(())
        }
        NumpyKind::FixedText | NumpyKind::VarText | NumpyKind::Bytes | NumpyKind::Void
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
        if array.dtype().itemsize() != item
            || !array.is_c_contiguous()
            || array.len() != rows * width
            || column >= width.max(1)
        {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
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
