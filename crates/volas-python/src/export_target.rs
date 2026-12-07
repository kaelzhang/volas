//! Export targets: the family a requested NumPy dtype belongs to, and the two
//! native targets (`float64`, `datetime64[ns]`) whose cells volas writes itself.
//!
//! For a native target the explicit-dtype export owner
//! (`numpy_export::columns_to_numpy_with`) reads every column once, in one typed
//! pass, straight into its slice of the output. The missing rule between the
//! two representations lives here: an instant that is `NaT` is `NaN` as a float,
//! and a float that names no instant (`NaN`, `±inf`) is `NaT`. A missing integer
//! / bool cell takes the target's missing value. The owner applies a caller's
//! fill afterwards.
//!
//! Every other target converts through NumPy. [`flexible`] routes its columns,
//! resolves flexible width and generic units from the kept cells, and admits
//! the conversion before the owner prepares any row-sized array.
pub(crate) mod flexible;

use numpy::datetime::{units::Nanoseconds, Datetime};
use numpy::npyffi::NPY_TYPES;
use numpy::{Element, PyArrayDescr, PyArrayDescrMethods, PyArrayMethods};
use pyo3::prelude::*;
use volas_core::{datetime::NAT, Column, ColumnView, Validity};

use crate::array_like::NumpyKind;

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
    /// Any other kind (fixed-width text, records, subarrays).
    Other,
}

impl ExportTarget {
    pub(crate) fn of(dt: &Bound<'_, PyArrayDescr>) -> ExportTarget {
        match NumpyKind::of_dtype(dt) {
            NumpyKind::Float | NumpyKind::Complex => ExportTarget::Float,
            NumpyKind::Signed | NumpyKind::Unsigned => ExportTarget::Integer,
            NumpyKind::Bool => ExportTarget::Bool,
            NumpyKind::Instant | NumpyKind::Duration => ExportTarget::Temporal,
            NumpyKind::Object => ExportTarget::Object,
            NumpyKind::Text | NumpyKind::Binary
                if dt.itemsize() == 0 && dt.num() != NPY_TYPES::NPY_VOID as std::ffi::c_int =>
            {
                ExportTarget::UnsizedText
            }
            NumpyKind::Text | NumpyKind::Binary | NumpyKind::Other => ExportTarget::Other,
        }
    }

    /// Whether the target has no representation for a missing value.
    pub(crate) fn has_no_na(self) -> bool {
        matches!(self, ExportTarget::Integer | ExportTarget::Bool)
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

/// The columns as one `target` array: `(height, columns)` for a frame, `(height,)`
/// for the single column of a Series. Each column is read once.
pub(crate) fn export<'py>(
    py: Python<'py>,
    target: NativeTarget,
    cols: &[Column],
    height: usize,
    frame: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let shape_2d = [height, cols.len()];
    let shape = if frame { &shape_2d[..] } else { &shape_2d[..1] };
    match target {
        NativeTarget::Float64 => assemble(py, shape, cols, float_cells),
        NativeTarget::DatetimeNs => assemble(py, shape, cols, instant_cells),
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
    shape: &[usize],
    cols: &[Column],
    write: impl Fn(&Column, Slots<'_, T>),
) -> PyResult<Bound<'py, PyAny>> {
    let output = crate::numpy_array::zeros::<T>(py, shape)?;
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
        slots.write(values.iter().enumerate().map(|(i, &x)| if valid.is_valid(i) { cell(x) } else { missing }));
    } else {
        slots.write(values.iter().map(|&x| cell(x)));
    }
}

fn float_cells(col: &Column, slots: Slots<'_, f64>) {
    match col.view() {
        ColumnView::F64(v) => slots.write(v.iter().copied()),
        ColumnView::F32(v) => slots.write(v.iter().map(|&x| f64::from(x))),
        ColumnView::I64(v, valid) => masked(slots, v, valid, f64::NAN, |x| x as f64),
        ColumnView::I32(v, valid) => masked(slots, v, valid, f64::NAN, f64::from),
        ColumnView::Bool(v, valid) => masked(slots, v, valid, f64::NAN, |x| f64::from(u8::from(x))),
        ColumnView::Datetime(v) => slots.write(v.iter().map(|&x| if x == NAT { f64::NAN } else { x as f64 })),
        ColumnView::Str(..) => unreachable!("text converts through NumPy"), // LCOV_EXCL_LINE
    }
}

fn instant_cells(col: &Column, slots: Slots<'_, Instant>) {
    let at = Instant::from;
    match col.view() {
        ColumnView::Datetime(v) => slots.write(v.iter().map(|&x| at(x))),
        ColumnView::I64(v, valid) => masked(slots, v, valid, at(NAT), at),
        ColumnView::I32(v, valid) => masked(slots, v, valid, at(NAT), |x| at(i64::from(x))),
        ColumnView::Bool(v, valid) => masked(slots, v, valid, at(NAT), |x| at(i64::from(x))),
        ColumnView::F64(v) => slots.write(v.iter().map(|&x| at(instant_of(x)))),
        ColumnView::F32(v) => slots.write(v.iter().map(|&x| at(instant_of(f64::from(x))))),
        ColumnView::Str(..) => unreachable!("text converts through NumPy"), // LCOV_EXCL_LINE
    }
}

/// The epoch-nanosecond count a float names: its integral part, held at the
/// `int64` bounds when it lies outside them. `NaN` and `±inf` name none: `NaT`.
#[inline]
fn instant_of(x: f64) -> i64 {
    if x.is_finite() { x as i64 } else { NAT }
}
