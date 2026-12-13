//! A 2-D NumPy array admitted as a destination Rust writes in place (`fill_into`'s
//! `out=`): aligned, writable, whole-element strides, and no element reached through
//! two indices.

use numpy::{Element, PyArray2, PyArrayMethods, PyReadwriteArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;

/// Whether two indices of a 2-D view reach one element — decided exactly, in constant
/// space (`fill_into` is a per-bar export). Crossing address spans are not shared
/// elements: `(3, 2)` stepping `(2, 3)` reaches 0, 3, 2, 5, 4, 7, each once.
///
/// The rule. Cells `(i, j)` and `(i', j')` meet iff `d·s = e·t` for `d = i − i'`,
/// `e = j' − j`, not both zero, with `|d| < rows`, `|e| < columns` and `s`, `t` the
/// row and column strides. `d` and `e` range over intervals symmetric about zero, so a
/// stride's sign changes nothing: take `a = |s|`, `b = |t|`. A view of no cell reaches
/// none; an axis of one cell has `d = 0` (or `e = 0`), so the other axis meets itself
/// iff it has more than one cell and a zero stride. With both axes longer than one cell, a zero
/// stride meets (`d = 1, e = 0`). Otherwise let `g = gcd(a, b)`: `d·(a/g) = e·(b/g)`
/// with `a/g`, `b/g` coprime forces `b/g | d` and `a/g | e`, so every solution is
/// `(d, e) = k·(b/g, a/g)`, and a non-zero one fits iff `b/g < rows` and `a/g < columns`.
/// The rule holds for strides in bytes as for strides in elements (a common factor
/// cancels in `b/g`, `a/g`).
fn aliased(shape: &[usize], strides: &[isize]) -> bool {
    let (rows, columns) = (shape[0], shape[1]);
    let (a, b) = (strides[0].unsigned_abs(), strides[1].unsigned_abs());
    if rows == 0 || columns == 0 {
        return false;
    }
    if rows == 1 || columns == 1 {
        return (rows > 1 && a == 0) || (columns > 1 && b == 0);
    }
    if a == 0 || b == 0 {
        return true;
    }
    let g = gcd(a, b);
    b / g < rows && a / g < columns
}

/// The greatest common divisor of two non-zero numbers (Euclid).
fn gcd(mut x: usize, mut y: usize) -> usize {
    while y != 0 {
        (x, y) = (y, x % y);
    }
    x
}

/// A 2-D NumPy array admitted as a destination Rust writes in place ([`numpy_output`]),
/// borrowed for writing while it lives. Its cells are seen as Rust views only when it
/// has at least one ([`NumpyOutput::cells`]).
pub(crate) struct NumpyOutput<'py, T: Element>(PyReadwriteArray2<'py, T>);

impl<'py, T: Element> NumpyOutput<'py, T> {
    /// The destination's shape, as NumPy describes it.
    pub(crate) fn shape(&self) -> &[usize] {
        self.0.shape()
    }

    /// The destination's cells, seen one column at a time; `None` when it has no cell.
    /// NumPy describes an array of no cell with a start and strides that vouch for
    /// nothing (`np.empty((3, 0))` steps `(0, 8)`, a reversed one points past its
    /// allocation), so no Rust view of one is ever formed — there is nothing to write.
    pub(crate) fn cells(&mut self) -> Option<NumpyCells<'_, T>> {
        let (shape, strides) = (self.0.shape(), self.0.strides());
        let (rows, columns) = (shape[0], shape[1]);
        if rows == 0 || columns == 0 {
            return None;
        }
        let (row_step, column_step) = (strides[0], strides[1]);
        let start = self.0.data().cast::<u8>();
        Some(NumpyCells { start, rows, columns, row_step, column_step, _out: std::marker::PhantomData })
    }
}

/// The cells of an admitted destination of at least one cell ([`NumpyOutput::cells`]),
/// mutably borrowed from it. A column is a 1-D Rust view: the destination as one 2-D
/// view would put an interleaved layout that holds each cell once (`(3, 2)` stepping
/// `(2, 3)` elements) through ndarray's span test, which refuses crossing spans.
pub(crate) struct NumpyCells<'a, T> {
    start: *mut u8,
    rows: usize,
    columns: usize,
    row_step: isize,
    column_step: isize,
    _out: std::marker::PhantomData<&'a mut T>,
}

impl<T> NumpyCells<'_, T> {
    /// Column `j`'s cells, top to bottom, as a Rust view borrowed from `self`.
    pub(crate) fn column_mut(&mut self, j: usize) -> Option<ndarray::ArrayViewMut1<'_, T>> {
        use ndarray::ShapeBuilder;
        if j >= self.columns {
            return None;
        }
        let step = self.row_step.unsigned_abs() / std::mem::size_of::<T>();
        // SAFETY: NumPy's own description of the live destination [`numpy_output`]
        // admitted — aligned, whole-element strides, no element reached through two
        // indices ([`aliased`]) — written only through this view while `self` (and the
        // array's writable borrow it extends) is held. Cell `(i, j)` lies `i · row_step +
        // j · column_step` bytes from `start`, so the column's lowest cell is row 0, or
        // its last row when the row stride is negative; a column of `rows ≥ 1` cells at
        // that start, stepping `|row_step|`, is exactly the column's cells.
        let mut column = unsafe {
            let top = self.start.offset(j as isize * self.column_step);
            let low = if self.row_step < 0 { top.offset(self.row_step * (self.rows as isize - 1)) } else { top };
            ndarray::ArrayViewMut1::from_shape_ptr(self.rows.strides(step), low.cast::<T>())
        };
        if self.row_step < 0 {
            column.invert_axis(ndarray::Axis(0));
        }
        Some(column)
    }
}

/// A 2-D NumPy array of exactly `T` as a destination Rust writes in place (`None` for any
/// other value). A read-only array, one whose start or strides Rust cannot see as `T`
/// values (unaligned, strides not whole elements), or one two of whose indices reach
/// one element ([`aliased`]) is refused: the caller asked for its own buffer to be
/// filled. Any other layout — C or Fortran order, negative or skipping strides — is
/// written in place.
pub(crate) fn numpy_output<'py, T: Element>(out: &Bound<'py, PyAny>, what: &str) -> PyResult<Option<NumpyOutput<'py, T>>> {
    let Ok(array) = out.cast::<PyArray2<T>>() else { return Ok(None) };
    let size = std::mem::size_of::<T>() as isize;
    let strides = array.strides();
    let shape = array.shape();
    let whole = strides.iter().all(|s| s % size == 0);
    if !(array.data() as usize).is_multiple_of(std::mem::align_of::<T>()) || !whole {
        return Err(crate::errors::val_err(format!(
            "{what} must be an aligned array whose strides are whole elements; pass a regular array"
        )));
    }
    let (rows, columns) = (shape[0], shape[1]);
    let (row_step, column_step) = (strides[0], strides[1]);
    if row_step == isize::MIN || column_step == isize::MIN {
        return Err(crate::errors::val_err(format!(
            "{what} stride exceeds the addressable range"
        )));
    }
    if rows > 0 && columns > 0 {
        crate::numpy_input::check_stride_range(rows, row_step, what)?;
        crate::numpy_input::check_stride_range(columns, column_step, what)?;
        let row_span = (rows - 1) as isize * row_step;
        let col_span = (columns - 1) as isize * column_step;
        if row_span.checked_add(col_span).is_none()
            || row_span.checked_sub(col_span).is_none()
            || col_span.checked_sub(row_span).is_none()
        {
            return Err(crate::errors::val_err(format!(
                "{what} stride exceeds the addressable range"
            )));
        }
    }
    let writing = array.try_readwrite().map_err(|_| crate::errors::val_err(format!("{what} must be writeable")))?;
    if aliased(shape, strides) {
        return Err(crate::errors::val_err(format!(
            "{what} reaches one element through two indices (a zero or overlapping stride); pass an array that holds every cell once"
        )));
    }
    Ok(Some(NumpyOutput(writing)))
}

#[cfg(test)]
mod tests {
    use super::aliased;
    use std::collections::HashSet;

    /// Whether two cells of `shape` stepping `strides` share an address, by listing them.
    fn listed(shape: [usize; 2], strides: [isize; 2]) -> bool {
        let mut seen = HashSet::new();
        for i in 0..shape[0] as isize {
            for j in 0..shape[1] as isize {
                if !seen.insert(i * strides[0] + j * strides[1]) {
                    return true;
                }
            }
        }
        false
    }

    #[test]
    fn the_overlap_rule_agrees_with_listing_every_address() {
        for rows in 0..7 {
            for columns in 0..7 {
                for a in -13..=13 {
                    for b in -13..=13 {
                        for size in [1, 4, 8] {
                            let strides = [a * size, b * size];
                            assert_eq!(aliased(&[rows, columns], &strides), listed([rows, columns], strides), "{rows}x{columns} {strides:?}");
                        }
                    }
                }
            }
        }
        assert!(!aliased(&[3, 2], &[16, 24]), "interleaved spans hold each cell once");
        assert!(aliased(&[3, 2], &[8, 16]), "cells (2, 0) and (0, 1) meet");
    }
}
