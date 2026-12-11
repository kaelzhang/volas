//! Element-wise comparison between `PyTimestamp` and NumPy `ndarray` operands.

use pyo3::prelude::*;
use volas_core::{datetime, CmpOp};

use super::PyTimestamp;
use crate::array_like::NumpyKind;
use crate::pyerr;

impl PyTimestamp {
    /// Compare this Timestamp element-wise against a NumPy `ndarray` right-hand
    /// operand: a `datetime64` array compares on its unit grid (an aware Timestamp against that naive array is
    /// all-unequal, and ordering raises `TypeError`); an `object` array compares
    /// each element with this Timestamp; any other array is all-unequal, and its
    /// ordering is left to NumPy. The array is read as its base `ndarray` — its shape,
    /// dtype and values as NumPy holds them — so a subclass (`np.matrix`, an override of
    /// `dtype`, `shape` or `__array_ufunc__`) never decides the result, a plain `ndarray`.
    pub(super) fn compare_array(
        &self,
        py: Python<'_>,
        np: &Bound<'_, PyModule>,
        array: &Bound<'_, numpy::PyUntypedArray>,
        op: pyo3::basic::CompareOp,
    ) -> PyResult<Py<PyAny>> {
        use numpy::PyUntypedArrayMethods;
        use pyo3::basic::CompareOp::*;
        let (name, cmp) = match op {
            Lt => ("lt", CmpOp::Lt),
            Le => ("le", CmpOp::Le),
            Eq => ("eq", CmpOp::Eq),
            Ne => ("ne", CmpOp::Ne),
            Gt => ("gt", CmpOp::Gt),
            Ge => ("ge", CmpOp::Ge),
        };
        let base = crate::coerce::base_ndarray(array.as_any())?;
        let shape = pyo3::types::PyTuple::new(py, array.shape())?;
        // the cells NumPy flattens (a copy, unless contiguous) are admitted first
        let cells = array
            .shape()
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d));
        let fill = |value: bool| -> PyResult<Py<PyAny>> {
            let fun = if value { "ones" } else { "zeros" };
            Ok(np.call_method1(fun, (&shape, np.getattr("bool_")?))?.unbind())
        };
        let operator = py.import("operator")?;
        match NumpyKind::of_dtype(&array.dtype()) {
            NumpyKind::Instant if self.tz.is_aware() => match op {
                Eq => fill(false),
                Ne => fill(true),
                _ => Err(crate::errors::type_err("Cannot compare tz-naive and tz-aware timestamps")),
            },
            NumpyKind::Instant => {
                let (unit, count) = crate::coerce::numpy_time_dtype(array.dtype().as_any())?;
                if (unit == "ns" && count == 1) || unit == "generic" {
                    return Ok(operator.call_method1(name, (self.to_numpy(py)?, &base))?.unbind());
                }
                let grid = datetime::Datetime64Comparison::new(self.ns, &unit, count).map_err(pyerr)?;
                let counts = crate::coerce::numpy_time_counts(array)?;
                crate::sequence::admit_cells(cells, 8, "NumPy values")?;
                let flat = crate::array_like::ndarray_method(&counts, "ravel", &[], None)?;
                let raw = crate::numpy_input::numpy_input::<i64>(&flat)?
                    .ok_or_else(|| crate::errors::type_err("datetime64 counts must read as a flat int64 array"))?;
                let cells = match raw.values() {
                    crate::numpy_input::NumpyValues::Regular(values) => grid.compare_values(values.iter().copied(), cmp),
                    crate::numpy_input::NumpyValues::Strided(values) => grid.compare_values(values, cmp),
                }
                .map_err(pyerr)?;
                Ok(crate::numpy_array::from_vec(py, cells)?.call_method1("reshape", (&shape,))?.unbind())
            }
            NumpyKind::Object => {
                let me = Py::new(py, PyTimestamp { ns: self.ns, tz: self.tz.clone() })?;
                crate::sequence::admit_cells(cells, crate::sequence::LIST_SLOT, "NumPy values")?;
                let flat = crate::array_like::ndarray_method(&base, "ravel", &[], None)?;
                let cells = flat
                    .try_iter()?
                    .map(|x| operator.call_method1(name, (&me, x?))?.is_truthy())
                    .collect::<PyResult<Vec<bool>>>()?;
                Ok(crate::numpy_array::from_vec(py, cells)?.call_method1("reshape", (&shape,))?.unbind())
            }
            NumpyKind::Bool
            | NumpyKind::Signed
            | NumpyKind::Unsigned
            | NumpyKind::Float
            | NumpyKind::Complex
            | NumpyKind::Duration
            | NumpyKind::FixedText
            | NumpyKind::VarText
            | NumpyKind::Bytes
            | NumpyKind::Void
            | NumpyKind::Other => match op {
                Eq => fill(false),
                Ne => fill(true),
                _ => Ok(py.NotImplemented()),
            },
        }
    }
}
