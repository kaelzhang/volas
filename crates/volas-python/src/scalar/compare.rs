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
                let budget = crate::try_tracked()?;
                let _admitted = crate::sequence::admit_cells(cells, 8, "NumPy values", &budget)?;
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
                let budget = crate::try_tracked()?;
                let _admitted = crate::sequence::admit_cells(cells, crate::sequence::LIST_SLOT, "NumPy values", &budget)?;
                let flat = crate::array_like::ndarray_method(&base, "ravel", &[], None)?;
                let cells = cells.ok_or_else(|| {
                    pyerr(volas_core::budget::capacity_overflow("NumPy comparison values"))
                })?;
                let mut out = Vec::<bool>::new();
                crate::errors::reserve_exact_vec(&mut out, cells, "NumPy values")?;
                let mut items = flat.try_iter()?;
                for item in items.by_ref().take(cells) {
                    out.push(operator.call_method1(name, (&me, item?))?.is_truthy()?);
                }
                if out.len() != cells || items.next().is_some() {
                    return Err(crate::errors::val_err("NumPy array changed length during comparison"));
                }
                Ok(crate::numpy_array::from_vec(py, out)?.call_method1("reshape", (&shape,))?.unbind())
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

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::basic::CompareOp;
    use pyo3::exceptions::PyMemoryError;

    #[test]
    fn object_array_comparison_returns_memory_error_when_allocator_refuses() {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let np = py.import("numpy").unwrap();
            let ts = PyTimestamp { ns: 10, tz: volas_core::Tz::Naive };
            let n = 1003usize;
            let obj_dtype = np.getattr("dtype").unwrap().call1(("object",)).unwrap();
            let raw = np.call_method1("full", ((n,), 0i64, &obj_dtype)).unwrap();
            let arr = raw.cast::<numpy::PyUntypedArray>().unwrap();

            let (res, fired) = crate::entry_budget::refuse_next_layout(
                n * std::mem::size_of::<bool>(),
                std::mem::align_of::<bool>(),
                || ts.compare_array(py, &np, arr, CompareOp::Eq),
            );
            assert!(fired, "expected object comparison result allocation to hit refusal");
            assert!(res.unwrap_err().is_instance_of::<PyMemoryError>(py));

            // 2-D object array preserves shape and compares elements accurately.
            let me = Py::new(py, PyTimestamp { ns: 10, tz: volas_core::Tz::Naive }).unwrap();
            let other = Py::new(py, PyTimestamp { ns: 20, tz: volas_core::Tz::Naive }).unwrap();
            let mat = np
                .call_method1("empty", ((2usize, 2usize), &obj_dtype))
                .unwrap();
            mat.set_item((0, 0), &me).unwrap();
            mat.set_item((0, 1), &other).unwrap();
            mat.set_item((1, 0), 0i64).unwrap();
            mat.set_item((1, 1), &me).unwrap();
            let out = ts
                .compare_array(py, &np, mat.cast::<numpy::PyUntypedArray>().unwrap(), CompareOp::Eq)
                .unwrap();
            let out = out.bind(py);
            assert_eq!(out.getattr("shape").unwrap().extract::<(usize, usize)>().unwrap(), (2, 2));
            assert_eq!(
                out.call_method0("tolist").unwrap().extract::<Vec<Vec<bool>>>().unwrap(),
                vec![vec![true, false], vec![false, true]]
            );

            // Empty multi-dimensional object array succeeds with zero elements.
            let empty = np.call_method1("empty", ((0usize, 3usize), &obj_dtype)).unwrap();
            let out = ts
                .compare_array(py, &np, empty.cast::<numpy::PyUntypedArray>().unwrap(), CompareOp::Ne)
                .unwrap();
            assert_eq!(
                out.bind(py).getattr("shape").unwrap().extract::<(usize, usize)>().unwrap(),
                (0, 3)
            );
        });
    }
}
