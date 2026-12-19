use super::*;

pub(crate) fn masked_plan(
    py: Python<'_>,
    cols: &[Column],
    height: usize,
    frame: bool,
) -> PyResult<ExportPlan> {
    if frame {
        return Ok(MatrixPlan::new(py, cols, height, None, true)?.buffers);
    }
    let col = &cols[0];
    let mut plan = ExportPlan::new(height);
    if col.dtype() == DType::Utf8 {
        plan.object_array(height, crate::pyheap::cell_objects(py, col)?);
    } else {
        plan.hold(Buffer::Values {
            cells: height,
            itemsize: source_dtype_size(col.dtype()),
        });
    }
    plan.hold(Buffer::Mask(height));
    Ok(plan)
}

pub(crate) fn to_masked<'py>(
    py: Python<'py>,
    cols: &[Column],
    height: usize,
    frame: bool,
) -> PyResult<Bound<'py, PyAny>> {
    to_masked_in(py, cols, height, frame, &volas_core::MemoryBudget::tracked())
}

pub(crate) fn to_masked_in<'py>(
    py: Python<'py>,
    cols: &[Column],
    height: usize,
    frame: bool,
    budget: &volas_core::MemoryBudget,
) -> PyResult<Bound<'py, PyAny>> {
    let (data, mask) = if frame {
        let MatrixPlan { target, cells, buffers } = MatrixPlan::new(py, cols, height, None, true)?;
        let mut build = buffers.admit_in("masked array cells", budget)?;
        let data = target.build_matrix(py, &mut build, cols, height, cells)?;
        let mask = build.values_matrix(
            py,
            || matrix_cells(cols, height, cells, |col, row| !col.is_valid(row)),
            height,
            cols.len(),
        )?;
        build.finish()?;
        (data, mask)
    } else {
        let col = &cols[0];
        let plan = masked_plan(py, cols, height, false)?;
        let mut build = plan.admit_in("masked array cells", budget)?;
        let data = build_default(py, &mut build, col, None)?;
        let mask = build.mask(py, col)?;
        build.finish()?;
        (data, mask)
    };
    let kwargs = pyo3::types::PyDict::new(py);
    kwargs.set_item("mask", mask)?;
    kwargs.set_item("copy", false)?;
    kwargs.set_item("shrink", false)?;
    py.import("numpy.ma")?
        .getattr("MaskedArray")?
        .call((data,), Some(&kwargs))
}

pub(super) fn object_export_plan(
    py: Python<'_>,
    cols: &[Column],
    height: usize,
) -> PyResult<ExportPlan> {
    let cells = admit_shape(&[height, cols.len()], size_of::<usize>())?;
    let mut plan = ExportPlan::new(cells);
    list_objects(py, &mut plan, cols, cells)?;
    Ok(plan)
}

pub(super) fn list_objects(
    py: Python<'_>,
    plan: &mut ExportPlan,
    cols: &[Column],
    cells: usize,
) -> PyResult<()> {
    let objects = cols
        .iter()
        .map(|col| crate::pyheap::cell_objects(py, col))
        .sum::<PyResult<u128>>()?;
    plan.object_array(cells, objects);
    Ok(())
}

pub(super) fn object_array<'py>(
    py: Python<'py>,
    build: &mut Build,
    cols: &[Column],
    height: usize,
    frame: bool,
    fill: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let width = cols.len();
    let array = build.object_array(py, height * width, |i| {
        let (col, row) = (&cols[i % width], i / width);
        if let Some(fill) = fill.filter(|_| !col.is_valid(row)) {
            return Ok(fill.clone().unbind());
        }
        scalar_to_py(py, col, row)
    })?;
    if frame {
        array.call_method1("reshape", ((height, width),))
    } else {
        Ok(array)
    }
}

/// Fill NumPy holes, preserving a Timestamp's UTC nanoseconds for datetime64.
pub(crate) fn set_numpy_missing<'py>(
    destination: &Bound<'py, PyAny>,
    mask: &Bound<'py, PyAny>,
    value: &Bound<'py, PyAny>,
) -> PyResult<()> {
    if let Some(stamp) = crate::convert::borrowed::<crate::scalar::PyTimestamp>(value)? {
        if crate::array_like::dtype_kind(destination)?
            == Some(crate::array_like::NumpyKind::Instant)
        {
            let py = destination.py();
            let scalar = crate::scalar::numpy_module(py)?
                .call_method1("datetime64", (stamp.ns, "ns"))?;
            return destination.set_item(mask, scalar);
        }
    }
    destination.set_item(mask, value)
}

pub(crate) fn requested_descr<'py>(
    py: Python<'py>,
    spec: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArrayDescr>> {
    use pyo3::exceptions::{PyTypeError, PyValueError};
    let supplied = explicit::dtype_attribute(spec)?;
    let dtype = supplied.as_ref().unwrap_or(spec);
    let parsed = crate::scalar::numpy_module(py)?.call_method1("dtype", (dtype,)).or_else(|err| {
        if err.traceback(py).is_none() && (err.is_instance_of::<PyTypeError>(py) || err.is_instance_of::<PyValueError>(py)) {
            let repr = spec.repr()?;
            return Err(pyerr(volas_core::VolasError::UnsupportedDType(format!("unknown dtype {repr}"))));
        }
        Err(err)
    })?;
    let descr = parsed.cast_into::<PyArrayDescr>()?;
    crate::export_target::reject_void_dtype(&descr)?;
    Ok(descr)
}

