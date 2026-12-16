//! Explicit-dtype NumPy export: target resolution, buffer planning, and
//! native/converted builders for `to_numpy(dtype=..., na_value=...)`.

use numpy::{PyArray1, PyArrayDescr, PyArrayDescrMethods, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PySlice;
use volas_core::{Column, ColumnView, MemoryBudget};

use crate::convert::scalar_to_py;
use crate::export_plan::{Buffer, Build, ExportPlan};
use crate::export_target::flexible::{self, Route};
use crate::export_target::{ExportTarget, NativeTarget, TextCells};
use crate::numpy_array::admit_shape;

use super::{
    column_to_numpy, object_array, object_export_plan, requested_descr, set_numpy_missing, Instant,
};

/// The rows a route converts: every row, or only the present rows of a masked
/// column, counted before any cell is read.
struct KeptRows<'a> {
    col: &'a Column,
    masked: bool,
    next: usize,
    left: usize,
}

impl<'a> KeptRows<'a> {
    fn new(col: &'a Column, route: Route) -> Self {
        Self {
            col,
            masked: route.masked,
            next: 0,
            left: route.kept,
        }
    }
}

impl Iterator for KeptRows<'_> {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        if self.left == 0 {
            return None;
        }
        while self.masked && !self.col.is_valid(self.next) {
            self.next += 1;
        }
        let row = self.next;
        self.next += 1;
        self.left -= 1;
        Some(row)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.left, Some(self.left))
    }
}

impl ExactSizeIterator for KeptRows<'_> {}

/// The cells of `rows`, each mapped by `cell`, in one exactly sized vector.
fn kept<T: Copy, U>(values: &[T], rows: KeptRows<'_>, cell: impl Fn(T) -> U) -> PyResult<Vec<U>> {
    let mut out = volas_core::reserve_rows(rows.len(), "NumPy export values").map_err(crate::pyerr)?;
    out.extend(rows.map(|row| cell(values[row])));
    Ok(out)
}

/// The cells a route converts, built directly in the source representation
/// the resolution read ([`flexible::source_dtype`]) with no NA collapse (int
/// stays int, datetime stays `datetime64[ns]`), as the source buffer `build`
/// lists: the base for every converted explicit cast (an object target is
/// built by [`object_array`]). A masked column keeps only its present
/// cells, so missing payloads never reach a conversion.
fn column_values<'py>(
    py: Python<'py>,
    build: &mut Build,
    col: &Column,
    route: Route,
) -> PyResult<Bound<'py, PyAny>> {
    let mut rows = KeptRows::new(col, route);
    let n = route.kept;
    match col.view() {
        ColumnView::F64(v, _) => build.values(py, || kept(v, rows, |x| x), n),
        ColumnView::F32(v, _) => build.values(py, || kept(v, rows, |x| x), n),
        ColumnView::I64(v, _) => build.values(py, || kept(v, rows, |x| x), n),
        ColumnView::I32(v, _) => build.values(py, || kept(v, rows, |x| x), n),
        ColumnView::Bool(v, _) => build.values(py, || kept(v, rows, |x| x), n),
        // Text converts from its Python objects, each kept cell boxed
        // straight into a NumPy-owned object array.
        ColumnView::Str(..) => build.object_array(py, n, move |_| {
            let row = rows.next().expect("text export row count");
            scalar_to_py(py, col, row)
        }),
        ColumnView::Datetime(v, _) => build.values(py, || kept(v, rows, Instant::from), n),
    }
}

/// Column names for explicit-dtype exports, zero-allocation for both frames and single columns.
#[derive(Clone, Copy)]
pub(crate) enum ColumnNames<'a> {
    Frame(&'a [String]),
    Single(Option<&'a str>),
}

impl<'a> ColumnNames<'a> {
    pub(crate) fn get(&self, index: usize) -> Option<&'a str> {
        match self {
            Self::Frame(names) => names.get(index).map(String::as_str),
            Self::Single(name) => (index == 0).then_some(*name).flatten(),
        }
    }
}

/// Export one column using the requested dtype or its admitted default.
pub(crate) fn column_to_numpy_with<'py>(
    py: Python<'py>,
    col: &Column,
    name: Option<&str>,
    dtype: Option<&Bound<'py, PyAny>>,
    na_value: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    if let Some(dt) = dtype {
        return columns_to_numpy_with(
            py,
            std::slice::from_ref(col),
            ColumnNames::Single(name),
            col.len(),
            dt,
            na_value,
            false,
        );
    }
    // The default NA model is independent of explicit target conversion.
    column_to_numpy(py, col, na_value)
}

/// Refuse a missing cell the target cannot represent when no fill replaces it.
fn admit_missing(
    target: ExportTarget,
    filled: bool,
    dtype: &Bound<'_, PyAny>,
    missing: bool,
) -> PyResult<()> {
    if !filled && target.has_no_na() && missing {
        return Err(crate::pyerr(volas_core::VolasError::DType(format!(
            "cannot export missing values as NumPy dtype {dtype} without na_value"
        ))));
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ValidationPhase {
    /// Values are validated after budget admission (fixed-width descriptors).
    Deferred,
    /// Values were already validated before width/unit inference (unsized text / generic time).
    ValidatedBeforeResolution,
}

/// How an explicit-dtype export builds its output, decided before its plan.
enum Explicit<'py> {
    /// An object target: each column's cells boxed ([`object_array`]).
    Objects,
    /// A native target written by one typed pass per column
    /// ([`crate::export_target`]).
    Native(NativeTarget),
    /// Any other target, `resolved` from the kept cells: a text column written
    /// directly ([`TextCells`]), every other one converted by NumPy from its
    /// source cells. A `direct` export is a single complete column whose
    /// conversion is the output.
    Converted {
        resolved: Bound<'py, PyArrayDescr>,
        routes: Vec<Route>,
        writes: Vec<Option<TextCells>>,
        direct: bool,
        validation: ValidationPhase,
    },
}

/// An explicit-dtype export of some columns, its target decided and its
/// buffers planned before any row-sized array exists.
pub(crate) struct ExplicitExport<'py> {
    explicit: Explicit<'py>,
    requested: Bound<'py, PyArrayDescr>,
    fill: Option<Bound<'py, PyAny>>,
    shape: Vec<usize>,
    frame: bool,
    plan: ExportPlan,
}

/// Read an explicit dtype provider once before NumPy's generic fallback can
/// clear an exception raised by its attribute access.
pub(super) fn dtype_attribute<'py>(dtype: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    use pyo3::exceptions::PyAttributeError;
    use pyo3::types::{PyBytes, PyDict, PyList, PyString, PyTuple, PyType};

    if dtype.is_instance_of::<PyArrayDescr>()
        || dtype.is_instance_of::<numpy::PyUntypedArray>()
        || dtype.is_instance_of::<PyType>()
        || dtype.is_instance_of::<PyString>()
        || dtype.is_instance_of::<PyBytes>()
        || dtype.is_instance_of::<PyTuple>()
        || dtype.is_instance_of::<PyList>()
        || dtype.is_instance_of::<PyDict>()
        || crate::array_like::is_numpy_scalar(dtype)
    {
        return Ok(None);
    }
    match dtype.getattr("dtype") {
        Ok(value) => Ok(Some(value)),
        Err(err) if err.is_instance_of::<PyAttributeError>(dtype.py())
            && err.traceback(dtype.py()).is_none() => Ok(None),
        Err(err) => Err(err),
    }
}

/// Resolve a NumPy array protocol request for an export that allocates: the element
/// dtype of the requested descriptor. For a subarray dtype (`'(2,)f8'`) NumPy itself
/// appends the subarray axes to what `__array__` returns, so the export is of its base
/// (`f8`) — what `to_numpy(dtype='(2,)f8')` returns once NumPy has expanded it.
/// The descriptor's dtype string describes a 16-byte void element and loses the subarray shape.
pub(crate) fn array_dtype<'py>(
    py: Python<'py>,
    dtype: Option<Py<PyAny>>,
    copy: Option<bool>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    if copy == Some(false) {
        return Err(crate::errors::val_err(
            "volas cannot return a zero-copy NumPy array (to_numpy copies); pass \
             copy=True/None, or use __dlpack__ / to_arrow for a borrowed view",
        ));
    }
    dtype
        .map(|dt| Ok(crate::export_target::element_dtype(&requested_descr(py, dt.bind(py))?)?.into_any()))
        .transpose()
}

/// Metadata and fill validation shared by single-column and frame exports.
pub(crate) struct ExplicitTarget<'py> {
    requested: Bound<'py, PyArrayDescr>,
    target: ExportTarget,
    infer: bool,
    fill: Option<Bound<'py, PyAny>>,
    unresolved_fill: Option<Bound<'py, PyAny>>,
}

impl<'py> ExplicitTarget<'py> {
    pub(crate) fn prepare(
        py: Python<'py>,
        dtype: &Bound<'py, PyAny>,
        na_value: Option<&Bound<'py, PyAny>>,
        dtypes: impl IntoIterator<Item = volas_core::DType>,
        budget: &MemoryBudget,
    ) -> PyResult<Self> {
        let requested = requested_descr(py, dtype)?;
        let target = ExportTarget::of(&requested)?;
        let infer = requested.itemsize() == 0 || flexible::generic_time_unit(&requested)?;
        if infer {
            crate::export_target::prepare_fill(&requested, na_value, true, budget)?;
        }
        crate::export_target::admit_dtypes(&requested, dtypes.into_iter().map(|dtype| (dtype, None)), |_| {
            format!("cannot convert a string column to {dtype}; use dtype='object' to keep strings")
        })?;
        let fill = if infer { None } else { crate::export_target::prepare_fill(&requested, na_value, false, budget)? };
        let unresolved_fill = if infer { na_value.cloned() } else { None };
        Ok(Self { requested, target, infer, fill, unresolved_fill })
    }

    pub(crate) fn check_dtype(&self, dtype: volas_core::DType) -> PyResult<()> {
        crate::export_target::admit_dtypes(&self.requested, [(dtype, None)], |_| {
            format!("cannot convert a string column to {}; use dtype='object' to keep strings", self.requested)
        })
    }
}

/// Resolve and price an explicit target before creating row-sized output.
pub(crate) fn explicit_export<'py>(
    py: Python<'py>,
    cols: &[Column],
    names: ColumnNames<'_>,
    height: usize,
    dtype: &Bound<'py, PyAny>,
    na_value: Option<&Bound<'py, PyAny>>,
    frame: bool,
) -> PyResult<ExplicitExport<'py>> {
    let budget = MemoryBudget::host_default();
    ExplicitTarget::prepare(py, dtype, na_value, cols.iter().map(Column::dtype), &budget)?
        .plan(py, cols, names, height, frame, &budget)
}

impl<'py> ExplicitTarget<'py> {
    pub(crate) fn plan(
        self,
        py: Python<'py>,
        cols: &[Column],
        names: ColumnNames<'_>,
        height: usize,
        frame: bool,
        budget: &MemoryBudget,
    ) -> PyResult<ExplicitExport<'py>> {
        let Self { requested, target, infer, fill, unresolved_fill } = self;
        let shape = if frame {
            vec![height, cols.len()]
        } else {
            vec![height]
        };
        let export = |explicit, fill, plan| ExplicitExport {
            explicit,
            requested: requested.clone(),
            fill,
            shape: shape.clone(),
            frame,
            plan,
        };
        if target == ExportTarget::Object && !requested.has_subarray() {
            return Ok(export(
                Explicit::Objects,
                fill,
                object_export_plan(py, cols, height)?,
            ));
        }
        if let Some(native) =
            NativeTarget::of(&requested).filter(|_| cols.iter().all(crate::export_target::reads))
        {
            let cells = admit_shape(&shape, 8)?;
            let mut plan = ExportPlan::new(cells);
            plan.hold(Buffer::Values { cells, itemsize: 8 });
            let has_missing = cols.iter().any(Column::has_missing);
            let fill = fill.filter(|_| has_missing);
            if fill.is_some() {
                // One mask is reused by the columns with missing cells.
                plan.hold(Buffer::Mask(height));
            }
            return Ok(export(Explicit::Native(native), fill, plan));
        }
        let mut routes = Vec::with_capacity(cols.len());
        for col in cols {
            routes.push(Route::of(col));
        }
        // A value-dependent descriptor must reject incompatible cells before it can read them to infer its layout.
        let validation = if infer {
            ExplicitExport::validate_requested(&requested, unresolved_fill.is_some(), cols, names)?;
            ValidationPhase::ValidatedBeforeResolution
        } else {
            ValidationPhase::Deferred
        };
        let resolved = flexible::resolve(&requested, target, cols, &routes, unresolved_fill.as_ref(), infer, budget)?;
        let has_missing = routes.iter().any(|route| route.masked);
        let fill = if infer {
            unresolved_fill.as_ref().map(|value| flexible::admit_fill(value, &resolved, budget)).transpose()?
        } else {
            fill
        }.filter(|_| has_missing);
        // NumPy's boolean assignment supports a fill on an unspecified time unit
        // even where its slice assignment rejects that unit.
        if !flexible::generic_time_unit(&resolved)? {
            for route in &mut routes {
                route.fill_entirely = route.masked && route.kept == 0;
            }
        }
        let writes: Vec<Option<TextCells>> = cols
            .iter()
            .zip(&routes)
            .map(|(col, route)| TextCells::of(col, route.masked, &resolved))
            .collect();
        // A complete 1-D conversion already is the output; avoid allocating and
        // copying it again merely to assemble a single column.
        let direct = !frame && !routes[0].masked && writes[0].is_none();
        let plan = converted_export_plan(py, &shape, &resolved, cols, &routes, &writes, direct)?;
        Ok(export(
            Explicit::Converted {
                resolved,
                routes,
                writes,
                direct,
                validation,
            },
            fill,
            plan,
        ))
    }
}

impl<'py> ExplicitExport<'py> {
    /// The most bytes the export holds at once, if the values fit its target.
    pub(crate) fn peak(&self, cols: &[Column], names: ColumnNames<'_>) -> PyResult<u128> {
        Self::validate_values(
            &self.explicit,
            &self.requested,
            self.fill.is_some(),
            cols,
            names,
        )?;
        Ok(self.plan.peak())
    }

    fn validate_requested(
        requested: &Bound<'_, PyArrayDescr>,
        filled: bool,
        cols: &[Column],
        names: ColumnNames<'_>,
    ) -> PyResult<()> {
        let target = ExportTarget::of(requested)?;
        for (i, col) in cols.iter().enumerate() {
            admit_missing(target, filled, requested.as_any(), col.has_missing())?;
            crate::export_target::admit_values(col, requested, names.get(i))?;
        }
        Ok(())
    }

    fn validate_values(
        explicit: &Explicit<'_>,
        requested: &Bound<'_, PyArrayDescr>,
        filled: bool,
        cols: &[Column],
        names: ColumnNames<'_>,
    ) -> PyResult<()> {
        if !matches!(
            explicit,
            Explicit::Objects
                | Explicit::Converted {
                    validation: ValidationPhase::ValidatedBeforeResolution,
                    ..
                }
        ) {
            Self::validate_requested(requested, filled, cols, names)?;
        }
        if let Explicit::Converted { resolved, .. } = explicit {
            for (i, col) in cols.iter().enumerate() {
                flexible::admit_resolved(col, resolved, names.get(i))?;
            }
        }
        Ok(())
    }

    pub(crate) fn peak_in(
        &self, cols: &[Column], names: ColumnNames<'_>, budget: &MemoryBudget,
    ) -> PyResult<u128> {
        self.plan.check_in(self.capacity_role(), budget)?;
        self.peak(cols, names)
    }

    fn capacity_role(&self) -> &'static str {
        match self.explicit {
            Explicit::Objects => "NumPy object array cells",
            Explicit::Native(_) => "NumPy array cells",
            Explicit::Converted { .. } => "NumPy array cells and conversion workspace",
        }
    }

    pub(crate) fn build_in(
        self,
        py: Python<'py>,
        cols: &[Column],
        names: ColumnNames<'_>,
        budget: &volas_core::MemoryBudget,
    ) -> PyResult<Bound<'py, PyAny>> {
        let na_value = self.fill.as_ref();
        let role = self.capacity_role();
        let mut build = self.plan.admit_in(role, budget)?;
        Self::validate_values(
            &self.explicit,
            &self.requested,
            na_value.is_some(),
            cols,
            names,
        )?;
        let out = match &self.explicit {
            Explicit::Objects => {
                object_array(py, &mut build, cols, self.shape[0], self.frame, na_value)?
            }
            Explicit::Native(native) => native_to_numpy(
                py,
                &mut build,
                *native,
                cols,
                &self.shape,
                na_value,
                self.frame,
            )?,
            Explicit::Converted {
                resolved,
                routes,
                writes,
                direct,
                ..
            } => converted_to_numpy(
                py,
                &mut build,
                cols,
                &self.shape,
                resolved,
                routes,
                writes,
                *direct,
                na_value,
                self.frame,
            )?,
        };
        build.finish()?;
        Ok(out)
    }
}

/// The explicit export of `cols` (a frame's, or a Series' single column) as
/// `dtype`, `na_value` at each missing cell ([`explicit_export`]).
pub(crate) fn columns_to_numpy_with<'py>(
    py: Python<'py>,
    cols: &[Column],
    names: ColumnNames<'_>,
    height: usize,
    dtype: &Bound<'py, PyAny>,
    na_value: Option<&Bound<'py, PyAny>>,
    frame: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let budget = MemoryBudget::host_default();
    ExplicitTarget::prepare(py, dtype, na_value, cols.iter().map(Column::dtype), &budget)?
        .plan(py, cols, names, height, frame, &budget)?
        .build_in(py, cols, names, &budget)
}

/// A native-target export: the typed pass, then a fill written through one
/// mask, rewritten for each column holding a missing cell.
fn native_to_numpy<'py>(
    py: Python<'py>,
    build: &mut Build,
    native: NativeTarget,
    cols: &[Column],
    shape: &[usize],
    na_value: Option<&Bound<'py, PyAny>>,
    frame: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let output = crate::export_target::export(py, build, native, cols, shape)?;
    let Some(fill) = na_value.filter(|_| cols.iter().any(Column::has_missing)) else {
        return Ok(output);
    };
    let mask = build.matrix(py, &numpy::dtype::<bool>(py), &shape[..1])?;
    for (j, col) in cols.iter().enumerate().filter(|(_, col)| col.has_missing()) {
        write_mask(&mask, col)?;
        let destination = if frame {
            output.get_item((PySlice::full(py), j))?
        } else {
            output.clone()
        };
        set_numpy_missing(&destination, &mask, fill)?;
    }
    Ok(output)
}

/// Write the missing mask of `col` into `mask` (`True` exactly at its missing
/// cells).
fn write_mask(mask: &Bound<'_, PyAny>, col: &Column) -> PyResult<()> {
    let mask = mask.cast::<PyArray1<bool>>()?;
    let mut cells = mask.readwrite();
    for (row, slot) in cells.as_slice_mut()?.iter_mut().enumerate() {
        *slot = !col.is_valid(row);
    }
    Ok(())
}

/// Plan the working set of a converted export, colocated with [`converted_to_numpy`]
/// so the buffer plan and build sequence cannot drift across files.
fn converted_export_plan(
    py: Python<'_>,
    shape: &[usize],
    resolved: &Bound<'_, PyArrayDescr>,
    cols: &[Column],
    routes: &[Route],
    writes: &[Option<TextCells>],
    direct: bool,
) -> PyResult<ExportPlan> {
    let itemsize = resolved.itemsize();
    let cells = if shape.contains(&0) {
        0
    } else {
        admit_shape(shape, itemsize)?
    };
    let height = shape[0];
    let mut plan = ExportPlan::new(cells);
    if !direct {
        plan.hold(Buffer::Values { cells, itemsize });
    }
    for ((col, route), write) in cols.iter().zip(routes).zip(writes) {
        if route.fill_entirely {
            continue;
        }
        let mask = route.masked.then(|| plan.hold(Buffer::Mask(height)));
        if write.is_none() {
            let source: Vec<_> = match col.view() {
                ColumnView::Str(text, valid) => plan
                    .boxed_array(route.kept, crate::pyheap::text_objects(py, text, valid)?)
                    .into(),
                _ => vec![plan.hold(Buffer::Values {
                    cells: route.kept,
                    itemsize: flexible::source_dtype(py, col).itemsize(),
                })],
            };
            let held = if flexible::source_dtype(py, col).is_equiv_to(resolved) {
                source
            } else {
                let converted = plan.hold(Buffer::Values {
                    cells: route.kept,
                    itemsize,
                });
                source.into_iter().for_each(|listed| plan.release(listed));
                vec![converted]
            };
            if direct {
                return Ok(plan);
            }
            held.into_iter().for_each(|listed| plan.release(listed));
        }
        if let Some(mask) = mask {
            plan.release(mask);
        }
    }
    Ok(plan)
}

/// A converted export ([`Explicit::Converted`]): each column's text written
/// directly, or its source cells converted and written through its mask's
/// in-place inverse after filling the missing cells.
#[allow(clippy::too_many_arguments)]
fn converted_to_numpy<'py>(
    py: Python<'py>,
    build: &mut Build,
    cols: &[Column],
    shape: &[usize],
    resolved: &Bound<'py, PyArrayDescr>,
    routes: &[Route],
    writes: &[Option<TextCells>],
    direct: bool,
    na_value: Option<&Bound<'py, PyAny>>,
    frame: bool,
) -> PyResult<Bound<'py, PyAny>> {
    if direct {
        let source = column_values(py, build, &cols[0], routes[0])?;
        return build.cast(&source, resolved);
    }
    let height = shape[0];
    let output = build.matrix(py, resolved, shape)?;
    let rows = PySlice::new(py, 0, height as isize, 1);
    for (j, ((col, &route), write)) in cols.iter().zip(routes).zip(writes).enumerate() {
        let text_written = if let (Some(text), ColumnView::Str(cells, valid)) = (write, col.view())
        {
            text.write(&output, cells, valid, j, cols.len())?;
            if !route.masked {
                continue;
            }
            true
        } else {
            false
        };
        let destination = if frame {
            output.get_item((&rows, j))?
        } else {
            output.clone()
        };
        let missing = || match na_value {
            Some(value) => Ok(value.clone()),
            None => flexible::default_missing(py, resolved),
        };
        if route.fill_entirely {
            set_numpy_missing(&destination, rows.as_any(), &missing()?)?;
            continue;
        }
        // Each column releases its mask, source and converted cells before the
        // next one begins: the working set its plan lists.
        let mask = route.masked.then(|| build.mask(py, col)).transpose()?;
        if text_written {
            if let Some(mask) = mask {
                set_numpy_missing(&destination, &mask, &missing()?)?;
            }
            continue;
        }
        let converted = {
            let source = column_values(py, build, col, route)?;
            build.cast(&source, resolved)?
        };
        match mask {
            Some(mask) => {
                set_numpy_missing(&destination, &mask, &missing()?)?;
                for bit in mask.cast::<PyArray1<bool>>()?.readwrite().as_slice_mut()? {
                    *bit = !*bit;
                }
                destination.set_item(mask, converted)?;
            }
            None => destination.set_item(&rows, converted)?,
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::exceptions::PyMemoryError;

    #[test]
    fn explicit_export_kept_returns_memory_error_when_allocator_refuses() {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let np = py.import("numpy").unwrap();
            let n = 1003usize;
            let col = Column::i64((0..n as i64).collect());
            let target = np.getattr("dtype").unwrap().call1(("float16",)).unwrap();

            let (res, fired) = crate::entry_budget::refuse_next_layout(
                n * std::mem::size_of::<i64>(),
                std::mem::align_of::<i64>(),
                || column_to_numpy_with(py, &col, None, Some(&target), None),
            );
            assert!(fired, "expected kept() buffer allocation to hit refusal");
            assert!(res.unwrap_err().is_instance_of::<PyMemoryError>(py));

            // Normal explicit export succeeds with exact values.
            let small = Column::i64(vec![1, 2, 3]);
            let out = column_to_numpy_with(py, &small, None, Some(&target), None).unwrap();
            assert_eq!(out.call_method0("tolist").unwrap().extract::<Vec<f64>>().unwrap(), vec![1.0, 2.0, 3.0]);
        });
    }
}
