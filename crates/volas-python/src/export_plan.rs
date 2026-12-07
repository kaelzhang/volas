//! The buffers an export allocates, listed before the first one exists.
//!
//! An export first writes its [`ExportPlan`]: every buffer it will build (boxed
//! objects, pointer arrays, masks and their inverses, output arrays), in the order it builds them, each priced, and the point at which a
//! transient one is released. The plan's peak is what the export admits. The
//! export then builds from the plan ([`Build`]): each allocation first takes
//! the next buffer the plan lists, and one the plan does not list next is
//! refused, as is a plan with a buffer left unbuilt. So one description both
//! prices the export and is the script it builds by: no export path allocates
//! what its plan does not list. The [`Export`] catalog names every export with a
//! plan (`_export_plan`, `_export_catalog`).

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyList;

use crate::pyheap::POINTER;

/// One buffer an export allocates, by what it holds and how many cells.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Buffer {
    /// The boxed Python objects of `cells` cells or labels (shared singletons
    /// take nothing), priced by [`crate::pyheap`].
    Objects(usize),
    /// A pointer per cell: a list's or an object array's slots.
    Pointers(usize),
    /// `(label, value)` tuples, one per cell.
    Pairs(usize),
    /// A dict's tables for `cells` entries, every replaced one held.
    Tables(usize),
    /// A one-byte-a-cell bool mask: a column's missing cells, or their inverse.
    Mask(usize),
    /// A typed NumPy array of `cells` values of `itemsize` bytes.
    Values { cells: usize, itemsize: usize },
}

impl Buffer {
    /// The bytes of a buffer whose size its cells fix; `None` for one priced
    /// from the interpreter's heap.
    fn bytes(self) -> Option<u128> {
        let cells = |n: usize, size: usize| n as u128 * size as u128;
        match self {
            Self::Pointers(n) => Some(cells(n, 1) * POINTER),
            Self::Mask(n) => Some(cells(n, 1)),
            Self::Values { cells: n, itemsize } => Some(cells(n, itemsize)),
            Self::Objects(_) | Self::Pairs(_) | Self::Tables(_) => None,
        }
    }
}

/// A buffer the plan lists: built and held, or released.
enum Step {
    Build(Buffer, u128),
    Release(usize),
}

/// The buffers an export builds, in order, and the most it holds at once.
pub(crate) struct ExportPlan {
    steps: Vec<Step>,
    /// The cells the export's admission names.
    cells: usize,
}

/// A listed buffer, to release it.
#[derive(Clone, Copy)]
pub(crate) struct Listed(usize);

impl ExportPlan {
    pub(crate) fn new(cells: usize) -> Self {
        Self { steps: Vec::new(), cells }
    }

    /// List `buffer`, whose cells fix its size, held until released.
    pub(crate) fn hold(&mut self, buffer: Buffer) -> Listed {
        let bytes = buffer.bytes().expect("a buffer priced from the heap is listed with its price");
        self.priced(buffer, bytes)
    }

    /// List `buffer` of `bytes` (objects, tuples and tables, priced from the heap).
    pub(crate) fn priced(&mut self, buffer: Buffer, bytes: u128) -> Listed {
        self.steps.push(Step::Build(buffer, bytes));
        Listed(self.steps.len() - 1)
    }

    /// Release a listed buffer before the next one is built.
    pub(crate) fn release(&mut self, listed: Listed) {
        self.steps.push(Step::Release(listed.0));
    }

    /// An object array of `cells` boxed cells ([`Build::object_array`]): its
    /// pointers, then the objects (`objects` bytes).
    pub(crate) fn object_array(&mut self, cells: usize, objects: u128) -> Listed {
        let pointers = self.hold(Buffer::Pointers(cells));
        self.priced(Buffer::Objects(cells), objects);
        pointers
    }

    /// The most bytes the export holds at once.
    pub(crate) fn peak(&self) -> u128 {
        let (mut held, mut peak) = (0u128, 0u128);
        for step in &self.steps {
            match *step {
                Step::Build(_, bytes) => {
                    held += bytes;
                    peak = peak.max(held);
                }
                Step::Release(at) => {
                    if let Step::Build(_, bytes) = self.steps[at] {
                        held -= bytes;
                    }
                }
            }
        }
        peak
    }

    /// Admit the peak against the host under `role`, before any buffer exists;
    /// then build by the plan.
    pub(crate) fn admit(self, role: &str) -> PyResult<Build> {
        crate::pyheap::admit_objects(self.cells, self.peak(), role)?;
        let listed: Vec<Buffer> = self
            .steps
            .into_iter()
            .filter_map(|step| match step {
                Step::Build(buffer, _) => Some(buffer),
                Step::Release(_) => None,
            })
            .collect();
        Ok(Build { listed: listed.into_iter() })
    }
}

/// An admitted plan, building its buffers in the order it lists them.
pub(crate) struct Build {
    listed: std::vec::IntoIter<Buffer>,
}

/// The error of an export that departs from its plan: a defect, never data.
fn drift(what: String) -> PyErr {
    PyRuntimeError::new_err(format!("export departs from its admitted plan: {what}"))
}

impl Build {
    /// Take the next listed buffer, which must be `buffer`, before building it.
    pub(crate) fn take(&mut self, buffer: Buffer) -> PyResult<()> {
        match self.listed.next() {
            Some(listed) if listed == buffer => Ok(()),
            listed => Err(drift(format!("it builds {buffer:?} where the plan lists {listed:?}"))),
        }
    }

    /// The export is built: every listed buffer was.
    pub(crate) fn finish(mut self) -> PyResult<()> {
        match self.listed.next() {
            None => Ok(()),
            Some(left) => Err(drift(format!("it never builds the listed {left:?}"))),
        }
    }

    /// A NumPy object array of `cells` slots, each the object `cell` boxes
    /// ([`ExportPlan::object_array`]).
    pub(crate) fn object_array<'py>(
        &mut self,
        py: Python<'py>,
        cells: usize,
        cell: impl FnMut(usize) -> PyResult<Py<PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.take(Buffer::Pointers(cells))?;
        self.take(Buffer::Objects(cells))?;
        Ok(crate::numpy_array::object_1d(py, cells, cell)?.into_any())
    }

    /// A list of `cells` `None` placeholders, one exactly sized pointer array the
    /// export then fills in place.
    pub(crate) fn list<'py>(&mut self, py: Python<'py>, cells: usize) -> PyResult<Bound<'py, PyList>> {
        self.take(Buffer::Pointers(cells))?;
        PyList::new(py, (0..cells).map(|_| py.None()))
    }

    /// A typed NumPy array of `values`, whose vector this build lists.
    pub(crate) fn values<'py, T: numpy::Element + Send + Sync>(
        &mut self,
        py: Python<'py>,
        values: impl FnOnce() -> PyResult<Vec<T>>,
        cells: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.take(Buffer::Values { cells, itemsize: size_of::<T>() })?;
        Ok(crate::numpy_array::from_vec(py, values()?)?.into_any())
    }

    /// The missing mask of `col` (`True` exactly at its missing cells).
    pub(crate) fn mask<'py>(&mut self, py: Python<'py>, col: &volas_core::Column) -> PyResult<Bound<'py, PyAny>> {
        self.take(Buffer::Mask(col.len()))?;
        Ok(crate::numpy_array::from_vec(py, col.validity_mask(false))?.into_any())
    }

    /// The inverse of a `cells`-cell `mask`, a new mask.
    pub(crate) fn invert<'py>(&mut self, mask: &Bound<'py, PyAny>, cells: usize) -> PyResult<Bound<'py, PyAny>> {
        self.take(Buffer::Mask(cells))?;
        mask.call_method0("__invert__")
    }
}

/// A catalog of the exports with a plan, by the name `_export_plan` gives each.
/// A variant is constructed only through its catalog's [`ALL`](Catalog::ALL), so
/// one left out of it is never constructed, which the build refuses as dead code.
pub(crate) trait Catalog: Copy + 'static {
    /// Every export of the catalog.
    const ALL: &'static [Self];
    fn name(self) -> &'static str;
    /// Whether the export takes `na_value`.
    fn fills(self) -> bool;

    /// The export named `name`, refusing a fill it does not take.
    fn named(name: &str, filled: bool) -> PyResult<Self> {
        let export = Self::ALL
            .iter()
            .copied()
            .find(|export| export.name() == name)
            .ok_or_else(|| PyValueError::new_err(format!("no export {name:?} has a plan here")))?;
        if filled && !export.fills() {
            return Err(PyValueError::new_err(format!("{name} takes no na_value")));
        }
        Ok(export)
    }

    /// The names of the catalog's exports.
    fn names() -> Vec<&'static str> {
        Self::ALL.iter().map(|export| export.name()).collect()
    }
}

/// A Series' exports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SeriesExport {
    /// `to_list()`.
    List,
    /// `items()`.
    Items,
    /// `to_dict()`.
    Dict,
    /// `to_numpy()` / `__array__()` without a dtype (`na_value` optional).
    Numpy,
    /// `to_numpy(dtype='object')` (`na_value` optional).
    NumpyObject,
    /// The `index` array.
    Index,
}

impl Catalog for SeriesExport {
    const ALL: &'static [Self] = &[Self::List, Self::Items, Self::Dict, Self::Numpy, Self::NumpyObject, Self::Index];

    fn name(self) -> &'static str {
        match self {
            Self::List => "to_list",
            Self::Items => "items",
            Self::Dict => "to_dict",
            Self::Numpy => "to_numpy",
            Self::NumpyObject => "to_numpy_object",
            Self::Index => "index",
        }
    }

    fn fills(self) -> bool {
        matches!(self, Self::Numpy | Self::NumpyObject)
    }
}

/// A DataFrame's exports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FrameExport {
    /// `to_numpy()` / `__array__()` without a dtype (`na_value` optional).
    Numpy,
    /// `to_numpy(dtype='object')` (`na_value` optional).
    NumpyObject,
    /// The `index` array.
    Index,
    /// `exec(directive)` without a dtype (`na_value` optional).
    Exec,
    /// `exec(directive, dtype='object')` (`na_value` optional).
    ExecObject,
}

impl Catalog for FrameExport {
    const ALL: &'static [Self] = &[Self::Numpy, Self::NumpyObject, Self::Index, Self::Exec, Self::ExecObject];

    fn name(self) -> &'static str {
        match self {
            Self::Numpy => "to_numpy",
            Self::NumpyObject => "to_numpy_object",
            Self::Index => "index",
            Self::Exec => "exec",
            Self::ExecObject => "exec_object",
        }
    }

    fn fills(self) -> bool {
        !matches!(self, Self::Index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plan_peaks_at_what_it_holds_at_once() {
        let mut plan = ExportPlan::new(10);
        let mask = plan.hold(Buffer::Mask(10));
        let first = plan.object_array(4, 100);
        plan.release(first);
        plan.object_array(4, 100);
        plan.hold(Buffer::Pointers(10));
        let inverse = plan.hold(Buffer::Mask(10));
        plan.release(inverse);
        plan.release(mask);
        plan.hold(Buffer::Values { cells: 10, itemsize: 1 });
        // the mask, the second array's 4 pointers (the first's are released)
        // and both arrays' objects, the output and the inverse
        assert_eq!(plan.peak(), 10 + 100 + 32 + 100 + 80 + 10);
        assert_eq!(ExportPlan::new(0).peak(), 0);
        assert_eq!(Buffer::Pairs(3).bytes(), None);
    }

    #[test]
    fn a_build_takes_only_the_buffers_its_plan_lists() {
        Python::attach(|py| {
            let mut plan = ExportPlan::new(3);
            plan.hold(Buffer::Mask(3));
            plan.hold(Buffer::Values { cells: 3, itemsize: 8 });
            let mut build = plan.admit("test cells").unwrap();
            build.take(Buffer::Mask(3)).unwrap();
            // a buffer the plan does not list next is refused
            let refused = build.take(Buffer::Values { cells: 4, itemsize: 8 }).unwrap_err();
            assert!(refused.is_instance_of::<PyRuntimeError>(py));
            assert!(build.take(Buffer::Mask(1)).unwrap_err().to_string().contains("lists None"));
            // a listed buffer left unbuilt is refused
            let mut plan = ExportPlan::new(1);
            plan.hold(Buffer::Pointers(1));
            assert!(plan.admit("test cells").unwrap().finish().unwrap_err().to_string().contains("never builds"));
            // a plan past the host is refused before anything is built
            let mut plan = ExportPlan::new(1);
            plan.priced(Buffer::Objects(1), u128::MAX);
            assert!(plan.admit("test cells").is_err());
        });
    }

    #[test]
    fn every_export_is_named_by_its_catalog() {
        assert_eq!(SeriesExport::names(), ["to_list", "items", "to_dict", "to_numpy", "to_numpy_object", "index"]);
        assert_eq!(FrameExport::names(), ["to_numpy", "to_numpy_object", "index", "exec", "exec_object"]);
        assert_eq!(SeriesExport::named("to_numpy", true).unwrap(), SeriesExport::Numpy);
        assert_eq!(FrameExport::named("exec_object", true).unwrap(), FrameExport::ExecObject);
        Python::attach(|py| {
            for refused in [SeriesExport::named("exec", false).err(), SeriesExport::named("items", true).err(), FrameExport::named("index", true).err()] {
                assert!(refused.unwrap().is_instance_of::<PyValueError>(py));
            }
        });
    }
}
