//! The buffers an export allocates, listed before the first one exists.
//!
//! An export first writes its [`ExportPlan`]: every buffer it will build (boxed
//! objects, pointer arrays, masks and their inverses, source copies, converted
//! cells, output arrays, dict tables), in the order it builds them, each priced,
//! and the point at which a transient one is released. The plan's peak is what
//! the export admits. The export then builds from the plan ([`Build`]): the only
//! way an export allocates is one of the build's allocation operations
//! ([`alloc`]), and each consumes the next listed buffer after checking that
//! the dtype and shape it is about to allocate are that buffer's. A slot is
//! consumed once, by the allocation that builds it; an allocation the plan does
//! not list next is refused before it allocates, and so is a plan with a buffer
//! left unbuilt. So one description both prices the export and is the script it
//! builds by. The catalogs ([`SeriesExport`], [`FrameExport`], [`RowExport`])
//! name every export with a plan (`_export_plan`, `_export_catalog`).

mod alloc;

#[cfg(test)]
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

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
    /// The native allocation for one packed Arrow bitmap.
    ArrowBitmap(usize),
}

/// What one cell of an allocated array holds, read from its dtype.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Cells {
    /// A bool: a mask, or bool values.
    Bool,
    /// A Python object pointer.
    Object,
    /// Any other dtype, by its item size.
    Typed(usize),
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
            Self::ArrowBitmap(bytes) => Some(crate::pyheap::native_buffer_bytes(bytes as u128)),
            Self::Objects(_) | Self::Pairs(_) | Self::Tables(_) => None,
        }
    }

    /// Whether an array of `count` cells holding `cells` is this buffer.
    fn holds(self, count: usize, cells: Cells) -> bool {
        match self {
            Self::Values { cells: n, itemsize } => {
                n == count && (cells == Cells::Typed(itemsize) || (cells == Cells::Bool && itemsize == 1))
            }
            Self::Mask(n) => n == count && cells == Cells::Bool,
            Self::Pointers(n) => n == count && cells == Cells::Object,
            Self::Objects(_) | Self::Pairs(_) | Self::Tables(_) | Self::ArrowBitmap(_) => false,
        }
    }
}

/// A buffer the plan lists: built and held, or released.
enum Step {
    Build(Buffer, u128),
    Release(usize),
}

#[cfg(test)]
pub(crate) fn one_buffer_plan_metadata() -> (usize, usize) {
    // The first Vec::push reserves four Steps and admission collects one Buffer.
    (2, 4 * size_of::<Step>() + size_of::<Buffer>())
}

/// The buffers an export builds, in order, and the most it holds at once.
pub(crate) struct ExportPlan {
    steps: Vec<Step>,
    /// The cells the export's admission names.
    cells: usize,
}

/// A listed buffer, affine (move-only) so it can be released at most once.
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
    /// pointers, then the objects (`objects` bytes). The pointers are returned;
    /// the objects stay held by whatever the array hands them to.
    pub(crate) fn object_array(&mut self, cells: usize, objects: u128) -> Listed {
        let [pointers, _] = self.boxed_array(cells, objects);
        pointers
    }

    /// An object array of `cells` boxed cells whose objects die with it (a
    /// transient source of a conversion): its pointers and its objects, both
    /// to release.
    pub(crate) fn boxed_array(&mut self, cells: usize, objects: u128) -> [Listed; 2] {
        let pointers = self.hold(Buffer::Pointers(cells));
        [pointers, self.priced(Buffer::Objects(cells), objects)]
    }

    /// The most bytes the export holds at once.
    pub(crate) fn peak(&self) -> u128 {
        let (mut held, mut peak) = (0u128, 0u128);
        for step in &self.steps {
            match *step {
                Step::Build(_, bytes) => {
                    held = held.saturating_add(bytes);
                    peak = peak.max(held);
                }
                Step::Release(at) => {
                    if let Step::Build(_, bytes) = self.steps[at] {
                        debug_assert!(held >= bytes, "export plan released more bytes than held");
                        held = held.saturating_sub(bytes);
                    }
                }
            }
        }
        peak
    }

    /// Admit the peak against the host under `role`, before any buffer exists;
    /// then build by the plan.
    pub(crate) fn admit(self, role: &'static str) -> PyResult<Build> {
        self.admit_in(role, &volas_core::MemoryBudget::host_default())
    }

    pub(crate) fn check_in(&self, role: &'static str, budget: &volas_core::MemoryBudget) -> PyResult<()> {
        budget.check_transient(self.cells, self.peak(), role).map_err(crate::pyerr)
    }

    /// Admit the same plan against the caller's export budget.
    pub(crate) fn admit_in(self, role: &'static str, budget: &volas_core::MemoryBudget) -> PyResult<Build> {
        self.check_in(role, budget)?;
        let count = self.steps.iter().filter(|step| matches!(step, Step::Build(..))).count();
        let mut listed = Vec::new();
        volas_core::reserve_row_storage(count, "export plan entries", |n| listed.try_reserve_exact(n))
            .map_err(crate::pyerr)?;
        listed.extend(self.steps.into_iter().filter_map(|step| match step {
            Step::Build(buffer, _) => Some(buffer),
            Step::Release(_) => None,
        }));
        Ok(Build { listed, next: 0 })
    }
}

/// An admitted plan, building its buffers in the order it lists them. Its
/// allocation operations ([`alloc`]) are the only way an export allocates.
pub(crate) struct Build {
    listed: Vec<Buffer>,
    /// The next listed buffer: every earlier one is built.
    next: usize,
}

/// The error of an export that departs from its plan: a defect, never data.
fn drift(what: String) -> PyErr {
    crate::errors::runtime_err(format!("export departs from its admitted plan: {what}"))
}

impl Build {
    /// Consume the next listed buffer, which must be `buffer` (an object
    /// buffer, built by Python as the export boxes its cells).
    fn take(&mut self, buffer: Buffer) -> PyResult<()> {
        match self.listed.get(self.next).copied() {
            Some(listed) if listed == buffer => {
                self.next += 1;
                Ok(())
            }
            listed => Err(drift(format!("it builds {buffer:?} where the plan lists {listed:?}"))),
        }
    }

    pub(crate) fn arrow_bitmap(&mut self, bytes: usize) -> PyResult<Vec<u64>> {
        self.take(Buffer::ArrowBitmap(bytes))?;
        volas_core::reserve_rows(bytes / size_of::<u64>(), "Arrow export").map_err(crate::pyerr)
    }

    /// Consume the next listed buffer for an array of `count` cells holding
    /// `cells`, before the array is allocated. One that is not the listed
    /// buffer is refused and consumes nothing.
    fn take_array(&mut self, count: usize, cells: Cells) -> PyResult<()> {
        match self.listed.get(self.next).copied() {
            Some(listed) if listed.holds(count, cells) => {
                self.next += 1;
                Ok(())
            }
            listed => Err(drift(format!("it builds {count} {cells:?} cells where the plan lists {listed:?}"))),
        }
    }

    /// The export is built: every listed buffer was.
    pub(crate) fn finish(self) -> PyResult<()> {
        match self.listed.get(self.next) {
            None => Ok(()),
            Some(left) => Err(drift(format!("it never builds the listed {left:?}"))),
        }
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
    /// Whether the export is an explicit `dtype` conversion, which then
    /// needs its dtype.
    fn typed(self) -> bool {
        false
    }

    /// The export named `name`, refusing a fill it does not take.
    fn named(name: &str, filled: bool) -> PyResult<Self> {
        let export = Self::ALL
            .iter()
            .copied()
            .find(|export| export.name() == name)
            .ok_or_else(|| crate::errors::val_err(format!("no export {name:?} has a plan here")))?;
        if filled && !export.fills() {
            return Err(crate::errors::val_err(format!("{name} takes no na_value")));
        }
        Ok(export)
    }

    /// The export named `name`, refusing a fill it does not take, a dtype it
    /// does not take and a missing dtype it needs.
    fn requested(name: &str, filled: bool, typed: bool) -> PyResult<Self> {
        let export = Self::named(name, filled)?;
        match (export.typed(), typed) {
            (false, true) => Err(crate::errors::val_err(format!("{name} takes no dtype"))),
            (true, false) => Err(crate::errors::val_err(format!("{name} needs its dtype"))),
            _ => Ok(export),
        }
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
    /// `to_numpy(dtype=...)` / `__array__(dtype=...)` to any other dtype
    /// (`na_value` optional).
    NumpyDtype,
    /// `to_pandas()`.
    Pandas,
    /// The explicit NumPy-backed pandas export.
    PandasNumpy,
    /// The Arrow-backed pandas export.
    PandasArrow,
    /// NumPy values and their missing mask.
    Masked,
}

impl Catalog for SeriesExport {
    const ALL: &'static [Self] = &[
        Self::List,
        Self::Items,
        Self::Dict,
        Self::Numpy,
        Self::NumpyObject,
        Self::Index,
        Self::NumpyDtype,
        Self::Pandas,
        Self::PandasNumpy,
        Self::PandasArrow,
        Self::Masked,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::List => "to_list",
            Self::Items => "items",
            Self::Dict => "to_dict",
            Self::Numpy => "to_numpy",
            Self::NumpyObject => "to_numpy_object",
            Self::Index => "index",
            Self::NumpyDtype => "to_numpy_dtype",
            Self::Pandas => "to_pandas",
            Self::PandasNumpy => "to_pandas_numpy",
            Self::PandasArrow => "to_pandas_arrow",
            Self::Masked => "to_masked_array",
        }
    }

    fn fills(self) -> bool {
        matches!(self, Self::Numpy | Self::NumpyObject | Self::NumpyDtype)
    }

    fn typed(self) -> bool {
        self == Self::NumpyDtype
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
    /// `to_numpy(dtype=...)` / `__array__(dtype=...)` to any other dtype
    /// (`na_value` optional).
    NumpyDtype,
    /// `exec(directive, dtype=...)` to any other dtype (`na_value` optional).
    ExecDtype,
    /// `to_pandas()`.
    Pandas,
    /// The explicit NumPy-backed pandas export.
    PandasNumpy,
    /// The Arrow-backed pandas export.
    PandasArrow,
    /// NumPy values and their missing mask.
    Masked,
}

impl Catalog for FrameExport {
    const ALL: &'static [Self] = &[
        Self::Numpy,
        Self::NumpyObject,
        Self::Index,
        Self::Exec,
        Self::ExecObject,
        Self::NumpyDtype,
        Self::ExecDtype,
        Self::Pandas,
        Self::PandasNumpy,
        Self::PandasArrow,
        Self::Masked,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Numpy => "to_numpy",
            Self::NumpyObject => "to_numpy_object",
            Self::Index => "index",
            Self::Exec => "exec",
            Self::ExecObject => "exec_object",
            Self::NumpyDtype => "to_numpy_dtype",
            Self::ExecDtype => "exec_dtype",
            Self::Pandas => "to_pandas",
            Self::PandasNumpy => "to_pandas_numpy",
            Self::PandasArrow => "to_pandas_arrow",
            Self::Masked => "to_masked_array",
        }
    }

    fn fills(self) -> bool {
        !matches!(self, Self::Index | Self::Pandas | Self::PandasNumpy | Self::PandasArrow | Self::Masked)
    }

    fn typed(self) -> bool {
        matches!(self, Self::NumpyDtype | Self::ExecDtype)
    }
}

/// A Row's exports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RowExport {
    Numpy,
    NumpyObject,
    NumpyDtype,
    Dict,
}

impl Catalog for RowExport {
    const ALL: &'static [Self] = &[Self::Numpy, Self::NumpyObject, Self::NumpyDtype, Self::Dict];

    fn name(self) -> &'static str {
        match self {
            Self::Numpy => "to_numpy",
            Self::NumpyObject => "to_numpy_object",
            Self::NumpyDtype => "to_numpy_dtype",
            Self::Dict => "to_dict",
        }
    }

    fn fills(self) -> bool {
        self != Self::Dict
    }

    fn typed(self) -> bool {
        self == Self::NumpyDtype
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
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let (mask, float) = (numpy::dtype::<bool>(py), numpy::dtype::<f64>(py));
            let mut plan = ExportPlan::new(3);
            plan.hold(Buffer::Mask(3));
            plan.hold(Buffer::Values { cells: 3, itemsize: 8 });
            let mut build = plan.admit("test cells").unwrap();
            // the listed mask, allocated
            let built = build.matrix(py, &mask, &[3]).unwrap();
            assert_eq!(built.len().unwrap(), 3);
            // an allocation the plan does not list next is refused, and
            // consumes nothing: four cells of the listed item size
            let refused = build.matrix(py, &float, &[4]).unwrap_err();
            assert!(refused.is_instance_of::<PyRuntimeError>(py));
            // the listed three cells are then allocated
            assert_eq!(build.matrix(py, &float, &[3]).unwrap().len().unwrap(), 3);
            // past the plan, an allocation is refused
            assert!(build.matrix(py, &mask, &[1]).unwrap_err().to_string().contains("lists None"));
            build.finish().unwrap();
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
        assert_eq!(
            SeriesExport::names(),
            ["to_list", "items", "to_dict", "to_numpy", "to_numpy_object", "index", "to_numpy_dtype", "to_pandas", "to_pandas_numpy", "to_pandas_arrow", "to_masked_array"]
        );
        assert_eq!(
            FrameExport::names(),
            ["to_numpy", "to_numpy_object", "index", "exec", "exec_object", "to_numpy_dtype", "exec_dtype", "to_pandas", "to_pandas_numpy", "to_pandas_arrow", "to_masked_array"]
        );
        assert_eq!(RowExport::names(), ["to_numpy", "to_numpy_object", "to_numpy_dtype", "to_dict"]);
        assert_eq!(SeriesExport::named("to_numpy", true).unwrap(), SeriesExport::Numpy);
        assert_eq!(FrameExport::named("exec_object", true).unwrap(), FrameExport::ExecObject);
        assert_eq!(FrameExport::requested("exec_dtype", true, true).unwrap(), FrameExport::ExecDtype);
        crate::entry_budget::initialize();
        Python::attach(|py| {
            for refused in [SeriesExport::named("exec", false).err(), SeriesExport::named("items", true).err(), FrameExport::named("index", true).err()] {
                assert!(refused.unwrap().is_instance_of::<PyValueError>(py));
            }
            for refused in [
                SeriesExport::requested("to_numpy_dtype", false, false).err(),
                FrameExport::requested("to_numpy", false, true).err(),
                FrameExport::requested("to_pandas", true, false).err(),
                RowExport::requested("to_dict", true, false).err(),
            ] {
                assert!(refused.unwrap().is_instance_of::<PyValueError>(py));
            }
        });
    }
}
