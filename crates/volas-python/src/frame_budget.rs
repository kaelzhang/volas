//! The frame's budget: the one owner of the bytes building a frame from its planned
//! inputs holds at once — while its plans are read, when the frame is admitted, as each
//! column and the index are built, and as a `dtype=` cast or a conversion
//! (`to_datetime`) rewrites the columns built.

use pyo3::prelude::*;
use volas_core::{Column, DType};

use crate::frame_input::{ColumnBudget, ColumnPlan, Inspected, PyColumnPlan};
use crate::pyerr;

/// What a refusal of the frame's bytes calls them.
const STORAGE: &str = "frame input bytes";

/// The frame's budget — the one owner of its peak, the most bytes building it holds at
/// once — and of what its plans may hold. Building a column holds what the columns built
/// before it retain, its own peak, and what every input after it already holds
/// ([`ColumnBudget::held`]: the list a sequence was read into lives from its planning to
/// its build); building the index (after the columns) holds what every column retains
/// and its own peak; a cast of the columns built to the frame's `dtype=` (or a
/// conversion of them) holds what every column and the index retain, each column's cast
/// replacing it in turn.
pub(crate) struct FrameBudget {
    columns: Vec<ColumnBudget>,
    index: Option<ColumnBudget>,
    cast: Option<DType>,
}

/// The frame's peak as a plan being read holds `h` bytes: `max(with + h, without)` —
/// the most bytes building an input holds while the plan holds them, and building any
/// other.
#[derive(Clone, Copy)]
pub(crate) struct HeldPeak {
    with: u128,
    without: u128,
    /// The frame's most rows (the count a refusal names).
    rows: usize,
}

impl HeldPeak {
    /// Refuse the frame's peak as the plan holds `held` bytes.
    pub(crate) fn hold(self, held: u128) -> PyResult<()> {
        let bytes = self.with.saturating_add(held).max(self.without);
        volas_core::admit_bytes(self.rows, bytes, STORAGE).map_err(pyerr)
    }
}

impl FrameBudget {
    /// The budget of the frame of `columns` and `index`, its columns cast to `cast` once
    /// built (none: not cast).
    fn new(columns: Vec<ColumnBudget>, index: Option<ColumnBudget>, cast: Option<DType>) -> Self {
        Self { columns, index, cast }
    }

    /// The bytes building each column holds, then the index's.
    fn terms(&self) -> (Vec<u128>, u128) {
        let index_held = self.index.map_or(0, |index| index.held);
        let mut later = self.columns.iter().fold(index_held, |held, b| held.saturating_add(b.held));
        let mut built = 0u128;
        let mut terms = Vec::with_capacity(self.columns.len());
        for b in &self.columns {
            later = later.saturating_sub(b.held);
            terms.push(built.saturating_add(b.peak).saturating_add(later));
            built = built.saturating_add(b.retained);
        }
        (terms, self.index.map_or(0, |index| built.saturating_add(index.index_peak())))
    }

    /// The most bytes casting the columns built to [`FrameBudget::cast`] holds: what the
    /// columns and the index retain, each column not of the target dtype replaced in turn
    /// by its cast (a borrowed column's buffer stays with its `Series`).
    fn cast_peak(&self) -> u128 {
        let Some(target) = self.cast else { return 0 };
        let index = self.index.map_or(0, ColumnBudget::index_retained);
        let mut live = self.retained().saturating_add(index);
        let mut peak = 0u128;
        for b in self.columns.iter().filter(|b| b.dtype != Some(target)) {
            let cast = if target == DType::Utf8 {
                volas_core::BufferKind::StrColumn {
                    rows: b.rows,
                    spare_rows: 0,
                    payload_bytes: b.rows as u128,
                    spare_bytes: 0,
                    validity: volas_core::ValiditySpec::None,
                }
                .bytes()
            } else {
                volas_core::BufferKind::FixedColumn {
                    dtype: target,
                    rows: b.rows,
                    spare: 0,
                    validity: volas_core::ValiditySpec::None,
                }
                .bytes()
            };
            peak = peak.max(live.saturating_add(cast));
            live = if b.borrowed { live } else { live.saturating_sub(b.retained) }.saturating_add(cast);
        }
        peak
    }

    /// The frame's peak.
    fn peak(&self) -> u128 {
        let (terms, index) = self.terms();
        terms.into_iter().fold(index.max(self.cast_peak()), u128::max)
    }

    /// The bytes the columns retain once built.
    fn retained(&self) -> u128 {
        self.columns.iter().fold(0, |bytes, b| bytes.saturating_add(b.retained))
    }

    /// The most rows of an input (the count a refusal names).
    fn rows(&self) -> usize {
        self.columns.iter().chain(&self.index).map(|b| b.rows).max().unwrap_or(0)
    }

    /// Plan the frame of the columns `values` and the index `index`: every input is
    /// priced first; then each sequence (no list, tuple, array or pandas object) is read
    /// into the list its plan holds, refused — before it holds past them — once the
    /// frame's peak with what it holds exceeds the host's physical memory (a
    /// `MemoryError`, as the frame's own admission refuses it).
    pub(crate) fn plan<'py>(
        values: &[Bound<'py, PyAny>],
        index: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(Vec<PyColumnPlan<'py>>, Option<PyColumnPlan<'py>>)> {
        let inspected = values.iter().map(PyColumnPlan::inspect).collect::<PyResult<Vec<_>>>()?;
        let index = index.map(PyColumnPlan::inspect).transpose()?;
        let mut frame = Self::new(
            inspected.iter().map(Inspected::budget).collect(),
            index.as_ref().map(Inspected::budget),
            None,
        );
        let mut columns = Vec::with_capacity(inspected.len());
        for (at, input) in inspected.into_iter().enumerate() {
            let plan = input.read(|| frame.held_peak(Some(at)))?;
            frame.columns[at] = plan.budget();
            columns.push(plan);
        }
        let index = index.map(|input| input.read(|| frame.held_peak(None))).transpose()?;
        Ok((columns, index))
    }

    /// The frame's peak as the plan of column `at` (the index for `None`), not yet read,
    /// holds what it reads: priced at the least it holds besides ([`HeldPeak`]).
    fn held_peak(&self, at: Option<usize>) -> HeldPeak {
        let mut frame = Self::new(self.columns.clone(), self.index, None);
        let pending = match at {
            Some(at) => &mut frame.columns[at],
            None => frame.index.as_mut().expect("a pending index is planned"),
        };
        *pending = ColumnBudget { held: 0, peak: pending.retained, ..*pending };
        let (terms, index) = frame.terms();
        let most = |terms: &[u128]| terms.iter().copied().fold(0, u128::max);
        let rows = self.rows();
        match at {
            // building it and every column before it, while it holds what it read
            Some(at) => HeldPeak { with: most(&terms[..=at]), without: most(&terms[at + 1..]).max(index), rows },
            None => HeldPeak { with: most(&terms).max(index), without: 0, rows },
        }
    }

    /// Admit the frame — an input past the host's physical memory by itself refused by
    /// its own admission ([`ColumnPlan::admit_single`]), then the frame's peak — and start
    /// building it.
    fn admit<P: ColumnPlan, E: ColumnPlan>(plans: &[P], index: Option<&E>, cast: Option<DType>) -> PyResult<FrameBuild> {
        let host = u128::from(volas_core::host_memory());
        let columns = plans.iter().map(|plan| single(plan, host)).collect::<PyResult<Vec<_>>>()?;
        let index = index.map(|plan| single(plan, host)).transpose()?;
        let frame = Self::new(columns, index, cast);
        volas_core::admit_bytes(frame.rows(), frame.peak(), STORAGE).map_err(pyerr)?;
        let held_later = frame.columns.iter().chain(&frame.index).fold(0u128, |held, b| held.saturating_add(b.held));
        Ok(FrameBuild { remaining: frame.retained(), held_later, used: 0, host, frame })
    }
}

/// The budget of `plan`, refused by its own admission when it is past the host's `host`
/// bytes by itself.
fn single(plan: &impl ColumnPlan, host: u128) -> PyResult<ColumnBudget> {
    let b = plan.budget();
    if b.peak > host {
        plan.admit_single()?;
    }
    Ok(b)
}

/// A frame being built from its admitted plans, in order — its columns, then its index —
/// against its [`FrameBudget`]: what the inputs built so far use, what the columns not
/// yet built are priced at, and what the inputs not yet built hold.
struct FrameBuild {
    frame: FrameBudget,
    host: u128,
    used: u128,
    remaining: u128,
    held_later: u128,
}

impl FrameBuild {
    /// Admit building the column of budget `b` next, and the bytes the frame leaves it:
    /// the host's memory less what the columns built use, what the columns after it are
    /// priced at, and what they and the index hold or retain.
    fn column(&mut self, b: ColumnBudget) -> PyResult<u64> {
        self.remaining = self.remaining.saturating_sub(b.retained);
        self.held_later = self.held_later.saturating_sub(b.held);
        let building = self.used.saturating_add(b.peak).saturating_add(self.held_later);
        volas_core::admit_bytes(b.rows, building, STORAGE).map_err(pyerr)?;
        Ok(self.host.saturating_sub(self.others()) as u64)
    }

    /// Count the column `col` of budget `b` built, refusing the frame once what it uses
    /// exceeds the host's memory.
    fn column_built(&mut self, b: ColumnBudget, col: &Column) -> PyResult<()> {
        if b.borrowed {
            return Ok(());
        }
        self.used = self.used.saturating_add(col.storage_bytes());
        volas_core::admit_bytes(col.len(), self.others(), STORAGE).map_err(pyerr)
    }

    /// What the columns built use, and what the inputs not yet built are priced at or hold.
    fn others(&self) -> u128 {
        self.used.saturating_add(self.remaining).saturating_add(self.held_later).saturating_add(self.frame.index.map_or(0, ColumnBudget::index_retained))
    }

    /// Admit building the index of budget `eb` (after every column), and the bytes the
    /// frame leaves it: the host's memory less what the columns built use.
    fn index(&self, eb: ColumnBudget) -> PyResult<u64> {
        volas_core::admit_bytes(eb.rows, self.used.saturating_add(eb.index_peak()), STORAGE).map_err(pyerr)?;
        Ok(self.host.saturating_sub(self.used) as u64)
    }

    /// Count the index labels `col` of budget `eb` built: `int32` labels are kept widened.
    fn index_built(&mut self, eb: ColumnBudget, col: &Column) {
        if col.dtype() == DType::I32 {
            self.used = self.used.saturating_add((col.len() as u128).saturating_mul(8));
        } else if !eb.borrowed {
            self.used = self.used.saturating_add(col.storage_bytes());
        }
    }
}

/// Admit and build a frame from its planned columns `plans` and optional planned
/// `index`, its columns to be cast to `cast` (a `dtype=`, or a conversion's dtype) once
/// built — all against the one [`FrameBudget`]:
/// - any single over-host input is refused by its own zero-allocation `admit_single`, then
///   the frame's peak (building each column while the inputs planned after it hold what
///   they hold, building the index, casting to `cast`) before column 0 allocates;
/// - each column is built from its plan, in order, and may take what the frame leaves it
///   ([`FrameBuild::column`]); then the index.
///
/// Returns the columns, the index labels, and the bytes they use (what a cast after them
/// starts from).
pub(crate) fn materialize_plans<P: ColumnPlan, E: ColumnPlan>(
    plans: Vec<P>,
    index: Option<E>,
    cast: Option<DType>,
) -> PyResult<(Vec<Column>, Option<Column>, u128)> {
    let mut build = FrameBudget::admit(&plans, index.as_ref(), cast)?;
    let mut cols = Vec::with_capacity(plans.len());
    for plan in plans {
        let b = plan.budget();
        let col = plan.build(build.column(b)?)?;
        build.column_built(b, &col)?;
        cols.push(col);
    }
    let labels = match index {
        Some(plan) => {
            let eb = plan.budget();
            let col = plan.build(build.index(eb)?)?;
            build.index_built(eb, &col);
            Some(col)
        }
        None => None,
    };
    Ok((cols, labels, build.used))
}
