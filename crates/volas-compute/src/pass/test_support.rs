//! Test-only state-sink and pass-capture helpers.

use super::{try_copy_marks, KernelPass, StateSink, States};
use volas_core::{Column, Result};

pub(crate) trait StateSinkTestExt: StateSink {
    fn shifted(&self, _start: usize) -> Self { self.child() }
    fn restore_offset(&mut self, _start: usize) {}
}

impl StateSinkTestExt for () {}
impl StateSinkTestExt for super::ValueSink {}

impl StateSinkTestExt for States {
    fn shifted(&self, start: usize) -> Self {
        if let Some(err) = self.points.error() { return Self::failed(err.clone()); }
        let first = self.marks.partition_point(|&end| end <= start);
        let slice = &self.marks[first..];
        let planned = if slice.is_empty() { 0 } else { self.points.max_words };
        try_copy_marks(slice, start, self.workspace.clone())
            .and_then(|marks| Self::try_with_ordered_marks(marks, planned, self.workspace.clone()))
            .unwrap_or_else(Self::failed)
    }

    fn restore_offset(&mut self, start: usize) {
        self.points.restore_offset(start);
    }
}

impl States {
    /// Request snapshots at positive row counts, pre-admitting and reserving
    /// `planned_words` of snapshot storage.
    pub(crate) fn try_with_marks(marks: Vec<usize>, planned_words: usize) -> Result<Self> {
        Self::try_with_workspace(marks, planned_words, None)
    }

    /// Request snapshots at positive row counts in tests.
    pub fn with_marks(marks: Vec<usize>) -> Self {
        let planned = (volas_core::host_memory() as usize / 8).saturating_sub(marks.len().saturating_mul(3));
        Self::try_with_marks(marks, planned).unwrap_or_else(Self::failed)
    }
}

impl KernelPass {
    /// Run with selected snapshot row counts in tests.
    pub fn run_marked(marks: &[usize], run: impl FnOnce(&mut States) -> Column) -> Option<Self> {
        let mut plan = volas_core::MaterializationPlan::new("test pass", 1);
        let slot = plan.push_workspace(0, 16 << 20);
        let mut mem = volas_core::MemoryBudget::host_default();
        let mut scope = mem.scope();
        let mut admitted = plan.admit(&mut scope).ok()?;
        let ws = admitted.workspace(slot).ok()?;
        admitted.finish();
        scope.commit();
        let planned = (ws.remaining_bytes().unwrap_or(0) as usize / 16)
            .saturating_sub(marks.len().saturating_mul(3));
        let requested = try_copy_marks(marks, 0, Some(ws.clone())).ok()?;
        let states = States::try_with_workspace(requested, planned, Some(ws)).ok()?;
        Self::run_with_states(states, run).ok().flatten()
    }

    /// Run with selected snapshot row counts, propagating capture admission errors.
    pub fn try_run_marked(
        marks: &[usize],
        planned_words: usize,
        run: impl FnOnce(&mut States) -> Column,
    ) -> Result<Option<Self>> {
        let requested = try_copy_marks(marks, 0, None)?;
        let states = States::try_with_workspace(requested, planned_words, None)?;
        Self::run_with_states(states, run)
    }

    pub(crate) fn run(run: impl FnOnce(&mut States) -> Column) -> Option<Self> {
        Self::run_marked(&[], run)
    }

    fn run_with_states(mut states: States, run: impl FnOnce(&mut States) -> Column) -> Result<Option<Self>> {
        let values = run(&mut states);
        states.take_error()?;
        let (Some(after), Some(before)) = (states.after, states.before) else {
            return Ok(None);
        };
        Ok(Some(Self { values, after, before, points: states.points }))
    }
}
