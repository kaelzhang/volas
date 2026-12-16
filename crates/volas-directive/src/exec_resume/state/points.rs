use volas_compute::{StateWordArena, StateWordWriter, StateWords};
use volas_core::materialization::AdmittedWorkspace;

/// Framed continuation snapshots share immutable word chunks. The byte layout
/// is exactly this module's ordinary node/chain wire format; core stores only slices.
pub(in crate::exec_resume) struct FramedPoints {
    rows: Vec<usize>,
    words: StateWordArena,
    workspace: AdmittedWorkspace,
}

#[derive(Default)]
pub(in crate::exec_resume) struct FramedBatch {
    rows: Vec<usize>,
    states: Vec<StateWords>,
    pub word_bytes: u128,
}

impl FramedBatch {
    pub fn allocated_bytes(&self) -> u128 {
        self.word_bytes + self.rows.capacity() as u128 * size_of::<usize>() as u128
            + self.states.capacity() as u128 * size_of::<StateWords>() as u128
    }

    pub fn iter(&self) -> impl Iterator<Item = (usize, &StateWords)> {
        self.rows.iter().copied().zip(&self.states)
    }

    pub fn into_records(self) -> impl Iterator<Item = (usize, StateWords)> {
        self.rows.into_iter().zip(self.states)
    }
}

impl FramedPoints {
    pub(in crate::exec_resume) fn metadata_bytes(count: usize) -> u128 {
        StateWordArena::metadata_bytes(count)
            + count as u128 * size_of::<usize>() as u128
    }

    pub(in crate::exec_resume) fn uniform_build_bytes(count: usize, width: usize) -> u128 {
        StateWordArena::uniform_bytes(count, width).0 + count as u128 * size_of::<usize>() as u128
    }

    pub(in crate::exec_resume) fn uniform_finish_bytes(count: usize, width: usize) -> u128 {
        let (open, _) = StateWordArena::uniform_bytes(count, width);
        let rows = count as u128 * size_of::<usize>() as u128;
        let states = count as u128 * size_of::<StateWords>() as u128;
        open + rows + states
    }

    pub(in crate::exec_resume) fn try_with_uniform(
        count: usize, width: usize, workspace: AdmittedWorkspace,
    ) -> volas_core::Result<Self> {
        let rows = workspace.alloc_vec(count, 0)?;
        let arena = workspace.with_resident(rows.capacity() as u128 * size_of::<usize>() as u128);
        let words = StateWordArena::try_with_uniform_workspace(count, width, arena)?;
        Ok(Self { rows, words, workspace })
    }

    pub fn try_with_plan(
        count: usize, planned_words: usize, workspace: AdmittedWorkspace,
    ) -> volas_core::Result<Self> {
        let row_bytes = count as u128 * size_of::<usize>() as u128;
        let bytes = Self::metadata_bytes(count) + planned_words as u128 * 8;
        workspace.check(count, bytes)?;
        let rows = workspace.alloc_vec(count, 0)?;
        let arena_workspace = workspace.with_resident(row_bytes);
        let words = StateWordArena::try_with_workspace(count, planned_words, arena_workspace)?;
        Ok(Self { rows, words, workspace })
    }

    pub fn iter(&self) -> impl Iterator<Item = (usize, &[f64])> {
        self.rows.iter().copied().zip(self.words.iter())
    }
    #[cfg(test)]
    pub(in crate::exec_resume) fn allocated_bytes(&self) -> u128 {
        self.words.allocated_bytes() + self.rows.capacity() as u128 * size_of::<usize>() as u128
    }

    pub(in crate::exec_resume) fn uncovered_bytes(&self, workspace: &AdmittedWorkspace) -> u128 {
        self.words.uncovered_bytes(workspace) + self.rows.capacity() as u128 * size_of::<usize>() as u128
    }

    /// Append a chain already formed through this owner's chain framing helpers.
    pub fn push(&mut self, end: usize, state: &[f64]) -> volas_core::Result<()> {
        self.words.try_write(state.len(), |words| {
            words.extend_from_slice(state)?;
            Ok(true)
        })?;
        self.rows.push(end);
        Ok(())
    }

    pub fn push_typed(&mut self, end: usize, state: &[f64]) -> volas_core::Result<()> {
        self.words.try_write(state.len().saturating_add(1), |words| {
            words.push(super::TYPED_NODE)?;
            words.extend_from_slice(state)?;
            Ok(true)
        })?;
        self.rows.push(end);
        Ok(())
    }

    /// Compose a chain while preserving this owner's wire layout.
    pub fn try_transform(
        &mut self,
        widths: Vec<usize>,
        workspace: AdmittedWorkspace,
        mut write: impl FnMut(usize, &[f64], &mut StateWordWriter<'_>) -> volas_core::Result<bool>,
    ) -> volas_core::Result<()> {
        let planned_words = widths.iter().copied().fold(0usize, usize::saturating_add);
        let resident = self.uncovered_bytes(&workspace)
            + widths.capacity() as u128 * size_of::<usize>() as u128;
        let mut next = Self::try_with_plan(
            self.rows.len(),
            planned_words,
            workspace.with_resident(resident),
        )?;
        for ((end, state), width) in self.iter().zip(widths) {
            if width == 0 { continue; }
            if next.words.try_write(width, |words| write(end, state, words))? {
                next.rows.push(end);
            }
        }
        next.workspace = self.workspace.clone();
        *self = next;
        Ok(())
    }

    #[cfg(test)]
    pub fn finish(self) -> volas_core::Result<FramedBatch> {
        let workspace = self.workspace.clone();
        self.finish_in(workspace)
    }

    pub(in crate::exec_resume) fn finish_in(self, workspace: AdmittedWorkspace) -> volas_core::Result<FramedBatch> {
        if self.rows.is_empty() { return Ok(FramedBatch::default()); }
        let retained = self.words.retained_bytes();
        let rows = self.rows.capacity() as u128 * size_of::<usize>() as u128;
        let states = self.words.finish_in(&workspace.with_resident(rows))?;
        debug_assert_eq!(self.rows.len(), states.len());
        Ok(FramedBatch { rows: self.rows, states, word_bytes: retained })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use volas_core::materialization::{MaterializationPlan, MemoryBudget};

    #[test]
    fn try_transform_counts_existing_arena_bytes_against_budget() {
        let count = 64usize;
        let width = 1024usize;
        let single_bytes = FramedPoints::metadata_bytes(count) + (count * width) as u128 * 8;
        // Cap fits one arena plus chunk overhead and widths, but NOT two concurrent arenas.
        let cap = single_bytes + single_bytes / 2 + 131072;
        let mut plan = MaterializationPlan::new("points transform test", count);
        let slot = plan.push_workspace(0, cap);
        let mut budget = MemoryBudget::with_cap(Some(cap as u64 + 131072));
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope).unwrap();
        let workspace = admitted.workspace(slot).unwrap();
        admitted.finish();
        scope.commit();

        let mut points = FramedPoints::try_with_plan(count, count * width, workspace.clone()).unwrap();
        let payload = vec![1.0; width];
        for row in 0..count {
            points.push(row, &payload).unwrap();
        }
        assert!(
            points.allocated_bytes() * 2 > cap,
            "test setup must have 2 * allocated_bytes > cap"
        );
        let widths = vec![width; count];
        let err = points.try_transform(widths, workspace, |_, state, words| {
            words.extend_from_slice(state)?;
            Ok(true)
        });
        assert!(
            matches!(err, Err(volas_core::VolasError::Memory(_))),
            "expected Memory error when old and new arenas together exceed cap, got {err:?}"
        );
    }

    #[test]
    fn try_transform_does_not_pin_transient_workspace_into_finish() {
        let count = 32usize;
        let width = 64usize;
        let base_cap = 512 * 1024u128;
        let mut plan = MaterializationPlan::new("points finish workspace test", count);
        let slot = plan.push_workspace(0, base_cap);
        let mut budget = MemoryBudget::with_cap(Some(base_cap as u64 + 65536));
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope).unwrap();
        let base_ws = admitted.workspace(slot).unwrap();
        admitted.finish();
        scope.commit();

        let mut points = FramedPoints::try_with_plan(count, count * width, base_ws.clone()).unwrap();
        let payload = vec![1.0; width];
        for row in 0..count {
            points.push(row, &payload).unwrap();
        }
        // Pass a transient workspace carrying large temporary resident bytes (simulating b + snapshots).
        let transient_resident = 384 * 1024u128;
        let transient_ws = base_ws.with_resident(transient_resident);
        let widths = vec![width; count];
        points.try_transform(widths, transient_ws, |_, state, words| {
            words.extend_from_slice(state)?;
            Ok(true)
        }).unwrap();
        // After transient buffers are dropped, a subsequent transform (or finish) using self.workspace
        // must NOT still carry the transient 256 KiB resident charge.
        let bigger = vec![width * 12; count];
        points.try_transform(bigger, base_ws, |_, state, words| {
            for _ in 0..12 { words.extend_from_slice(state)?; }
            Ok(true)
        }).expect("try_transform must not pin transient workspace into self.workspace");
        let batch = points.finish().expect("finish must succeed on base workspace");
        assert_eq!(batch.iter().count(), count);
    }

    #[test]
    fn transforming_checkpoints_extends_each_record_and_refuses_over_host_storage() {
        let mut budget = MemoryBudget::host_default();
        let mut plan = MaterializationPlan::new("checkpoint transform", 2);
        let slot = plan.push_workspace(0, budget.limit() - AdmittedWorkspace::owner_bytes());
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope).unwrap();
        let ws = admitted.workspace(slot).unwrap();
        admitted.finish();
        let mut points = FramedPoints::try_with_plan(2, 5, ws.clone()).unwrap();
        points.push(529, &[1.0, f64::NAN]).unwrap();
        points.push(1553, &[2.0, 3.0, 4.0]).unwrap();
        points.try_transform(vec![3, 4], ws.clone(), |_, state, out| {
            out.extend_from_slice(state)?;
            out.push(5.0)?;
            Ok(true)
        }).unwrap();
        assert_eq!(points.iter().nth(1), Some((1553, &[2.0, 3.0, 4.0, 5.0][..])));
        let over_words = usize::try_from(volas_core::host_memory() / 8).unwrap() + 1;
        assert!(matches!(
            points.try_transform(vec![over_words, 4], ws, |_, _, _| Ok(true)),
            Err(volas_core::VolasError::Memory(_))
        ));
        assert_eq!(points.iter().nth(1), Some((1553, &[2.0, 3.0, 4.0, 5.0][..])));
    }
}
