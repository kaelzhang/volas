use volas_compute::{StateWordArena, StateWordWriter, StateWords};
use volas_core::materialization::{AdmittedWorkspace, MaterializationPlan, MemoryBudget};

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
        count: usize, planned_words: usize, workspace: Option<AdmittedWorkspace>,
    ) -> volas_core::Result<Self> {
        let row_bytes = count as u128 * size_of::<usize>() as u128;
        let bytes = Self::metadata_bytes(count) + planned_words as u128 * 8;
        let workspace = match workspace {
            Some(workspace) => {
                workspace.check(count, bytes)?;
                workspace
            }
            None => {
                let mut plan = MaterializationPlan::new("checkpoint snapshots", count);
                let slot = plan.push_workspace(0, bytes);
                let mut budget = MemoryBudget::host_default();
                let mut scope = budget.scope();
                let mut admitted = plan.admit(&mut scope)?;
                let workspace = admitted.workspace(slot)?;
                admitted.finish();
                scope.commit();
                workspace
            }
        };
        let rows = workspace.alloc_vec(count, 0)?;
        let arena_workspace = workspace.with_resident(row_bytes);
        let words = StateWordArena::try_with_workspace(count, planned_words, arena_workspace)?;
        Ok(Self { rows, words, workspace })
    }

    pub fn iter(&self) -> impl Iterator<Item = (usize, &[f64])> {
        self.rows.iter().copied().zip(self.words.iter())
    }
    pub(in crate::exec_resume) fn allocated_bytes(&self) -> u128 {
        self.words.allocated_bytes() + self.rows.capacity() as u128 * size_of::<usize>() as u128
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
        workspace: Option<AdmittedWorkspace>,
        mut write: impl FnMut(usize, &[f64], &mut StateWordWriter<'_>) -> volas_core::Result<bool>,
    ) -> volas_core::Result<()> {
        let planned_words = widths.iter().copied().fold(0usize, usize::saturating_add);
        let resident = self.allocated_bytes()
            + widths.capacity() as u128 * size_of::<usize>() as u128;
        let base = workspace.unwrap_or_else(|| self.workspace.clone());
        let mut next = Self::try_with_plan(
            self.rows.len(),
            planned_words,
            Some(base.with_resident(resident)),
        )?;
        for ((end, state), width) in self.iter().zip(widths) {
            if width == 0 { continue; }
            if next.words.try_write(width, |words| write(end, state, words))? {
                next.rows.push(end);
            }
        }
        next.workspace = base;
        *self = next;
        Ok(())
    }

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

        let mut points = FramedPoints::try_with_plan(count, count * width, Some(workspace)).unwrap();
        let payload = vec![1.0; width];
        for row in 0..count {
            points.push(row, &payload).unwrap();
        }
        assert!(
            points.allocated_bytes() * 2 > cap,
            "test setup must have 2 * allocated_bytes > cap"
        );
        let widths = vec![width; count];
        let err = points.try_transform(widths, None, |_, state, words| {
            words.extend_from_slice(state)?;
            Ok(true)
        });
        assert!(
            matches!(err, Err(volas_core::VolasError::Memory(_))),
            "expected Memory error when old and new arenas together exceed cap, got {err:?}"
        );
    }
}
