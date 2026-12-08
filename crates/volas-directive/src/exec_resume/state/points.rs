use volas_core::dataframe::{StateWordArena, StateWordWriter};
use volas_core::materialization::{AdmittedWorkspace, MaterializationPlan, MemoryBudget};

/// Framed continuation snapshots share immutable word chunks. The byte layout
/// is exactly this module's ordinary node/chain wire format; core stores only slices.
pub(in crate::exec_resume) struct FramedPoints {
    rows: Vec<usize>,
    words: StateWordArena,
    workspace: AdmittedWorkspace,
}

impl FramedPoints {
    pub fn try_with_plan(
        count: usize, planned_words: usize, workspace: Option<AdmittedWorkspace>,
    ) -> volas_core::Result<Self> {
        let row_bytes = count as u128 * size_of::<usize>() as u128;
        let arena = StateWordArena::metadata_bytes(count)
            + count as u128 * size_of::<(usize, volas_core::StateWords)>() as u128 + planned_words as u128 * 8;
        let bytes = row_bytes + arena;
        let workspace = match workspace {
            Some(workspace) => {
                workspace.check(count, bytes)?;
                workspace
            }
            None => {
                let mut plan = MaterializationPlan::new("checkpoint snapshots", count);
                let slot = plan.push_workspace(0, bytes);
                let mut admitted = plan.admit(&mut MemoryBudget::host_default())?;
                let workspace = admitted.workspace(slot)?;
                admitted.finish();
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

    /// Compose a chain while preserving this owner's wire layout.
    pub fn try_transform(
        &mut self,
        widths: Vec<usize>,
        mut write: impl FnMut(usize, &[f64], &mut StateWordWriter<'_>) -> volas_core::Result<bool>,
    ) -> volas_core::Result<()> {
        let planned_words = widths.iter().copied().fold(0usize, usize::saturating_add);
        let resident = (self.rows.capacity() + widths.capacity()) as u128 * size_of::<usize>() as u128;
        let workspace = self.workspace.with_resident(resident);
        let mut next = Self::try_with_plan(self.rows.len(), planned_words, Some(workspace))?;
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

    pub fn finish(self) -> volas_core::Result<Vec<(usize, volas_core::StateWords)>> {
        if self.rows.is_empty() { return Ok(Vec::new()); }
        let retained = self.words.retained_bytes();
        let rows = self.rows.capacity() as u128 * size_of::<usize>() as u128;
        let states = self.words.finish()?;
        let workspace = self.workspace;
        let live = retained + rows
            + states.capacity() as u128 * size_of::<volas_core::StateWords>() as u128;
        let mut out = workspace.alloc_vec(self.rows.len(), live)?;
        out.extend(self.rows.into_iter().zip(states));
        Ok(out)
    }
}
