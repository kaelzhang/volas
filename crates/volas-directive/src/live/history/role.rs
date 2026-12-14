use volas_core::{MemoryBudget, Result};

use super::{anchors::AnchorSnapshot, Anchors, Checkpoint};

impl Checkpoint {
    pub(in crate::live) fn reads_raw_column(&self, name: &str) -> bool {
        self.raw.iter().any(|(input, _)| input == name)
    }
}

impl Anchors {
    /// Take an immutable view of the anchors over the old schema. A publisher
    /// still holding that schema cannot add to this view after the role changes.
    pub(in crate::live) fn frozen_without_raw_column(
        &self,
        name: &str,
        budget: &mut MemoryBudget,
    ) -> Result<Option<Self>> {
        let anchors = self.bounded_in(0, usize::MAX, budget)?;
        let reads = |point: &Checkpoint| point.reads_raw_column(name);
        let has_input = match &anchors.frozen {
            None => false,
            Some(AnchorSnapshot::Dense(range) | AnchorSnapshot::Sparse(range)) => range.points().iter().any(reads),
            Some(AnchorSnapshot::Many(store)) => {
                let mut previous_end = 0;
                store.get().chunks.iter().any(|chunk| {
                    let len = chunk.end - previous_end;
                    previous_end = chunk.end;
                    chunk.points.get().slice()[chunk.start..chunk.start + len].iter().any(reads)
                })
            }
        };
        Ok((!has_input).then_some(anchors))
    }
}
