use volas_core::{MemoryBudget, Result};

use super::{anchors::{bank_range, AnchorSnapshot}, Anchors, Checkpoint, ANCHOR_SPACING};

impl Checkpoint {
    pub(in crate::live) fn reads_raw_column(&self, name: &str) -> bool {
        self.raw.iter().any(|(input, _)| input == name)
    }
}

impl Anchors {
    /// Reserve a writer for a range that can publish a periodic checkpoint.
    pub(in crate::live) fn with_writer_in(origin: usize, rows: usize, budget: &mut MemoryBudget) -> Result<Self> {
        let anchors = Self::default();
        if rows >= ANCHOR_SPACING - origin % ANCHOR_SPACING {
            anchors.try_share_in(budget)
        } else {
            Ok(anchors)
        }
    }

    pub(in crate::live) fn has_writer(&self) -> bool { self.held.get().is_some() }

    pub(in crate::live) fn has_snapshot(&self) -> bool { self.frozen.is_some() }

    /// Take an immutable view of the anchors over the old schema. A publisher
    /// still holding that schema cannot add to this view after the role changes.
    pub(in crate::live) fn frozen_without_raw_column(
        &self,
        name: &str,
        budget: &mut MemoryBudget,
    ) -> Result<Option<Self>> {
        let (anchors, _) = self.selection_in(0, usize::MAX, None, budget)?;
        let reads = |point: &Checkpoint| point.reads_raw_column(name);
        let has_input = match &anchors.frozen {
            None => false,
            Some(AnchorSnapshot::Bank { points, start, len, .. }) => bank_range(points.get(), *start, *len).iter().any(reads),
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
