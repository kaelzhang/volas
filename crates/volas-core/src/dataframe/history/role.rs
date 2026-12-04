use super::{AnchorSnapshot, Anchors, Checkpoint};

impl Checkpoint {
    pub(in crate::dataframe) fn reads_raw_column(&self, name: &str) -> bool {
        self.raw.iter().any(|(input, _)| input == name)
    }
}

impl Anchors {
    /// Take an immutable view of the anchors over the old schema. A publisher
    /// still holding that schema cannot add to this view after the role changes.
    pub(in crate::dataframe) fn frozen_without_raw_column(&self, name: &str) -> Option<Self> {
        let anchors = self.bounded(0, usize::MAX);
        let reads = |point: &Checkpoint| point.reads_raw_column(name);
        let has_input = match &anchors.frozen {
            None => false,
            Some(AnchorSnapshot::Dense(range) | AnchorSnapshot::Sparse(range)) => range.points().iter().any(reads),
            Some(AnchorSnapshot::Many(store)) => {
                let mut previous_end = 0;
                store.chunks.iter().any(|chunk| {
                    let len = chunk.end - previous_end;
                    previous_end = chunk.end;
                    chunk.points.slice()[chunk.start..chunk.start + len].iter().any(reads)
                })
            }
        };
        (!has_input).then_some(anchors)
    }
}
