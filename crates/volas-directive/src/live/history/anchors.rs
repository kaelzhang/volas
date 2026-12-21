//! Sorted periodic checkpoint anchors owned by a cached computed column.

use volas_core::materialization::{AdmittedArc, AdmittedVec, AllocSink, AllocationOwner, BudgetScope};
use volas_core::Result;

use super::{Checkpoint, CheckpointRef};

/// Spacing between periodic checkpoint anchors (rows).
pub(crate) const ANCHOR_SPACING: usize = 256;

/// Periodic checkpoint anchors stored in ascending `at` order.
#[derive(Debug, Default)]
pub(crate) struct Anchors {
    points: Vec<CheckpointRef>,
    _owner: Option<AllocationOwner>,
}

/// Read-only borrowed view over a column's anchors.
#[derive(Clone, Copy)]
pub(crate) struct AnchorView<'a> {
    points: &'a [CheckpointRef],
}

impl<'a> AnchorView<'a> {
    #[allow(dead_code)]
    pub(crate) fn empty() -> Self {
        Self { points: &[] }
    }

    #[allow(dead_code)]
    pub(crate) fn as_slice(&self) -> &'a [CheckpointRef] {
        self.points
    }

    /// Nearest anchor with `point.at <= at`.
    pub(crate) fn nearest(&self, at: usize) -> Option<CheckpointRef> {
        let idx = self.points.partition_point(|p| p.at <= at);
        idx.checked_sub(1).map(|i| AdmittedArc::clone(&self.points[i]))
    }
}

impl Anchors {
    pub(crate) fn view(&self) -> AnchorView<'_> {
        AnchorView {
            points: &self.points,
        }
    }

    #[allow(dead_code)]
    pub(crate) fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    #[allow(dead_code)]
    pub(crate) fn len(&self) -> usize {
        self.points.len()
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = &CheckpointRef> {
        self.points.iter()
    }

    #[allow(dead_code)]
    pub(crate) fn nearest(&self, at: usize) -> Option<CheckpointRef> {
        self.view().nearest(at)
    }

    pub(crate) fn fork_in(&self, sink: &mut AllocSink<'_, '_>) -> Result<Self> {
        if self.points.is_empty() {
            return Ok(Self::default());
        }
        let mut vec: AdmittedVec<CheckpointRef> = sink.vec(self.points.len())?;
        for point in &self.points {
            vec.try_push(AdmittedArc::clone(point), sink)?;
        }
        let (points, owner) = vec.into_parts();
        Ok(Self {
            points,
            _owner: Some(owner),
        })
    }

    pub(crate) fn admit_storage_in(&self, scope: &mut BudgetScope<'_>) -> Result<()> {
        if let Some(owner) = &self._owner {
            owner.admit_in(scope)?;
        }
        for point in &self.points {
            point.owner().admit_in(scope)?;
            point.admit_storage_in(scope)?;
        }
        Ok(())
    }

    pub(crate) fn from_checkpoints(
        incoming: Vec<Checkpoint>,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<Self> {
        if incoming.is_empty() {
            return Ok(Self::default());
        }
        let mut sorted: Vec<Checkpoint> = incoming;
        sorted.sort_by_key(|p| p.at);
        sorted.dedup_by_key(|p| p.at);
        let mut vec: AdmittedVec<CheckpointRef> = sink.vec(sorted.len())?;
        for point in sorted {
            let arc = sink.arc(point)?;
            vec.try_push(arc, sink)?;
        }
        let (points, owner) = vec.into_parts();
        Ok(Self {
            points,
            _owner: Some(owner),
        })
    }

    pub(crate) fn merge_in(
        &mut self,
        incoming: Vec<Checkpoint>,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<()> {
        if incoming.is_empty() {
            return Ok(());
        }
        let mut combined: AdmittedVec<CheckpointRef> =
            sink.vec(self.points.len() + incoming.len())?;
        for point in &self.points {
            combined.try_push(AdmittedArc::clone(point), sink)?;
        }
        for point in incoming {
            let arc = sink.arc(point)?;
            combined.try_push(arc, sink)?;
        }
        combined.as_mut_slice().sort_by_key(|p| p.at);
        let (combined_vec, _combined_owner) = combined.into_parts();
        // Keep the latest entry for any duplicate coordinate.
        let mut vec: AdmittedVec<CheckpointRef> = sink.vec(combined_vec.len())?;
        for point in combined_vec {
            if vec.as_slice().last().is_some_and(|last| last.at == point.at) {
                *vec.as_mut_slice().last_mut().unwrap() = point;
            } else {
                vec.try_push(point, sink)?;
            }
        }
        drop(_combined_owner);
        let (points, owner) = vec.into_parts();
        self.points = points;
        self._owner = Some(owner);
        Ok(())
    }

    /// Keep only anchors with `at < end`.
    pub(crate) fn truncate_before(&mut self, end: usize) {
        let keep = self.points.partition_point(|p| p.at < end);
        self.points.truncate(keep);
    }

    /// Keep only anchors with `at >= start`.
    pub(crate) fn retain_from(&mut self, start: usize) {
        let drop = self.points.partition_point(|p| p.at < start);
        if drop > 0 {
            self.points.drain(..drop);
        }
    }

    /// Clear all anchors and release their directory allocation.
    pub(crate) fn clear(&mut self) {
        self.points.clear();
        self.points.shrink_to_fit();
        self._owner = None;
    }
}
