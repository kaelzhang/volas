//! Sorted periodic checkpoint anchors owned by a cached computed column.

use std::sync::Arc;

use volas_core::materialization::{AdmittedVec, AdmittedWorkspace, AllocationOwner, BudgetScope};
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
        idx.checked_sub(1).map(|i| Arc::clone(&self.points[i]))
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

    pub(crate) fn fork_in(&self, workspace: &AdmittedWorkspace) -> Result<Self> {
        if self.points.is_empty() {
            return Ok(Self::default());
        }
        let mut vec: AdmittedVec<CheckpointRef> = workspace.vec(self.points.len())?;
        for point in &self.points {
            vec.try_push(Arc::clone(point), workspace)?;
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
            point.admit_storage_in(scope)?;
        }
        Ok(())
    }

    pub(crate) fn from_checkpoints(
        incoming: Vec<Checkpoint>,
        workspace: &AdmittedWorkspace,
    ) -> Result<Self> {
        if incoming.is_empty() {
            return Ok(Self::default());
        }
        let mut sorted: Vec<Checkpoint> = incoming;
        sorted.sort_by_key(|p| p.at);
        sorted.dedup_by_key(|p| p.at);
        let mut vec: AdmittedVec<CheckpointRef> = workspace.vec(sorted.len())?;
        for point in sorted {
            vec.try_push(Arc::new(point), workspace)?;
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
        workspace: &AdmittedWorkspace,
    ) -> Result<()> {
        if incoming.is_empty() {
            return Ok(());
        }
        let mut combined: Vec<CheckpointRef> =
            Vec::with_capacity(self.points.len() + incoming.len());
        combined.extend(self.points.iter().cloned());
        combined.extend(incoming.into_iter().map(Arc::new));
        combined.sort_by_key(|p| p.at);
        // Keep the latest entry for any duplicate coordinate.
        let mut deduped: Vec<CheckpointRef> = Vec::with_capacity(combined.len());
        for point in combined {
            if deduped.last().is_some_and(|last| last.at == point.at) {
                *deduped.last_mut().unwrap() = point;
            } else {
                deduped.push(point);
            }
        }
        let mut vec: AdmittedVec<CheckpointRef> = workspace.vec(deduped.len())?;
        for point in deduped {
            vec.try_push(point, workspace)?;
        }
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
