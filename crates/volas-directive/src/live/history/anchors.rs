//! Sorted periodic checkpoint anchors owned by a cached computed column.

use volas_core::budget::{
    try_alloc_exact_vec, MemoryHold, MemoryReservation, OwnerDescriptor, OwnerId,
};
use volas_core::{Result, VolasError};

use super::{Checkpoint, CheckpointRef};

/// Spacing between periodic checkpoint anchors (rows).
pub(crate) const ANCHOR_SPACING: usize = 256;

/// Periodic checkpoint anchors stored in ascending `at` order.
#[derive(Debug)]
pub(crate) struct Anchors {
    // Field order is load-bearing: `points` drops strictly before `_hold` (AR7 §5.2).
    points: Vec<CheckpointRef>,
    _hold: MemoryHold,
    owner_id: OwnerId,
}

impl Default for Anchors {
    fn default() -> Self {
        Self {
            points: Vec::new(),
            _hold: MemoryHold::empty(),
            owner_id: OwnerId::next(),
        }
    }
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
        idx.checked_sub(1).map(|i| self.points[i].clone())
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

    pub(crate) fn fork_in(&self, res: &mut MemoryReservation) -> Result<Self> {
        if self.points.is_empty() {
            return Ok(Self::default());
        }
        let mut points =
            try_alloc_exact_vec::<CheckpointRef>(self.points.len(), res, "checkpoint anchors")?;
        for point in &self.points {
            points.push(point.clone());
        }
        let bytes = vec_bytes(&points);
        let hold = res.carve_retained(bytes, "checkpoint anchors")?.into_hold()?;
        Ok(Self {
            points,
            _hold: hold,
            owner_id: OwnerId::next(),
        })
    }

    pub(crate) fn collect_owners(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        let bytes = vec_bytes(&self.points);
        if bytes > 0 {
            push_owner(
                out,
                OwnerDescriptor::from_hold(self.owner_id, &self._hold, bytes),
            )?;
        }
        for point in &self.points {
            push_owner(out, point.descriptor())?;
            point.collect_owners(out)?;
        }
        Ok(())
    }

    pub(crate) fn from_checkpoints(
        incoming: Vec<Checkpoint>,
        res: &mut MemoryReservation,
    ) -> Result<Self> {
        if incoming.is_empty() {
            return Ok(Self::default());
        }
        let mut sorted: Vec<Checkpoint> = incoming;
        sorted.sort_by_key(|p| p.at);
        sorted.dedup_by_key(|p| p.at);
        let mut points =
            try_alloc_exact_vec::<CheckpointRef>(sorted.len(), res, "checkpoint anchors")?;
        let bytes = vec_bytes(&points);
        for point in sorted {
            match point.try_new_ref(res, "checkpoint anchor") {
                Ok(cp_ref) => points.push(cp_ref),
                Err(err) => {
                    drop(points);
                    res.shrink(bytes);
                    return Err(err);
                }
            }
        }
        let hold = res.carve_retained(bytes, "checkpoint anchors")?.into_hold()?;
        Ok(Self {
            points,
            _hold: hold,
            owner_id: OwnerId::next(),
        })
    }

    pub(crate) fn merge_in(
        &mut self,
        incoming: Vec<Checkpoint>,
        res: &mut MemoryReservation,
    ) -> Result<()> {
        if incoming.is_empty() {
            return Ok(());
        }
        let mut combined = try_alloc_exact_vec::<CheckpointRef>(
            self.points.len() + incoming.len(),
            res,
            "checkpoint anchors",
        )?;
        let combined_bytes = vec_bytes(&combined);
        let build_res = (|| -> Result<(Vec<CheckpointRef>, MemoryHold)> {
            for point in &self.points {
                combined.push(point.clone());
            }
            for point in incoming {
                let cp_ref = point.try_new_ref(res, "checkpoint anchor")?;
                combined.push(cp_ref);
            }
            combined.sort_by_key(|p| p.at);
            let mut next =
                try_alloc_exact_vec::<CheckpointRef>(combined.len(), res, "checkpoint anchors")?;
            let next_bytes = vec_bytes(&next);
            for point in combined.drain(..) {
                if next.last().is_some_and(|last| last.at == point.at) {
                    *next.last_mut().unwrap() = point;
                } else {
                    next.push(point);
                }
            }
            let hold = match res.carve_retained(next_bytes, "checkpoint anchors") {
                Ok(carved) => carved.into_hold()?,
                Err(err) => {
                    drop(next);
                    res.shrink(next_bytes);
                    return Err(err);
                }
            };
            Ok((next, hold))
        })();
        drop(combined);
        res.shrink(combined_bytes);
        let (next, next_hold) = build_res?;
        // Drop old backing Vec strictly before refunding its old MemoryHold (AR7 §5.2).
        let old_points = std::mem::replace(&mut self.points, next);
        drop(old_points);
        self._hold = next_hold;
        self.owner_id = OwnerId::next();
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
        self._hold = MemoryHold::empty();
        self.owner_id = OwnerId::next();
    }
}

#[inline]
fn vec_bytes(vec: &Vec<CheckpointRef>) -> u64 {
    (vec.capacity() as u128)
        .saturating_mul(std::mem::size_of::<CheckpointRef>() as u128)
        .min(u64::MAX as u128) as u64
}

#[inline]
fn push_owner(out: &mut Vec<OwnerDescriptor>, desc: OwnerDescriptor) -> Result<()> {
    out.try_reserve(1)
        .map_err(|_| VolasError::allocator_failure(1, "anchor owner descriptors"))?;
    out.push(desc);
    Ok(())
}
