//! Anchor coordinate schedule for periodic checkpoint capture.

use volas_core::budget::{try_alloc_exact_vec, MemoryBudget, MemoryHold};

use crate::live::ANCHOR_SPACING;
use crate::types::{Ast, Continuation};

/// Budget-funded sorted end-exclusive anchor coordinates.
/// Field order is load-bearing: `data` drops strictly before `_hold`.
pub(crate) struct AnchorMarks {
    data: Vec<usize>,
    _hold: MemoryHold,
}

impl AnchorMarks {
    #[inline]
    pub(crate) const fn empty() -> Self {
        Self {
            data: Vec::new(),
            _hold: MemoryHold::empty(),
        }
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[usize] {
        self.data.as_slice()
    }
}

fn max_seeded_words(node: &Ast) -> u128 {
    match node.continuation() {
        Continuation::None => 0,
        Continuation::Own(cmd) => super::recurrence::typed_codec(&super::bound(cmd), Default::default())
            .ok()
            .flatten()
            .map_or(0, |(codec, _)| {
                codec
                    .state_words_for_prefix(usize::MAX)
                    .map_or(u128::MAX, |words| words as u128 + 1)
            }),
        Continuation::Chain(plan) => plan.nodes.iter().fold(1u128, |words, own| {
            let ring_words = (plan.span as u128).saturating_mul(2).saturating_add(4);
            words
                .saturating_add(max_seeded_words(own))
                .saturating_add(ring_words)
        }),
    }
}

/// Periodic anchor cadence for a bound directive.
///
/// Periodic capture starts after warm-up (`first_seeded_row`) on an absolute grid
/// whose spacing scales with the largest framed state so total anchor storage stays
/// bounded by `O(rows)` even for very large periods.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AnchorSchedule {
    first_seeded_row: usize,
    pub(crate) spacing: usize,
}

impl AnchorSchedule {
    pub(crate) fn new(node: &Ast) -> Self {
        let reach = crate::lookback::reach(node);
        let first_seeded_row = if reach.history.recursive() {
            reach.lookback.saturating_add(1)
        } else {
            1
        };
        let max_framed_words = usize::try_from(max_seeded_words(node)).unwrap_or(usize::MAX);
        let spacing = ANCHOR_SPACING
            .max(max_framed_words)
            .max(reach.lookback)
            .max(reach.resume);
        Self {
            first_seeded_row,
            spacing,
        }
    }

    /// Next end-exclusive anchor boundary strictly after `done` and at or after
    /// `since + first_seeded_row`.
    pub(crate) fn next_end(&self, since: usize, done: usize) -> Option<usize> {
        let minimum = since
            .checked_add(self.first_seeded_row)?
            .max(done.checked_add(1)?);
        minimum.div_ceil(self.spacing).checked_mul(self.spacing)
    }

    /// Whether `end` is an exact anchor boundary for a history starting at `since`.
    pub(crate) fn contains(&self, since: usize, end: usize) -> bool {
        end >= since.saturating_add(self.first_seeded_row) && end.is_multiple_of(self.spacing)
    }

    /// Collect sorted, unique end-exclusive anchor boundaries in `(start, stop]`,
    /// admitting the directory allocation against `budget` before populating.
    pub(crate) fn marks(
        &self,
        since: usize,
        start: usize,
        stop: usize,
        budget: &MemoryBudget,
    ) -> volas_core::Result<AnchorMarks> {
        let Some(first) = self.next_end(since, start) else {
            return Ok(AnchorMarks::empty());
        };
        if first > stop {
            return Ok(AnchorMarks::empty());
        }
        let count = (stop - first) / self.spacing + 1;
        let mut res = budget.try_reserve(0, "periodic anchor marks")?;
        let mut data = try_alloc_exact_vec::<usize>(count, &mut res, "periodic anchor marks")?;
        let mut cur = Some(first);
        while let Some(end) = cur {
            if end > stop {
                break;
            }
            data.push(end);
            cur = end.checked_add(self.spacing);
        }
        let bytes = (data.capacity() as u128)
            .saturating_mul(std::mem::size_of::<usize>() as u128)
            .min(u64::MAX as u128) as u64;
        let hold = match res.carve_retained(bytes, "periodic anchor marks") {
            Ok(carved) => carved.into_hold()?,
            Err(err) => {
                drop(data);
                res.shrink(bytes);
                return Err(err);
            }
        };
        Ok(AnchorMarks { data, _hold: hold })
    }
}
