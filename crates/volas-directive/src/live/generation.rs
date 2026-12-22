//! Source generation tracking for proving that continuation records match the
//! physical rows they were computed from.

use std::hash::BuildHasher;
use std::ops::Range;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, OnceLock,
};

use volas_core::budget::{
    try_alloc_exact_vec, MemoryBudget, MemoryHold, MemoryReservation, OwnerDescriptor, OwnerId,
};
use volas_core::{Result, VolasError};

use crate::types::Ast;

use super::{CheckpointBinding, GenerationList, LiveFrame};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct SourceGeneration([u64; 3]);

impl SourceGeneration {
    pub(crate) fn words(self) -> [u64; 3] {
        self.0
    }

    pub(crate) fn from_words(words: [u64; 3]) -> Result<Self> {
        if words[2] == 0 {
            return Err(VolasError::Value("invalid source generation".into()));
        }
        Ok(Self(words))
    }

    fn namespace() -> [u64; 2] {
        static SEED: OnceLock<[u64; 2]> = OnceLock::new();
        let [high, low] = *SEED.get_or_init(|| {
            let hash = std::collections::hash_map::RandomState::new();
            [hash.hash_one(0u8), hash.hash_one(1u8)]
        });
        [high, low ^ u64::from(std::process::id())]
    }

    pub(crate) fn issue() -> Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let [high, low] = Self::namespace();
        let sequence = NEXT
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
                value.checked_add(1)
            })
            .map_err(|_| VolasError::Overflow("source generation sequence exhausted".into()))?;
        Ok(Self([high, low, sequence]))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct GenerationSpan {
    pub(crate) rows: Range<usize>,
    pub(crate) generation: SourceGeneration,
}

#[derive(Debug)]
pub(crate) struct SourceHistory {
    // Field order is load-bearing: `spans` drops strictly before `_hold` (AR7 §5.2).
    pub(crate) spans: Vec<GenerationSpan>,
    pub(crate) _hold: MemoryHold,
}

#[inline]
fn spans_vec_bytes(spans: &Vec<GenerationSpan>) -> u64 {
    (spans.capacity() as u128)
        .saturating_mul(std::mem::size_of::<GenerationSpan>() as u128)
        .min(u64::MAX as u128) as u64
}

#[cfg(test)]
fn generation_at(spans: &[GenerationSpan], absolute: usize) -> Option<SourceGeneration> {
    let idx = spans.partition_point(|span| span.rows.end <= absolute);
    let span = spans.get(idx)?;
    span.rows.contains(&absolute).then_some(span.generation)
}

fn spans_intersect_vec_in(
    spans: &[GenerationSpan],
    range: Range<usize>,
    res: &mut MemoryReservation,
    role: &'static str,
) -> Result<Vec<GenerationSpan>> {
    let start_idx = spans.partition_point(|span| span.rows.end <= range.start);
    let mut count = 0usize;
    for span in &spans[start_idx..] {
        if span.rows.start >= range.end {
            break;
        }
        let s = span.rows.start.max(range.start);
        let e = span.rows.end.min(range.end);
        if s < e {
            count += 1;
        }
    }
    if count == 0 {
        return Ok(Vec::new());
    }
    let mut out = try_alloc_exact_vec::<GenerationSpan>(count, res, role)?;
    for span in &spans[start_idx..] {
        if span.rows.start >= range.end {
            break;
        }
        let s = span.rows.start.max(range.start);
        let e = span.rows.end.min(range.end);
        if s < e {
            out.push(GenerationSpan {
                rows: s..e,
                generation: span.generation,
            });
        }
    }
    Ok(out)
}

fn spans_intersect_funded(
    spans: &[GenerationSpan],
    range: Range<usize>,
    res: &mut MemoryReservation,
) -> Result<(Vec<GenerationSpan>, MemoryHold)> {
    let out = spans_intersect_vec_in(spans, range, res, "source directory")?;
    if out.is_empty() {
        return Ok((out, MemoryHold::empty()));
    }
    let bytes = spans_vec_bytes(&out);
    let hold = match res.carve_retained(bytes, "source directory") {
        Ok(carved) => carved.into_hold()?,
        Err(err) => {
            drop(out);
            res.shrink(bytes);
            return Err(err);
        }
    };
    Ok((out, hold))
}

fn spans_match(
    directory: &[GenerationSpan],
    covered: &Range<usize>,
    proof: &[GenerationSpan],
) -> bool {
    let Some(first) = directory.first() else {
        return true;
    };
    let check_start = covered.start.max(first.rows.start);
    let check_end = covered.end;
    if check_start >= check_end {
        return true;
    }
    let mut pos = check_start;
    let mut proof_idx = proof.partition_point(|span| span.rows.end <= pos);
    let mut dir_idx = directory.partition_point(|span| span.rows.end <= pos);
    while pos < check_end {
        let Some(req) = proof.get(proof_idx) else {
            return false;
        };
        let Some(dir) = directory.get(dir_idx) else {
            return false;
        };
        if req.rows.is_empty() || req.rows.start > pos || dir.rows.start > pos {
            return false;
        }
        if req.generation != dir.generation {
            return false;
        }
        let next = req.rows.end.min(dir.rows.end).min(check_end);
        if next <= pos {
            return false;
        }
        pos = next;
        if pos >= req.rows.end {
            proof_idx += 1;
        }
        if pos >= dir.rows.end {
            dir_idx += 1;
        }
    }
    true
}

impl SourceHistory {
    pub(crate) fn validate(&self, retained: Range<usize>) -> Result<()> {
        let mut prior_end = 0;
        let mut covered = retained.start;
        for span in self.spans.as_slice() {
            if span.rows.is_empty()
                || span.rows.start < prior_end
                || span.rows.end > retained.end
            {
                return Err(VolasError::Value("invalid source history spans".into()));
            }
            if span.rows.start <= covered {
                covered = covered.max(span.rows.end);
            }
            prior_end = span.rows.end;
        }
        if retained.start > retained.end || covered != retained.end {
            return Err(VolasError::Value(
                "source history does not cover all retained rows".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn proves(&self, binding: &CheckpointBinding) -> bool {
        binding.valid_extent()
            && spans_match(
                self.spans.as_slice(),
                &binding.covered,
                binding.generations.as_slice(),
            )
    }
}

#[derive(Debug)]
pub(super) struct SourceDirectory {
    // Field order is load-bearing: `spans` drops strictly before `_hold` (AR7 §5.2).
    spans: Vec<GenerationSpan>,
    _hold: MemoryHold,
    owner_id: OwnerId,
}

impl SourceDirectory {
    pub(super) fn new_in(rows: Range<usize>, res: &mut MemoryReservation) -> Result<Self> {
        if rows.is_empty() {
            return Ok(Self {
                spans: Vec::new(),
                _hold: MemoryHold::empty(),
                owner_id: OwnerId::next(),
            });
        }
        let generation = SourceGeneration::issue()?;
        let mut spans = try_alloc_exact_vec::<GenerationSpan>(1, res, "source directory")?;
        spans.push(GenerationSpan { rows, generation });
        let bytes = spans_vec_bytes(&spans);
        let hold = res.carve_retained(bytes, "source directory")?.into_hold()?;
        Ok(Self {
            spans,
            _hold: hold,
            owner_id: OwnerId::next(),
        })
    }

    pub(super) fn fork_in(&self, res: &mut MemoryReservation) -> Result<Self> {
        if self.spans.is_empty() {
            return Ok(Self {
                spans: Vec::new(),
                _hold: MemoryHold::empty(),
                owner_id: OwnerId::next(),
            });
        }
        let mut spans =
            try_alloc_exact_vec::<GenerationSpan>(self.spans.len(), res, "source directory")?;
        for span in &self.spans {
            spans.push(span.clone());
        }
        let bytes = spans_vec_bytes(&spans);
        let hold = res.carve_retained(bytes, "source directory")?.into_hold()?;
        Ok(Self {
            spans,
            _hold: hold,
            owner_id: OwnerId::next(),
        })
    }

    pub(super) fn from_history(history: SourceHistory) -> Self {
        if history.spans.is_empty() {
            drop(history);
            return Self {
                spans: Vec::new(),
                _hold: MemoryHold::empty(),
                owner_id: OwnerId::next(),
            };
        }
        Self {
            spans: history.spans,
            _hold: history._hold,
            owner_id: OwnerId::next(),
        }
    }

    pub(super) fn spans(&self) -> &[GenerationSpan] {
        &self.spans
    }

    pub(super) fn generations_for_in(
        &self,
        range: Range<usize>,
        budget: &MemoryBudget,
    ) -> Result<GenerationList> {
        let start_idx = self.spans.partition_point(|span| span.rows.end <= range.start);
        let mut count = 0usize;
        let mut single: Option<GenerationSpan> = None;
        for span in &self.spans[start_idx..] {
            if span.rows.start >= range.end {
                break;
            }
            let s = span.rows.start.max(range.start);
            let e = span.rows.end.min(range.end);
            if s < e {
                count += 1;
                if count == 1 {
                    single = Some(GenerationSpan {
                        rows: s..e,
                        generation: span.generation,
                    });
                } else {
                    break;
                }
            }
        }
        if count == 0 {
            return Ok(GenerationList::empty());
        }
        if count == 1 {
            return Ok(GenerationList::inline(
                single.expect("single generation span"),
            ));
        }
        let mut res = budget.try_reserve(0, "checkpoint binding generations")?;
        let spans =
            spans_intersect_vec_in(&self.spans, range, &mut res, "checkpoint binding generations")?;
        let list =
            GenerationList::try_from_reserved(spans, &mut res, "checkpoint binding generations")?;
        drop(res);
        Ok(list)
    }

    pub(super) fn proves_binding(&self, binding: &CheckpointBinding) -> bool {
        binding.valid_extent()
            && spans_match(&self.spans, &binding.covered, binding.generations.as_slice())
    }

    #[cfg(test)]
    pub(super) fn generation_at(&self, at: usize) -> Option<SourceGeneration> {
        generation_at(&self.spans, at)
    }

    /// Whether `try_record_append_in_place` can extend the tail span in place
    /// with zero heap allocation and zero owner changes.
    #[inline]
    pub(super) fn can_record_append_in_place(
        &self,
        prev_end: usize,
        added: usize,
        last_changed: bool,
    ) -> bool {
        if last_changed {
            return false;
        }
        if added == 0 {
            return true;
        }
        prev_end.checked_add(added).is_some()
            && self
                .spans
                .last()
                .is_some_and(|last| last.rows.end == prev_end)
    }

    /// Extend the active tail generation span in place with zero heap allocation
    /// and zero owner changes. Returns `true` iff applied in place.
    #[inline]
    pub(super) fn try_record_append_in_place(
        &mut self,
        prev_end: usize,
        added: usize,
        last_changed: bool,
    ) -> bool {
        if last_changed {
            return false;
        }
        if added == 0 {
            return true;
        }
        let Some(new_end) = prev_end.checked_add(added) else {
            return false;
        };
        let Some(last) = self.spans.last_mut() else {
            return false;
        };
        if last.rows.end != prev_end {
            return false;
        }
        last.rows.end = new_end;
        true
    }

    pub(super) fn record_append_in(
        &mut self,
        prev_end: usize,
        added: usize,
        last_changed: bool,
        res: &mut MemoryReservation,
    ) -> Result<()> {
        if last_changed && prev_end > 0 {
            self.bump_range_in(prev_end - 1..prev_end, res)?;
        }
        if added > 0 {
            let new_end = prev_end
                .checked_add(added)
                .ok_or_else(|| VolasError::Overflow("source generation row count".into()))?;
            let generation = SourceGeneration::issue()?;
            if let Some(last) = self.spans.last_mut() {
                if last.rows.end == prev_end && !last_changed {
                    // Extend the active tail generation if appending without modifying the previous row.
                    last.rows.end = new_end;
                    return Ok(());
                }
            }
            let new_span = GenerationSpan {
                rows: prev_end..new_end,
                generation,
            };
            if self.spans.len() < self.spans.capacity() && !self._hold.is_empty() {
                self.spans.push(new_span);
            } else {
                let mut next = try_alloc_exact_vec::<GenerationSpan>(
                    self.spans.len() + 1,
                    res,
                    "source directory",
                )?;
                let next_bytes = spans_vec_bytes(&next);
                let next_hold = match res.carve_retained(next_bytes, "source directory") {
                    Ok(carved) => carved.into_hold()?,
                    Err(err) => {
                        drop(next);
                        res.shrink(next_bytes);
                        return Err(err);
                    }
                };
                for span in self.spans.drain(..) {
                    next.push(span);
                }
                next.push(new_span);
                // Drop old Vec strictly before refunding its old MemoryHold (AR7 §5.2).
                let old = std::mem::replace(&mut self.spans, next);
                drop(old);
                self._hold = next_hold;
                self.owner_id = OwnerId::next();
            }
        }
        Ok(())
    }

    pub(super) fn bumped_range_in(
        &self,
        range: Range<usize>,
        res: &mut MemoryReservation,
    ) -> Result<Self> {
        if range.is_empty() {
            return self.fork_in(res);
        }
        let fresh = SourceGeneration::issue()?;
        let mut next =
            try_alloc_exact_vec::<GenerationSpan>(self.spans.len() + 2, res, "source directory")?;
        let next_bytes = spans_vec_bytes(&next);
        let next_hold = match res.carve_retained(next_bytes, "source directory") {
            Ok(carved) => carved.into_hold()?,
            Err(err) => {
                drop(next);
                res.shrink(next_bytes);
                return Err(err);
            }
        };
        let mut inserted = false;
        for span in &self.spans {
            if span.rows.end <= range.start {
                next.push(span.clone());
            } else if span.rows.start >= range.end {
                if !inserted {
                    next.push(GenerationSpan {
                        rows: range.clone(),
                        generation: fresh,
                    });
                    inserted = true;
                }
                next.push(span.clone());
            } else {
                if span.rows.start < range.start {
                    next.push(GenerationSpan {
                        rows: span.rows.start..range.start,
                        generation: span.generation,
                    });
                }
                if !inserted {
                    next.push(GenerationSpan {
                        rows: range.clone(),
                        generation: fresh,
                    });
                    inserted = true;
                }
                if span.rows.end > range.end {
                    next.push(GenerationSpan {
                        rows: range.end..span.rows.end,
                        generation: span.generation,
                    });
                }
            }
        }
        if !inserted {
            next.push(GenerationSpan {
                rows: range,
                generation: fresh,
            });
        }
        Ok(Self {
            spans: next,
            _hold: next_hold,
            owner_id: OwnerId::next(),
        })
    }

    pub(super) fn bump_range_in(
        &mut self,
        range: Range<usize>,
        res: &mut MemoryReservation,
    ) -> Result<()> {
        if range.is_empty() {
            return Ok(());
        }
        let next = self.bumped_range_in(range, res)?;
        // Field order on `SourceDirectory` drops old `spans` strictly before old `_hold` (AR7 §5.2).
        *self = next;
        Ok(())
    }

    pub(super) fn select_in(
        &self,
        retained: Range<usize>,
        res: &mut MemoryReservation,
    ) -> Result<Self> {
        let (spans, hold) = spans_intersect_funded(&self.spans, retained, res)?;
        Ok(Self {
            spans,
            _hold: hold,
            owner_id: OwnerId::next(),
        })
    }

    pub(super) fn snapshot_in(
        &self,
        retained: Range<usize>,
        res: &mut MemoryReservation,
    ) -> Result<SourceHistory> {
        let (spans, hold) = spans_intersect_funded(&self.spans, retained, res)?;
        Ok(SourceHistory { spans, _hold: hold })
    }

    pub(super) fn collect_owners(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        let bytes = spans_vec_bytes(&self.spans);
        if bytes > 0 {
            out.try_reserve(1)
                .map_err(|_| VolasError::allocator_failure(1, "source directory owners"))?;
            out.push(OwnerDescriptor::from_hold(self.owner_id, &self._hold, bytes));
        }
        Ok(())
    }
}

/// Borrowed read-only view of a `LiveFrame`'s data schema and source generations.
#[derive(Clone, Copy)]
pub(crate) struct SourceView<'a> {
    live: &'a LiveFrame,
}

impl<'a> SourceView<'a> {
    pub(super) fn new(live: &'a LiveFrame) -> Self {
        Self { live }
    }

    pub(crate) fn is_computed_at(self, pos: usize) -> bool {
        self.live
            .frame
            .names()
            .get(pos)
            .is_some_and(|name| self.live.is_computed(name))
    }

    pub(crate) fn check_positions(self) -> Result<()> {
        const MAX_EXACT_POSITION: usize = 1usize << 53;
        match self.live.origin().checked_add(self.live.height()) {
            Some(end) if end <= MAX_EXACT_POSITION => Ok(()),
            _ => Err(VolasError::Overflow(
                "computed row position exceeds exact f64 integer range (2^53)".into(),
            )),
        }
    }

    pub(crate) fn bind_ast(self, node: &Ast) -> std::result::Result<Ast, super::DirectiveError> {
        crate::bind::bind_frame_resolved(node, &|candidate| {
            if let Some(actual) = super::namespace::data_column_label(self.live, candidate, false) {
                return Some(actual.to_owned());
            }
            None
        })
    }

    pub(crate) fn bind<'n>(
        self,
        node: &'n Ast,
    ) -> std::result::Result<std::borrow::Cow<'n, Ast>, super::DirectiveError> {
        if node.frame_bound {
            Ok(std::borrow::Cow::Borrowed(node))
        } else {
            self.bind_ast(node).map(std::borrow::Cow::Owned)
        }
    }

    pub(crate) fn key_for(self, node: &Ast) -> Result<Arc<str>> {
        crate::exec_resume::history::checkpoint_key(node, |name| {
            if self.live.is_computed(name) {
                return None;
            }
            self.live
                .frame
                .column(name)
                .ok()
                .map(volas_core::Column::dtype)
        })
    }

    pub(crate) fn generations_for_in(
        self,
        range: Range<usize>,
        budget: &MemoryBudget,
    ) -> Result<GenerationList> {
        self.live.source.generations_for_in(range, budget)
    }

    pub(crate) fn proves_binding(self, binding: &CheckpointBinding) -> bool {
        self.live.source.proves_binding(binding)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_directory_tracks_appends_and_writes() {
        let budget = MemoryBudget::tracked();
        let mut res = budget.try_reserve(0, "source directory test").unwrap();
        let mut dir = SourceDirectory::new_in(0..5, &mut res).unwrap();
        let g0 = dir.generation_at(2).unwrap();
        dir.record_append_in(5, 3, false, &mut res).unwrap();
        assert_eq!(dir.generation_at(7), Some(g0));
        dir.bump_range_in(2..4, &mut res).unwrap();
        assert_ne!(dir.generation_at(2), Some(g0));
        assert_eq!(dir.generation_at(1), Some(g0));
        assert_eq!(dir.generation_at(4), Some(g0));
        drop(dir);
        drop(res);
        assert_eq!(budget.report().reserved_bytes, 0);
    }
}
