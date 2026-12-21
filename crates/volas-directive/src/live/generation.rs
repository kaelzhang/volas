//! Source generation tracking for proving that continuation records match the
//! physical rows they were computed from.

use std::hash::BuildHasher;
use std::ops::Range;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, OnceLock,
};

use volas_core::materialization::{AdmittedVec, AllocSink, AllocationOwner, BudgetScope};
#[cfg(test)]
use volas_core::MemoryBudget;
use volas_core::{Result, VolasError};

use crate::types::Ast;

use super::{CheckpointBinding, LiveFrame};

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
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |value| value.checked_add(1))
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
    pub(crate) spans: AdmittedVec<GenerationSpan>,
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
    sink: &mut AllocSink<'_, '_>,
) -> Result<AdmittedVec<GenerationSpan>> {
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
        return Ok(AdmittedVec::empty());
    }
    let mut out = sink.vec::<GenerationSpan>(count)?;
    for span in &spans[start_idx..] {
        if span.rows.start >= range.end {
            break;
        }
        let s = span.rows.start.max(range.start);
        let e = span.rows.end.min(range.end);
        if s < e {
            out.try_push(
                GenerationSpan {
                    rows: s..e,
                    generation: span.generation,
                },
                sink,
            )?;
        }
    }
    Ok(out)
}

fn spans_intersect_in(
    spans: &[GenerationSpan],
    range: Range<usize>,
    sink: &mut AllocSink<'_, '_>,
) -> Result<(Vec<GenerationSpan>, Option<AllocationOwner>)> {
    let out = spans_intersect_vec_in(spans, range, sink)?;
    if out.is_empty() {
        return Ok((Vec::new(), None));
    }
    let (vec, owner) = out.into_parts();
    Ok((vec, Some(owner)))
}

fn spans_match(directory: &[GenerationSpan], covered: &Range<usize>, proof: &[GenerationSpan]) -> bool {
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

fn spans_intersect(spans: &[GenerationSpan], range: Range<usize>) -> Vec<GenerationSpan> {
    let mut out = Vec::new();
    let start_idx = spans.partition_point(|span| span.rows.end <= range.start);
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
    out
}

pub(super) fn trim_generations(generations: &mut Vec<GenerationSpan>, min_row: usize) {
    let start_idx = generations.partition_point(|span| span.rows.end <= min_row);
    if start_idx > 0 {
        generations.drain(..start_idx);
    }
    if let Some(first) = generations.first_mut() {
        if first.rows.start < min_row {
            first.rows.start = min_row;
        }
    }
}

impl SourceHistory {
    pub(crate) fn validate(&self, retained: Range<usize>) -> Result<()> {
        let mut prior_end = 0;
        let mut covered = retained.start;
        for span in self.spans.as_slice() {
            if span.rows.is_empty() || span.rows.start < prior_end || span.rows.end > retained.end {
                return Err(VolasError::Value("invalid source history spans".into()));
            }
            if span.rows.start <= covered {
                covered = covered.max(span.rows.end);
            }
            prior_end = span.rows.end;
        }
        if retained.start > retained.end || covered != retained.end {
            return Err(VolasError::Value("source history does not cover all retained rows".into()));
        }
        Ok(())
    }

    pub(crate) fn proves(&self, binding: &CheckpointBinding) -> bool {
        binding.valid_extent()
            && spans_match(self.spans.as_slice(), &binding.covered, &binding.generations)
    }
}

#[derive(Debug)]
pub(super) struct SourceDirectory {
    spans: Vec<GenerationSpan>,
    owner: Option<AllocationOwner>,
}

impl SourceDirectory {
    pub(super) fn new_in(rows: Range<usize>, sink: &mut AllocSink<'_, '_>) -> Result<Self> {
        if rows.is_empty() {
            return Ok(Self {
                spans: Vec::new(),
                owner: None,
            });
        }
        let mut out = sink.vec::<GenerationSpan>(1)?;
        out.try_push(
            GenerationSpan {
                rows,
                generation: SourceGeneration::issue()?,
            },
            sink,
        )?;
        let (spans, owner) = out.into_parts();
        Ok(Self {
            spans,
            owner: Some(owner),
        })
    }

    pub(super) fn fork_in(&self, sink: &mut AllocSink<'_, '_>) -> Result<Self> {
        if self.spans.is_empty() {
            return Ok(Self {
                spans: Vec::new(),
                owner: None,
            });
        }
        let mut out = sink.vec::<GenerationSpan>(self.spans.len())?;
        for span in &self.spans {
            out.try_push(span.clone(), sink)?;
        }
        let (spans, owner) = out.into_parts();
        Ok(Self {
            spans,
            owner: Some(owner),
        })
    }

    pub(super) fn from_history_in(
        history: SourceHistory,
        _sink: &mut AllocSink<'_, '_>,
    ) -> Result<Self> {
        if history.spans.is_empty() {
            return Ok(Self {
                spans: Vec::new(),
                owner: None,
            });
        }
        let (spans, owner) = history.spans.into_parts();
        Ok(Self {
            spans,
            owner: Some(owner),
        })
    }

    pub(super) fn spans(&self) -> &[GenerationSpan] {
        &self.spans
    }

    pub(super) fn generations_for(&self, range: Range<usize>) -> Vec<GenerationSpan> {
        spans_intersect(&self.spans, range)
    }

    pub(super) fn proves_binding(&self, binding: &CheckpointBinding) -> bool {
        binding.valid_extent() && spans_match(&self.spans, &binding.covered, &binding.generations)
    }

    #[cfg(test)]
    pub(super) fn generation_at(&self, at: usize) -> Option<SourceGeneration> {
        generation_at(&self.spans, at)
    }

    pub(super) fn record_append_in(
        &mut self,
        prev_end: usize,
        added: usize,
        last_changed: bool,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<()> {
        if last_changed && prev_end > 0 {
            self.bump_range_in(prev_end - 1..prev_end, sink)?;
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
            if self.spans.len() < self.spans.capacity() && self.owner.is_some() {
                self.spans.push(new_span);
            } else {
                let mut next = sink.vec::<GenerationSpan>(self.spans.len() + 1)?;
                for span in self.spans.drain(..) {
                    next.try_push(span, sink)?;
                }
                next.try_push(new_span, sink)?;
                let (spans, owner) = next.into_parts();
                self.spans = spans;
                self.owner = Some(owner);
            }
        }
        Ok(())
    }

    pub(super) fn bump_range_in(
        &mut self,
        range: Range<usize>,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<()> {
        if range.is_empty() {
            return Ok(());
        }
        let fresh = SourceGeneration::issue()?;
        let mut next = sink.vec::<GenerationSpan>(self.spans.len() + 2)?;
        let mut inserted = false;
        for span in self.spans.drain(..) {
            if span.rows.end <= range.start {
                next.try_push(span, sink)?;
            } else if span.rows.start >= range.end {
                if !inserted {
                    next.try_push(
                        GenerationSpan {
                            rows: range.clone(),
                            generation: fresh,
                        },
                        sink,
                    )?;
                    inserted = true;
                }
                next.try_push(span, sink)?;
            } else {
                if span.rows.start < range.start {
                    next.try_push(
                        GenerationSpan {
                            rows: span.rows.start..range.start,
                            generation: span.generation,
                        },
                        sink,
                    )?;
                }
                if !inserted {
                    next.try_push(
                        GenerationSpan {
                            rows: range.clone(),
                            generation: fresh,
                        },
                        sink,
                    )?;
                    inserted = true;
                }
                if span.rows.end > range.end {
                    next.try_push(
                        GenerationSpan {
                            rows: range.end..span.rows.end,
                            generation: span.generation,
                        },
                        sink,
                    )?;
                }
            }
        }
        if !inserted {
            next.try_push(
                GenerationSpan {
                    rows: range,
                    generation: fresh,
                },
                sink,
            )?;
        }
        let (spans, owner) = next.into_parts();
        self.spans = spans;
        self.owner = Some(owner);
        Ok(())
    }

    pub(super) fn select_in(
        &self,
        retained: Range<usize>,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<Self> {
        let (spans, owner) = spans_intersect_in(&self.spans, retained, sink)?;
        Ok(Self { spans, owner })
    }

    pub(super) fn snapshot_in(
        &self,
        retained: Range<usize>,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<SourceHistory> {
        Ok(SourceHistory {
            spans: spans_intersect_vec_in(&self.spans, retained, sink)?,
        })
    }

    pub(super) fn admit_storage_in(&self, scope: &mut BudgetScope<'_>) -> Result<()> {
        if let Some(owner) = &self.owner {
            owner.admit_in(scope)?;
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

    pub(crate) fn bind<'n>(self, node: &'n Ast) -> std::result::Result<std::borrow::Cow<'n, Ast>, super::DirectiveError> {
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
            self.live.frame.column(name).ok().map(volas_core::Column::dtype)
        })
    }

    pub(crate) fn generations_for(self, range: Range<usize>) -> Result<Vec<GenerationSpan>> {
        Ok(self.live.source.generations_for(range))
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
        let mut budget = MemoryBudget::tracked();
        let mut scope = budget.scope();
        let mut sink = scope.sink("source directory test");
        let mut dir = SourceDirectory::new_in(0..5, &mut sink).unwrap();
        let g0 = dir.generation_at(2).unwrap();
        dir.record_append_in(5, 3, false, &mut sink).unwrap();
        assert_eq!(dir.generation_at(7), Some(g0));
        dir.bump_range_in(2..4, &mut sink).unwrap();
        assert_ne!(dir.generation_at(2), Some(g0));
        assert_eq!(dir.generation_at(1), Some(g0));
        assert_eq!(dir.generation_at(4), Some(g0));
        drop(sink);
        scope.commit();
    }
}
