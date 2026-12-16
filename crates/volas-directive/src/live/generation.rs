//! Source identity for the prefixes described by continuation records.

use std::hash::BuildHasher;
use std::ops::Range;
use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicU64, Ordering},
};

use volas_core::materialization::capacity_overflow;
use volas_core::{MemoryBudget, Result, VolasError};
use volas_compute::IndicatorOptions;

use super::window::WindowState;
use super::{CheckpointBinding, CheckpointPhase, LiveFrame};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SourceGeneration([u64; 3]);

impl SourceGeneration {
    /// Sentinel generation for stateless standalone `DataFrame` checkpoints
    /// (never issued by a `LiveFrame`'s `SourceDirectory`).
    pub(crate) const fn standalone() -> Self {
        Self([0, 0, 1])
    }

    pub fn words(self) -> [u64; 3] { self.0 }

    pub fn from_words(words: [u64; 3]) -> Result<Self> {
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

    fn issue() -> Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self::issue_from(&NEXT)
    }

    fn issue_from(next: &AtomicU64) -> Result<Self> {
        let [high, low] = Self::namespace();
        let sequence = next.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |value| value.checked_add(1))
            .map_err(|_| VolasError::Overflow("source generation sequence exhausted".into()))?;
        Ok(Self([high, low, sequence]))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GenerationSpan {
    pub rows: Range<usize>,
    pub generation: SourceGeneration,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceHistory {
    pub spans: Vec<GenerationSpan>,
}

/// A run of equal tokens in the packed checkpoint's coordinate order.
/// The start is the preceding run's end, or zero for the first run.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObservationGeneration {
    pub end: usize,
    pub token: SourceGeneration,
}

impl ObservationGeneration {
    /// Check each coordinate against the independently retained generation.
    #[doc(hidden)]
    pub fn matches(
        runs: &[Self],
        mut coordinates: impl Iterator<Item = usize>,
        mut generation_at: impl FnMut(usize) -> Option<SourceGeneration>,
    ) -> bool {
        let mut start = 0;
        let mut previous = None;
        for run in runs {
            if run.end <= start || previous == Some(run.token) {
                return false;
            }
            for _ in start..run.end {
                if coordinates.next().and_then(&mut generation_at) != Some(run.token) {
                    return false;
                }
            }
            start = run.end;
            previous = Some(run.token);
        }
        coordinates.next().is_none()
    }
}

fn generation_at(spans: &[GenerationSpan], absolute: usize) -> Option<SourceGeneration> {
    let span = spans.get(spans.partition_point(|span| span.rows.end <= absolute))?;
    span.rows.contains(&absolute).then_some(span.generation)
}

fn covers(spans: &[GenerationSpan], rows: Range<usize>) -> bool {
    let mut next = rows.start;
    for span in &spans[spans.partition_point(|span| span.rows.end <= next)..] {
        if next >= rows.end || span.rows.start > next {
            break;
        }
        next = span.rows.end;
    }
    next >= rows.end
}

impl SourceHistory {
    pub fn validate(&self, retained: Range<usize>) -> Result<()> {
        let mut prior_end = 0;
        let mut covered = retained.start;
        for span in &self.spans {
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

    pub fn generation_at(&self, absolute: usize) -> Option<SourceGeneration> {
        generation_at(&self.spans, absolute)
    }

    pub fn proves(&self, binding: &CheckpointBinding) -> bool {
        binding.valid_extent()
            && self.generation_at(binding.covered.end - 1) == Some(binding.source)
    }

    pub(crate) fn proves_record(&self, point: &super::Checkpoint) -> bool {
        self.proves(point.binding()) && point.source_matches(
            |rows| covers(&self.spans, rows), |at| self.generation_at(at),
        )
    }

}

#[derive(Clone, Debug)]
pub(super) struct SourceDirectory {
    sealed: Option<Arc<Vec<GenerationSpan>>>,
    sealed_base: Option<GenerationSpan>,
    inline_seal: bool,
    tail: Option<GenerationSpan>,
    forming: Option<GenerationSpan>,
    extends: bool,
}

pub(super) struct PreparedSourceAppend {
    forming: Option<GenerationSpan>,
    appended: Range<usize>,
    new_tail: Option<SourceGeneration>,
    sealed: Option<Arc<Vec<GenerationSpan>>>,
}

impl SourceDirectory {
    pub(super) fn new(rows: Range<usize>) -> Result<Self> {
        let tail = if rows.is_empty() {
            None
        } else {
            Some(GenerationSpan { rows, generation: SourceGeneration::issue()? })
        };
        Ok(Self { sealed: None, sealed_base: None, inline_seal: false, tail, forming: None, extends: true })
    }

    pub(super) fn fork(&self) -> Self {
        Self { extends: false, ..self.clone() }
    }

    pub(super) fn restored(mut history: SourceHistory) -> Self {
        let tail = history.spans.pop();
        let sealed = (!history.spans.is_empty()).then(|| Arc::new(history.spans));
        Self { sealed, sealed_base: None, inline_seal: false, tail, forming: None, extends: false }
    }

    fn sealed(&self) -> &[GenerationSpan] {
        self.sealed.as_deref().map_or(self.sealed_base.as_slice(), Vec::as_slice)
    }

    fn spans(&self) -> impl Iterator<Item = GenerationSpan> + '_ {
        self.sealed().iter().cloned().chain(self.tail.iter().filter_map(|tail| {
            let mut span = tail.clone();
            if let Some(forming) = &self.forming {
                span.rows.end = forming.rows.start;
            }
            (!span.rows.is_empty()).then_some(span)
        })).chain(self.forming.iter().cloned())
    }

    fn generation_at(&self, at: usize) -> Option<SourceGeneration> {
        self.forming.iter().chain(&self.tail)
            .find(|span| span.rows.contains(&at))
            .map(|span| span.generation)
            .or_else(|| generation_at(self.sealed(), at))
    }

    fn covers(&self, rows: Range<usize>) -> bool {
        let mut end = rows.end;
        for span in self.forming.iter().chain(&self.tail) {
            if span.rows.start < end && end <= span.rows.end {
                end = span.rows.start;
            }
        }
        end <= rows.start || covers(self.sealed(), rows.start..end)
    }

    pub(super) fn allocated_bytes(&self) -> u128 {
        self.sealed.as_ref().map_or(0, |spans| Self::span_buffer_bytes(spans.capacity()))
    }

    fn span_buffer_bytes(capacity: usize) -> u128 {
        capacity as u128 * size_of::<GenerationSpan>() as u128
            + (size_of::<Vec<GenerationSpan>>() + 2 * size_of::<usize>()) as u128
    }

    pub(super) fn snapshot_in(&self, budget: &mut MemoryBudget) -> Result<SourceHistory> {
        let count = self.spans().count();
        budget.check_transient(count, count as u128 * size_of::<GenerationSpan>() as u128, "source history")?;
        let mut spans = volas_core::reserve_rows(count, "source history")?;
        spans.extend(self.spans());
        Ok(SourceHistory { spans })
    }

    pub(super) fn select(
        &self, mut retained: Range<usize>, hidden: impl Iterator<Item = Range<usize>>, budget: &mut MemoryBudget,
    ) -> Result<Self> {
        let mut hidden = hidden.filter(|range| !range.is_empty()).peekable();
        while let Some(range) = hidden.next_if(|range| range.start <= retained.end && range.end >= retained.start) {
            retained.start = retained.start.min(range.start);
            retained.end = retained.end.max(range.end);
        }
        if hidden.peek().is_none() && self.sealed().is_empty() && self.forming.is_none() {
            let tail = self.tail.as_ref().and_then(|span| intersect(span, &retained));
            return Ok(Self { sealed: None, sealed_base: None, inline_seal: false, tail, forming: None, extends: false });
        }
        let mut ranges = Vec::<Range<usize>>::new();
        let selected = if hidden.peek().is_none() {
            std::slice::from_ref(&retained)
        } else {
            for range in hidden.chain(std::iter::once(retained.clone())).filter(|range| !range.is_empty()) {
                if ranges.len() == ranges.capacity() {
                    let next = ranges.len().checked_add(1)
                        .ok_or_else(|| capacity_overflow("retained source ranges"))?;
                    let count = volas_core::materialization::growth_capacity(ranges.capacity(), next);
                    let peak = (count as u128 + ranges.capacity() as u128) * size_of::<Range<usize>>() as u128;
                    budget.check_transient(count, peak, "retained source ranges")?;
                    volas_core::reserve_row_storage(count, "retained source ranges", |_| {
                        ranges.try_reserve_exact(count - ranges.len())
                    })?;
                }
                ranges.push(range);
            }
            ranges.sort_unstable_by_key(|range| range.start);
            let mut merged = 0;
            for index in 0..ranges.len() {
                if merged > 0 && ranges[merged - 1].end >= ranges[index].start {
                    let end = ranges[index].end;
                    ranges[merged - 1].end = ranges[merged - 1].end.max(end);
                } else {
                    ranges[merged] = ranges[index].clone();
                    merged += 1;
                }
            }
            &ranges[..merged]
        };
        let spans = || self.spans().flat_map(move |span| {
            let first = selected.partition_point(|range| range.end <= span.rows.start);
            let end = first + selected[first..].partition_point(|range| range.start < span.rows.end);
            selected[first..end].iter().filter_map(move |range| intersect(&span, range))
        });
        let mut probe = spans();
        let tail = probe.next();
        if probe.next().is_none() {
            return Ok(Self { sealed: None, sealed_base: None, inline_seal: false, tail, forming: None, extends: false });
        }
        let count = spans().count();
        let scratch = ranges.capacity() as u128 * size_of::<Range<usize>>() as u128;
        let mut scope = budget.scope();
        let mut out = Self::reserve_spans(count, scratch, "retained source history", &mut scope)?;
        out.extend(spans());
        let selected = Self::restored(SourceHistory { spans: out });
        scope.commit();
        Ok(selected)
    }

    pub(super) fn with_live_tail(mut self) -> Self {
        self.inline_seal = true;
        self
    }

    fn reserve_spans(
        count: usize, scratch: u128, role: &'static str, scope: &mut volas_core::BudgetScope<'_>,
    ) -> Result<Vec<GenerationSpan>> {
        let bytes = Self::span_buffer_bytes(count);
        scope.admit_peak_and_commit(count, bytes + scratch, bytes, role)?;
        volas_core::reserve_rows(count, role)
    }

    pub(super) fn rewrite(&self, from: usize, end: usize, budget: &mut MemoryBudget) -> Result<Self> {
        if from.checked_add(1) == Some(end) {
            let forming = Some(GenerationSpan { rows: from..end, generation: SourceGeneration::issue()? });
            return Ok(Self { sealed: self.sealed.clone(), sealed_base: self.sealed_base.clone(), inline_seal: self.inline_seal, tail: self.tail.clone(), forming, extends: self.extends });
        }
        let Some(old_tail) = self.forming.as_ref().or(self.tail.as_ref()) else {
            return Self::new(from..end);
        };
        debug_assert_eq!(end, old_tail.rows.end);
        if from >= end { return Ok(self.fork()); }
        let count = self.spans().count().checked_add(1)
            .ok_or_else(|| capacity_overflow("source history"))?;
        let mut scope = budget.scope();
        let mut spans = Self::reserve_spans(count, 0, "revised source history", &mut scope)?;
        let generation = SourceGeneration::issue()?;
        for span in self.spans() {
            if span.rows.start < from && from < span.rows.end {
                spans.push(GenerationSpan { rows: span.rows.start..from, generation: span.generation });
            }
            if span.rows.end <= from {
                spans.push(span);
                continue;
            }
            let start = span.rows.start.max(from);
            if let Some(last) = spans.last_mut().filter(|last| last.generation == generation && last.rows.end == start) {
                last.rows.end = span.rows.end;
            } else {
                spans.push(GenerationSpan { rows: start..span.rows.end, generation });
            }
        }
        let mut next = Self::restored(SourceHistory { spans });
        next.extends = true;
        scope.commit();
        Ok(next)
    }

    fn seal(&mut self, span: GenerationSpan) {
        if let Some(sealed) = &mut self.sealed {
            Arc::get_mut(sealed).expect("exclusive source history").push(span);
        } else {
            debug_assert!(self.inline_seal && self.sealed_base.is_none());
            self.sealed_base = Some(span);
        }
    }

    fn can_extend(&self) -> bool {
        self.extends && self.forming.is_none()
            && self.tail.as_ref().is_some_and(|span| span.generation.0[..2] == SourceGeneration::namespace())
    }

    fn prepare_append(&self, appended: Range<usize>, changed: bool) -> Result<PreparedSourceAppend> {
        let forming = if changed {
            let end = appended.start;
            Some(GenerationSpan { rows: end - 1..end, generation: SourceGeneration::issue()? })
        } else {
            None
        };
        let new_tail = if !appended.is_empty() && (changed || !self.can_extend()) {
            Some(SourceGeneration::issue()?)
        } else {
            None
        };
        Ok(PreparedSourceAppend { forming, appended, new_tail, sealed: None })
    }

    fn append_span_capacity(&self, prepared: &PreparedSourceAppend) -> Result<Option<usize>> {
        if prepared.new_tail.is_none() {
            return Ok(None);
        }
        let forming = prepared.forming.as_ref().or(self.forming.as_ref());
        let seals_tail = self.tail.as_ref().is_some_and(|tail| {
            forming.is_none_or(|forming| tail.rows.start < forming.rows.start)
        });
        let added = usize::from(seals_tail) + usize::from(forming.is_some());
        let current = self.sealed().len();
        if added == 0 || (added == 1 && self.inline_seal && current == 0) {
            return Ok(None);
        }
        let needed = current.checked_add(added).ok_or_else(|| capacity_overflow("source history"))?;
        if self.sealed.as_ref().is_some_and(|spans| {
            Arc::strong_count(spans) == 1 && needed <= spans.capacity()
        }) {
            return Ok(None);
        }
        Ok(Some(volas_core::materialization::growth_capacity(current, needed)))
    }

    pub(super) fn append_allocation_bytes(&self, prepared: &PreparedSourceAppend) -> Result<u128> {
        Ok(self.append_span_capacity(prepared)?.map_or(0, Self::span_buffer_bytes))
    }

    pub(super) fn reserve_append(&self, prepared: &mut PreparedSourceAppend, budget: &mut MemoryBudget) -> Result<()> {
        if let Some(count) = self.append_span_capacity(prepared)? {
            let mut scope = budget.scope();
            let mut next = Self::reserve_spans(count, 0, "source history", &mut scope)?;
            next.extend_from_slice(self.sealed());
            prepared.sealed = Some(Arc::new(next));
            scope.commit();
        }
        Ok(())
    }

    fn commit_append(&mut self, prepared: PreparedSourceAppend) {
        let PreparedSourceAppend { forming, appended, new_tail, sealed } = prepared;
        if forming.is_some() { self.forming = forming; }
        if appended.is_empty() { return; }
        let Some(generation) = new_tail else {
            self.tail.as_mut().expect("prepared tail extension").rows.end = appended.end;
            return;
        };
        if let Some(sealed) = sealed {
            self.sealed = Some(sealed);
            self.sealed_base = None;
        }
        if let Some(mut tail) = self.tail.take() {
            if let Some(forming) = &self.forming {
                tail.rows.end = forming.rows.start;
            }
            if !tail.rows.is_empty() { self.seal(tail); }
        }
        if let Some(forming) = self.forming.take() { self.seal(forming); }
        self.tail = Some(GenerationSpan { rows: appended, generation });
        self.extends = true;
    }
}

fn intersect(span: &GenerationSpan, range: &Range<usize>) -> Option<GenerationSpan> {
    let rows = span.rows.start.max(range.start)..span.rows.end.min(range.end);
    (!rows.is_empty()).then_some(GenerationSpan { rows, generation: span.generation })
}

impl LiveFrame {
    pub(super) fn prepare_source_append(&self, appended: usize, changed: bool) -> Result<PreparedSourceAppend> {
        let height = self.frame.height();
        let end = self.origin + height;
        let next_height = height.checked_add(appended).ok_or_else(|| VolasError::Overflow("source row range".into()))?;
        let appended_end = WindowState::admit_origin(self.origin, next_height, self.first_computed.is_some())?;
        self.source.prepare_append(end..appended_end, changed)
    }

    pub(super) fn commit_source_append(&mut self, prepared: PreparedSourceAppend) {
        self.source.commit_append(prepared);
    }


    #[doc(hidden)]
    pub fn checkpoint_binding(
        &self, key: Arc<str>, options: IndicatorOptions, history_start: usize, covered_end: usize,
    ) -> Result<CheckpointBinding> {
        let height = self.frame.height();
        let end = self.origin + height;
        let source = covered_end.checked_sub(1).filter(|_| history_start < covered_end && covered_end <= end)
            .and_then(|at| self.source.generation_at(at))
            .ok_or_else(|| VolasError::Value("checkpoint range is outside source history".into()))?;
        Ok(CheckpointBinding {
            key, options, source, history_start, covered: history_start..covered_end,
            phase: if height > 0 && covered_end == end { CheckpointPhase::Forming } else { CheckpointPhase::Closed },
        })
    }

    pub(crate) fn proves_checkpoint_record(&self, point: &super::Checkpoint) -> bool {
        self.proves_checkpoint(point.binding()) && point.source_matches(
            |rows| self.source.covers(rows), |at| self.source.generation_at(at),
        )
    }

    #[doc(hidden)]
    pub fn source_generation_at(&self, at: usize) -> Option<SourceGeneration> {
        self.source.generation_at(at)
    }

    #[doc(hidden)]
    pub fn proves_checkpoint(&self, binding: &CheckpointBinding) -> bool {
        binding.valid_extent()
            && binding.fits_frame(self.origin, self.frame.height())
            && self.source.generation_at(binding.covered.end - 1) == Some(binding.source)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exhausted_sequence_returns_overflow_without_wrapping() {
        let next = AtomicU64::new(u64::MAX - 1);
        assert_eq!(SourceGeneration::issue_from(&next).unwrap().words()[2], u64::MAX - 1);
        for _ in 0..2 {
            assert!(matches!(SourceGeneration::issue_from(&next), Err(VolasError::Overflow(_))));
            assert_eq!(next.load(Ordering::Relaxed), u64::MAX);
        }
    }

    #[test]
    fn directory_selection_and_rewrite_check_the_budget_before_allocating() {
        let original = SourceDirectory::new(0..5).unwrap();
        let generation = original.generation_at(4);
        let mut limited = MemoryBudget::with_cap(Some(0));
        assert!(matches!(original.rewrite(2, 5, &mut limited), Err(VolasError::Memory(_))));
        assert_eq!(original.generation_at(4), generation);
        assert_eq!(limited.committed(), 0);

        let revised = original.rewrite(2, 5, &mut MemoryBudget::host_default()).unwrap();
        assert!(matches!(revised.select(0..5, std::iter::empty(), &mut limited), Err(VolasError::Memory(_))));
        assert_eq!(limited.committed(), 0);
        let tail = revised.select(2..5, std::iter::empty(), &mut limited).unwrap();
        assert_eq!(tail.generation_at(4), revised.generation_at(4));
        assert_eq!(tail.generation_at(1), None);
    }
}
