//! Immutable state words and arena ranges. The directive owns their encoding.

use std::fmt;
use std::ops::{Deref, Range};
use std::sync::Arc;

use crate::materialization::{
    state::{share_bytes, StateCharge, StateReservation, StateShare}, AdmittedWorkspace, BufferKind, Lifetime,
    MaterializationPlan, MemoryBudget, SharingMode, StateWorkspace,
};
use crate::{Result, VolasError};

#[derive(Clone)]
enum WordBlock {
    Owned(StateShare<Vec<f64>>),
    External(Arc<Vec<f64>>),
}

impl WordBlock {
    fn words(&self) -> &Vec<f64> {
        match self {
            Self::Owned(words) => words.get(),
            Self::External(words) => words,
        }
    }
}

/// An immutable range of a physically shared state word block.
#[derive(Clone)]
pub struct StateWords {
    block: WordBlock,
    // Arena fragments fit in an arena page. A block larger than this index
    // width is only shared as a whole, marked by a maximal end.
    range: Range<u32>,
}

impl StateWords {
    /// Allocation layout of an owned word block, separate from its payload.
    #[doc(hidden)]
    pub const OWNED_HEADER_BYTES: u128 = share_bytes::<Vec<f64>>() as u128;

    pub(super) fn identity(&self) -> usize {
        match &self.block {
            WordBlock::Owned(words) => words.identity(),
            WordBlock::External(words) => Arc::as_ptr(words).addr(),
        }
    }

    pub(super) fn allocated_bytes(&self) -> u128 {
        let header = match self.block {
            WordBlock::Owned(_) => Self::OWNED_HEADER_BYTES,
            WordBlock::External(_) => (size_of::<Vec<f64>>() + 2 * size_of::<usize>()) as u128,
        };
        header + self.block.words().capacity() as u128 * 8
    }

    fn new(block: WordBlock, range: Range<usize>) -> Self {
        debug_assert!(range.end < u32::MAX as usize || range == (0..block.words().len()));
        Self {
            block,
            range: range.start as u32..u32::try_from(range.end).unwrap_or(u32::MAX),
        }
    }

    fn word_range(&self) -> Range<usize> {
        let end = if self.range.end == u32::MAX { self.block.words().len() } else { self.range.end as usize };
        self.range.start as usize..end
    }

    /// Publish a range of an existing shared allocation. Holding a small range
    /// of a large external block requires an admitted copy of that range.
    pub fn from_shared(words: Arc<Vec<f64>>, range: Range<usize>) -> Result<Option<Self>> {
        if range.start > range.end || range.end > words.len() {
            return Ok(None);
        }
        if words.capacity() <= StateWordArena::WORDS.max(range.len()) {
            return Ok(Some(Self::new(WordBlock::External(words), range)));
        }
        let count = range.len();
        let bytes = count as u128 * 8 + Self::OWNED_HEADER_BYTES;
        let mut workspace = StateWorkspace::admit_host(
            "checkpoint snapshots", words.capacity() as u128 * 8, bytes,
        )?;
        let mut reservation = workspace.claim(count, bytes)?;
        let mut copy = reservation.alloc_vec(count)?;
        copy.extend_from_slice(&words[range]);
        let point = Self::owned(reservation.share(copy)?, 0..count);
        Ok(Some(point))
    }

    fn owned(words: StateShare<Vec<f64>>, range: Range<usize>) -> Self {
        Self::new(WordBlock::Owned(words), range)
    }

    /// Copy two checkpoint endpoints for a caller that owns the returned vectors.
    #[doc(hidden)]
    pub fn copy_pair(after: &Self, before: Option<&Self>) -> Result<(Vec<f64>, Option<Vec<f64>>)> {
        const ROLE: &str = "checkpoint replay words";
        let resident = after.allocated_bytes() + before.filter(|words| words.identity() != after.identity())
            .map_or(0, Self::allocated_bytes);
        let mut plan = MaterializationPlan::new(ROLE, 1);
        let mut plan_copy = |source: &Self| {
            plan.push(
                BufferKind::RawWords { count: source.len(), elem_bytes: size_of::<f64>() },
                SharingMode::Owned,
                Lifetime::Persistent,
            )
        };
        let after_slot = plan_copy(after);
        let before_slot = before.map(&mut plan_copy);
        let mut budget = MemoryBudget::host_default();
        budget.charge_persistent(1, resident, ROLE)?;
        let mut admitted = plan.admit(&mut budget)?;
        let mut copy = |source: &Self, slot| -> Result<Vec<f64>> {
            let mut words = admitted.alloc_vec(slot, source.len())?;
            words.extend_from_slice(source);
            Ok(words)
        };
        let after = copy(after, after_slot)?;
        let before = before.zip(before_slot).map(|(source, slot)| copy(source, slot)).transpose()?;
        admitted.finish();
        Ok((after, before))
    }
}

impl TryFrom<Vec<f64>> for StateWords {
    type Error = VolasError;

    fn try_from(words: Vec<f64>) -> Result<Self> {
        if words.capacity() > StateWordArena::WORDS.max(words.len()) {
            let len = words.len();
            // Move the payload only into an admitted block of its used size.
            let bytes = len as u128 * 8 + Self::OWNED_HEADER_BYTES;
            let mut workspace = StateWorkspace::admit_host(
                "checkpoint snapshots", words.capacity() as u128 * 8, bytes,
            )?;
            let mut reservation = workspace.claim(len, bytes)?;
            let mut copy = reservation.alloc_vec(len)?;
            copy.extend_from_slice(&words);
            let point = Self::owned(reservation.share(copy)?, 0..len);
                return Ok(point);
        }
        let len = words.len();
        let bytes = Self::OWNED_HEADER_BYTES + words.capacity() as u128 * 8;
        let mut workspace = StateWorkspace::admit_host("checkpoint snapshots", 0, bytes)?;
        let mut reservation = workspace.claim(len, bytes)?;
        reservation.adopt_vec(&words)?;
        let point = Self::owned(reservation.share(words)?, 0..len);
        Ok(point)
    }
}

impl Deref for StateWords {
    type Target = [f64];

    fn deref(&self) -> &[f64] {
        &self.block.words()[self.word_range()]
    }
}

impl fmt::Debug for StateWords {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { self.deref().fmt(f) }
}

impl PartialEq for StateWords {
    fn eq(&self, other: &Self) -> bool { self.deref() == other.deref() }
}

/// An append cursor into a fixed-capacity, admitted word range.
#[doc(hidden)]
pub struct StateWordWriter<'a> {
    target: &'a mut Vec<f64>,
    start: usize,
    limit: usize,
    overrun: bool,
}

impl<'a> StateWordWriter<'a> {
    /// Use an already reserved tail of a vector without exposing its capacity
    /// or earlier words to the encoder.
    pub fn new(target: &'a mut Vec<f64>, width: usize) -> Result<Self> {
        let start = target.len();
        if width > target.capacity() - start {
            return Err(Self::over_limit());
        }
        Ok(Self { target, start, limit: width, overrun: false })
    }

    pub fn len(&self) -> usize { self.target.len() - self.start }
    pub fn is_empty(&self) -> bool { self.len() == 0 }

    #[cold]
    fn over_limit() -> VolasError {
        VolasError::Memory("checkpoint words exceed their admitted range".into())
    }

    fn check(&mut self, added: usize) -> Result<()> {
        if added > self.limit - self.len() {
            self.overrun = true;
            return Err(Self::over_limit());
        }
        Ok(())
    }

    pub fn push(&mut self, word: f64) -> Result<()> {
        self.check(1)?;
        self.target.push(word);
        Ok(())
    }

    pub fn extend_from_slice(&mut self, words: &[f64]) -> Result<()> {
        self.check(words.len())?;
        self.target.extend_from_slice(words);
        Ok(())
    }

    pub fn extend(&mut self, words: impl IntoIterator<Item = f64>) -> Result<()> {
        for word in words { self.push(word)?; }
        Ok(())
    }

    pub fn resize(&mut self, len: usize, word: f64) -> Result<()> {
        if len > self.limit {
            self.overrun = true;
            return Err(Self::over_limit());
        }
        self.target.resize(self.start + len, word);
        Ok(())
    }
}

/// An admitted publication pass. Ranges share their completed chunks, and an
/// encoding receives only the part it can publish. A wide state owns its chunk.
#[doc(hidden)]
pub struct StateWordArena {
    chunks: Vec<StateShare<Vec<f64>>>,
    ranges: Vec<(usize, Range<usize>)>,
    allocated_words: usize,
    max_words: usize,
    workspace: StateWorkspace,
    _metadata_charge: StateCharge,
}

impl StateWordArena {
    pub(super) const WORDS: usize = 4096;
    const CHUNK_HEADER: u128 = StateWords::OWNED_HEADER_BYTES;

    /// Maximum metadata at the point of publishing the arena's immutable directory.
    #[doc(hidden)]
    pub fn metadata_bytes(states: usize) -> u128 {
        states as u128 * (Self::CHUNK_HEADER
            + size_of::<StateShare<Vec<f64>>>() as u128
            + size_of::<(usize, Range<usize>)>() as u128
            + size_of::<StateWords>() as u128)
    }

    fn directory_bytes(states: usize) -> u128 {
        states as u128 * (size_of::<StateShare<Vec<f64>>>() + size_of::<(usize, Range<usize>)>()) as u128
    }

    /// Open and retained arena bytes for a pass with uniform, fixed-width publications.
    #[doc(hidden)]
    pub fn uniform_bytes(states: usize, width: usize) -> (u128, u128) {
        let per_chunk = (Self::WORDS / width.max(1)).max(1);
        let retained = (states as u128 * width as u128).saturating_mul(8)
            .saturating_add(states.div_ceil(per_chunk) as u128 * Self::CHUNK_HEADER);
        (Self::directory_bytes(states).saturating_add(retained), retained)
    }

    /// Start a standalone publication under the host memory ledger.
    pub fn try_with_budget(states: usize, words: usize) -> Result<Self> {
        let mut budget = MemoryBudget::host_default();
        let bytes = Self::metadata_bytes(states).saturating_add(words as u128 * 8);
        if Self::metadata_bytes(states) > budget.limit() {
            budget.check_transient(states, bytes, "checkpoint snapshots")?;
        }
        // The word bound may be larger than the host. Individual claims still
        // have to fit physical memory; starting an empty arena costs metadata.
        let available = bytes.saturating_add(Self::WORDS as u128 * 8).min(budget.limit());
        let workspace = StateWorkspace::admit("checkpoint snapshots", 0, available, &mut budget)?;
        Self::new(states, words, workspace)
    }

    /// Start a publication in the producing kernel's admitted workspace.
    pub fn try_with_workspace(states: usize, words: usize, workspace: AdmittedWorkspace) -> Result<Self> {
        let bytes = Self::metadata_bytes(states).saturating_add(words as u128 * 8);
        workspace.check(states, bytes)?;
        let workspace = StateWorkspace::within("checkpoint snapshots", &workspace)?;
        Self::new(states, words, workspace)
    }

    /// Start the arena for a pass whose checkpoint width is fixed.
    #[doc(hidden)]
    pub fn try_with_uniform_workspace(states: usize, width: usize, workspace: AdmittedWorkspace) -> Result<Self> {
        workspace.check(states, Self::uniform_bytes(states, width).0)?;
        let workspace = StateWorkspace::within("checkpoint snapshots", &workspace)?;
        Self::new(states, states.saturating_mul(width), workspace)
    }

    fn new(states: usize, words: usize, mut workspace: StateWorkspace) -> Result<Self> {
        let mut reservation = workspace.claim(states, Self::directory_bytes(states))?;
        let ranges = reservation.alloc_vec(states)?;
        let chunks = reservation.alloc_vec(states)?;
        let charge = reservation.charge();
        drop(reservation);
        Ok(Self { ranges, chunks, allocated_words: 0, max_words: words, workspace, _metadata_charge: charge })
    }

    /// Total physical word capacity across the arena's chunks.
    pub fn allocated_words(&self) -> usize { self.allocated_words }

    pub fn retained_bytes(&self) -> u128 {
        self.allocated_words as u128 * 8 + self.chunks.len() as u128 * Self::CHUNK_HEADER
    }

    pub fn allocated_bytes(&self) -> u128 {
        self.retained_bytes()
            + self.chunks.capacity() as u128 * size_of::<StateShare<Vec<f64>>>() as u128
            + self.ranges.capacity() as u128 * size_of::<(usize, Range<usize>)>() as u128
    }

    fn vector(
        reservation: &mut StateReservation<'_>, prior: &[f64], capacity: usize,
    ) -> Result<StateShare<Vec<f64>>> {
        let mut next = reservation.alloc_vec(capacity)?;
        next.extend_from_slice(prior);
        reservation.share(next)
    }

    /// Append at most `width` words. On failure no range is published and
    /// every allocation made for that range is released.
    pub fn try_write(&mut self, width: usize, write: impl FnOnce(&mut StateWordWriter<'_>) -> Result<bool>) -> Result<bool> {
        if self.ranges.len() == self.ranges.capacity() {
            return Err(VolasError::Memory("checkpoint rows exceed the directive plan".into()));
        }
        let tail = self.chunks.last().map(StateShare::get);
        let start = tail.map_or(0, Vec::len);
        let capacity = tail.map_or(0, Vec::capacity);
        let end = start.saturating_add(width);
        let append = tail.is_some() && (start == 0 || end <= Self::WORDS);
        if append && end <= capacity {
            let slot = self.chunks.len() - 1;
            let tail = self.chunks[slot].get_mut().expect("open arena chunk");
            if let Some(end) = Self::write(tail, width, write)? {
                self.ranges.push((slot, start..end));
                return Ok(true);
            }
            return Ok(false);
        }

        let available = self.max_words - self.allocated_words;
        let needed = if append { end.saturating_sub(capacity) } else { width };
        let trim = !append && capacity > start;
        let available = if trim { available + capacity - start } else { available };
        if needed > available {
            return Err(VolasError::Memory(format!(
                "cannot reserve {width} checkpoint words in a plan for {}", self.max_words,
            )));
        }
        let next_capacity = if append {
            end
        } else {
            let slot_width = width.max(1);
            slot_width.saturating_mul((Self::WORDS / slot_width).max(1)).min(available)
        };
        let bytes = (next_capacity as u128 + if trim { start as u128 } else { 0 }) * 8
            + Self::CHUNK_HEADER * (1 + u128::from(trim));
        let mut reservation = self.workspace.claim(width, bytes)?;
        let prior = if append { tail.expect("append to current tail").as_slice() } else { &[] };
        let mut next = Self::vector(&mut reservation, prior, next_capacity)?;
        let trimmed = if trim {
            Some(Self::vector(&mut reservation, tail.expect("trim current tail"), start)?)
        } else {
            None
        };
        let Some(end) = Self::write(next.get_mut().expect("new arena chunk"), width, write)? else {
            return Ok(false);
        };

        drop(reservation);
        if append || trim {
            self.allocated_words -= capacity;
            if let Some(trimmed) = trimmed {
                self.allocated_words += trimmed.get().capacity();
                *self.chunks.last_mut().expect("trim current tail") = trimmed;
            }
        }
        self.allocated_words += next.get().capacity();
        let slot = if append {
            *self.chunks.last_mut().expect("replace current tail") = next;
            self.chunks.len() - 1
        } else {
            let slot = self.chunks.len();
            self.chunks.push(next);
            slot
        };
        self.ranges.push((slot, if append { start..end } else { 0..end }));
        Ok(true)
    }

    fn write(
        words: &mut Vec<f64>, width: usize, write: impl FnOnce(&mut StateWordWriter<'_>) -> Result<bool>,
    ) -> Result<Option<usize>> {
        let start = words.len();
        let mut writer = StateWordWriter::new(words, width)?;
        let result = write(&mut writer).and_then(|written| {
            if written && writer.overrun { Err(StateWordWriter::over_limit()) } else { Ok(written) }
        });
        if !matches!(result, Ok(true)) {
            words.truncate(start);
        }
        result.map(|written| written.then_some(words.len()))
    }

    /// States in publication order, while the arena is still open.
    pub fn iter(&self) -> impl Iterator<Item = &[f64]> {
        self.ranges.iter().map(|(slot, range)| &self.chunks[*slot].get()[range.clone()])
    }

    /// Seal the pass's chunks without copying any words.
    pub fn finish(mut self) -> Result<Vec<StateWords>> {
        let count = self.ranges.len();
        let mut reservation = self.workspace.claim(count, count as u128 * size_of::<StateWords>() as u128)?;
        let mut result = reservation.alloc_vec(count)?;
        result.extend(self.ranges.into_iter().map(|(slot, range)| {
            StateWords::owned(self.chunks[slot].clone(), range)
        }));
        Ok(result)
    }

    /// Seal the arena using the workspace of the publication phase.
    #[doc(hidden)]
    pub fn finish_in(mut self, workspace: &AdmittedWorkspace) -> Result<Vec<StateWords>> {
        self.workspace.set_phase(workspace)?;
        self.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataframe::{LiveState, StateBuffer};

    #[derive(Clone, Copy)]
    struct Activity(f64);

    thread_local! {
        static ENCODES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    impl LiveState for Activity {
        type Item = ();

        fn snapshot_len(&self) -> usize { 1 }

        fn write_snapshot(&self, _: &[()], output: &mut [f64]) {
            ENCODES.set(ENCODES.get() + 1);
            output[0] = self.0;
        }

        fn storage_len(&self) -> usize { 0 }

        fn seed_storage(&self, _: &[f64], storage: &mut [()]) -> Option<()> {
            storage.is_empty().then_some(())
        }
    }

    #[test]
    fn live_slots_freeze_explicitly_and_reuse_only_unique_storage() {
        let encodes = || ENCODES.get();
        let stage = |slot: &mut Option<StateBuffer>, value| {
            let bytes = StateBuffer::stage_bytes::<Activity>(slot, 0).unwrap();
            let mut workspace = StateWorkspace::admit("activity", 0, bytes, &mut MemoryBudget::host_default()).unwrap();
            let staged = StateBuffer::stage_live(slot, 0, &mut workspace, |_| Activity(value)).unwrap();
            if value == 1.0 { staged.0 = 2.0; }
            staged as *mut Activity
        };
        let snapshot = |state: &StateBuffer| {
            state.snapshot(0, &mut MemoryBudget::host_default()).unwrap().into_owned()
        };
        let mut slot = Some(StateBuffer::try_from(vec![5.0]).unwrap());
        let address = stage(&mut slot, 1.0);
        assert_eq!(encodes(), 0);
        assert_eq!(slot.as_ref().unwrap().live::<Activity>().unwrap().0, 2.0);
        let shared = slot.as_ref().unwrap().clone();
        assert_eq!(format!("{shared:?}"), "StateBuffer(live continuation state)");
        assert_eq!(format!("{:?}", StateBuffer::try_from(vec![5.0]).unwrap()), "StateBuffer([5.0])");
        // Neither frozen words nor an activity without a last-row record project an earlier row.
        assert!(StateBuffer::try_from(vec![5.0]).unwrap().previous().is_none());
        assert!(shared.previous().is_none());
        assert_eq!(encodes(), 0);
        let frozen = snapshot(&shared);
        assert_eq!(&*frozen, &[2.0]);
        assert_eq!(&*frozen, &[2.0]);
        assert_eq!(encodes(), 1);

        let separate = stage(&mut slot, 3.0);
        assert_ne!(address, separate);
        assert_eq!(&*frozen, &[2.0]);
        assert_eq!(encodes(), 1);
        assert_eq!(snapshot(slot.as_ref().unwrap())[0], 3.0);
        let held = slot.as_ref().unwrap().clone();
        assert!(slot.as_mut().unwrap().staging::<Activity>().is_none(), "a shared session is not staged in place");
        drop(held);
        let crate::dataframe::state_buffer::Staging { session: prior, staged, .. } = slot.as_mut().unwrap().staging::<Activity>().unwrap();
        assert_eq!(prior.0, 3.0);
        let staged_at = std::ptr::from_mut(staged);
        *staged = Some(Activity(4.0));
        assert_eq!(encodes(), 2);
        assert_eq!(snapshot(slot.as_ref().unwrap())[0], 3.0, "a staged activity is not the last row yet");
        slot.as_mut().unwrap().discard_staged();
        assert!(!slot.as_mut().unwrap().commit_staged(), "a discarded activity is not committed");
        *slot.as_mut().unwrap().staging::<Activity>().unwrap().staged = Some(Activity(4.0));
        assert!(slot.as_mut().unwrap().commit_staged());
        let reused = std::ptr::from_mut(slot.as_mut().unwrap().staging::<Activity>().unwrap().staged);
        assert_eq!(staged_at, reused, "the activity is committed in its own allocation");
        assert_eq!(encodes(), 3);
        assert_eq!(snapshot(slot.as_ref().unwrap())[0], 4.0);
        assert_eq!(encodes(), 4);
    }

    /// An activity with two storage words beside its header.
    #[derive(Clone, Copy)]
    struct Tape;

    impl LiveState for Tape {
        type Item = f64;

        fn snapshot_len(&self) -> usize { 2 }

        fn write_snapshot(&self, storage: &[f64], output: &mut [f64]) { output.copy_from_slice(storage); }

        fn storage_len(&self) -> usize { 2 }

        fn seed_storage(&self, words: &[f64], storage: &mut [f64]) -> Option<()> {
            if storage.len() != self.storage_len() || storage.len() != words.len() {
                return None;
            }
            storage.copy_from_slice(words);
            Some(())
        }
    }

    /// A copied session takes the storage of the shared session it copies; one opened
    /// from a state of another form seeds it from that state's words.
    #[test]
    fn a_copied_session_takes_its_storage_from_its_source() {
        let snapshot = |state: &StateBuffer| state.snapshot(0, &mut MemoryBudget::host_default()).unwrap().into_owned();
        let mut shared = None;
        let bytes = StateBuffer::stage_bytes::<Tape>(&mut shared, 2).unwrap();
        let mut workspace = StateWorkspace::admit("tape", 0, bytes, &mut MemoryBudget::host_default()).unwrap();
        StateBuffer::stage_live(&mut shared, 2, &mut workspace, |storage| { storage.copy_from_slice(&[5.0, 6.0]); Tape }).unwrap();
        let shared = shared.unwrap();
        let held = shared.clone();
        let mut copy = None;
        StateBuffer::stage_copy(&mut copy, Tape, &held, 0).unwrap();
        assert_eq!(snapshot(copy.as_ref().unwrap()), [5.0, 6.0]);
        assert!(!copy.unwrap().same_allocation(&shared));
        let frozen = StateBuffer::try_from(vec![1.0, 2.0]).unwrap();
        let mut copy = None;
        StateBuffer::stage_copy(&mut copy, Tape, &frozen, 0).unwrap();
        assert_eq!(snapshot(copy.as_ref().unwrap()), [1.0, 2.0]);
    }

    #[test]
    fn shared_words_preserve_ranges_values_and_lifetime() {
        let arena = Arc::new(vec![1.0, -0.0, f64::from_bits(0x7ff8000000000123), 4.0]);
        let selected = StateWords::from_shared(Arc::clone(&arena), 1..3).unwrap().unwrap();
        assert_eq!(selected.as_ptr(), arena[1..].as_ptr());
        let clone = selected.clone();
        drop(arena);
        drop(selected);
        assert_eq!(clone[0].to_bits(), (-0.0f64).to_bits());
        assert_eq!(clone[1].to_bits(), 0x7ff8000000000123);
        let owned = StateWords::try_from(vec![2.0, 3.0]).unwrap();
        assert_eq!(format!("{owned:?}"), "[2.0, 3.0]");
        assert_eq!(owned, StateWords::try_from(vec![2.0, 3.0]).unwrap());
    }

    #[test]
    fn safe_shared_words_reject_invalid_ranges_and_allow_empty_ones() {
        let arena = Arc::new(vec![1.0, 2.0]);
        assert!(StateWords::from_shared(Arc::clone(&arena), 1..3).unwrap().is_none());
        assert!(StateWords::from_shared(Arc::clone(&arena), Range { start: 2, end: 1 }).unwrap().is_none());
        assert!(StateWords::from_shared(arena, 2..2).unwrap().unwrap().is_empty());
    }
}

#[cfg(test)]
mod arena_tests {
    use super::*;

    #[test]
    fn publication_chunks_share_words_and_release_unreachable_chunks() {
        let mut arena = StateWordArena::try_with_budget(5, 5 * StateWordArena::WORDS / 2).unwrap();
        let bits = [(-0.0f64).to_bits(), 0x7ff8000000000123];
        let half = StateWordArena::WORDS / 2;
        for k in 0..5 {
            assert!(arena.try_write(half, |words| {
                words.extend((0..half).map(|i| f64::from_bits(bits[(i + k) % 2])))?;
                Ok(true)
            }).unwrap());
        }
        assert_eq!(arena.iter().count(), 5);
        assert!(arena.allocated_words() >= 5 * half);
        let states = arena.finish().unwrap();
        assert!(std::ptr::eq(states[0].block.words(), states[1].block.words()));
        assert!(!std::ptr::eq(states[1].block.words(), states[2].block.words()));
        let WordBlock::Owned(words) = &states[0].block else { panic!("arena owns the chunk"); };
        let unreachable = words.is_released();
        let kept = states[2].clone();
        let pointer = kept.as_ptr();
        drop(states);
        assert!(unreachable());
        assert_eq!(kept.as_ptr(), pointer);
        assert_eq!(kept[0].to_bits(), bits[0]);
        assert_eq!(kept[1].to_bits(), bits[1]);
    }

    #[test]
    fn wide_states_failed_publications_and_external_capacity_are_bounded() {
        assert!(StateWordArena::try_with_budget(0, 0).unwrap().finish().unwrap().is_empty());
        let mut arena = StateWordArena::try_with_budget(2, 10_001).unwrap();
        assert!(!arena.try_write(1, |words| { words.push(99.0)?; Ok(false) }).unwrap());
        assert!(arena.try_write(10_000, |words| { words.resize(words.len() + 10_000, 7.0)?; Ok(true) }).unwrap());
        assert!(arena.try_write(1, |words| { words.push(-0.0)?; Ok(true) }).unwrap());
        let states = arena.finish().unwrap();
        assert_eq!(states.len(), 2);
        assert_eq!(states[0].len(), 10_000);
        assert_eq!(states[1][0].to_bits(), (-0.0f64).to_bits());
        assert!(!std::ptr::eq(states[0].block.words(), states[1].block.words()));
        let mut excess = Vec::with_capacity(1_048_576);
        excess.extend([-0.0, f64::from_bits(0x7ff8000000000123)]);
        let excess = Arc::new(excess);
        let weak = Arc::downgrade(&excess);
        let state = StateWords::from_shared(excess, 0..2).unwrap().unwrap();
        assert!(weak.upgrade().is_none());
        assert_eq!(state[0].to_bits(), (-0.0f64).to_bits());
        assert_eq!(state[1].to_bits(), 0x7ff8000000000123);
    }

    #[test]
    fn arena_rejects_over_host_reservations_and_propagates_writer_errors() {
        let over_words = usize::try_from(crate::host_memory() / 8).unwrap() + 1;
        assert!(matches!(
            StateWordArena::try_with_budget(usize::MAX, 0),
            Err(crate::VolasError::Memory(_))
        ));
        let mut arena = StateWordArena::try_with_budget(4, usize::MAX).unwrap();
        assert!(matches!(
            arena.try_write(over_words, |_| Ok(true)),
            Err(crate::VolasError::Memory(msg)) if msg.contains("physical memory")
        ));
        // Reserve-in-place growth on an existing tail and rollback on writer Err(_).
        assert!(arena.try_write(1500, |words| { words.resize(words.len() + 1500, 1.0)?; Ok(true) }).unwrap());
        assert!(arena.try_write(1500, |words| { words.resize(words.len() + 1500, 2.0)?; Ok(true) }).unwrap());
        assert!(arena.try_write(500, |words| { words.resize(words.len() + 500, 3.0)?; Ok(true) }).unwrap());
        let err = arena.try_write(1, |words| {
            assert!(words.resize(100_000, 0.0).is_err());
            Err(crate::VolasError::Memory("synthetic limit".into()))
        });
        assert!(matches!(err, Err(crate::VolasError::Memory(msg)) if msg == "synthetic limit"));
        let states = arena.finish().unwrap();
        assert_eq!(states.iter().map(|s| s.len()).collect::<Vec<_>>(), vec![1500, 1500, 500]);
    }

    #[test]
    fn arena_enforces_the_admitted_word_and_row_limits_before_publication() {
        let mut arena = StateWordArena::try_with_budget(1, 1).unwrap();
        assert!(matches!(arena.try_write(2, |_| panic!("over-wide writer called")), Err(crate::VolasError::Memory(_))));
        assert!(arena.try_write(1, |words| { words.push(-0.0)?; Ok(true) }).unwrap());
        assert!(matches!(arena.try_write(1, |_| panic!("extra writer called")), Err(crate::VolasError::Memory(_))));
        let only = arena.finish().unwrap();
        assert_eq!(only.len(), 1);
        assert_eq!(only[0][0].to_bits(), (-0.0f64).to_bits());
    }

    #[test]
    fn arena_releases_chunk_padding_needed_by_a_wide_next_state() {
        let mut arena = StateWordArena::try_with_budget(2, 5000).unwrap();
        assert!(arena.try_write(1000, |words| { words.resize(1000, 1.0)?; Ok(true) }).unwrap());
        assert!(arena.try_write(3500, |words| { words.resize(3500, 2.0)?; Ok(true) }).unwrap());
        assert_eq!(arena.allocated_words(), 4500);
        let states = arena.finish().unwrap();
        assert_eq!(states.iter().map(|state| state.len()).collect::<Vec<_>>(), [1000, 3500]);
        assert!(states[0].iter().all(|&word| word == 1.0));
        assert!(states[1].iter().all(|&word| word == 2.0));
    }

    #[test]
    fn arena_rolls_back_a_writer_that_grows_past_its_budget() {
        let mut arena = StateWordArena::try_with_budget(2, 2).unwrap();
        assert!(arena.try_write(1, |words| { words.push(-0.0)?; Ok(true) }).unwrap());
        assert!(matches!(arena.try_write(1, |words| { words.resize(3, 1.0)?; Ok(true) }), Err(crate::VolasError::Memory(_))));
        assert!(arena.try_write(1, |words| { words.push(2.0)?; Ok(true) }).unwrap());
        let states = arena.finish().unwrap();
        assert_eq!(states.len(), 2);
        assert_eq!(states[0][0].to_bits(), (-0.0f64).to_bits());
        assert_eq!(states[1][0], 2.0);
    }

    #[test]
    fn arena_rolls_back_when_splitting_a_warm_chunk_would_exceed_its_budget() {
        let mut budget = MemoryBudget::host_default();
        let mut plan = crate::MaterializationPlan::new("checkpoint workspace", 2);
        let slot = plan.push_workspace(0, 7000 * 8 + StateWordArena::metadata_bytes(2));
        let mut admitted = plan.admit(&mut budget).unwrap();
        let workspace = admitted.workspace(slot).unwrap();
        admitted.finish();
        let mut arena = StateWordArena::try_with_workspace(2, 7000, workspace).unwrap();
        assert!(arena.try_write(1, |words| { words.push(-0.0)?; Ok(true) }).unwrap());
        assert!(matches!(arena.try_write(1, |words| {
            assert!(words.is_empty());
            words.resize(StateWordArena::WORDS + 1, 2.0)?;
            panic!("the writer exceeded its admitted slice"); // LCOV_EXCL_LINE
        }), Err(crate::VolasError::Memory(_))));
        assert!(matches!(arena.try_write(StateWordArena::WORDS + 1, |_| {
            panic!("the writer ran without an admitted split"); // LCOV_EXCL_LINE
        }), Err(crate::VolasError::Memory(_))));
        let mut empty = Vec::new();
        assert!(matches!(StateWordWriter::new(&mut empty, 1), Err(crate::VolasError::Memory(_))));
        assert!(!arena.try_write(1, |words| { words.push(100.0)?; Ok(false) }).unwrap());
        assert!(arena.try_write(1, |words| { words.push(3.0)?; Ok(true) }).unwrap());
        let states = arena.finish().unwrap();
        assert_eq!(states.len(), 2);
        assert_eq!(states[0][0].to_bits(), (-0.0f64).to_bits());
        assert_eq!(&*states[1], &[3.0]);
    }
}

#[cfg(test)]
mod growing_tests {
    use super::*;

    #[test]
    fn a_narrow_state_grows_the_workspace_tail_after_a_wide_state() {
        use crate::materialization::{MaterializationPlan, MemoryBudget};

        let width = StateWordArena::WORDS / 2 + 1;
        let bytes = (StateWordArena::WORDS * 16) as u64;
        let mut plan = MaterializationPlan::new("state word arena", 2);
        let slot = plan.push_workspace(0, u128::from(bytes));
        let mut admitted = plan.admit(&mut MemoryBudget::with_cap(Some(bytes))).unwrap();
        let workspace = admitted.workspace(slot).unwrap();
        admitted.finish();

        let mut arena = StateWordArena::try_with_workspace(2, width + 1, workspace).unwrap();
        assert!(arena.try_write(width, |words| { words.resize(width, 7.0)?; Ok(true) }).unwrap());
        assert_eq!(arena.allocated_words(), width);
        assert!(arena.try_write(1, |words| { words.push(-0.0)?; Ok(true) }).unwrap());
        assert_eq!(arena.allocated_words(), width + 1);
        let states = arena.finish().unwrap();
        assert!(std::ptr::eq(states[0].block.words(), states[1].block.words()));
        assert_eq!(states[0].len(), width);
        assert!(states[0].iter().all(|&word| word == 7.0));
        assert_eq!(states[1][0].to_bits(), (-0.0_f64).to_bits());
    }

    #[test]
    fn growing_warm_frames_never_overfill_a_shared_chunk() {
        let scale = StateWordArena::WORDS / 4096;
        let sizes = [2400 * scale, 1200 * scale, 1200 * scale, 6000 * scale, 3600 * scale, 1];
        let mut arena = StateWordArena::try_with_budget(sizes.len() + 1, sizes.iter().sum::<usize>() + 1).unwrap();
        for width in sizes {
            arena.try_write(width, |words| { words.resize(words.len() + width, -0.0)?; Ok(true) }).unwrap();
        }
        // A rejected oversized frame cannot leave excess capacity behind a
        // previous successful publication in the same tail.
        assert!(!arena.try_write(1, |words| { assert!(words.resize(100_000, 0.0).is_err()); Ok(false) }).unwrap());
        let states = arena.finish().unwrap();
        for state in &states {
            assert!(state.block.words().len() <= StateWordArena::WORDS || state.word_range() == (0..state.block.words().len()));
            assert!(state.block.words().capacity() <= StateWordArena::WORDS.max(state.len()));
            assert!(state.iter().all(|word| word.to_bits() == (-0.0f64).to_bits()));
        }
        assert!(std::ptr::eq(states[0].block.words(), states[1].block.words()));
        assert!(!std::ptr::eq(states[1].block.words(), states[2].block.words()));
        assert_eq!(states.iter().map(|s| s.len()).collect::<Vec<_>>(), sizes);
    }
}
