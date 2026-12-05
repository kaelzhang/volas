//! Immutable words whose encoding belongs entirely to the directive owner.
//! A batch may store many states in one allocation; core only owns their checked
//! ranges and shared lifetime, never the meaning of any word.

use std::any::Any;
use std::fmt;
use std::ops::{Deref, Range};
use std::sync::{Arc, OnceLock};
use crate::materialization::AdmittedWorkspace;

/// A whole carried state, shared on frame slices and reusable as step scratch.
#[derive(Clone, Debug)]
pub struct StateBuffer(Arc<StateStorage>);

enum StateStorage {
    Words(Vec<f64>),
    Live(Box<dyn ErasedState>),
}

impl fmt::Debug for StateStorage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Words(words) => words.fmt(f),
            Self::Live(_) => f.write_str("live continuation state"),
        }
    }
}

/// A directive-owned activity with a stable representation for cold readers.
#[doc(hidden)]
pub trait LiveState: Send + Sync + 'static {
    type Snapshot: AsRef<[f64]> + Send + Sync;

    fn snapshot(&self) -> Self::Snapshot;
}

trait ErasedState: Any + Send + Sync {
    fn words(&self) -> &[f64];
}

struct LiveBuffer<T: LiveState> {
    state: T,
    frozen: OnceLock<T::Snapshot>,
}

impl<T: LiveState> ErasedState for LiveBuffer<T> {
    fn words(&self) -> &[f64] {
        self.frozen.get_or_init(|| self.state.snapshot()).as_ref()
    }
}

impl StateBuffer {
    pub(super) fn scratch_words(slot: &mut Option<Self>, len: usize) -> &mut [f64] {
        if slot.as_ref().is_none_or(|next| next.len() != len) {
            // A successful step publishes every word, so recycled buffers need no clearing.
            *slot = Some(Self::from(vec![0.0; len]));
        }
        slot.as_mut().expect("step scratch allocated").make_mut()
    }

    pub(super) fn make_mut(&mut self) -> &mut [f64] {
        if !matches!(Arc::get_mut(&mut self.0), Some(StateStorage::Words(_))) {
            *self = Self::from(self.to_vec());
        }
        let Some(StateStorage::Words(words)) = Arc::get_mut(&mut self.0) else { unreachable!() };
        words.as_mut_slice()
    }

    #[doc(hidden)]
    pub fn live<T: LiveState>(&self) -> Option<&T> {
        let StateStorage::Live(live) = self.0.as_ref() else { return None; };
        let buffer = (live.as_ref() as &dyn Any).downcast_ref::<LiveBuffer<T>>()?;
        Some(&buffer.state)
    }

    /// Heap capacity for a resident activity and its lazily initialized snapshot.
    #[doc(hidden)]
    pub const fn live_bytes<T: LiveState>() -> usize {
        std::mem::size_of::<LiveBuffer<T>>() + std::mem::size_of::<StateStorage>()
            + 2 * std::mem::size_of::<usize>()
    }

    /// Heap capacity of a continuation without freezing it.
    #[doc(hidden)]
    pub fn allocated_bytes(&self) -> u128 {
        let payload = match self.0.as_ref() {
            StateStorage::Words(words) => words.capacity() * size_of::<f64>(),
            StateStorage::Live(live) => size_of_val(live.as_ref()),
        };
        (payload + size_of::<StateStorage>() + 2 * size_of::<usize>()) as u128
    }

    #[doc(hidden)]
    pub fn can_reuse_live<T: LiveState>(slot: &mut Option<Self>) -> bool {
        slot.as_mut().and_then(Self::live_mut::<T>).is_some()
    }

    /// Stage or reuse an exclusively owned slot. A shared slot keeps its frozen
    /// state for the frame that holds it.
    #[doc(hidden)]
    pub fn stage_live<T: LiveState>(slot: &mut Option<Self>, state: T) -> crate::Result<&mut T> {
        Self::stage_live_in(slot, state, None, 0)
    }

    /// Stage an activity from the caller's workspace alongside its live buffers.
    #[doc(hidden)]
    pub fn stage_live_in<T: LiveState>(
        slot: &mut Option<Self>, state: T, workspace: Option<AdmittedWorkspace>, resident: u128,
    ) -> crate::Result<&mut T> {
        if !Self::can_reuse_live::<T>(slot) {
            return Self::open_live(slot, state, workspace, resident);
        }
        let buffer = slot.as_mut().and_then(Self::live_mut::<T>).expect("reusable live slot");
        buffer.state = state;
        buffer.frozen.take();
        Ok(&mut buffer.state)
    }

    #[cold]
    #[inline(never)]
    fn open_live<T: LiveState>(
        slot: &mut Option<Self>, state: T, workspace: Option<AdmittedWorkspace>, resident: u128,
    ) -> crate::Result<&mut T> {
        let bytes = resident + Self::live_bytes::<T>() as u128
            + slot.as_ref().map_or(0, Self::allocated_bytes);
        match workspace {
            Some(workspace) => workspace.check(1, bytes)?,
            None => crate::admit_bytes(1, bytes, "live continuation state")?,
        }
        let live = Box::new(LiveBuffer { state, frozen: OnceLock::new() });
        let buffer = slot.insert(Self(Arc::new(StateStorage::Live(live))));
        Ok(&mut buffer.live_mut::<T>().expect("new live slot").state)
    }

    fn live_mut<T: LiveState>(&mut self) -> Option<&mut LiveBuffer<T>> {
        let StateStorage::Live(live) = Arc::get_mut(&mut self.0)? else {
            return None;
        };
        (live.as_mut() as &mut dyn Any).downcast_mut()
    }

    #[cfg(test)]
    pub(super) fn is_released(&self) -> impl Fn() -> bool + use<> {
        let weak = Arc::downgrade(&self.0);
        move || weak.upgrade().is_none()
    }
}

impl From<Vec<f64>> for StateBuffer {
    fn from(words: Vec<f64>) -> Self {
        Self(Arc::new(StateStorage::Words(words)))
    }
}

impl Deref for StateBuffer {
    type Target = [f64];

    fn deref(&self) -> &[f64] {
        match self.0.as_ref() {
            StateStorage::Words(words) => words.as_slice(),
            StateStorage::Live(live) => live.words(),
        }
    }
}

#[derive(Clone)]
pub struct StateWords {
    words: Arc<Vec<f64>>,
    range: Range<usize>,
}

impl StateWords {
    /// Publish a checked range of shared words. Oversized external arenas are
    /// bounded here; native passes use the chunk arena directly. Invalid ranges
    /// are rejected before a value can be constructed through this safe API.
    pub fn from_shared(words: Arc<Vec<f64>>, range: Range<usize>) -> Option<Self> {
        if range.start > range.end || range.end > words.len() { return None; }
        // External shared arenas enter the same bounded ownership model at
        // publication. The native builder writes directly into these chunks.
        if words.capacity() > StateWordArena::WORDS.max(range.len()) {
            return Some(words[range].to_vec().into());
        }
        Some(Self { words, range })
    }

}

impl From<Arc<Vec<f64>>> for StateWords {
    fn from(words: Arc<Vec<f64>>) -> Self {
        let end = words.len();
        Self::from_shared(words, 0..end).expect("whole state")
    }
}

impl From<Vec<f64>> for StateWords {
    fn from(words: Vec<f64>) -> Self {
        Self::from(Arc::new(words))
    }
}

impl Deref for StateWords {
    type Target = [f64];
    fn deref(&self) -> &[f64] {
        &self.words[self.range.clone()]
    }
}

impl fmt::Debug for StateWords {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.deref().fmt(f)
    }
}

impl PartialEq for StateWords {
    fn eq(&self, other: &Self) -> bool {
        self.deref() == other.deref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Activity(f64, Arc<std::sync::atomic::AtomicUsize>);

    impl LiveState for Activity {
        type Snapshot = [f64; 1];

        fn snapshot(&self) -> Self::Snapshot {
            self.1.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            [self.0]
        }
    }

    #[test]
    fn live_slots_freeze_on_read_and_reuse_only_unique_storage() {
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

        let encodes = Arc::new(AtomicUsize::new(0));
        let activity = |value| Activity(value, Arc::clone(&encodes));
        let mut slot = Some(StateBuffer::from(vec![5.0]));
        let stage = StateBuffer::stage_live(&mut slot, activity(1.0)).unwrap();
        let address = stage as *mut Activity;
        stage.0 = 2.0;
        assert_eq!(encodes.load(Relaxed), 0);
        assert_eq!(slot.as_ref().unwrap().live::<Activity>().unwrap().0, 2.0);
        let frozen = slot.as_ref().unwrap().clone();
        assert_eq!(format!("{frozen:?}"), "StateBuffer(live continuation state)");
        assert_eq!(format!("{:?}", StateBuffer::from(vec![5.0])), "StateBuffer([5.0])");
        assert_eq!(encodes.load(Relaxed), 0);
        assert_eq!(&*frozen, &[2.0]);
        assert_eq!(&*frozen, &[2.0]);
        assert_eq!(encodes.load(Relaxed), 1);

        let separate = StateBuffer::stage_live(&mut slot, activity(3.0)).unwrap();
        let separate = separate as *mut Activity;
        assert_ne!(address, separate);
        assert_eq!(&*frozen, &[2.0]);
        assert_eq!(encodes.load(Relaxed), 1);
        assert_eq!(slot.as_ref().unwrap()[0], 3.0);
        let reused = StateBuffer::stage_live(&mut slot, activity(4.0)).unwrap();
        assert_eq!(separate, reused as *mut Activity);
        assert_eq!(encodes.load(Relaxed), 2);
        assert_eq!(slot.as_ref().unwrap()[0], 4.0);
        assert_eq!(encodes.load(Relaxed), 3);
    }

    #[test]
    fn shared_words_preserve_ranges_values_and_lifetime() {
        let arena = Arc::new(vec![1.0, -0.0, f64::from_bits(0x7ff8000000000123), 4.0]);
        let selected = StateWords::from_shared(Arc::clone(&arena), 1..3).unwrap();
        assert_eq!(selected.as_ptr(), arena[1..].as_ptr());
        let clone = selected.clone();
        drop(arena);
        drop(selected);
        assert_eq!(clone[0].to_bits(), (-0.0f64).to_bits());
        assert_eq!(clone[1].to_bits(), 0x7ff8000000000123);
        let owned = StateWords::from(vec![2.0, 3.0]);
        assert_eq!(format!("{owned:?}"), "[2.0, 3.0]");
        assert_eq!(owned, StateWords::from(vec![2.0, 3.0]));
    }

    #[test]
    fn safe_shared_words_reject_invalid_ranges_and_allow_empty_ones() {
        let arena = Arc::new(vec![1.0, 2.0]);
        assert!(StateWords::from_shared(Arc::clone(&arena), 1..3).is_none());
        assert!(StateWords::from_shared(Arc::clone(&arena), Range { start: 2, end: 1 }).is_none());
        assert!(StateWords::from_shared(arena, 2..2).unwrap().is_empty());
    }
}

/// A publication pass's opaque word arena. Completed chunks are immutable after
/// `finish`; no state crosses a chunk boundary. A single wide state is its own chunk.
#[doc(hidden)]
pub struct StateWordArena {
    chunks: Vec<Vec<f64>>,
    ranges: Vec<(usize, Range<usize>)>,
    allocated_words: usize,
    max_states: usize,
    max_words: usize,
    workspace: Option<AdmittedWorkspace>,
}

impl Default for StateWordArena {
    fn default() -> Self {
        Self { chunks: Vec::new(), ranges: Vec::new(), allocated_words: 0, max_states: usize::MAX, max_words: usize::MAX, workspace: None }
    }
}

impl StateWordArena {
    pub(super) const WORDS: usize = 4096;

    /// Reserve the range table and limit the total live word capacity.
    pub fn try_with_budget(states: usize, words: usize) -> crate::Result<Self> {
        Self::try_with_workspace(states, words, None)
    }

    /// Publish bounded chunks using the same workspace as the producing kernel.
    pub fn try_with_workspace(states: usize, words: usize, workspace: Option<AdmittedWorkspace>) -> crate::Result<Self> {
        let mut arena = Self { max_states: states, max_words: words, workspace, ..Self::default() };
        arena.ranges = arena.alloc(states)?;
        Ok(arena)
    }

    fn alloc<T>(&self, count: usize) -> crate::Result<Vec<T>> {
        match self.workspace {
            Some(workspace) => workspace.alloc_vec(count, self.allocated_bytes()),
            None => crate::reserve_rows(count, "checkpoint snapshots"),
        }
    }

    /// Total `f64` words currently held across all open and completed chunks.
    pub fn allocated_words(&self) -> usize {
        self.allocated_words
    }

    pub fn allocated_bytes(&self) -> u128 {
        self.allocated_words as u128 * 8
            + self.ranges.capacity() as u128 * size_of::<(usize, Range<usize>)>() as u128
            + self.chunks.capacity() as u128 * size_of::<Vec<f64>>() as u128
    }

    fn admit_words(&self, extra_words: usize) -> crate::Result<()> {
        let total = self.allocated_words.saturating_add(extra_words);
        let bytes = self.allocated_bytes().saturating_add(extra_words as u128 * 8);
        match self.workspace {
            Some(workspace) => workspace.check(total, bytes)?,
            None => crate::admit_bytes(total, bytes, "checkpoint snapshots")?,
        }
        if total > self.max_words {
            return Err(crate::VolasError::Memory(format!("cannot reserve {total} checkpoint words in a plan for {}", self.max_words)));
        }
        Ok(())
    }

    fn reserve_chunk_slot(&mut self) -> crate::Result<()> {
        if let Some(workspace) = self.workspace {
            let live = self.allocated_bytes() - self.chunks.capacity() as u128 * size_of::<Vec<f64>>() as u128;
            workspace.reserve(&mut self.chunks, 1, live)
        } else {
            crate::reserve_row_storage(self.chunks.len().saturating_add(1), "checkpoint snapshots", |_| self.chunks.try_reserve(1))
        }
    }

    /// Append one state into the open tail. `width` is admitted and reserved
    /// fallibly before writing; warm encodings may still grow fallibly.
    /// Returning `Ok(false)` or `Err(_)` publishes nothing and rolls back excess capacity.
    pub fn try_write(
        &mut self,
        width: usize,
        write: impl FnOnce(&mut Vec<f64>) -> crate::Result<bool>,
    ) -> crate::Result<bool> {
        if self.ranges.len() == self.max_states {
            return Err(crate::VolasError::Memory("checkpoint rows exceed the directive plan".into()));
        }
        if let Some(workspace) = self.workspace {
            let live = self.allocated_bytes() - self.ranges.capacity() as u128 * size_of::<(usize, Range<usize>)>() as u128;
            workspace.reserve(&mut self.ranges, 1, live)?;
        } else {
            crate::reserve_row_storage(self.ranges.len().saturating_add(1), "checkpoint snapshots", |_| self.ranges.try_reserve(1))?;
        }
        if self.chunks.last().is_none_or(|tail| !tail.is_empty() && tail.len().saturating_add(width) > Self::WORDS) {
            // Reserve whole frames, not padding that no complete state can use.
            // A wide state owns one chunk; ordinary chunks stay within WORDS.
            let slot_width = width.max(1);
            // Release padding in the preceding chunk when it would consume
            // words needed by a subsequent state.
            if self.max_words.saturating_sub(self.allocated_words) < slot_width {
                if let Some(tail) = self.chunks.last_mut() {
                    let old_cap = tail.capacity();
                    tail.shrink_to_fit();
                    self.allocated_words = self.allocated_words.saturating_sub(old_cap).saturating_add(tail.capacity());
                }
            }
            let available = self.max_words.saturating_sub(self.allocated_words);
            let capacity = slot_width.saturating_mul((Self::WORDS / slot_width).max(1))
                .min(available).max(slot_width);
            self.admit_words(capacity)?;
            self.reserve_chunk_slot()?;
            let chunk = self.alloc::<f64>(capacity)?;
            self.allocated_words = self.allocated_words.saturating_add(chunk.capacity());
            self.chunks.push(chunk);
        }
        let slot = self.chunks.len() - 1;
        let tail = &mut self.chunks[slot];
        let start = tail.len();
        let cap_before = tail.capacity();
        if start.saturating_add(width) > cap_before {
            let extra = start.saturating_add(width) - cap_before;
            self.admit_words(extra)?;
            let resident = self.allocated_bytes() - cap_before as u128 * 8;
            let tail = &mut self.chunks[slot];
            if let Some(workspace) = self.workspace {
                workspace.reserve(tail, width, resident)?;
            } else {
                crate::reserve_row_storage(start.saturating_add(width), "checkpoint snapshots", |_| {
                    tail.try_reserve_exact(width)
                })?;
            }
            let new_cap = tail.capacity();
            self.allocated_words = self.allocated_words.saturating_sub(cap_before).saturating_add(new_cap);
        }
        let tail = &mut self.chunks[slot];
        let cap_before_write = tail.capacity();
        let written = write(tail);
        self.allocated_words = self
            .allocated_words
            .saturating_sub(cap_before_write)
            .saturating_add(tail.capacity());
        match written {
            Ok(true) => {}
            other => {
                let cap = tail.capacity();
                tail.truncate(start);
                if cap > Self::WORDS {
                    tail.shrink_to_fit();
                    self.allocated_words = self
                        .allocated_words
                        .saturating_sub(cap)
                        .saturating_add(tail.capacity());
                }
                return other;
            }
        }
        if self.allocated_words > self.max_words {
            tail.truncate(start);
            let old_cap = tail.capacity();
            tail.shrink_to(cap_before_write);
            self.allocated_words = self.allocated_words.saturating_sub(old_cap).saturating_add(tail.capacity());
            return Err(crate::VolasError::Memory("checkpoint snapshots exceed the directive plan".into()));
        }
        let end = tail.len();
        if end > Self::WORDS || tail.capacity() > Self::WORDS {
            if let Err(error) = self.finish_growth(slot, start) {
                let tail = &mut self.chunks[slot];
                let old_cap = tail.capacity();
                tail.truncate(start);
                tail.shrink_to(cap_before_write);
                self.allocated_words = self.allocated_words.saturating_sub(old_cap).saturating_add(tail.capacity());
                return Err(error);
            }
        } else {
            self.ranges.push((slot, start..end));
        }
        Ok(true)
    }

    /// A wider warm frame can exceed its seed-width hint. Repair only the open
    /// chunk before publication; completed chunks and derived frames never copy.
    #[cold]
    #[inline(never)]
    fn finish_growth(&mut self, slot: usize, start: usize) -> crate::Result<()> {
        let end = self.chunks[slot].len();
        if start > 0 && end > Self::WORDS {
            let written = end - start;
            self.admit_words(written)?;
            self.reserve_chunk_slot()?;
            let mut words = self.alloc::<f64>(written)?;
            let tail = &mut self.chunks[slot];
            let old_cap = tail.capacity();
            words.extend_from_slice(&tail[start..]);
            tail.truncate(start);
            if tail.capacity() > Self::WORDS {
                tail.shrink_to_fit();
            }
            self.allocated_words = self
                .allocated_words
                .saturating_sub(old_cap)
                .saturating_add(tail.capacity())
                .saturating_add(words.capacity());
            let new_slot = self.chunks.len();
            self.chunks.push(words);
            self.ranges.push((new_slot, 0..written));
        } else {
            let tail = &mut self.chunks[slot];
            let old_cap = tail.capacity();
            tail.shrink_to_fit();
            self.allocated_words = self
                .allocated_words
                .saturating_sub(old_cap)
                .saturating_add(tail.capacity());
            self.ranges.push((slot, start..tail.len()));
        }
        Ok(())
    }

    /// States in publication order, before their chunks become shared.
    pub fn iter(&self) -> impl Iterator<Item = &[f64]> {
        self.ranges.iter().map(|(slot, range)| &self.chunks[*slot][range.clone()])
    }

    /// Seal the pass's chunks without copying any words.
    pub fn finish(self) -> crate::Result<Vec<StateWords>> {
        let mut chunks = self.alloc::<Arc<Vec<f64>>>(self.chunks.len())?;
        let mut out = match self.workspace {
            Some(workspace) => workspace.alloc_vec(self.ranges.len(),
                self.allocated_bytes() + chunks.capacity() as u128 * size_of::<Arc<Vec<f64>>>() as u128)?,
            None => crate::reserve_rows(self.ranges.len(), "checkpoint snapshots")?,
        };
        chunks.extend(self.chunks.into_iter().map(Arc::new));
        out.extend(self.ranges.into_iter().map(|(slot, range)| StateWords {
            words: Arc::clone(&chunks[slot]),
            range,
        }));
        Ok(out)
    }
}

#[cfg(test)]
mod arena_tests {
    use super::*;

    #[test]
    fn publication_chunks_share_words_and_release_unreachable_chunks() {
        let mut arena = StateWordArena::default();
        let bits = [(-0.0f64).to_bits(), 0x7ff8000000000123];
        let half = StateWordArena::WORDS / 2;
        for k in 0..5 {
            assert!(arena.try_write(half, |words| {
                words.extend((0..half).map(|i| f64::from_bits(bits[(i + k) % 2])));
                Ok(true)
            }).unwrap());
        }
        assert_eq!(arena.iter().count(), 5);
        assert!(arena.allocated_words() >= 5 * half);
        let states = arena.finish().unwrap();
        assert!(Arc::ptr_eq(&states[0].words, &states[1].words));
        assert!(!Arc::ptr_eq(&states[1].words, &states[2].words));
        let unreachable = Arc::downgrade(&states[0].words);
        let kept = states[2].clone();
        let pointer = kept.as_ptr();
        drop(states);
        assert!(unreachable.upgrade().is_none());
        assert_eq!(kept.as_ptr(), pointer);
        assert_eq!(kept[0].to_bits(), bits[0]);
        assert_eq!(kept[1].to_bits(), bits[1]);
    }

    #[test]
    fn wide_states_failed_publications_and_external_capacity_are_bounded() {
        assert!(StateWordArena::default().finish().unwrap().is_empty());
        let mut arena = StateWordArena::default();
        assert!(!arena.try_write(1, |words| { words.push(99.0); Ok(false) }).unwrap());
        assert!(arena.try_write(10_000, |words| { words.resize(words.len() + 10_000, 7.0); Ok(true) }).unwrap());
        assert!(arena.try_write(1, |words| { words.push(-0.0); Ok(true) }).unwrap());
        let states = arena.finish().unwrap();
        assert_eq!(states.len(), 2);
        assert_eq!(states[0].len(), 10_000);
        assert_eq!(states[1][0].to_bits(), (-0.0f64).to_bits());
        assert!(!Arc::ptr_eq(&states[0].words, &states[1].words));
        let mut excess = Vec::with_capacity(1_048_576);
        excess.extend([-0.0, f64::from_bits(0x7ff8000000000123)]);
        let excess = Arc::new(excess);
        let weak = Arc::downgrade(&excess);
        let state = StateWords::from(excess);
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
        assert!(arena.try_write(1500, |words| { words.resize(words.len() + 1500, 1.0); Ok(true) }).unwrap());
        assert!(arena.try_write(1500, |words| { words.resize(words.len() + 1500, 2.0); Ok(true) }).unwrap());
        assert!(arena.try_write(500, |words| { words.resize(words.len() + 500, 3.0); Ok(true) }).unwrap());
        let err = arena.try_write(1, |words| {
            words.reserve(100_000);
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
        assert!(arena.try_write(1, |words| { words.push(-0.0); Ok(true) }).unwrap());
        assert!(matches!(arena.try_write(1, |_| panic!("extra writer called")), Err(crate::VolasError::Memory(_))));
        let only = arena.finish().unwrap();
        assert_eq!(only.len(), 1);
        assert_eq!(only[0][0].to_bits(), (-0.0f64).to_bits());
    }

    #[test]
    fn arena_releases_chunk_padding_needed_by_a_wide_next_state() {
        let mut arena = StateWordArena::try_with_budget(2, 5000).unwrap();
        assert!(arena.try_write(1000, |words| { words.resize(1000, 1.0); Ok(true) }).unwrap());
        assert!(arena.try_write(3500, |words| { words.resize(3500, 2.0); Ok(true) }).unwrap());
        assert_eq!(arena.allocated_words(), 4500);
        let states = arena.finish().unwrap();
        assert_eq!(states.iter().map(|state| state.len()).collect::<Vec<_>>(), [1000, 3500]);
        assert!(states[0].iter().all(|&word| word == 1.0));
        assert!(states[1].iter().all(|&word| word == 2.0));
    }

    #[test]
    fn arena_rolls_back_a_writer_that_grows_past_its_budget() {
        let mut arena = StateWordArena::try_with_budget(2, 2).unwrap();
        assert!(arena.try_write(1, |words| { words.push(-0.0); Ok(true) }).unwrap());
        assert!(matches!(arena.try_write(1, |words| { words.resize(3, 1.0); Ok(true) }), Err(crate::VolasError::Memory(_))));
        assert!(arena.try_write(1, |words| { words.push(2.0); Ok(true) }).unwrap());
        let states = arena.finish().unwrap();
        assert_eq!(states.len(), 2);
        assert_eq!(states[0][0].to_bits(), (-0.0f64).to_bits());
        assert_eq!(states[1][0], 2.0);
    }

    #[test]
    fn arena_rolls_back_when_splitting_a_warm_chunk_would_exceed_its_budget() {
        let mut arena = StateWordArena::try_with_budget(2, 7000).unwrap();
        assert!(arena.try_write(1, |words| { words.push(-0.0); Ok(true) }).unwrap());
        assert!(matches!(arena.try_write(1, |words| {
            words.reserve_exact(StateWordArena::WORDS);
            words.resize(StateWordArena::WORDS + 1, 2.0);
            Ok(true)
        }), Err(crate::VolasError::Memory(_))));
        assert!(arena.try_write(1, |words| { words.push(3.0); Ok(true) }).unwrap());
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
        let workspace = admitted.workspace(slot);
        admitted.finish();

        let mut arena = StateWordArena::try_with_workspace(2, width + 1, Some(workspace)).unwrap();
        assert!(arena.try_write(width, |words| { words.resize(width, 7.0); Ok(true) }).unwrap());
        assert_eq!(arena.allocated_words(), width);
        assert!(arena.try_write(1, |words| { words.push(-0.0); Ok(true) }).unwrap());
        assert_eq!(arena.allocated_words(), width + 1);
        let states = arena.finish().unwrap();
        assert!(Arc::ptr_eq(&states[0].words, &states[1].words));
        assert_eq!(states[0].len(), width);
        assert!(states[0].iter().all(|&word| word == 7.0));
        assert_eq!(states[1][0].to_bits(), (-0.0_f64).to_bits());
    }

    #[test]
    fn growing_warm_frames_never_overfill_a_shared_chunk() {
        let mut arena = StateWordArena::default();
        let scale = StateWordArena::WORDS / 4096;
        let sizes = [2400 * scale, 1200 * scale, 1200 * scale, 6000 * scale, 3600 * scale, 1];
        for width in sizes {
            arena.try_write(1, |words| { words.resize(words.len() + width, -0.0); Ok(true) }).unwrap();
        }
        // A rejected oversized frame cannot leave excess capacity behind a
        // previous successful publication in the same tail.
        assert!(!arena.try_write(1, |words| { words.reserve(100_000); Ok(false) }).unwrap());
        let states = arena.finish().unwrap();
        for state in &states {
            assert!(state.words.len() <= StateWordArena::WORDS || state.range == (0..state.words.len()));
            assert!(state.words.capacity() <= StateWordArena::WORDS.max(state.len()));
            assert!(state.iter().all(|word| word.to_bits() == (-0.0f64).to_bits()));
        }
        assert!(Arc::ptr_eq(&states[0].words, &states[1].words));
        assert!(!Arc::ptr_eq(&states[1].words, &states[2].words));
        assert_eq!(states.iter().map(|s| s.len()).collect::<Vec<_>>(), sizes);
    }
}
