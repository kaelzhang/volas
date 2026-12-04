//! Immutable words whose encoding belongs entirely to the directive owner.
//! A batch may store many states in one allocation; core only owns their checked
//! ranges and shared lifetime, never the meaning of any word.

use std::fmt;
use std::ops::{Deref, Range};
use std::sync::Arc;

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
#[derive(Default)]
pub struct StateWordArena {
    chunks: Vec<Vec<f64>>,
    ranges: Vec<(usize, Range<usize>)>,
    allocated_words: usize,
}

impl StateWordArena {
    pub(super) const WORDS: usize = 4096;

    /// Pre-admit and reserve range metadata for `states` publications.
    pub fn try_with_capacity(states: usize) -> crate::Result<Self> {
        let ranges = crate::reserve_rows(states, "checkpoint snapshots")?;
        Ok(Self { chunks: Vec::new(), ranges, allocated_words: 0 })
    }

    /// Total `f64` words currently held across all open and completed chunks.
    pub fn allocated_words(&self) -> usize {
        self.allocated_words
    }

    fn admit_words(&self, extra_words: usize) -> crate::Result<()> {
        let total = self.allocated_words.saturating_add(extra_words);
        let bytes = (total as u128)
            .saturating_mul(std::mem::size_of::<f64>() as u128)
            .saturating_add(
                (self.ranges.capacity() as u128)
                    .saturating_mul(std::mem::size_of::<(usize, Range<usize>)>() as u128),
            );
        crate::admit_bytes(total, bytes, "checkpoint snapshots")
    }

    /// Append one state into the open tail. `width` is admitted and reserved
    /// fallibly before writing; warm encodings may still grow fallibly.
    /// Returning `Ok(false)` or `Err(_)` publishes nothing and rolls back excess capacity.
    pub fn write(
        &mut self,
        width: usize,
        write: impl FnOnce(&mut Vec<f64>) -> crate::Result<bool>,
    ) -> crate::Result<bool> {
        crate::reserve_row_storage(self.ranges.len().saturating_add(1), "checkpoint snapshots", |_| self.ranges.try_reserve(1))?;
        if self.chunks.last().is_none_or(|tail| !tail.is_empty() && tail.len().saturating_add(width) > Self::WORDS) {
            // Reserve whole frames, not padding that no complete state can use.
            // A wide state owns one chunk; ordinary chunks stay within WORDS.
            let slot_width = width.max(1);
            let capacity = slot_width.saturating_mul((Self::WORDS / slot_width).max(1));
            self.admit_words(capacity)?;
            crate::reserve_row_storage(self.chunks.len().saturating_add(1), "checkpoint snapshots", |_| self.chunks.try_reserve(1))?;
            let chunk = crate::reserve_rows::<f64>(capacity, "checkpoint snapshots")?;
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
            let tail = &mut self.chunks[slot];
            crate::reserve_row_storage(start.saturating_add(width), "checkpoint snapshots", |_| {
                tail.try_reserve(width)
            })?;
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
        let end = tail.len();
        if end > Self::WORDS || tail.capacity() > Self::WORDS {
            self.finish_growth(slot, start)?;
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
            crate::reserve_row_storage(self.chunks.len().saturating_add(1), "checkpoint snapshots", |_| self.chunks.try_reserve(1))?;
            let mut words = crate::reserve_rows::<f64>(written, "checkpoint snapshots")?;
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
        let mut chunks = crate::reserve_rows::<Arc<Vec<f64>>>(self.chunks.len(), "checkpoint snapshots")?;
        chunks.extend(self.chunks.into_iter().map(Arc::new));
        let mut out = crate::reserve_rows::<StateWords>(self.ranges.len(), "checkpoint snapshots")?;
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
            assert!(arena.write(half, |words| {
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
        assert!(!arena.write(1, |words| { words.push(99.0); Ok(false) }).unwrap());
        assert!(arena.write(10_000, |words| { words.resize(words.len() + 10_000, 7.0); Ok(true) }).unwrap());
        assert!(arena.write(1, |words| { words.push(-0.0); Ok(true) }).unwrap());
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
            StateWordArena::try_with_capacity(usize::MAX),
            Err(crate::VolasError::Memory(_))
        ));
        let mut arena = StateWordArena::try_with_capacity(4).unwrap();
        assert!(matches!(
            arena.write(over_words, |_| Ok(true)),
            Err(crate::VolasError::Memory(msg)) if msg.contains("physical memory")
        ));
        // Reserve-in-place growth on an existing tail and rollback on writer Err(_).
        assert!(arena.write(1500, |words| { words.resize(words.len() + 1500, 1.0); Ok(true) }).unwrap());
        assert!(arena.write(1500, |words| { words.resize(words.len() + 1500, 2.0); Ok(true) }).unwrap());
        assert!(arena.write(500, |words| { words.resize(words.len() + 500, 3.0); Ok(true) }).unwrap());
        let err = arena.write(1, |words| {
            words.reserve(100_000);
            Err(crate::VolasError::Memory("synthetic limit".into()))
        });
        assert!(matches!(err, Err(crate::VolasError::Memory(msg)) if msg == "synthetic limit"));
        let states = arena.finish().unwrap();
        assert_eq!(states.iter().map(|s| s.len()).collect::<Vec<_>>(), vec![1500, 1500, 500]);
    }
}

#[cfg(test)]
mod growing_tests {
    use super::*;

    #[test]
    fn growing_warm_frames_never_overfill_a_shared_chunk() {
        let mut arena = StateWordArena::default();
        let scale = StateWordArena::WORDS / 4096;
        let sizes = [2400 * scale, 1200 * scale, 1200 * scale, 6000 * scale, 3600 * scale, 1];
        for width in sizes {
            arena.write(1, |words| { words.resize(words.len() + width, -0.0); Ok(true) }).unwrap();
        }
        // A rejected oversized frame cannot leave excess capacity behind a
        // previous successful publication in the same tail.
        assert!(!arena.write(1, |words| { words.reserve(100_000); Ok(false) }).unwrap());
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
