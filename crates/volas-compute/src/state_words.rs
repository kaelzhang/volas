//! Immutable state words and arena ranges. The directive owns their encoding.

use std::fmt;
use std::ops::{Deref, Range};

use volas_core::materialization::{
    state::{share_bytes, StateCharge, StateReservation, StateShare}, AdmittedWorkspace, BufferKind,
    Lifetime, MaterializationPlan, MemoryBudget, SharingMode, StateWorkspace,
};
use volas_core::{Result, VolasError, materialization::capacity_overflow};

/// An immutable range of a physically shared state word block.
#[derive(Clone)]
pub struct StateWords {
    block: StateShare<Vec<f64>>,
    // Arena fragments fit in an arena page. A block larger than this index
    // width is only shared as a whole, marked by a maximal end.
    range: Range<u32>,
}

impl StateWords {
    /// Allocation layout of an owned word block, separate from its payload.
    #[doc(hidden)]
    pub const OWNED_HEADER_BYTES: u128 = share_bytes::<Vec<f64>>() as u128;
    /// Layout of the first state block on a fresh ledger.
    #[doc(hidden)]
    pub const COLD_HEADER_BYTES: u128 = StateShare::<Vec<f64>>::cold_allocation_layout().size() as u128;

    #[doc(hidden)]
    pub fn identity(&self) -> usize {
        self.block.identity()
    }

    #[doc(hidden)]
    pub fn charged_state_bytes(&self, budget: &MemoryBudget) -> u128 {
        budget.state_bytes(&self.block)
    }

    #[doc(hidden)]
    pub fn settle_state_credit(&mut self, reservation: &mut volas_core::materialization::MemoryReservation) {
        reservation.settle_state_credit(&mut self.block);
    }

    /// Preserve the other owner's credit when this range enters a holder.
    /// `resident` accounts for the source storage still outside the budget.
    #[doc(hidden)]
    pub fn own_shared_credit_in(&mut self, resident: u128, budget: &mut MemoryBudget) -> Result<()> {
        if self.block.has_shared_budget_credit() {
            let len = self.len();
            let bytes = Self::OWNED_HEADER_BYTES + len as u128 * 8;
            let mut workspace = StateWorkspace::admit("checkpoint snapshots", resident, bytes, budget)?;
            let mut reservation = workspace.claim(len, bytes)?;
            let mut words = reservation.alloc_vec(len)?;
            words.extend_from_slice(self);
            *self = Self::owned(reservation.share(words)?, 0..len);
        }
        Ok(())
    }

    pub fn allocated_bytes(&self) -> u128 {
        self.block.allocated_header_bytes() as u128
            + self.block.get().capacity() as u128 * size_of::<f64>() as u128
    }

    fn new(block: StateShare<Vec<f64>>, range: Range<usize>) -> Self {
        debug_assert!(range.end < u32::MAX as usize || range == (0..block.get().len()));
        Self {
            block,
            range: range.start as u32..u32::try_from(range.end).unwrap_or(u32::MAX),
        }
    }

    fn word_range(&self) -> Range<usize> {
        let end = if self.range.end == u32::MAX { self.block.get().len() } else { self.range.end as usize };
        self.range.start as usize..end
    }

    /// Admit an owned word vector under `budget`. Vectors with large excess
    /// capacity are copied into a right-sized admitted block.
    pub fn from_vec_in(words: Vec<f64>, budget: &mut MemoryBudget) -> Result<Self> {
        let len = words.len();
        if words.capacity() > StateWordArena::WORDS.max(len) {
            // Move the payload only into an admitted block of its used size.
            let bytes = len as u128 * 8 + Self::OWNED_HEADER_BYTES;
            let mut workspace = StateWorkspace::admit(
                "checkpoint snapshots", words.capacity() as u128 * 8, bytes, budget,
            )?;
            let mut reservation = workspace.claim(len, bytes)?;
            let mut copy = reservation.alloc_vec(len)?;
            copy.extend_from_slice(&words);
            return Ok(Self::owned(reservation.share(copy)?, 0..len));
        }
        let state = budget.adopt_state_vec("checkpoint snapshots", words)?;
        Ok(Self::owned(state, 0..len))
    }

    fn owned(words: StateShare<Vec<f64>>, range: Range<usize>) -> Self {
        Self::new(words, range)
    }

    /// Copy two checkpoint endpoints with the caller's uncovered live storage.
    #[doc(hidden)]
    pub fn copy_pair(
        after: &Self, before: Option<&Self>, resident: u128, budget: &mut MemoryBudget,
    ) -> Result<(Vec<f64>, Option<Vec<f64>>)> {
        const ROLE: &str = "checkpoint replay words";
        let mut plan = MaterializationPlan::new(ROLE, 1);
        let mut plan_copy = |source: &Self| {
            plan.push(
                BufferKind::RawWords { count: source.len(), elem_bytes: std::mem::size_of::<f64>() },
                SharingMode::Owned,
                Lifetime::Persistent,
            )
        };
        let after_slot = plan_copy(after);
        let before_slot = before.map(&mut plan_copy);
        let mut scope = budget.scope();
        scope.charge_persistent(1, resident, ROLE)?;
        let mut admitted = plan.admit(&mut scope)?;
        let mut copy = |source: &Self, slot| -> Result<Vec<f64>> {
            let mut words = admitted.alloc_vec(slot, source.len())?;
            words.extend_from_slice(source);
            Ok(words)
        };
        let after = copy(after, after_slot)?;
        let before = before.zip(before_slot).map(|(source, slot)| copy(source, slot)).transpose()?;
        admitted.finish();
        scope.commit();
        Ok((after, before))
    }
}

impl Deref for StateWords {
    type Target = [f64];

    fn deref(&self) -> &[f64] {
        &self.block.get()[self.word_range()]
    }
}

impl fmt::Debug for StateWords {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { self.deref().fmt(f) }
}

impl PartialEq for StateWords {
    fn eq(&self, other: &Self) -> bool { self.deref() == other.deref() }
}

pub(crate) fn validate_checkpoint_layout<T>(capacity: usize) -> Result<()> {
    std::alloc::Layout::array::<T>(capacity)
        .map(|_| ())
        .map_err(|_| capacity_overflow("checkpoint storage"))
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
        validate_checkpoint_layout::<f64>(width)?;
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
        VolasError::Value("checkpoint words exceed their admitted range".into())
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

    pub(crate) fn fixed_slice(&mut self) -> &mut [f64] {
        self.target.resize(self.start + self.limit, 0.0);
        &mut self.target[self.start..]
    }

    pub(crate) fn write(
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
}

/// An admitted publication pass. Ranges share their completed chunks, and an
/// encoding receives only the part it can publish. A wide state owns its chunk.
#[doc(hidden)]
pub struct StateWordArena {
    chunks: Vec<StateShare<Vec<f64>>>,
    ranges: Vec<(usize, Range<usize>)>,
    allocated_words: usize,
    max_words: usize,
    uniform_width: Option<usize>,
    workspace: StateWorkspace,
    _metadata_charge: StateCharge,
}

impl StateWordArena {
    #[doc(hidden)]
    pub const WORDS: usize = 4096;
    const CHUNK_HEADER: u128 = StateWords::OWNED_HEADER_BYTES;

    /// Maximum metadata at the point of publishing the arena's immutable directory.
    #[doc(hidden)]
    pub fn metadata_bytes(states: usize) -> u128 {
        states as u128 * (Self::CHUNK_HEADER
            + std::mem::size_of::<StateShare<Vec<f64>>>() as u128
            + std::mem::size_of::<(usize, Range<usize>)>() as u128
            + std::mem::size_of::<StateWords>() as u128)
    }

    fn directory_bytes(states: usize, chunks: usize) -> u128 {
        chunks as u128 * size_of::<StateShare<Vec<f64>>>() as u128
            + states as u128 * size_of::<(usize, Range<usize>)>() as u128
    }

    fn uniform_chunks(states: usize, width: usize) -> usize {
        states.div_ceil((Self::WORDS / width.max(1)).max(1))
    }

    /// Open and retained arena bytes for a pass with uniform, fixed-width publications.
    #[doc(hidden)]
    pub fn uniform_bytes(states: usize, width: usize) -> (u128, u128) {
        let chunks = Self::uniform_chunks(states, width);
        let retained = (states as u128 * width as u128).saturating_mul(8)
            .saturating_add(chunks as u128 * Self::CHUNK_HEADER);
        (Self::directory_bytes(states, chunks).saturating_add(retained), retained)
    }

    /// Start a publication in the producing kernel's admitted workspace.
    pub fn try_with_workspace(states: usize, words: usize, workspace: AdmittedWorkspace) -> Result<Self> {
        Self::validate_directory(states, states)?;
        let bytes = Self::metadata_bytes(states).saturating_add(words as u128 * 8);
        workspace.check(states, bytes)?;
        let workspace = StateWorkspace::within("checkpoint snapshots", &workspace)?;
        Self::new(states, words, states, None, workspace)
    }

    /// Start the arena for a pass whose checkpoint width is fixed.
    #[doc(hidden)]
    pub fn try_with_uniform_workspace(states: usize, width: usize, workspace: AdmittedWorkspace) -> Result<Self> {
        let words = states.checked_mul(width).ok_or_else(|| capacity_overflow("checkpoint words"))?;
        let chunks = Self::uniform_chunks(states, width);
        Self::validate_directory(states, chunks)?;
        validate_checkpoint_layout::<f64>(width)?;
        workspace.check(states, Self::uniform_bytes(states, width).0)?;
        let workspace = StateWorkspace::within("checkpoint snapshots", &workspace)?;
        Self::new(states, words, chunks, Some(width), workspace)
    }

    fn validate_directory(states: usize, chunks: usize) -> Result<()> {
        validate_checkpoint_layout::<(usize, Range<usize>)>(states)?;
        validate_checkpoint_layout::<StateShare<Vec<f64>>>(chunks)
    }

    fn new(states: usize, words: usize, chunks: usize, uniform_width: Option<usize>, mut workspace: StateWorkspace) -> Result<Self> {
        let mut reservation = workspace.claim(states, Self::directory_bytes(states, chunks))?;
        let ranges = reservation.alloc_vec(states)?;
        let chunks = reservation.alloc_vec(chunks)?;
        let charge = reservation.charge();
        drop(reservation);
        Ok(Self { ranges, chunks, allocated_words: 0, max_words: words, uniform_width, workspace, _metadata_charge: charge })
    }

    /// Existing arena bytes that the destination workspace has not already funded.
    #[doc(hidden)]
    pub fn uncovered_bytes(&self, workspace: &AdmittedWorkspace) -> u128 {
        if self.workspace.shares_capacity(workspace) { 0 } else { self.allocated_bytes() }
    }

    /// Total physical word capacity across the arena's chunks.
    pub fn allocated_words(&self) -> usize { self.allocated_words }

    pub fn retained_bytes(&self) -> u128 {
        self.allocated_words as u128 * 8 + self.chunks.len() as u128 * Self::CHUNK_HEADER
    }

    pub fn allocated_bytes(&self) -> u128 {
        self.retained_bytes()
            + self.chunks.capacity() as u128 * std::mem::size_of::<StateShare<Vec<f64>>>() as u128
            + self.ranges.capacity() as u128 * std::mem::size_of::<(usize, Range<usize>)>() as u128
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
        validate_checkpoint_layout::<f64>(width)?;
        if self.uniform_width.is_some_and(|maximum| width > maximum) {
            return Err(VolasError::Value("checkpoint width exceeds the uniform plan".into()));
        }
        if self.ranges.len() == self.ranges.capacity() {
            return Err(VolasError::Value("checkpoint rows exceed the directive plan".into()));
        }
        let tail = self.chunks.last().map(StateShare::get);
        let start = tail.map_or(0, Vec::len);
        let capacity = tail.map_or(0, Vec::capacity);
        let end = start.checked_add(width).ok_or_else(|| capacity_overflow("checkpoint words"))?;
        let append = tail.is_some() && (start == 0 || end <= Self::WORDS);
        if append && end <= capacity {
            let slot = self.chunks.len() - 1;
            let tail = self.chunks[slot].get_mut().expect("open arena chunk");
            if let Some(end) = StateWordWriter::write(tail, width, write)? {
                self.ranges.push((slot, start..end));
                return Ok(true);
            }
            return Ok(false);
        }

        let available = self.max_words - self.allocated_words;
        let needed = if append { end.saturating_sub(capacity) } else { width };
        let trim = !append && capacity > start;
        if !append && self.chunks.len() == self.chunks.capacity() {
            return Err(VolasError::Value("checkpoint chunks exceed the directive plan".into()));
        }
        let available = if trim { available + capacity - start } else { available };
        if needed > available {
            return Err(VolasError::Value(format!(
                "cannot reserve {width} checkpoint words in a plan for {}", self.max_words,
            )));
        }
        let next_capacity = if append {
            end
        } else {
            let slot_width = width.max(1);
            slot_width.saturating_mul((Self::WORDS / slot_width).max(1)).min(available)
        };
        validate_checkpoint_layout::<f64>(next_capacity)?;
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
        let Some(end) = StateWordWriter::write(next.get_mut().expect("new arena chunk"), width, write)? else {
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

    /// States in publication order, while the arena is still open.
    pub fn iter(&self) -> impl Iterator<Item = &[f64]> {
        self.ranges.iter().map(|(slot, range)| &self.chunks[*slot].get()[range.clone()])
    }

    /// Seal the pass's chunks without copying any words.
    pub fn finish(mut self) -> Result<Vec<StateWords>> {
        let count = self.ranges.len();
        let mut reservation = self.workspace.claim(count, count as u128 * std::mem::size_of::<StateWords>() as u128)?;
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

pub(crate) fn zero(words: &[f64]) -> bool {
    words.iter().all(|word| word.to_bits() == 0)
}

pub(crate) fn write_integer(value: usize, words: &mut [f64]) {
    let value = value as u64;
    words.copy_from_slice(&[f64::from(value as u32), f64::from((value >> 32) as u32)]);
}

pub(crate) fn read_u32(word: f64) -> Option<u32> {
    volas_numeric::state_words::decode_unsigned(word).and_then(|value| u32::try_from(value).ok())
}

pub(crate) fn read_integer(words: &[f64]) -> Option<usize> {
    let lo = u64::from(read_u32(words[0])?);
    let hi = u64::from(read_u32(words[1])?);
    usize::try_from(lo | hi << 32).ok()
}

pub(crate) fn write_optional_row(row: Option<usize>, words: &mut [f64]) {
    words[0] = if row.is_some() { 1.0 } else { 0.0 };
    write_integer(row.unwrap_or(0), &mut words[1..]);
}

pub(crate) fn read_optional_row(words: &[f64]) -> Option<Option<usize>> {
    let row = read_integer(&words[1..])?;
    match read_u32(words[0])? {
        0 if row == 0 => Some(None),
        1 => Some(Some(row)),
        _ => None,
    }
}

/// A fixed-width, indexable view over the sole checkpoint representation.
#[derive(Clone, Copy)]
pub(crate) struct Words<'a> {
    pub(crate) at: &'a dyn Fn(usize) -> f64,
    pub(crate) start: usize,
    pub(crate) len: usize,
}

impl Words<'_> {
    pub(crate) fn get(self, at: usize) -> f64 {
        (self.at)(self.start + at)
    }

    pub(crate) fn sub(self, start: usize, len: usize) -> Self {
        debug_assert!(start <= self.len && len <= self.len - start);
        Self {
            start: self.start + start,
            len,
            ..self
        }
    }

    pub(crate) fn array<const N: usize>(self, start: usize) -> [f64; N] {
        std::array::from_fn(|i| self.get(start + i))
    }

    pub(crate) fn is_zero(self) -> bool {
        (0..self.len).all(|i| self.get(i).to_bits() == 0)
    }

    pub(crate) fn copy(self, out: &mut [f64]) {
        for (i, word) in out.iter_mut().enumerate() {
            *word = self.get(i);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn owned_words_preserve_values_and_respect_budget() {
        let mut budget = MemoryBudget::host_default();
        let owned = StateWords::from_vec_in(
            vec![-0.0, f64::from_bits(0x7ff8000000000123)],
            &mut budget,
        ).unwrap();
        let clone = owned.clone();
        drop(owned);
        assert_eq!(clone[0].to_bits(), (-0.0f64).to_bits());
        assert_eq!(clone[1].to_bits(), 0x7ff8000000000123);
        let pair = StateWords::from_vec_in(vec![2.0, 3.0], &mut budget).unwrap();
        assert_eq!(format!("{pair:?}"), "[2.0, 3.0]");
        assert_eq!(pair, StateWords::from_vec_in(vec![2.0, 3.0], &mut budget).unwrap());
        let mut tiny = MemoryBudget::with_cap(Some(1));
        assert!(matches!(
            StateWords::from_vec_in(vec![1.0, 2.0], &mut tiny),
            Err(VolasError::Memory(_))
        ));
    }
}

#[cfg(test)]
mod arena_tests {
    use super::*;

    impl StateWordArena {
        pub(super) fn try_with_budget(states: usize, words: usize) -> Result<Self> {
            let mut budget = MemoryBudget::host_default();
            Self::validate_directory(states, states)?;
        let bytes = Self::metadata_bytes(states).saturating_add(words as u128 * 8);
            if Self::metadata_bytes(states) > budget.limit() {
                budget.check_transient(states, bytes, "checkpoint snapshots")?;
            }
            let available = bytes.saturating_add(Self::WORDS as u128 * 8).min(budget.limit());
            let workspace = StateWorkspace::admit("checkpoint snapshots", 0, available, &mut budget)?;
            Self::new(states, words, states, None, workspace)
        }
    }

    #[test]
    fn uniform_arena_checks_each_record_before_encoding() {
        let mut budget = MemoryBudget::with_cap(Some(1 << 12));
        let mut plan = volas_core::MaterializationPlan::new("uniform records", 2);
        let publication = (2 * size_of::<StateWords>()) as u128;
        let slot = plan.push_workspace(0, StateWordArena::uniform_bytes(2, 2).0 + publication);
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope).unwrap();
        let workspace = admitted.workspace(slot).unwrap();
        admitted.finish();
        let mut arena = StateWordArena::try_with_uniform_workspace(2, 2, workspace).unwrap();
        let before = arena.allocated_bytes();
        assert!(matches!(arena.try_write(3, |_| panic!("a wide record reached its encoder")), Err(VolasError::Value(_))));
        assert_eq!(arena.allocated_bytes(), before);
        assert_eq!(arena.iter().count(), 0);
        assert!(arena.try_write(2, |writer| { writer.push(5.0)?; Ok(true) }).unwrap());
        assert!(arena.try_write(2, |writer| { writer.extend([6.0, 7.0])?; Ok(true) }).unwrap());
        let states = arena.finish().unwrap();
        assert_eq!(&*states[0], &[5.0]);
        assert_eq!(&*states[1], &[6.0, 7.0]);
    }

    #[cfg(volas_test_work)]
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
        assert!(std::ptr::eq(states[0].block.get(), states[1].block.get()));
        assert!(!std::ptr::eq(states[1].block.get(), states[2].block.get()));
        let unreachable = states[0].block.is_released();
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
        assert!(!std::ptr::eq(states[0].block.get(), states[1].block.get()));
        let mut excess = Vec::with_capacity(1_048_576);
        excess.extend([-0.0, f64::from_bits(0x7ff8000000000123)]);
        let original = excess.as_ptr();
        let mut budget = MemoryBudget::host_default();
        let state = StateWords::from_vec_in(excess, &mut budget).unwrap();
        assert_ne!(state.as_ptr(), original);
        assert_eq!(state[0].to_bits(), (-0.0f64).to_bits());
        assert_eq!(state[1].to_bits(), 0x7ff8000000000123);
    }

    #[test]
    fn arena_rejects_over_host_reservations_and_propagates_writer_errors() {
        let over_words = usize::try_from(volas_core::host_memory() / 8).unwrap() + 1;
        assert!(matches!(
            StateWordArena::try_with_budget(usize::MAX, 0),
            Err(VolasError::Overflow(_))
        ));
        let mut arena = StateWordArena::try_with_budget(4, usize::MAX).unwrap();
        assert!(matches!(
            arena.try_write(over_words, |_| Ok(true)),
            Err(VolasError::Memory(msg)) if msg.contains("physical memory")
        ));
        // Reserve-in-place growth on an existing tail and rollback on writer Err(_).
        assert!(arena.try_write(1500, |words| { words.resize(words.len() + 1500, 1.0)?; Ok(true) }).unwrap());
        assert!(arena.try_write(1500, |words| { words.resize(words.len() + 1500, 2.0)?; Ok(true) }).unwrap());
        assert!(arena.try_write(500, |words| { words.resize(words.len() + 500, 3.0)?; Ok(true) }).unwrap());
        let err = arena.try_write(1, |words| {
            assert!(words.resize(100_000, 0.0).is_err());
            Err(VolasError::Memory("synthetic limit".into()))
        });
        assert!(matches!(err, Err(VolasError::Memory(msg)) if msg == "synthetic limit"));
        let states = arena.finish().unwrap();
        assert_eq!(states.iter().map(|s| s.len()).collect::<Vec<_>>(), vec![1500, 1500, 500]);
    }

    #[test]
    fn arena_enforces_the_admitted_word_and_row_limits_before_publication() {
        let mut arena = StateWordArena::try_with_budget(1, 1).unwrap();
        assert!(matches!(arena.try_write(2, |_| panic!("over-wide writer called")), Err(VolasError::Value(_))));
        assert!(arena.try_write(1, |words| { words.push(-0.0)?; Ok(true) }).unwrap());
        assert!(matches!(arena.try_write(1, |_| panic!("extra writer called")), Err(VolasError::Value(_))));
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
        assert!(matches!(arena.try_write(1, |words| { words.resize(3, 1.0)?; Ok(true) }), Err(VolasError::Value(_))));
        assert!(arena.try_write(1, |words| { words.push(2.0)?; Ok(true) }).unwrap());
        let states = arena.finish().unwrap();
        assert_eq!(states.len(), 2);
        assert_eq!(states[0][0].to_bits(), (-0.0f64).to_bits());
        assert_eq!(states[1][0], 2.0);
    }

    #[test]
    fn arena_rolls_back_when_splitting_a_warm_chunk_would_exceed_its_budget() {
        let mut budget = MemoryBudget::host_default();
        let mut plan = MaterializationPlan::new("checkpoint workspace", 2);
        let slot = plan.push_workspace(0, 7000 * 8 + StateWordArena::metadata_bytes(2));
        let mut _s = budget.scope();
        let mut admitted = plan.admit(&mut _s).unwrap();
        let workspace = admitted.workspace(slot).unwrap();
        admitted.finish(); _s.commit();
        let mut arena = StateWordArena::try_with_workspace(2, 7000, workspace).unwrap();
        assert!(arena.try_write(1, |words| { words.push(-0.0)?; Ok(true) }).unwrap());
        assert!(matches!(arena.try_write(1, |words| {
            assert!(words.is_empty());
            words.resize(StateWordArena::WORDS + 1, 2.0)?;
            panic!("the writer exceeded its admitted slice"); // LCOV_EXCL_LINE
        }), Err(VolasError::Value(_))));
        assert!(matches!(arena.try_write(StateWordArena::WORDS + 1, |_| {
            panic!("the writer ran without an admitted split"); // LCOV_EXCL_LINE
        }), Err(VolasError::Memory(_))));
        let mut empty = Vec::new();
        assert!(matches!(StateWordWriter::new(&mut empty, 1), Err(VolasError::Value(_))));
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
        let width = StateWordArena::WORDS / 2 + 1;
        let bytes = (StateWordArena::WORDS * 16) as u64;
        let mut plan = MaterializationPlan::new("state word arena", 2);
        let slot = plan.push_workspace(0, u128::from(bytes));
        let mut budget = MemoryBudget::with_cap(Some(bytes));
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope).unwrap();
        let workspace = admitted.workspace(slot).unwrap();
        admitted.finish();
        scope.commit();

        let mut arena = StateWordArena::try_with_workspace(2, width + 1, workspace).unwrap();
        assert!(arena.try_write(width, |words| { words.resize(width, 7.0)?; Ok(true) }).unwrap());
        assert_eq!(arena.allocated_words(), width);
        assert!(arena.try_write(1, |words| { words.push(-0.0)?; Ok(true) }).unwrap());
        assert_eq!(arena.allocated_words(), width + 1);
        let states = arena.finish().unwrap();
        assert!(std::ptr::eq(states[0].block.get().as_ptr(), states[1].block.get().as_ptr()));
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
            assert!(state.block.get().len() <= StateWordArena::WORDS || state.word_range() == (0..state.block.get().len()));
            assert!(state.block.get().capacity() <= StateWordArena::WORDS.max(state.len()));
            assert!(state.iter().all(|word| word.to_bits() == (-0.0f64).to_bits()));
        }
        assert!(std::ptr::eq(states[0].block.get().as_ptr(), states[1].block.get().as_ptr()));
        assert!(!std::ptr::eq(states[1].block.get().as_ptr(), states[2].block.get().as_ptr()));
        assert_eq!(states.iter().map(|s| s.len()).collect::<Vec<_>>(), sizes);
    }
}
