//! Physical storage for a carried state, including its share and heap capacity.

use std::alloc::Layout;
use std::any::Any;
use std::fmt;

use crate::materialization::{
    state::{share_bytes, StateCharge, StateShare}, MemoryBudget, StateWorkspace,
};
use crate::{Result, VolasError};

/// A carried state, shared on frame slices.
///
/// A live session that keeps its last-row undo record also serves the state one
/// row earlier: [`previous`](Self::previous) projects the same allocation at that
/// row, so both endpoints of a cached column hold one physical session.
#[derive(Clone)]
pub struct StateBuffer(StateShare<StateStorage>, Row);

/// The row of a live session this handle describes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Row {
    Last,
    Previous,
}

enum StateStorage {
    Words(Vec<f64>),
    Live { buffer: Box<dyn ErasedState>, bytes: u128 },
}

/// A borrowed or explicitly materialized snapshot.
pub struct StateSnapshot<'a>(SnapshotWords<'a>);

enum SnapshotWords<'a> {
    Borrowed(&'a [f64]),
    Owned { words: Vec<f64>, _charge: StateCharge },
}

impl std::ops::Deref for StateSnapshot<'_> {
    type Target = [f64];

    fn deref(&self) -> &[f64] {
        match &self.0 {
            SnapshotWords::Borrowed(words) => words,
            SnapshotWords::Owned { words, .. } => words,
        }
    }
}

impl AsRef<[f64]> for StateSnapshot<'_> {
    fn as_ref(&self) -> &[f64] { self }
}

impl StateSnapshot<'_> {
    /// Transfer the result to a consumer that manages its own memory budget.
    pub fn into_owned(self) -> Vec<f64> {
        match self.0 {
            SnapshotWords::Borrowed(words) => words.to_vec(),
            SnapshotWords::Owned { words, .. } => words,
        }
    }
}

impl fmt::Debug for StateBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0.get() {
            StateStorage::Words(words) => f.debug_tuple("StateBuffer").field(words).finish(),
            StateStorage::Live { .. } => f.write_str("StateBuffer(live continuation state)"),
        }
    }
}

/// A fixed-size header for directive activity. Its owned heap storage is
/// provided by core and cannot grow through the slice given to the initializer.
#[doc(hidden)]
pub trait LiveState: Copy + Send + Sync + 'static {
    type Item: Copy + Default + Send + Sync;

    fn snapshot_len(&self) -> usize;
    fn write_snapshot(&self, storage: &[Self::Item], output: &mut [f64]);

    /// The same activity one row earlier, when it keeps that row's undo record.
    fn previous(&self) -> Option<Self> {
        None
    }

    /// The storage this activity keeps beside its header: none by default.
    fn storage_len(&self) -> usize {
        0
    }

    /// Fill a new copy's storage from the words of the state this activity was opened
    /// from, when that state is not a session of this type.
    fn seed_storage(&self, _words: &[f64], _storage: &mut [Self::Item]) {}
}

trait ErasedState: Any + Send + Sync {
    fn snapshot_len(&self) -> usize;
    fn write_snapshot(&self, row: Row, output: &mut [f64]);
    fn has_previous(&self) -> bool;
    fn commit_staged(&mut self) -> bool;
    fn discard_staged(&mut self);
}

/// A live activity: its header at the last row, the header a step decided for the next
/// row (committed only when the row is published), and its storage.
struct LiveBuffer<T: LiveState> {
    state: Option<T>,
    staged: Option<T>,
    storage: Vec<T::Item>,
}

fn vec_bytes<T>(values: &Vec<T>) -> u128 {
    values.capacity() as u128 * size_of::<T>() as u128
}

impl<T: LiveState> LiveBuffer<T> {
    fn at(&self, row: Row) -> Option<T> {
        let state = self.state?;
        match row {
            Row::Last => Some(state),
            Row::Previous => state.previous(),
        }
    }
}

impl<T: LiveState> ErasedState for LiveBuffer<T> {
    fn snapshot_len(&self) -> usize { self.state.expect("initialized state").snapshot_len() }
    fn write_snapshot(&self, row: Row, output: &mut [f64]) {
        // A previous-row handle exists only while the session keeps that record.
        self.at(row).expect("projected state").write_snapshot(&self.storage, output);
    }
    fn has_previous(&self) -> bool { self.state.is_some_and(|state| state.previous().is_some()) }
    fn commit_staged(&mut self) -> bool {
        let Some(next) = self.staged.take() else { return false };
        self.state = Some(next);
        true
    }
    fn discard_staged(&mut self) { self.staged = None; }
}

/// An exclusive live session open for one step: its activity at the row its handle
/// describes, its storage, and the slot the step stages the next row's activity in.
pub(crate) struct Staging<'a, T: LiveState> {
    pub(crate) session: T,
    pub(crate) storage: &'a mut [T::Item],
    pub(crate) staged: &'a mut Option<T>,
}

/// Frozen-format state words held live in three regions of one storage: the last
/// row's words, the words of the row before when the session keeps that record, and a
/// spare region. A step writes the next row's words into the spare region only, so a
/// step that declines leaves both rows as they were; once the row is published the
/// spare region holds the last row and the former last row is its record. They read as
/// words ([`StateBuffer::words`]) like frozen ones.
#[derive(Clone, Copy)]
pub(crate) struct WordSession {
    len: usize,
    current: u8,
    previous: Option<u8>,
}

impl WordSession {
    /// The regions of one session's storage.
    pub(crate) const REGIONS: usize = 3;

    /// A session holding `words` (in the first region of `storage`, three times their length).
    pub(crate) fn seed(words: &[f64], storage: &mut [f64]) -> Self {
        storage[..words.len()].copy_from_slice(words);
        Self { len: words.len(), current: 0, previous: None }
    }

    fn at(self, region: u8) -> usize {
        usize::from(region) * self.len
    }

    fn current(self, storage: &[f64]) -> &[f64] {
        &storage[self.at(self.current)..self.at(self.current) + self.len]
    }

    /// The region that is neither the last row nor its record.
    fn spare(self) -> u8 {
        (0..).find(|&region| region != self.current && Some(region) != self.previous).expect("three regions")
    }

    /// The last row's words and the spare region, which a step writes the next row into.
    pub(crate) fn split(self, storage: &mut [f64]) -> (&[f64], &mut [f64]) {
        let (current, spare) = (self.at(self.current), self.at(self.spare()));
        if current < spare {
            let (head, tail) = storage.split_at_mut(spare);
            (&head[current..current + self.len], &mut tail[..self.len])
        } else {
            let (head, tail) = storage.split_at_mut(current);
            (&tail[..self.len], &mut head[spare..spare + self.len])
        }
    }

    /// The session once the spare region holds the next row: the last row becomes its record.
    pub(crate) fn advanced(self) -> Self {
        Self { current: self.spare(), previous: Some(self.current), ..self }
    }
}

impl LiveState for WordSession {
    type Item = f64;

    fn snapshot_len(&self) -> usize {
        self.len
    }

    fn write_snapshot(&self, storage: &[f64], output: &mut [f64]) {
        output.copy_from_slice(self.current(storage));
    }

    fn previous(&self) -> Option<Self> {
        self.previous.map(|current| Self { current, previous: None, ..*self })
    }
}

impl StateBuffer {
    /// Allocation layout of the frozen state holder, separate from its payload.
    #[doc(hidden)]
    pub const FROZEN_HEADER_BYTES: usize = share_bytes::<StateStorage>();

    /// The words already resident in this buffer: frozen words, or the words of this
    /// handle's row in a live word session. `None` for any other live activity.
    pub fn words(&self) -> Option<&[f64]> {
        match self.0.get() {
            StateStorage::Words(words) => Some(words),
            StateStorage::Live { buffer, .. } => {
                let words = (buffer.as_ref() as &dyn Any).downcast_ref::<LiveBuffer<WordSession>>()?;
                Some(words.at(self.1)?.current(&words.storage))
            }
        }
    }

    /// Explicitly encode a live state, borrowing existing frozen words.
    pub fn snapshot(&self, resident: u128, budget: &mut MemoryBudget) -> Result<StateSnapshot<'_>> {
        if let Some(words) = self.words() {
            return Ok(StateSnapshot(SnapshotWords::Borrowed(words)));
        }
        self.copy_snapshot(resident, budget)
    }

    pub(super) fn copy_snapshot(&self, resident: u128, budget: &mut MemoryBudget) -> Result<StateSnapshot<'static>> {
        let bytes = self.snapshot_bytes();
        let accounted = budget.owns_state(&self.0);
        let resident = resident.saturating_add(if accounted { 0 } else { self.allocated_bytes() });
        let mut workspace = StateWorkspace::admit("continuation snapshot", resident, bytes, budget)?;
        self.snapshot_vec(&mut workspace)
    }

    pub(crate) fn snapshot_vec(&self, workspace: &mut StateWorkspace) -> Result<StateSnapshot<'static>> {
        let len = match self.0.get() {
            StateStorage::Words(words) => words.len(),
            StateStorage::Live { buffer, .. } => buffer.snapshot_len(),
        };
        let mut reservation = workspace.claim(len, len as u128 * 8)?;
        let mut words = reservation.alloc_vec(len)?;
        words.resize(len, 0.0);
        match self.0.get() {
            StateStorage::Words(source) => words.copy_from_slice(source),
            StateStorage::Live { buffer, .. } => buffer.write_snapshot(self.1, &mut words),
        }
        Ok(StateSnapshot(SnapshotWords::Owned { words, _charge: reservation.charge() }))
    }

    pub(crate) fn snapshot_bytes(&self) -> u128 {
        let len = match self.0.get() {
            StateStorage::Words(words) => words.len(),
            StateStorage::Live { buffer, .. } => buffer.snapshot_len(),
        };
        len as u128 * 8
    }

    #[doc(hidden)]
    pub fn word_pair(
        words: [Option<Vec<f64>>; 2], resident: u128,
    ) -> Result<[Option<Self>; 2]> {
        Self::place_word_pair(words, |bytes| {
            StateWorkspace::admit_host("frozen continuation state", resident, bytes)
        })
    }

    /// Adopt already reserved words into the budget of their frozen owners.
    #[doc(hidden)]
    pub fn word_pair_in_budget(
        words: [Option<Vec<f64>>; 2], resident: u128, budget: &mut MemoryBudget,
    ) -> Result<[Option<Self>; 2]> {
        Self::place_word_pair(words, |bytes| {
            StateWorkspace::admit("frozen continuation state", resident, bytes, budget)
        })
    }

    fn place_word_pair(
        words: [Option<Vec<f64>>; 2], admit: impl FnOnce(u128) -> Result<StateWorkspace>,
    ) -> Result<[Option<Self>; 2]> {
        let bytes = words.iter().flatten().map(|words| Self::FROZEN_HEADER_BYTES as u128 + vec_bytes(words)).sum();
        let mut workspace = admit(bytes)?;
        let [state, before] = words;
        Ok([
            state.map(|words| Self::from_words_in(words, &mut workspace)).transpose()?,
            before.map(|words| Self::from_words_in(words, &mut workspace)).transpose()?,
        ])
    }

    /// Attach already reserved words to a charged owner in the same workspace.
    #[doc(hidden)]
    pub fn from_words_in(words: Vec<f64>, workspace: &mut StateWorkspace) -> Result<Self> {
        let mut reservation = workspace.claim(words.len(), Self::FROZEN_HEADER_BYTES as u128 + vec_bytes(&words))?;
        reservation.adopt_vec(&words)?;
        let state = reservation.share(StateStorage::Words(words))?;
        Ok(Self(state, Row::Last))
    }

    pub(super) fn copy_words_in(words: &[f64], workspace: &mut StateWorkspace) -> Result<Self> {
        let mut reservation = workspace.claim(words.len(), Self::FROZEN_HEADER_BYTES as u128 + size_of_val(words) as u128)?;
        let mut copy = reservation.alloc_vec(words.len())?;
        copy.extend_from_slice(words);
        reservation.share(StateStorage::Words(copy)).map(|state| Self(state, Row::Last))
    }

    /// The live activity at the row this handle describes.
    #[doc(hidden)]
    pub fn live<T: LiveState>(&self) -> Option<T> {
        let StateStorage::Live { buffer, .. } = self.0.get() else { return None; };
        (buffer.as_ref() as &dyn Any).downcast_ref::<LiveBuffer<T>>()?.at(self.1)
    }

    /// The same session one row earlier, sharing this allocation.
    #[doc(hidden)]
    pub fn previous(&self) -> Option<Self> {
        let StateStorage::Live { buffer, .. } = self.0.get() else { return None; };
        (self.1 == Row::Last && buffer.has_previous()).then(|| Self(self.0.clone(), Row::Previous))
    }

    /// Whether both handles hold the same physical allocation.
    pub(crate) fn same_allocation(&self, other: &Self) -> bool {
        self.0.identity() == other.0.identity()
    }

    /// An exclusive live session of type `T`, open for a step to stage its next row.
    /// `None` when the state is shared, frozen or another activity.
    pub(crate) fn staging<T: LiveState>(&mut self) -> Option<Staging<'_, T>> {
        let row = self.1;
        let buffer = self.live_mut::<T>()?;
        let session = buffer.at(row)?;
        Some(Staging { session, storage: &mut buffer.storage, staged: &mut buffer.staged })
    }

    /// Commit a staged activity as the last row. `false` when none was staged.
    pub(crate) fn commit_staged(&mut self) -> bool {
        let committed = self.erased_mut().is_some_and(|buffer| buffer.commit_staged());
        if committed {
            self.1 = Row::Last;
        }
        committed
    }

    /// Drop a staged activity: the session stays at the row it described.
    pub(crate) fn discard_staged(&mut self) {
        if let Some(buffer) = self.erased_mut() {
            buffer.discard_staged();
        }
    }

    /// The storage of a live session of type `T`, shared or not.
    pub(crate) fn live_storage<T: LiveState>(&self) -> Option<&[T::Item]> {
        let StateStorage::Live { buffer, .. } = self.0.get() else { return None; };
        Some(&(buffer.as_ref() as &dyn Any).downcast_ref::<LiveBuffer<T>>()?.storage)
    }

    /// Copy `session`, opened from a state that is shared, frozen or another activity,
    /// into a new exclusive slot admitted with that state still resident. Its storage
    /// is the shared session's own, or is seeded from the state's words.
    #[cold]
    #[inline(never)]
    pub(crate) fn stage_copy<T: LiveState>(slot: &mut Option<Self>, session: T, source: &Self, resident: u128) -> Result<()> {
        let count = session.storage_len();
        let bytes = Self::stage_bytes::<T>(slot, count)?;
        let words = match source.live_storage::<T>() {
            Some(_) => None,
            None if count == 0 => None,
            // A state of another form encodes its words for the new session's storage.
            None => Some(source.snapshot(resident, &mut MemoryBudget::host_default())?),
        };
        let encoded = words.as_ref().map_or(0, |words| if source.words().is_some() { 0 } else { words.len() as u128 * 8 });
        let mut workspace = StateWorkspace::admit_host("live continuation state", resident + encoded, bytes)?;
        Self::stage_live(slot, count, &mut workspace, |storage| {
            match (source.live_storage::<T>(), &words) {
                (Some(shared), _) => storage.copy_from_slice(shared),
                (None, Some(words)) => session.seed_storage(words, storage),
                (None, None) => {}
            }
            session
        })?;
        Ok(())
    }

    /// Bytes in the holder and the inline header of a fixed-size activity.
    #[doc(hidden)]
    pub const fn live_bytes<T: LiveState>() -> usize {
        Self::FROZEN_HEADER_BYTES + size_of::<LiveBuffer<T>>()
    }

    /// Complete reserved capacity, including a heap-backed activity's storage.
    #[doc(hidden)]
    pub fn allocated_bytes(&self) -> u128 {
        match self.0.get() {
            StateStorage::Words(words) => Self::FROZEN_HEADER_BYTES as u128 + vec_bytes(words),
            StateStorage::Live { bytes, .. } => *bytes,
        }
    }

    /// The total for physically distinct holders. Repeated references are free.
    #[doc(hidden)]
    pub fn resident_bytes<const N: usize>(states: [Option<&Self>; N]) -> u128 {
        states.iter().enumerate().filter_map(|(i, state)| {
            let state = (*state)?;
            (!states[..i].iter().flatten().any(|prior| {
                prior.0.identity() == state.0.identity()
            })).then(|| state.allocated_bytes())
        }).sum()
    }

    /// Peak slot cost including the previous allocation during a COW write.
    #[doc(hidden)]
    pub fn stage_bytes<T: LiveState>(slot: &mut Option<Self>, count: usize) -> Result<u128> {
        let prior = slot.as_ref().map_or(0, Self::allocated_bytes);
        if Self::reusable::<T>(slot, count) {
            return Ok(prior);
        }
        let heap = Layout::array::<T::Item>(count)
            .map_err(|_| VolasError::Memory("continuation state capacity overflows".into()))?;
        Ok(prior + Self::live_bytes::<T>() as u128 + heap.size() as u128)
    }

    fn reusable<T: LiveState>(slot: &mut Option<Self>, count: usize) -> bool {
        slot.as_mut().and_then(Self::live_mut::<T>).is_some_and(|buffer| buffer.storage.len() == count)
    }

    /// Initialize an admitted activity. The callback cannot acquire or replace
    /// the storage. A refusal or failed allocation leaves the old slot intact.
    #[doc(hidden)]
    pub fn stage_live<'a, T: LiveState>(
        slot: &'a mut Option<Self>, count: usize, workspace: &mut StateWorkspace, init: impl FnOnce(&mut [T::Item]) -> T,
    ) -> Result<&'a mut T> {
        let bytes = Self::stage_bytes::<T>(slot, count)?;
        let prior = slot.as_ref().map_or(0, Self::allocated_bytes);
        let resident = slot.as_ref().filter(|state| !workspace.owns(&state.0)).map_or(0, Self::allocated_bytes);
        let mut reservation = workspace.claim_with_resident(count, bytes - prior, resident)?;
        if !Self::reusable::<T>(slot, count) {
            let mut storage = reservation.alloc_vec(count)?;
            storage.resize(count, T::Item::default());

            // Allocate both holders before running the initializer. The
            // temporary header cannot escape uninitialized.
            let bytes = Self::live_bytes::<T>() as u128 + vec_bytes(&storage);
            let buffer = reservation.alloc_box(LiveBuffer { state: None::<T>, staged: None, storage })?;
            let state = reservation.share(StateStorage::Live { buffer, bytes })?;
            let mut candidate = Self(state, Row::Last);
            let buffer = candidate.live_mut::<T>().expect("new exclusive state slot");
            buffer.state = Some(init(&mut buffer.storage));
            *slot = Some(candidate);
        } else {
            let state = slot.as_mut().expect("exclusive state slot");
            state.1 = Row::Last;
            let buffer = state.live_mut::<T>().expect("exclusive state slot");
            buffer.staged = None;
            buffer.state = Some(init(&mut buffer.storage));
        }
        let buffer = slot.as_mut().and_then(Self::live_mut::<T>).expect("initialized state slot");
        Ok(buffer.state.as_mut().expect("initialized state"))
    }

    #[cfg(test)]
    pub(super) fn is_released(&self) -> impl Fn() -> bool + use<> {
        self.0.is_released()
    }

    /// The address of this allocation, observed without holding it.
    #[cfg(test)]
    pub(super) fn identity(&self) -> usize {
        self.0.identity()
    }

    fn live_mut<T: LiveState>(&mut self) -> Option<&mut LiveBuffer<T>> {
        (self.erased_mut()? as &mut dyn Any).downcast_mut()
    }

    fn erased_mut(&mut self) -> Option<&mut dyn ErasedState> {
        let StateStorage::Live { buffer, .. } = self.0.get_mut()? else { return None; };
        Some(buffer.as_mut())
    }
}

impl TryFrom<Vec<f64>> for StateBuffer {
    type Error = VolasError;

    fn try_from(words: Vec<f64>) -> Result<Self> {
        let mut workspace = StateWorkspace::admit_host(
            "frozen continuation state", 0, Self::FROZEN_HEADER_BYTES as u128 + vec_bytes(&words),
        )?;
        Self::from_words_in(words, &mut workspace)
    }
}
