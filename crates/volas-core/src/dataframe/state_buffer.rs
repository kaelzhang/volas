//! Physical storage for a carried state, including its share and heap capacity.

use std::alloc::Layout;
use std::any::Any;
use std::cell::RefCell;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::materialization::{
    state::{share_bytes, StateCharge, StateShare}, AdmittedWorkspace, MemoryBudget, StateWorkspace,
};
use crate::{Result, VolasError};

pub(super) mod ring;
use ring::RingBuffer;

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
    Ring { buffer: Box<RingBuffer>, bytes: u128 },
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
            StateStorage::Live { .. } | StateStorage::Ring { .. } => f.write_str("StateBuffer(live continuation state)"),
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

    /// The storage this activity keeps beside its header.
    fn storage_len(&self) -> usize;

    /// Fill a new copy's storage from the words of the state this activity was opened
    /// from. Return `None` when the source or destination has the wrong shape.
    fn seed_storage(&self, words: &[f64], storage: &mut [Self::Item]) -> Option<()>;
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
    pub(crate) storage_len: usize,
    pub(crate) staged: &'a mut Option<T>,
}

/// The last two committed frozen-format rows. The next row is prepared separately.
#[derive(Clone, Copy)]
pub(crate) struct WordSession {
    len: usize,
    current: u8,
    previous: Option<u8>,
}

impl WordSession {
    pub(crate) const REGIONS: usize = 2;

    pub(crate) fn seed(words: &[f64], storage: &mut [f64]) -> Self {
        storage[..words.len()].copy_from_slice(words);
        #[cfg(debug_assertions)]
        ring::record_traffic(words.len(), words.len());
        Self { len: words.len(), current: 0, previous: None }
    }

    fn at(self, region: u8) -> usize {
        usize::from(region) * self.len
    }

    fn current(self, storage: &[f64]) -> &[f64] {
        let start = self.at(self.current);
        &storage[start..start + self.len]
    }

    fn commit(self, storage: &mut [f64], next: &[f64]) -> Self {
        let current = 1 - self.current;
        let start = self.at(current);
        storage[start..start + self.len].copy_from_slice(next);
        Self { current, previous: Some(self.current), ..self }
    }
}

impl LiveState for WordSession {
    type Item = f64;

    fn snapshot_len(&self) -> usize { self.len }

    fn write_snapshot(&self, storage: &[f64], output: &mut [f64]) {
        output.copy_from_slice(self.current(storage));
    }

    fn previous(&self) -> Option<Self> {
        self.previous.map(|current| Self { current, previous: None, ..*self })
    }

    fn storage_len(&self) -> usize { Self::REGIONS * self.len }

    fn seed_storage(&self, words: &[f64], storage: &mut [f64]) -> Option<()> {
        if words.len() != self.len || storage.len() != self.storage_len() {
            return None;
        }
        let start = self.at(self.current);
        storage[start..start + self.len].copy_from_slice(words);
        Some(())
    }
}

const WORD_POOL_BYTES: u64 = 1024 * 1024;
// A scoped worker can prepare a candidate that the calling thread publishes.
static ACTIVE_WORD_BYTES: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static WORD_POOL: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

/// Taken out of the pool for the whole transaction, including caller code.
pub(super) struct WordScratch {
    words: Vec<f64>,
    charged: u64,
}

impl WordScratch {
    pub(super) fn take(len: usize, resident: u128, workspace: Option<&AdmittedWorkspace>) -> Result<Self> {
        let mut scratch = Self { words: WORD_POOL.with_borrow_mut(std::mem::take), charged: 0 };
        if scratch.words.capacity() < len {
            scratch.words = Vec::new();
        }
        if workspace.is_some_and(|space| space.check(len, resident + Self::active_bytes() + vec_bytes(&scratch.words)).is_err()) {
            scratch.words = Vec::new();
        }
        scratch.charge(len, resident, (len as u128 * 8).max(vec_bytes(&scratch.words)), workspace)?;
        if scratch.words.capacity() < len {
            crate::reserve_row_storage(len, "continuation scratch", |n| scratch.words.try_reserve_exact(n))?;
            scratch.charge(len, resident, vec_bytes(&scratch.words), workspace)?;
        }
        scratch.words.resize(len, 0.0);
        Ok(scratch)
    }

    fn charge(&mut self, len: usize, resident: u128, bytes: u128, workspace: Option<&AdmittedWorkspace>) -> Result<()> {
        let budget = MemoryBudget::host_default();
        let added = bytes - u128::from(self.charged);
        let mut active = ACTIVE_WORD_BYTES.load(Ordering::Relaxed);
        loop {
            let peak = resident + u128::from(active) + added;
            match workspace {
                Some(workspace) => workspace.check(len, peak)?,
                None => budget.check_transient(len, peak, "continuation scratch")?,
            }
            let added = added as u64; // The host ceiling is a u64.
            if added == 0 {
                return Ok(());
            }
            match ACTIVE_WORD_BYTES.compare_exchange_weak(active, active + added, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => {
                    self.charged += added;
                    return Ok(());
                }
                Err(observed) => active = observed,
            }
        }
    }

    pub(super) fn words(&mut self) -> &mut [f64] { &mut self.words }

    pub(super) fn active_bytes() -> u128 { u128::from(ACTIVE_WORD_BYTES.load(Ordering::Relaxed)) }
}

impl Drop for WordScratch {
    fn drop(&mut self) {
        ACTIVE_WORD_BYTES.fetch_sub(self.charged, Ordering::Relaxed);
        if vec_bytes(&self.words) <= u128::from(WORD_POOL_BYTES) {
            let _ = WORD_POOL.try_with(|pool| {
                let mut pool = pool.borrow_mut();
                if pool.capacity() < self.words.capacity() {
                    self.words.clear();
                    *pool = std::mem::take(&mut self.words);
                }
            });
        }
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
            StateStorage::Ring { .. } => None,
            StateStorage::Live { buffer, .. } => {
                let words = (buffer.as_ref() as &dyn Any).downcast_ref::<LiveBuffer<WordSession>>()?;
                Some(words.at(self.1)?.current(&words.storage))
            }
        }
    }

    pub(super) fn is_ring(&self) -> bool {
        matches!(self.0.get(), StateStorage::Ring { .. })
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

    pub(super) fn snapshot_in(&self, resident: u128, workspace: &AdmittedWorkspace) -> Result<StateSnapshot<'_>> {
        if let Some(words) = self.words() {
            return Ok(StateSnapshot(SnapshotWords::Borrowed(words)));
        }
        let workspace = workspace.with_resident(resident.saturating_add(self.workspace_resident(Some(workspace))));
        self.snapshot_vec(&mut StateWorkspace::within("continuation snapshot", &workspace))
    }

    pub(super) fn workspace_resident(&self, workspace: Option<&AdmittedWorkspace>) -> u128 {
        if workspace.is_some_and(|workspace| StateWorkspace::within("continuation state", workspace).owns(&self.0)) {
            0
        } else {
            self.allocated_bytes()
        }
    }

    pub(crate) fn snapshot_vec(&self, workspace: &mut StateWorkspace) -> Result<StateSnapshot<'static>> {
        let len = self.snapshot_len();
        let mut reservation = workspace.claim(len, len as u128 * 8)?;
        let mut words = reservation.alloc_vec(len)?;
        words.resize(len, 0.0);
        match self.0.get() {
            StateStorage::Words(source) => words.copy_from_slice(source),
            StateStorage::Ring { buffer, .. } => buffer.write_snapshot(self.1, &mut words),
            StateStorage::Live { buffer, .. } => buffer.write_snapshot(self.1, &mut words),
        }
        Ok(StateSnapshot(SnapshotWords::Owned { words, _charge: reservation.charge() }))
    }

    pub(crate) fn snapshot_bytes(&self) -> u128 {
        self.snapshot_len() as u128 * 8
    }

    pub(super) fn snapshot_len(&self) -> usize {
        match self.0.get() {
            StateStorage::Words(words) => words.len(),
            StateStorage::Ring { buffer, .. } => buffer.snapshot_len(),
            StateStorage::Live { buffer, .. } => buffer.snapshot_len(),
        }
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
        let has_previous = match self.0.get() {
            StateStorage::Words(_) => false,
            StateStorage::Ring { buffer, .. } => buffer.has_previous(),
            StateStorage::Live { buffer, .. } => buffer.has_previous(),
        };
        (self.1 == Row::Last && has_previous).then(|| Self(self.0.clone(), Row::Previous))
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
        Some(Staging { session, storage_len: buffer.storage.len(), staged: &mut buffer.staged })
    }

    pub(super) fn commit_words(&mut self, scratch: &mut WordScratch) {
        let row = self.1;
        let buffer = self.live_mut::<WordSession>().expect("exclusive word session");
        let session = buffer.at(row).expect("projected word session");
        buffer.state = Some(session.commit(&mut buffer.storage, scratch.words()));
        self.1 = Row::Last;
    }

    /// Commit a staged activity as the last row. `false` when none was staged.
    pub(crate) fn commit_staged(&mut self) -> bool {
        let committed = if let Some(buffer) = self.ring_mut() {
            buffer.commit_staged()
        } else {
            self.erased_mut().is_some_and(|buffer| buffer.commit_staged())
        };
        if committed {
            self.1 = Row::Last;
        }
        committed
    }

    /// Drop a staged activity: the session stays at the row it described.
    pub(crate) fn discard_staged(&mut self) {
        if let Some(buffer) = self.ring_mut() {
            buffer.discard_staged();
        } else if let Some(buffer) = self.erased_mut() {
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
    #[cfg(test)]
    pub(crate) fn stage_copy<T: LiveState>(slot: &mut Option<Self>, session: T, source: &Self, resident: u128) -> Result<bool> {
        Self::stage_copy_in(slot, session, source, resident, None)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn stage_copy_in<T: LiveState>(
        slot: &mut Option<Self>, session: T, source: &Self, resident: u128, workspace: Option<&AdmittedWorkspace>,
    ) -> Result<bool> {
        *slot = None;
        let count = session.storage_len();
        let shared = source.live_storage::<T>();
        if shared.is_some_and(|storage| {
            storage.len() != count || source.live::<T>().is_none_or(|prior| prior.storage_len() != count)
        }) {
            return Ok(false);
        }
        let words = if shared.is_none() && count != 0 {
            let extra = resident.saturating_sub(source.workspace_resident(workspace));
            Some(match workspace {
                Some(workspace) => source.snapshot_in(extra, workspace)?,
                None => source.snapshot(extra, &mut MemoryBudget::host_default())?,
            })
        } else {
            None
        };
        let encoded = words.as_ref().map_or(0, |words| {
            if workspace.is_some() || source.words().is_some() { 0 } else { size_of_val(words.as_ref()) as u128 }
        });
        let bytes = Self::stage_bytes::<T>(slot, count)?;
        let mut workspace = match workspace {
            Some(workspace) => StateWorkspace::within("live continuation state", &workspace.with_resident(resident + encoded)),
            None => StateWorkspace::admit_host("live continuation state", resident + encoded, bytes)?,
        };
        let mut valid = true;
        let mut candidate = None;
        Self::stage_live(&mut candidate, count, &mut workspace, |storage| {
            if let Some(shared) = shared {
                storage.copy_from_slice(shared);
            } else {
                valid = session.seed_storage(words.as_deref().unwrap_or(&[]), storage).is_some();
            }
            session
        })?;
        if valid {
            *slot = candidate;
        }
        Ok(valid)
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
            StateStorage::Live { bytes, .. } | StateStorage::Ring { bytes, .. } => *bytes,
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
