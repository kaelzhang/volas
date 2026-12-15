//! Physical storage for a carried state, including its share and heap capacity.

use std::fmt;

use volas_compute::ring::{RingBuffer, RingEncode, RingLayout, RingRow, RingSeed, RingStep};
use volas_core::materialization::{
    state::{share_bytes, StateCharge, StateReservation, StateShare},
    AdmittedWorkspace, MemoryBudget, StateWorkspace,
};
use volas_core::{Result, VolasError};

use crate::exec_resume::state::inline::InlineRecurrence;

/// A carried state, shared on frame slices.
///
/// A live session that keeps its last-row undo record also serves the state one
/// row earlier: [`previous`](Self::previous) projects the same allocation at that
/// row, so both endpoints of a cached column hold one physical session.
#[derive(Clone)]
pub struct StateBuffer(StateShare<StateStorage>, RingRow, bool);

enum StateStorage {
    Words(WordRows),
    WordSession(WordSession),
    Ring {
        buffer: Box<RingBuffer>,
        bytes: u128,
    },
    Inline(Box<InlineBuffer>),
}

struct InlineBuffer {
    state: InlineRecurrence,
    staged: Option<InlineRecurrence>,
}

impl InlineBuffer {
    fn at(&self, row: RingRow) -> Option<InlineRecurrence> {
        match row {
            RingRow::Last => Some(self.state),
            RingRow::Previous => self.state.previous(),
        }
    }

    fn has_previous(&self) -> bool {
        self.state.previous().is_some()
    }

    fn commit_staged(&mut self) -> bool {
        let Some(next) = self.staged.take() else {
            return false;
        };
        self.state = next;
        true
    }

    fn discard_staged(&mut self) {
        self.staged = None;
    }
}

/// A borrowed or explicitly materialized snapshot.
pub struct StateSnapshot<'a>(SnapshotWords<'a>);

enum SnapshotWords<'a> {
    Borrowed(&'a [f64]),
    Owned {
        words: Vec<f64>,
        _charge: StateCharge,
    },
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
    fn as_ref(&self) -> &[f64] {
        self
    }
}

impl StateSnapshot<'static> {
    /// Transfer the result to a consumer that manages its own memory budget.
    pub fn into_owned(self) -> Vec<f64> {
        match self.0 {
            SnapshotWords::Owned { words, .. } => words,
            SnapshotWords::Borrowed(_) => unreachable!("owned snapshot cannot borrow"),
        }
    }
}

impl fmt::Debug for StateBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0.get() {
            StateStorage::Words(_) | StateStorage::WordSession(_) => f
                .debug_tuple("StateBuffer")
                .field(&self.words().unwrap())
                .finish(),
            StateStorage::Inline(_) | StateStorage::Ring { .. } => {
                f.write_str("StateBuffer(live continuation state)")
            }
        }
    }
}

fn vec_bytes<T>(values: &Vec<T>) -> u128 {
    values.capacity() as u128 * size_of::<T>() as u128
}

struct WordRows {
    last: Vec<f64>,
    previous: Option<Vec<f64>>,
}

impl WordRows {
    fn at(&self, row: RingRow) -> &Vec<f64> {
        match row {
            RingRow::Last => &self.last,
            RingRow::Previous => self.previous.as_ref().expect("projected word state"),
        }
    }

    fn bytes(&self) -> u128 {
        StateBuffer::FROZEN_HEADER_BYTES as u128
            + vec_bytes(&self.last)
            + self.previous.as_ref().map_or(0, vec_bytes)
    }
}

struct WordSession {
    words: Vec<f64>,
    last: RingRow,
}

impl WordSession {
    fn range(&self, row: RingRow) -> std::ops::Range<usize> {
        let width = self.words.len() / 2;
        if row == self.last {
            0..width
        } else {
            width..self.words.len()
        }
    }

    fn commit(&mut self, from: RingRow, next: &[f64]) {
        if from == RingRow::Last {
            self.last = if self.last == RingRow::Last {
                RingRow::Previous
            } else {
                RingRow::Last
            };
        }
        let target = self.range(RingRow::Last);
        self.words[target].copy_from_slice(next);
    }
}

const INLINE_WORDS: usize = 64;

/// Scratch buffer for one word-step transaction.
pub(super) struct WordScratch {
    inline: [f64; INLINE_WORDS],
    len: usize,
    words: Vec<f64>,
}

impl WordScratch {
    pub(super) fn take(
        len: usize,
        resident: u128,
        workspace: &AdmittedWorkspace,
    ) -> Result<Self> {
        let mut words = Vec::new();
        if len > INLINE_WORDS {
            words = workspace.alloc_vec(len, resident)?;
            words.resize(len, 0.0);
        } else {
            workspace.check(len, resident)?;
        }
        Ok(Self {
            inline: [0.0; INLINE_WORDS],
            len,
            words,
        })
    }

    pub(super) fn words(&mut self) -> &mut [f64] {
        if self.len <= INLINE_WORDS {
            &mut self.inline[..self.len]
        } else {
            &mut self.words
        }
    }

    pub(super) fn allocated_bytes(&self) -> u128 {
        vec_bytes(&self.words)
    }
}

fn state_workspace_for(
    role: &'static str,
    resident: u128,
    bytes: u128,
    workspace: &AdmittedWorkspace,
) -> Result<StateWorkspace> {
    let mut sub = workspace.sub_budget(1, resident)?;
    StateWorkspace::admit(role, 0, bytes, &mut sub)
}

impl StateBuffer {
    /// Allocation layout of the frozen state holder, separate from its payload.
    #[doc(hidden)]
    pub const FROZEN_HEADER_BYTES: usize = share_bytes::<StateStorage>();

    /// Bytes in the holder for an inline recurrence state.
    pub(crate) const INLINE_HEADER_BYTES: u128 =
        Self::FROZEN_HEADER_BYTES as u128 + size_of::<InlineBuffer>() as u128;

    /// The words already resident at this handle's row, if stored as words.
    pub fn words(&self) -> Option<&[f64]> {
        match self.0.get() {
            StateStorage::Words(words) => Some(words.at(self.1)),
            StateStorage::WordSession(session) => Some(&session.words[session.range(self.1)]),
            StateStorage::Ring { .. } | StateStorage::Inline(_) => None,
        }
    }

    /// Explicitly encode a live state, borrowing existing frozen words.
    pub fn snapshot(&self, resident: u128, budget: &mut MemoryBudget) -> Result<StateSnapshot<'_>> {
        if let Some(words) = self.words() {
            return Ok(StateSnapshot(SnapshotWords::Borrowed(words)));
        }
        self.copy_snapshot(resident, budget)
    }

    pub fn copy_snapshot(
        &self,
        resident: u128,
        budget: &mut MemoryBudget,
    ) -> Result<StateSnapshot<'static>> {
        self.copy_snapshot_with_resident(
            resident.saturating_add(self.uncredited_bytes(budget)), budget,
        )
    }

    pub(crate) fn uncredited_bytes(&self, budget: &MemoryBudget) -> u128 {
        self.allocated_bytes().saturating_sub(budget.state_bytes(&self.0))
    }

    pub(crate) fn snapshot_for_resume(
        &self, resident: u128, budget: &mut MemoryBudget,
    ) -> Result<StateSnapshot<'_>> {
        if let Some(words) = self.words() {
            return Ok(StateSnapshot(SnapshotWords::Borrowed(words)));
        }
        self.copy_snapshot_with_resident(resident, budget)
    }

    fn copy_snapshot_with_resident(
        &self, resident: u128, budget: &mut MemoryBudget,
    ) -> Result<StateSnapshot<'static>> {
        let mut workspace = StateWorkspace::admit(
            "continuation snapshot", resident, self.snapshot_bytes(), budget,
        )?;
        self.snapshot_vec(&mut workspace)
    }

    pub(super) fn snapshot_in(
        &self,
        resident: u128,
        workspace: &AdmittedWorkspace,
    ) -> Result<StateSnapshot<'_>> {
        if let Some(words) = self.words() {
            return Ok(StateSnapshot(SnapshotWords::Borrowed(words)));
        }
        let resident = resident.saturating_add(self.workspace_resident(workspace));
        self.snapshot_vec(&mut state_workspace_for(
            "continuation snapshot",
            resident,
            self.snapshot_bytes(),
            workspace,
        )?)
    }

    pub(super) fn workspace_resident(&self, workspace: &AdmittedWorkspace) -> u128 {
        if StateWorkspace::within("continuation state", workspace)
            .is_ok_and(|state| state.owns(&self.0))
        {
            0
        } else {
            self.allocated_bytes()
        }
    }

    pub(crate) fn snapshot_vec(
        &self,
        workspace: &mut StateWorkspace,
    ) -> Result<StateSnapshot<'static>> {
        let len = self.snapshot_len();
        let mut reservation = workspace.claim(len, len as u128 * 8)?;
        let mut words = reservation.alloc_vec(len)?;
        words.resize(len, 0.0);
        self.write_snapshot(&mut words)?;
        Ok(StateSnapshot(SnapshotWords::Owned {
            words,
            _charge: reservation.charge(),
        }))
    }

    fn write_snapshot(&self, words: &mut [f64]) -> Result<()> {
        match self.0.get() {
            StateStorage::Words(_) | StateStorage::WordSession(_) => {
                words.copy_from_slice(self.words().unwrap());
                Ok(())
            }
            StateStorage::Ring { buffer, .. } => buffer.write_snapshot(self.1, words),
            StateStorage::Inline(buffer) => {
                let state = buffer.at(self.1).expect("projected inline state");
                words.copy_from_slice(state.current());
                Ok(())
            }
        }
    }

    pub(crate) fn snapshot_bytes(&self) -> u128 {
        self.snapshot_len() as u128 * 8
    }

    pub(super) fn snapshot_len(&self) -> usize {
        match self.0.get() {
            StateStorage::Words(words) => words.at(self.1).len(),
            StateStorage::WordSession(session) => session.words.len() / 2,
            StateStorage::Ring { buffer, .. } => buffer.snapshot_len(self.1),
            StateStorage::Inline(buffer) => buffer.state.snapshot_len(),
        }
    }

    #[doc(hidden)]
    pub fn word_pair(words: [Option<Vec<f64>>; 2], resident: u128) -> Result<[Option<Self>; 2]> {
        Self::place_word_pair(words, |bytes| {
            StateWorkspace::admit_host("frozen continuation state", resident, bytes)
        })
    }

    pub(crate) fn word_pair_in_budget(
        words: [Option<Vec<f64>>; 2],
        resident: u128,
        budget: &mut MemoryBudget,
    ) -> Result<[Option<Self>; 2]> {
        Self::place_word_pair(words, |bytes| {
            StateWorkspace::admit("frozen continuation state", resident, bytes, budget)
        })
    }

    fn place_word_pair(
        words: [Option<Vec<f64>>; 2],
        admit: impl FnOnce(u128) -> Result<StateWorkspace>,
    ) -> Result<[Option<Self>; 2]> {
        let bytes = Self::word_pair_bytes(words.each_ref().map(Option::as_ref));
        if bytes == 0 {
            return Ok([None, None]);
        }
        Self::word_pair_in_workspace(words, &mut admit(bytes)?)
    }

    pub(crate) fn word_pair_bytes(words: [Option<&Vec<f64>>; 2]) -> u128 {
        if words.iter().all(Option::is_none) {
            return 0;
        }
        Self::FROZEN_HEADER_BYTES as u128 + words.into_iter().flatten().map(vec_bytes).sum::<u128>()
    }

    pub(crate) fn word_pair_in_workspace(
        words: [Option<Vec<f64>>; 2],
        workspace: &mut StateWorkspace,
    ) -> Result<[Option<Self>; 2]> {
        let [state, before] = words;
        let Some(last) = state else {
            return Ok([
                None,
                before
                    .map(|words| Self::from_words_in(words, workspace))
                    .transpose()?,
            ]);
        };
        let state = Self::own_words(
            WordRows {
                last,
                previous: before,
            },
            workspace,
        )?;
        let before = state.previous();
        Ok([Some(state), before])
    }

    pub(crate) fn from_words_in(words: Vec<f64>, workspace: &mut StateWorkspace) -> Result<Self> {
        Self::own_words(
            WordRows {
                last: words,
                previous: None,
            },
            workspace,
        )
    }

    fn own_words(words: WordRows, workspace: &mut StateWorkspace) -> Result<Self> {
        let mut reservation = workspace.claim(words.last.len(), words.bytes())?;
        reservation.adopt_vec(&words.last)?;
        if let Some(before) = &words.previous {
            reservation.adopt_vec(before)?;
        }
        let state = reservation.share(StateStorage::Words(words))?;
        Ok(Self(state, RingRow::Last, false))
    }

    pub(super) fn copy_word_pair_in(
        [last, previous]: [Option<&[f64]>; 2],
        workspace: &mut StateWorkspace,
    ) -> Result<[Option<Self>; 2]> {
        let Some(last) = last else {
            return Ok([None, None]);
        };
        let bytes = Self::FROZEN_HEADER_BYTES as u128
            + size_of_val(last) as u128
            + previous.map_or(0, |words| size_of_val(words) as u128);
        let mut reservation = workspace.claim(last.len(), bytes)?;
        let mut copy = |words: &[f64]| -> Result<Vec<f64>> {
            let mut output = reservation.alloc_vec(words.len())?;
            output.extend_from_slice(words);
            Ok(output)
        };
        let words = WordRows {
            last: copy(last)?,
            previous: previous.map(copy).transpose()?,
        };
        let state = Self(
            reservation.share(StateStorage::Words(words))?,
            RingRow::Last,
            false,
        );
        let previous = state.previous();
        Ok([Some(state), previous])
    }

    pub(super) fn copy_word_session(
        &self,
        resident: u128,
        workspace: &AdmittedWorkspace,
    ) -> Result<Self> {
        let width = self.snapshot_len();
        let role = "live continuation state";
        let count = width
            .checked_mul(2)
            .ok_or_else(|| volas_core::materialization::capacity_overflow(role))?;
        let bytes = Self::FROZEN_HEADER_BYTES as u128 + count as u128 * size_of::<f64>() as u128;
        let mut workspace = state_workspace_for(role, resident, bytes, workspace)?;
        let mut reservation = workspace.claim(width, bytes)?;
        let mut words = reservation.alloc_vec(count)?;
        words.resize(count, 0.0);
        self.write_snapshot(&mut words[..width])?;
        let session = WordSession {
            words,
            last: RingRow::Last,
        };
        reservation
            .share(StateStorage::WordSession(session))
            .map(|state| Self(state, RingRow::Last, false))
    }

    /// The inline recurrence at the row this handle describes, if stored inline.
    pub(crate) fn inline(&self) -> Option<InlineRecurrence> {
        let StateStorage::Inline(buffer) = self.0.get() else {
            return None;
        };
        buffer.at(self.1)
    }

    /// Stage an inline recurrence into `slot` using `workspace`.
    pub(crate) fn stage_inline(
        slot: &mut Option<Self>,
        init: InlineRecurrence,
        workspace: &mut StateWorkspace,
    ) -> Result<()> {
        let reusable = slot.as_mut().and_then(Self::inline_mut).is_some();
        let needed = if reusable {
            0
        } else {
            Self::INLINE_HEADER_BYTES
        };
        let resident = slot
            .as_ref()
            .filter(|state| !workspace.owns(&state.0))
            .map_or(0, Self::allocated_bytes);
        let mut reservation = workspace.claim_with_resident(0, needed, resident)?;
        if !reusable {
            let buffer = reservation.alloc_box(InlineBuffer {
                state: init,
                staged: None,
            })?;
            let state = reservation.share(StateStorage::Inline(buffer))?;
            *slot = Some(Self(state, RingRow::Last, false));
        } else {
            let state = slot.as_mut().expect("exclusive state slot");
            state.1 = RingRow::Last;
            let buffer = state.inline_mut().expect("exclusive inline slot");
            buffer.staged = None;
            buffer.state = init;
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    pub(super) fn stage_inline_copy(
        slot: &mut Option<Self>,
        session: InlineRecurrence,
        resident: u128,
        workspace: &AdmittedWorkspace,
    ) -> Result<()> {
        *slot = None;
        let mut workspace = state_workspace_for(
            "live continuation state",
            resident,
            Self::INLINE_HEADER_BYTES,
            workspace,
        )?;
        Self::stage_inline(slot, session, &mut workspace)
    }

    pub(crate) fn staging_inline(
        &mut self,
    ) -> Option<(InlineRecurrence, &mut Option<InlineRecurrence>)> {
        let row = self.1;
        let buffer = self.inline_mut()?;
        let session = buffer.at(row)?;
        Some((session, &mut buffer.staged))
    }

    fn inline_mut(&mut self) -> Option<&mut InlineBuffer> {
        let StateStorage::Inline(buffer) = self.0.get_mut()? else {
            return None;
        };
        Some(buffer)
    }

    /// The same session one row earlier, sharing this allocation.
    #[doc(hidden)]
    pub fn previous(&self) -> Option<Self> {
        let has_previous = match self.0.get() {
            StateStorage::Words(words) => words.previous.is_some(),
            StateStorage::WordSession(_) => true,
            StateStorage::Ring { buffer, .. } => buffer.has_previous(),
            StateStorage::Inline(buffer) => buffer.has_previous(),
        };
        (self.1 == RingRow::Last && has_previous).then(|| Self(self.0.clone(), RingRow::Previous, self.2))
    }

    pub(crate) fn same_allocation(&self, other: &Self) -> bool {
        self.0.identity() == other.0.identity()
    }

    pub(super) fn mark_forked(&mut self) {
        self.2 = true;
    }

    pub(super) fn charged_state_bytes(&self, budget: &MemoryBudget) -> u128 {
        if self.2 { 0 } else { budget.state_bytes(&self.0) }
    }

    pub(super) fn can_step_words(&mut self) -> bool {
        match self.0.get_mut() {
            Some(StateStorage::WordSession(_)) => true,
            Some(StateStorage::Words(words)) => {
                words.previous.as_ref().is_some_and(|before| match self.1 {
                    RingRow::Last => before.capacity() >= words.last.len(),
                    RingRow::Previous => words.last.capacity() >= before.len(),
                })
            }
            _ => false,
        }
    }

    pub(super) fn commit_words(&mut self, scratch: &mut WordScratch) {
        let next = scratch.words();
        match self.0.get_mut() {
            Some(StateStorage::WordSession(session)) => session.commit(self.1, next),
            Some(StateStorage::Words(words)) => {
                if self.1 == RingRow::Last {
                    std::mem::swap(
                        &mut words.last,
                        words.previous.as_mut().expect("prepared word session"),
                    );
                }
                assert!(
                    words.last.capacity() >= next.len(),
                    "prepared word session capacity"
                );
                words.last.clear();
                words.last.extend_from_slice(next);
            }
            _ => unreachable!("exclusive word session"),
        }
        self.1 = RingRow::Last;
    }

    pub(crate) fn commit_staged(&mut self) -> bool {
        let committed = if let Some(buffer) = self.ring_mut() {
            buffer.commit_staged()
        } else if let Some(buffer) = self.inline_mut() {
            buffer.commit_staged()
        } else {
            false
        };
        if committed {
            self.1 = RingRow::Last;
        }
        committed
    }

    pub(crate) fn discard_staged(&mut self) {
        if let Some(buffer) = self.ring_mut() {
            buffer.discard_staged();
        } else if let Some(buffer) = self.inline_mut() {
            buffer.discard_staged();
        }
    }

    #[doc(hidden)]
    pub fn allocated_bytes(&self) -> u128 {
        match self.0.get() {
            StateStorage::Words(words) => words.bytes(),
            StateStorage::WordSession(session) => {
                Self::FROZEN_HEADER_BYTES as u128 + vec_bytes(&session.words)
            }
            StateStorage::Ring { bytes, .. } => *bytes,
            StateStorage::Inline(_) => Self::INLINE_HEADER_BYTES,
        }
    }

    #[doc(hidden)]
    pub fn resident_bytes<const N: usize>(states: [Option<&Self>; N]) -> u128 {
        states
            .iter()
            .enumerate()
            .filter_map(|(i, state)| {
                let state = (*state)?;
                (!states[..i]
                    .iter()
                    .flatten()
                    .any(|prior| prior.0.identity() == state.0.identity()))
                .then(|| state.allocated_bytes())
            })
            .sum()
    }

    pub(super) fn ring_mut(&mut self) -> Option<&mut RingBuffer> {
        let StateStorage::Ring { buffer, .. } = self.0.get_mut()? else {
            return None;
        };
        Some(buffer)
    }

    pub(in crate::live) fn ring_is_exclusive(&mut self) -> bool {
        self.ring_mut().is_some()
    }

    pub(in crate::live) fn exclusive_ring(
        &mut self,
        next_snapshot_words: usize,
    ) -> Option<RingStep<'_>> {
        let row = self.1;
        Some(self.ring_mut()?.step(row, next_snapshot_words))
    }

    pub(in crate::live) fn open_ring(
        &self,
        layouts: &[RingLayout],
        decode: impl for<'a> FnOnce(&'a [f64], &mut [RingSeed<'a>]) -> Option<()>,
        encode: RingEncode,
        resident: u128,
        workspace: &AdmittedWorkspace,
    ) -> Result<Option<Self>> {
        if layouts.is_empty() {
            return Ok(None);
        }
        let shared = match self.0.get() {
            StateStorage::Ring { buffer, .. } => {
                if !buffer.matches_layouts(layouts) {
                    return Ok(None);
                }
                Some(buffer.snapshot(self.1))
            }
            _ => None,
        };
        let ring_bytes = RingBuffer::required_bytes(layouts)?;
        let words = if shared.is_none() {
            let extra = resident.saturating_sub(self.workspace_resident(workspace));
            Some(self.snapshot_in(extra, workspace)?)
        } else {
            None
        };
        let seed_bytes = layouts.len() as u128 * RingLayout::SEED_BYTES_PER_NODE;
        let total_ring_bytes = ring_bytes.saturating_add(Self::FROZEN_HEADER_BYTES as u128);
        let mut workspace = state_workspace_for(
            "rolling continuation state",
            resident,
            seed_bytes.saturating_add(total_ring_bytes),
            workspace,
        )?;
        let (mut seeds, _seed_charge) = {
            let mut reservation = workspace.claim(layouts.len(), seed_bytes)?;
            let mut seeds = reservation.alloc_vec(layouts.len())?;
            seeds.resize(layouts.len(), RingSeed::default());
            (seeds, reservation.charge())
        };
        let mut reservation = workspace.claim(layouts.len(), total_ring_bytes)?;
        if let Some(shared) = shared {
            for (index, seed) in seeds.iter_mut().enumerate() {
                let node = shared.node(index).expect("matched rolling layouts");
                *seed = RingSeed {
                    tails: node.tails,
                    positions: node.positions,
                    kernel: node.kernel,
                    ..RingSeed::default()
                };
            }
        } else if decode(
            words.as_deref().expect("canonical rolling state"),
            &mut seeds,
        )
        .is_none()
        {
            return Ok(None);
        }
        let Some(buffer) = RingBuffer::open(
            layouts,
            &seeds,
            self.snapshot_len(),
            encode,
            &mut reservation,
        )?
        else {
            return Ok(None);
        };
        Self::own_ring(buffer, reservation).map(Some)
    }

    pub(crate) fn kernel_ring_in_workspace(
        last: &[f64],
        previous: Option<&[f64]>,
        snapshot_words: usize,
        encode: RingEncode,
        workspace: &mut StateWorkspace,
    ) -> Result<[Option<Self>; 2]> {
        if previous.is_some_and(|words| words.len() != last.len()) {
            return Err(VolasError::Value(
                "rolling kernel endpoints have different widths".into(),
            ));
        }
        let layouts = [RingLayout {
            reach: 0,
            slots: 0,
            kernel_words: last.len(),
        }];
        let bytes =
            RingBuffer::required_bytes(&layouts)?.saturating_add(Self::FROZEN_HEADER_BYTES as u128);
        let mut reservation = workspace.claim(1, bytes)?;
        let buffer =
            RingBuffer::from_kernels(last, previous, snapshot_words, encode, &mut reservation)?;
        let last = Self::own_ring(buffer, reservation)?;
        let previous = last.previous();
        Ok([Some(last), previous])
    }

    fn own_ring(buffer: RingBuffer, mut reservation: StateReservation<'_>) -> Result<Self> {
        let bytes = Self::FROZEN_HEADER_BYTES as u128 + buffer.allocated_bytes();
        let buffer = reservation.alloc_box(buffer)?;
        reservation
            .share(StateStorage::Ring { buffer, bytes })
            .map(|state| Self(state, RingRow::Last, false))
    }

    /// Freeze `words` into an admitted [`StateBuffer`] charged to `budget`.
    #[doc(hidden)]
    pub fn try_from_in(words: &[f64], budget: &mut MemoryBudget) -> Result<Self> {
        let payload = (words.len() as u128).saturating_mul(std::mem::size_of::<f64>() as u128);
        let mut workspace = StateWorkspace::admit(
            "frozen continuation state",
            0,
            Self::FROZEN_HEADER_BYTES as u128 + payload,
            budget,
        )?;
        let [Some(state), None] = Self::copy_word_pair_in([Some(words), None], &mut workspace)?
        else {
            unreachable!("single word slice always yields one state buffer")
        };
        Ok(state)
    }

    #[cfg(all(test, volas_test_work))]
    pub(super) fn is_released(&self) -> impl Fn() -> bool + use<> {
        self.0.is_released()
    }
}

impl TryFrom<Vec<f64>> for StateBuffer {
    type Error = VolasError;

    fn try_from(words: Vec<f64>) -> Result<Self> {
        let mut workspace = StateWorkspace::admit_host(
            "frozen continuation state",
            0,
            Self::FROZEN_HEADER_BYTES as u128 + vec_bytes(&words),
        )?;
        Self::from_words_in(words, &mut workspace)
    }
}

#[cfg(test)]
#[cfg(volas_test_work)]
mod tests {
    use super::*;

    #[test]
    fn inline_state_buffer_releases_and_projects_previous() {
        let mut workspace = StateWorkspace::admit_host(
            "inline state test",
            0,
            StateBuffer::INLINE_HEADER_BYTES * 2,
        )
        .unwrap();
        let mut slot = None;
        let rec = InlineRecurrence::from_words(&[1.0, 2.0], Some(&[0.5, 1.5]));
        StateBuffer::stage_inline(&mut slot, rec, &mut workspace).unwrap();
        let current = slot.take().unwrap();
        let released = current.is_released();
        let prev = current.previous().unwrap();
        assert!(current.same_allocation(&prev));
        let mut budget = MemoryBudget::host_default();
        assert_eq!(&*current.snapshot(0, &mut budget).unwrap(), &[1.0, 2.0]);
        assert_eq!(&*prev.snapshot(0, &mut budget).unwrap(), &[0.5, 1.5]);
        drop(current);
        assert!(!released());
        drop(prev);
        assert!(released());
    }

    #[test]
    fn word_pair_shares_allocation_and_releases_when_both_drop() {
        let [last, prev] =
            StateBuffer::word_pair([Some(vec![3.0, 4.0]), Some(vec![1.0, 2.0])], 0).unwrap();
        let last = last.unwrap();
        let prev = prev.unwrap();
        assert!(last.same_allocation(&prev));
        assert_eq!(last.words(), Some([3.0, 4.0].as_slice()));
        assert_eq!(prev.words(), Some([1.0, 2.0].as_slice()));
        let released = last.is_released();
        drop(last);
        assert!(!released());
        drop(prev);
        assert!(released());
    }
}
