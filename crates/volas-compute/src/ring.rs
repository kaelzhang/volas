//! Mirrored circular tails for the two committed endpoints and one trial row.
#![allow(dead_code)]

use volas_core::materialization::capacity_overflow;
use volas_core::materialization::state::StateReservation;
use volas_core::{Result, VolasError};
use volas_numeric::state_words::decode_unsigned;

#[cfg(volas_test_work)]
thread_local! {
    static STAGED_WORDS: std::cell::Cell<Option<[usize; 2]>> = const { std::cell::Cell::new(None) };
}

/// Observe the continuation storage reads and writes during staging.
#[cfg(volas_test_work)]
#[doc(hidden)]
pub fn measure_ring_traffic<T>(step: impl FnOnce() -> T) -> (T, [usize; 2]) {
    struct Restore(Option<[usize; 2]>);
    impl Drop for Restore {
        fn drop(&mut self) { STAGED_WORDS.set(self.0); }
    }
    let _restore = Restore(STAGED_WORDS.replace(Some([0, 0])));
    let result = step();
    (result, STAGED_WORDS.get().expect("rolling traffic counter"))
}

#[cfg(volas_test_work)]
fn record_traffic(reads: usize, writes: usize) {
    if let Some([read, written]) = STAGED_WORDS.get() {
        STAGED_WORDS.set(Some([read + reads, written + writes]));
    }
}

fn vec_bytes<T>(values: &Vec<T>) -> u128 {
    values.capacity() as u128 * std::mem::size_of::<T>() as u128
}

/// Endpoint selector matching the two committed projections of a continuation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RingRow {
    Last,
    Previous,
}

pub(crate) type RingEncode = for<'a> fn(RingSnapshot<'a>, &mut [f64]) -> Result<()>;

/// Storage for a node with equally sized tails in its first `slots` operands.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RingLayout {
    pub reach: usize,
    pub slots: u8,
    pub kernel_words: usize,
}

impl RingLayout {
    /// Number of node descriptors a cache step can hold inline.
    #[doc(hidden)]
    pub const INLINE_NODES: usize = 16;

    /// Transient decoder view admitted per node when opening a continuation.
    pub const SEED_BYTES_PER_NODE: u128 = std::mem::size_of::<RingSeed<'static>>() as u128;

    /// Fixed cost of the ring holder itself, paid once for the whole continuation.
    pub const HEADER_BYTES: u128 = std::mem::size_of::<RingBuffer>() as u128;

    /// Retained bytes for this node, including both mirrors, staging and undo.
    pub fn live_bytes(&self) -> Result<u128> {
        let words = self.storage_words()?;
        Ok(std::mem::size_of::<Node>() as u128
            + words as u128 * std::mem::size_of::<f64>() as u128
            + self.journal_words()? as u128 * std::mem::size_of::<u32>() as u128
            + self.bitmap_words()? as u128 * std::mem::size_of::<u32>() as u128)
    }

    fn storage_words(self) -> Result<usize> {
        if self.slots > 8 {
            return Err(VolasError::Value("too many rolling state operands".into()));
        }
        self.reach.checked_add(3)
            .and_then(|span| span.checked_mul(2 * (usize::from(self.slots) + 1)))
            .and_then(|tails| tails.checked_add(self.kernel_words.checked_mul(3)?))
            .ok_or_else(|| capacity_overflow("rolling state"))
    }

    fn bitmap_words(self) -> Result<usize> {
        self.reach.checked_add(3).and_then(|span| span.checked_mul(2))
            .and_then(|cells| cells.div_ceil(32).checked_mul(usize::from(self.slots)))
            .ok_or_else(|| capacity_overflow("rolling validity"))
    }

    fn journal_index_words(self) -> usize {
        // Entries address one kernel. Large kernels can still use full-width indices.
        if u32::try_from(self.kernel_words).is_ok() { 1 } else { 2 }
    }

    fn journal_words(self) -> Result<usize> {
        self.kernel_words.checked_mul(3 * self.journal_index_words())
            .ok_or_else(|| capacity_overflow("rolling journal"))
    }

    fn span(self) -> usize { self.reach + 3 }
}

/// Chronological values and their validity, borrowed from a snapshot or a live ring.
#[derive(Clone, Copy)]
pub(crate) struct RingTail<'a> {
    values: &'a [f64],
    validity: TailValidity<'a>,
}

#[derive(Clone, Copy)]
enum TailValidity<'a> {
    Snapshot(&'a [f64]),
    Live { words: &'a [u32], offset: usize },
}

impl<'a> RingTail<'a> {
    pub fn from_snapshot(values: &'a [f64], validity: &'a [f64]) -> Result<Self> {
        let extra = values.len() % 32;
        if validity.len() != values.len().div_ceil(32)
            || validity.iter().any(|&word| (word as u32 as f64).to_bits() != word.to_bits())
            || (extra != 0 && validity.last().is_some_and(|&word| (word as u32) >> extra != 0))
        {
            return Err(VolasError::Value("invalid rolling state validity words".into()));
        }
        Ok(Self { values, validity: TailValidity::Snapshot(validity) })
    }

    pub fn len(&self) -> usize { self.values.len() }

    pub fn is_empty(&self) -> bool { self.values.is_empty() }

    pub fn get(&self, index: usize) -> Option<Option<f64>> {
        if index >= self.len() {
            return None;
        }
        let valid = match self.validity {
            TailValidity::Snapshot(words) => (words[index / 32] as u32) & (1 << (index % 32)) != 0,
            TailValidity::Live { words, offset } => bit(words, offset + index),
        };
        #[cfg(volas_test_work)]
        record_traffic(1 + usize::from(valid), 0);
        Some(valid.then(|| self.values[index]))
    }

    fn back(&self, back: usize) -> Option<Option<f64>> {
        self.get(self.len().checked_sub(back)?.checked_sub(1)?)
    }
}

fn bit(words: &[u32], at: usize) -> bool {
    words[at / 32] & (1 << (at % 32)) != 0
}

fn set_bit(words: &mut [u32], at: usize, present: bool) {
    let mask = 1 << (at % 32);
    let word = &mut words[at / 32];
    *word = (*word & !mask) | if present { mask } else { 0 };
    #[cfg(volas_test_work)]
    record_traffic(1, 1);
}

pub(crate) struct RingOperands<'a> {
    pub tails: [Option<RingTail<'a>>; 8],
    pub positions: &'a [f64],
    pub prev_kernel: &'a [f64],
    pub next_kernel: &'a mut [f64],
    /// The index of the entering row in the operand views.
    pub count: usize,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct RingSeed<'a> {
    pub tails: [Option<RingTail<'a>>; 8],
    pub positions: &'a [f64],
    pub kernel: &'a [f64],
    /// Rebuild an admitted kernel suffix from authenticated retained rows.
    #[doc(hidden)]
    pub initialize_suffix: Option<fn(RingSeed<'_>, &mut [f64])>,
}

impl RingSeed<'_> {
    fn fits(self, layout: RingLayout) -> bool {
        let count = self.positions.len();
        self.kernel.len() <= layout.kernel_words && count <= layout.reach
            && self.positions.iter().all(|&word| decode_unsigned(word).is_some())
            && self.positions.windows(2).all(|rows| rows[0] < rows[1])
            && self.tails.iter().enumerate().all(|(slot, tail)| {
                if slot < usize::from(layout.slots) {
                    tail.is_some_and(|tail| tail.len() == count)
                } else {
                    tail.is_none()
                }
            })
    }
}

#[derive(Clone, Copy, Default)]
struct Cursor {
    next: usize,
    count: usize,
    kernel: u8,
}

struct Trial {
    cursor: Cursor,
    undo: Option<Undo>,
    edits: Edits,
}

#[derive(Clone, Copy, Default)]
struct Edits {
    prefix: usize,
    sparse: usize,
}

#[derive(Clone, Copy)]
struct Journal {
    offset: usize,
    index_words: usize,
}

impl Journal {
    // The first two fields store the committed and trial lists. The third maps a
    // kernel word to its trial-list entry for constant-time membership checks.
    const TRIAL_INDEX: usize = 2;

    fn get(self, words: &[u32], entry: usize, field: usize) -> usize {
        let at = self.offset + (3 * entry + field) * self.index_words;
        let low = words[at];
        if self.index_words == 1 { return low as usize; }
        (u64::from(low) | (u64::from(words[at + 1]) << 32)) as usize
    }

    fn set(self, words: &mut [u32], entry: usize, field: usize, index: usize) {
        let at = self.offset + (3 * entry + field) * self.index_words;
        words[at] = index as u32;
        if self.index_words == 2 {
            words[at + 1] = ((index as u64) >> 32) as u32;
        }
    }
}

impl Edits {
    fn contains(self, journal: Journal, indices: &[u32], side: usize, word: usize) -> bool {
        let index = journal.get(indices, word, Journal::TRIAL_INDEX);
        #[cfg(volas_test_work)]
        record_traffic(1 + usize::from(index < self.sparse), 0);
        index < self.sparse && journal.get(indices, index, side) == word
    }

    fn insert(&mut self, journal: Journal, indices: &mut [u32], side: usize, word: usize) {
        if word >= self.prefix && !self.contains(journal, indices, side, word) {
            // A stale index is ignored unless it points back into the active list.
            journal.set(indices, word, Journal::TRIAL_INDEX, self.sparse);
            journal.set(indices, self.sparse, side, word);
            self.sparse += 1;
            #[cfg(volas_test_work)]
            record_traffic(0, 2);
        }
    }

    fn copy(self, journal: Journal, indices: &[u32], side: usize, words: &mut [f64], from: usize, to: usize) {
        words.copy_within(from..from + self.prefix, to);
        for index in 0..self.sparse {
            let word = journal.get(indices, index, side);
            if word >= self.prefix {
                words[to + word] = words[from + word];
                #[cfg(volas_test_work)]
                record_traffic(1, 1);
            }
        }
        #[cfg(volas_test_work)]
        record_traffic(self.prefix + self.sparse, self.prefix);
    }
}

struct Undo {
    cell: usize,
    values: [f64; 8],
    present: [bool; 8],
    position: f64,
}

struct Node {
    layout: RingLayout,
    offset: usize,
    bitmap_offset: usize,
    edit_offset: usize,
    kernel_len: usize,
    last: Cursor,
    previous: Cursor,
    trial: Option<Trial>,
    /// Differences between the committed endpoints, in the other journal list.
    committed_edits: Edits,
    trial_side: usize,
}

impl Node {
    fn journal(&self) -> Journal {
        Journal { offset: self.edit_offset, index_words: self.layout.journal_index_words() }
    }

    fn cursor(&self, row: RingRow) -> Cursor {
        match row {
            RingRow::Last => self.last,
            RingRow::Previous => self.previous,
        }
    }

    fn seed(&mut self, seed: RingSeed<'_>, words: &mut [f64], validity: &mut [u32]) {
        self.last.count = seed.positions.len();
        self.last.next = self.last.count;
        self.kernel_len = if seed.initialize_suffix.is_some() {
            self.layout.kernel_words
        } else {
            seed.kernel.len()
        };
        let span = self.layout.span();
        for (slot, tail) in seed.tails.iter().enumerate() {
            if let Some(tail) = tail {
                let first = self.track(slot);
                let bits = &mut validity[self.bitmap_track(slot)..];
                for index in 0..tail.len() {
                    let value = tail.get(index).expect("admitted seed");
                    words[first + index] = tail.values[index];
                    words[first + index + span] = tail.values[index];
                    set_bit(bits, index, value.is_some());
                    set_bit(bits, index + span, value.is_some());
                }
                #[cfg(volas_test_work)]
                record_traffic(tail.len(), 2 * tail.len());
            }
        }
        let first = self.track(usize::from(self.layout.slots));
        words[first..][..seed.positions.len()].copy_from_slice(seed.positions);
        words[first + span..][..seed.positions.len()].copy_from_slice(seed.positions);
        let kernel = self.kernel_at();
        words[kernel..][..seed.kernel.len()].copy_from_slice(seed.kernel);
        let previous = self.kernel_slot(self.previous.kernel);
        if let Some(initialize) = seed.initialize_suffix {
            initialize(seed, &mut words[kernel + seed.kernel.len()..kernel + self.kernel_len]);
        }
        words.copy_within(kernel..kernel + self.kernel_len, previous);
        #[cfg(volas_test_work)]
        record_traffic(seed.positions.len() + 2 * self.kernel_len, 2 * seed.positions.len() + 2 * self.kernel_len);
    }

    fn track(&self, slot: usize) -> usize {
        self.offset + slot * self.layout.span() * 2
    }

    fn bitmap_track(&self, slot: usize) -> usize {
        self.bitmap_offset + slot * (self.layout.span() * 2).div_ceil(32)
    }

    fn kernel_at(&self) -> usize {
        self.track(usize::from(self.layout.slots) + 1)
    }

    fn kernel_slot(&self, slot: u8) -> usize {
        self.kernel_at() + usize::from(slot) * self.layout.kernel_words
    }

    fn first(&self, cursor: Cursor) -> usize {
        let span = self.layout.span();
        (span + cursor.next - cursor.count) % span
    }

    fn tail<'a>(&self, words: &'a [f64], validity: &'a [u32], slot: usize, cursor: Cursor) -> Option<RingTail<'a>> {
        if slot >= usize::from(self.layout.slots) {
            return None;
        }
        let offset = self.first(cursor);
        Some(RingTail {
            values: &words[self.track(slot) + offset..][..cursor.count],
            validity: TailValidity::Live { words: &validity[self.bitmap_track(slot)..], offset },
        })
    }

    fn positions<'a>(&self, words: &'a [f64], cursor: Cursor) -> &'a [f64] {
        &words[self.track(usize::from(self.layout.slots)) + self.first(cursor)..][..cursor.count]
    }

    fn kernel<'a>(&self, words: &'a [f64], cursor: Cursor) -> &'a [f64] {
        let start = self.kernel_slot(cursor.kernel);
        &words[start..start + self.kernel_len]
    }

    fn commit(&mut self, from: RingRow, words: &mut [f64], indices: &[u32]) {
        let trial = self.trial.take().expect("each rolling node staged");
        let base = self.cursor(from);
        let other = match from {
            RingRow::Last => self.previous,
            RingRow::Previous => self.last,
        };
        let mut next = trial.cursor;
        if trial.edits.prefix < self.kernel_len {
            // Reuse the superseded endpoint. Only differences from the base and
            // this trial have to be written for its kernel to be complete.
            let target = self.kernel_slot(other.kernel);
            let journal = self.journal();
            self.committed_edits.copy(
                journal, indices, 1 - self.trial_side, words, self.kernel_slot(base.kernel), target,
            );
            trial.edits.copy(journal, indices, self.trial_side, words, self.kernel_slot(next.kernel), target);
            next.kernel = other.kernel;
        }
        self.committed_edits = trial.edits;
        self.trial_side = 1 - self.trial_side;
        next.count = next.count.min(self.layout.reach);
        self.previous = base;
        self.last = next;
    }

    fn discard(&mut self, words: &mut [f64], validity: &mut [u32]) {
        // Dropping the trial closes its journal list and hides its kernel words.
        let Some(undo) = self.trial.take().and_then(|trial| trial.undo) else { return; };
        let span = self.layout.span();
        let slots = usize::from(self.layout.slots);
        for slot in 0..slots {
            let at = self.track(slot) + undo.cell;
            words[at] = undo.values[slot];
            words[at + span] = undo.values[slot];
            let bits = &mut validity[self.bitmap_track(slot)..];
            set_bit(bits, undo.cell, undo.present[slot]);
            set_bit(bits, undo.cell + span, undo.present[slot]);
        }
        let at = self.track(slots) + undo.cell;
        words[at] = undo.position;
        words[at + span] = undo.position;
        #[cfg(volas_test_work)]
        record_traffic(0, 2 * slots + 2);
    }
}

/// A read-only node of one committed endpoint.
pub(crate) struct RingNode<'a> {
    pub layout: RingLayout,
    pub tails: [Option<RingTail<'a>>; 8],
    pub positions: &'a [f64],
    pub kernel: &'a [f64],
    pub count: usize,
    pub cursor: usize,
}

/// The logical, oldest-first spans presented to the canonical encoder.
#[derive(Clone, Copy)]
pub(crate) struct RingSnapshot<'a> {
    buffer: &'a RingBuffer,
    row: RingRow,
}

impl<'a> RingSnapshot<'a> {
    pub fn len(&self) -> usize { self.buffer.nodes.len() }
    pub fn is_empty(&self) -> bool { self.buffer.nodes.is_empty() }

    pub fn node(&self, index: usize) -> Option<RingNode<'a>> {
        let node = self.buffer.nodes.get(index)?;
        let cursor = node.cursor(self.row);
        let words = &self.buffer.words;
        Some(RingNode {
            layout: node.layout,
            tails: std::array::from_fn(|slot| node.tail(words, &self.buffer.validity, slot, cursor)),
            positions: node.positions(words, cursor),
            kernel: node.kernel(words, cursor),
            count: cursor.count,
            cursor: cursor.next,
        })
    }
}

pub(crate) struct RingBuffer {
    nodes: Vec<Node>,
    words: Vec<f64>,
    validity: Vec<u32>,
    journal: Vec<u32>,
    snapshot_words: [usize; 2],
    encode: RingEncode,
    has_previous: bool,
    staged: Option<(RingRow, usize)>,
}

impl RingBuffer {
    /// Total bytes required for `layouts` (including `RingLayout::HEADER_BYTES`).
    pub fn required_bytes(layouts: &[RingLayout]) -> Result<u128> {
        Ok(RingCapacity::new(layouts)?.bytes)
    }

    /// Validate that `seeds` fit `layouts` and construct a `RingBuffer` inside `reservation`.
    pub fn open(
        layouts: &[RingLayout],
        seeds: &[RingSeed<'_>],
        snapshot_words: usize,
        encode: RingEncode,
        reservation: &mut StateReservation<'_>,
    ) -> Result<Option<Self>> {
        if layouts.is_empty() || layouts.len() != seeds.len() {
            return Ok(None);
        }
        if !seeds.iter().zip(layouts).all(|(seed, layout)| seed.fits(*layout)) {
            return Ok(None);
        }
        let capacity = RingCapacity::new(layouts)?;
        capacity.seed(layouts, seeds, snapshot_words, encode, reservation).map(Some)
    }

    /// Install already validated `last` and optional `previous` tail-free kernels into one ring.
    pub fn from_kernels(
        last: &[f64],
        previous: Option<&[f64]>,
        snapshot_words: usize,
        encode: RingEncode,
        reservation: &mut StateReservation<'_>,
    ) -> Result<Self> {
        if previous.is_some_and(|words| words.len() != last.len()) {
            return Err(VolasError::Value("rolling kernel endpoints have different widths".into()));
        }
        let layouts = [RingLayout { reach: 0, slots: 0, kernel_words: last.len() }];
        let capacity = RingCapacity::new(&layouts)?;
        let seed = RingSeed { kernel: last, ..RingSeed::default() };
        let mut buffer = capacity.seed(&layouts, &[seed], snapshot_words, encode, reservation)?;
        if let Some(previous) = previous {
            let node = &mut buffer.nodes[0];
            let at = node.kernel_slot(node.previous.kernel);
            buffer.words[at..][..previous.len()].copy_from_slice(previous);
            // The supplied endpoints may differ at any word.
            node.committed_edits.prefix = node.kernel_len;
            buffer.snapshot_words[1] = snapshot_words;
            buffer.has_previous = true;
        }
        Ok(buffer)
    }

    pub fn snapshot_len(&self, row: RingRow) -> usize {
        self.snapshot_words[if row == RingRow::Last { 0 } else { 1 }]
    }

    pub fn write_snapshot(&self, row: RingRow, output: &mut [f64]) -> Result<()> {
        (self.encode)(RingSnapshot { buffer: self, row }, output)
    }

    pub fn snapshot(&self, row: RingRow) -> RingSnapshot<'_> {
        RingSnapshot { buffer: self, row }
    }

    pub fn matches_layouts(&self, layouts: &[RingLayout]) -> bool {
        self.nodes.len() == layouts.len()
            && self.nodes.iter().zip(layouts).all(|(node, layout)| node.layout == *layout)
    }

    pub fn has_previous(&self) -> bool { self.has_previous }

    pub fn commit_staged(&mut self) -> bool {
        let Some((from, width)) = self.staged.take() else { return false; };
        for node in &mut self.nodes {
            node.commit(from, &mut self.words, &self.journal);
        }
        self.snapshot_words = [width, self.snapshot_len(from)];
        self.has_previous = true;
        true
    }

    pub fn discard_staged(&mut self) {
        self.staged = None;
        for node in &mut self.nodes {
            node.discard(&mut self.words, &mut self.validity);
        }
    }

    pub fn allocated_bytes(&self) -> u128 {
        RingLayout::HEADER_BYTES
            + vec_bytes(&self.nodes)
            + vec_bytes(&self.words)
            + vec_bytes(&self.validity)
            + vec_bytes(&self.journal)
    }

    /// Begin an exclusive staging transaction against `row`.
    pub fn step(&mut self, row: RingRow, next_snapshot_words: usize) -> RingStep<'_> {
        RingStep { buffer: self, row, next_snapshot_words, prepared: false }
    }
}

/// The private staging of a single rolling row.
pub(crate) struct RingStep<'a> {
    buffer: &'a mut RingBuffer,
    row: RingRow,
    next_snapshot_words: usize,
    prepared: bool,
}

impl RingStep<'_> {
    pub fn matches(&self, layouts: &[RingLayout]) -> bool {
        self.buffer.matches_layouts(layouts)
    }

    /// Write the entering operand in each mirror. Its old cell is kept for rollback.
    pub fn push_row(&mut self, node: usize, absolute: usize, values: [Option<f64>; 8]) -> Result<()> {
        self.begin(node, Some((absolute, values)))
    }

    /// Stage a row with no change to the selected endpoint, discarding any trial input.
    pub fn hold_row(&mut self, node: usize) -> Result<()> {
        if let Some(node) = self.buffer.nodes.get_mut(node) {
            node.discard(&mut self.buffer.words, &mut self.buffer.validity);
        }
        self.begin(node, None)
    }

    /// Last retained value of a committed operand.
    pub fn prior_value(&self, index: usize, slot: usize, back: usize) -> Option<Option<f64>> {
        let node = self.buffer.nodes.get(index)?;
        node.tail(&self.buffer.words, &self.buffer.validity, slot, node.cursor(self.row))?.back(back)
    }

    fn begin(&mut self, index: usize, entry: Option<(usize, [Option<f64>; 8])>) -> Result<()> {
        let node = self.buffer.nodes.get_mut(index).filter(|node| node.trial.is_none())
            .ok_or_else(|| VolasError::Value("rolling state node cannot stage a row".into()))?;
        let prior = node.cursor(self.row);
        if let Some((absolute, values)) = entry {
            let last = node.positions(&self.buffer.words, prior).last().copied();
            if decode_unsigned(absolute as f64) != Some(absolute)
                || last.is_some_and(|last| last >= absolute as f64)
                || values[usize::from(node.layout.slots)..].iter().any(Option::is_some)
            {
                return Err(VolasError::Value("invalid entering rolling state row".into()));
            }
            #[cfg(volas_test_work)]
            record_traffic(usize::from(last.is_some()), 0);
        }
        let spare = (0..3).find(|&slot| slot != node.last.kernel && slot != node.previous.kernel)
            .expect("a rolling kernel has a spare slot");
        let mut cursor = Cursor { kernel: spare, ..prior };
        let undo = entry.map(|(absolute, values)| {
            let span = node.layout.span();
            cursor.next = (prior.next + 1) % span;
            cursor.count += 1;
            let slots = usize::from(node.layout.slots);
            let at = node.track(slots) + prior.next;
            let mut undo = Undo { cell: prior.next, values: [0.0; 8], present: [false; 8], position: self.buffer.words[at] };
            self.buffer.words[at] = absolute as f64;
            self.buffer.words[at + span] = absolute as f64;
            for (slot, value) in values.into_iter().take(slots).enumerate() {
                let at = node.track(slot) + prior.next;
                let bits = &mut self.buffer.validity[node.bitmap_track(slot)..];
                undo.values[slot] = self.buffer.words[at];
                undo.present[slot] = bit(bits, prior.next);
                self.buffer.words[at] = value.unwrap_or(0.0);
                self.buffer.words[at + span] = value.unwrap_or(0.0);
                set_bit(bits, prior.next, value.is_some());
                set_bit(bits, prior.next + span, value.is_some());
            }
            #[cfg(volas_test_work)]
            record_traffic(2 * slots + 1, 2 * slots + 2);
            undo
        });
        node.trial = Some(Trial { cursor, undo, edits: Edits::default() });
        Ok(())
    }

    pub fn operands(&mut self, index: usize) -> Option<RingOperands<'_>> {
        let len = self.kernel_len(index)?;
        self.operands_prefix(index, len)
    }

    /// Borrow the staged tails and a contiguous prefix of the committed and trial kernels.
    /// The rest of the trial kernel remains accessible by word index.
    pub fn operands_prefix(&mut self, index: usize, len: usize) -> Option<RingOperands<'_>> {
        let node = self.buffer.nodes.get_mut(index)?;
        if len > node.kernel_len {
            return None;
        }
        let prev = node.cursor(self.row).kernel;
        let journal = node.journal();
        let width = node.layout.kernel_words;
        let kernel_at = node.kernel_at();
        let trial = node.trial.as_mut()?;
        let cursor = trial.cursor;
        let next = cursor.kernel;
        let from = kernel_at + usize::from(prev) * width;
        let to = kernel_at + usize::from(next) * width;
        let prefix = trial.edits.prefix;
        let words = &mut self.buffer.words;
        if len > prefix {
            if trial.edits.sparse == 0 {
                words.copy_within(from + prefix..from + len, to + prefix);
                #[cfg(volas_test_work)]
                record_traffic(len - prefix, len - prefix);
            } else {
                for word in prefix..len {
                    if !trial.edits.contains(journal, &self.buffer.journal, node.trial_side, word) {
                        words[to + word] = words[from + word];
                        #[cfg(volas_test_work)]
                        record_traffic(1, 1);
                    }
                }
            }
            trial.edits.prefix = len;
        }
        let (words, kernels) = words.split_at_mut(kernel_at);
        let words: &[f64] = words;
        let tails = std::array::from_fn(|slot| node.tail(words, &self.buffer.validity, slot, cursor));
        let positions = node.positions(words, cursor);
        let (prev_kernel, next_kernel) = if prev < next {
            let (early, late) = kernels.split_at_mut(usize::from(next) * width);
            (&early[usize::from(prev) * width..][..len], &mut late[..len])
        } else {
            let (early, late) = kernels.split_at_mut(usize::from(prev) * width);
            (&late[..len], &mut early[usize::from(next) * width..][..len])
        };
        Some(RingOperands { tails, positions, prev_kernel, next_kernel, count: node.cursor(self.row).count })
    }

    /// Read one candidate kernel word, taking an unwritten word from the selected endpoint.
    pub fn kernel_word(&self, index: usize, word: usize) -> Option<f64> {
        let node = self.buffer.nodes.get(index)?;
        let trial = node.trial.as_ref()?;
        if word >= node.kernel_len {
            return None;
        }
        let cursor = if word < trial.edits.prefix
            || trial.edits.contains(node.journal(), &self.buffer.journal, node.trial_side, word)
        {
            trial.cursor
        } else {
            node.cursor(self.row)
        };
        #[cfg(volas_test_work)]
        record_traffic(1, 0);
        Some(self.buffer.words[node.kernel_slot(cursor.kernel) + word])
    }

    /// Stage one kernel word in the admitted trial storage.
    pub fn set_kernel_word(&mut self, index: usize, word: usize, value: f64) -> Result<()> {
        let node = self.buffer.nodes.get_mut(index).filter(|node| word < node.kernel_len)
            .ok_or_else(|| VolasError::Value("invalid rolling kernel word".into()))?;
        let kernel_at = node.kernel_at();
        let journal = node.journal();
        let trial = node.trial.as_mut()
            .ok_or_else(|| VolasError::Value("rolling state node has no staged row".into()))?;
        trial.edits.insert(journal, &mut self.buffer.journal, node.trial_side, word);
        let at = kernel_at + usize::from(trial.cursor.kernel) * node.layout.kernel_words + word;
        self.buffer.words[at] = value;
        #[cfg(volas_test_work)]
        record_traffic(0, 1);
        Ok(())
    }

    /// Read a staged output, counting backward from the entering row.
    pub fn tail_value(&self, index: usize, slot: usize, back: usize) -> Option<Option<f64>> {
        let node = self.buffer.nodes.get(index)?;
        let cursor = node.trial.as_ref()?.cursor;
        if back >= node.layout.reach {
            return None;
        }
        node.tail(&self.buffer.words, &self.buffer.validity, slot, cursor)?.back(back)
    }

    pub fn tail_position(&self, index: usize, back: usize) -> Option<usize> {
        let node = self.buffer.nodes.get(index)?;
        let cursor = node.trial.as_ref()?.cursor;
        if back >= node.layout.reach {
            return None;
        }
        let positions = node.positions(&self.buffer.words, cursor);
        let word = *positions.get(positions.len().checked_sub(back)?.checked_sub(1)?)?;
        #[cfg(volas_test_work)]
        record_traffic(1, 0);
        decode_unsigned(word)
    }

    /// Size of the admitted kernel at the selected endpoint.
    pub fn kernel_len(&self, index: usize) -> Option<usize> {
        Some(self.buffer.nodes.get(index)?.kernel_len)
    }

    pub fn prepare(mut self) -> bool {
        self.prepared = self.buffer.nodes.iter().all(|node| node.trial.is_some());
        if self.prepared {
            self.buffer.staged = Some((self.row, self.next_snapshot_words));
        }
        self.prepared
    }
}

impl Drop for RingStep<'_> {
    fn drop(&mut self) {
        if !self.prepared {
            self.buffer.discard_staged();
        }
    }
}

struct RingCapacity {
    bytes: u128,
    words: usize,
    bitmap: usize,
    edits: usize,
}

impl RingCapacity {
    fn new(layouts: &[RingLayout]) -> Result<Self> {
        let mut capacity = Self { bytes: RingLayout::HEADER_BYTES, words: 0, bitmap: 0, edits: 0 };
        let overflow = || capacity_overflow("rolling state");
        for layout in layouts {
            capacity.bytes = capacity.bytes.checked_add(layout.live_bytes()?).ok_or_else(overflow)?;
            capacity.words = capacity.words.checked_add(layout.storage_words()?).ok_or_else(overflow)?;
            capacity.bitmap = capacity.bitmap.checked_add(layout.bitmap_words()?).ok_or_else(overflow)?;
            capacity.edits = capacity.edits.checked_add(layout.journal_words()?).ok_or_else(overflow)?;
        }
        use std::alloc::Layout;
        Layout::array::<Node>(layouts.len()).map_err(|_| overflow())?;
        Layout::array::<f64>(capacity.words).map_err(|_| overflow())?;
        Layout::array::<u32>(capacity.bitmap).map_err(|_| overflow())?;
        Layout::array::<u32>(capacity.edits).map_err(|_| overflow())?;
        Ok(capacity)
    }

    fn seed(
        self,
        layouts: &[RingLayout],
        seeds: &[RingSeed<'_>],
        snapshot_words: usize,
        encode: RingEncode,
        reservation: &mut StateReservation<'_>,
    ) -> Result<RingBuffer> {
        reservation.check_capacity(layouts.len(), self.bytes)?;
        let mut nodes = reservation.alloc_vec(layouts.len())?;
        let mut storage = reservation.alloc_vec(self.words)?;
        storage.resize(self.words, 0.0);
        let mut validity = reservation.alloc_vec(self.bitmap)?;
        validity.resize(self.bitmap, 0);
        let mut journal = reservation.alloc_vec(self.edits)?;
        journal.resize(self.edits, 0);
        let mut offset = 0;
        let mut bitmap_offset = 0;
        let mut edit_offset = 0;
        for (&layout, &seed) in layouts.iter().zip(seeds) {
            let mut node = Node {
                layout, offset, bitmap_offset, edit_offset, kernel_len: 0,
                last: Cursor::default(), previous: Cursor { kernel: 1, ..Cursor::default() }, trial: None,
                committed_edits: Edits::default(), trial_side: 0,
            };
            node.seed(seed, &mut storage, &mut validity);
            nodes.push(node);
            offset += layout.storage_words()?;
            bitmap_offset += layout.bitmap_words()?;
            edit_offset += layout.journal_words()?;
        }
        Ok(RingBuffer {
            nodes, words: storage, validity, journal, snapshot_words: [snapshot_words, 0],
            encode, has_previous: false, staged: None,
        })
    }
}

#[cfg(test)]
mod tests;
