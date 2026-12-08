//! Mirrored circular tails for the two committed endpoints and one trial row.

use crate::{Result, VolasError, materialization::{AdmittedWorkspace, StateWorkspace}};

use super::{Row, StateBuffer, StateStorage, vec_bytes};

#[cfg(debug_assertions)]
thread_local! {
    static STAGED_WORDS: std::cell::Cell<Option<[usize; 2]>> = const { std::cell::Cell::new(None) };
}

/// Observe the continuation storage reads and writes during staging.
#[cfg(debug_assertions)]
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

#[cfg(debug_assertions)]
pub(super) fn record_traffic(reads: usize, writes: usize) {
    if let Some([read, written]) = STAGED_WORDS.get() {
        STAGED_WORDS.set(Some([read + reads, written + writes]));
    }
}

type Encode = for<'a> fn(RingSnapshot<'a>, &mut [f64]);

/// Storage for a node with equally sized tails in its first `slots` operands.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RingLayout {
    pub reach: usize,
    pub slots: u8,
    pub kernel_words: usize,
}

impl RingLayout {
    /// Number of node descriptors a cache step can hold inline.
    #[doc(hidden)]
    pub const INLINE_NODES: usize = 16;

    /// Transient decoder view admitted per node when opening a continuation.
    pub const SEED_BYTES_PER_NODE: u128 = size_of::<RingSeed<'static>>() as u128;

    /// Fixed cost of the shared holder, paid once for the whole continuation.
    pub const HEADER_BYTES: u128 =
        (StateBuffer::FROZEN_HEADER_BYTES + size_of::<RingBuffer>()) as u128;

    /// Retained bytes for this node, including both mirrors, staging and undo.
    pub fn live_bytes(&self) -> Result<u128> {
        let words = self.storage_words()?;
        Ok(size_of::<Node>() as u128 + words as u128 * size_of::<f64>() as u128)
    }

    fn storage_words(self) -> Result<usize> {
        if self.slots > 8 {
            return Err(VolasError::Value("too many rolling state operands".into()));
        }
        self.reach.checked_add(3)
            .and_then(|span| span.checked_mul(2 * usize::from(self.slots)))
            .and_then(|tails| tails.checked_add(self.kernel_words.checked_mul(3)?))
            .ok_or_else(|| VolasError::Memory("rolling state capacity overflows".into()))
    }

    fn span(self) -> usize { self.reach + 3 }
}

pub struct RingOperands<'a> {
    pub tails: [Option<&'a [f64]>; 8],
    pub prev_kernel: &'a [f64],
    pub next_kernel: &'a mut [f64],
    /// The index of the entering row in the operand views.
    pub count: usize,
}

#[derive(Clone, Copy, Default)]
pub struct RingSeed<'a> {
    pub tails: [Option<&'a [f64]>; 8],
    pub kernel: &'a [f64],
}

impl RingSeed<'_> {
    fn fits(self, layout: RingLayout) -> bool {
        let count = self.count();
        self.kernel.len() <= layout.kernel_words && count <= layout.reach
            && self.tails.iter().enumerate().all(|(slot, tail)| {
                if slot < usize::from(layout.slots) {
                    tail.is_some_and(|tail| tail.len() == count)
                } else {
                    tail.is_none()
                }
            })
    }

    fn count(self) -> usize { self.tails[0].map_or(0, <[f64]>::len) }
}

#[derive(Clone, Copy, Default)]
struct Cursor {
    next: usize,
    count: usize,
    kernel: u8,
}

struct Trial {
    cursor: Cursor,
    undo: Option<(usize, [f64; 8])>,
}

struct Node {
    layout: RingLayout,
    offset: usize,
    kernel_len: usize,
    last: Cursor,
    previous: Cursor,
    trial: Option<Trial>,
}

impl Node {
    fn cursor(&self, row: Row) -> Cursor {
        match row {
            Row::Last => self.last,
            Row::Previous => self.previous,
        }
    }

    fn seed(&mut self, seed: RingSeed<'_>, words: &mut [f64]) {
        self.last.count = seed.count();
        self.last.next = self.last.count;
        self.kernel_len = seed.kernel.len();
        for (slot, tail) in seed.tails.iter().enumerate() {
            if let Some(tail) = tail {
                let first = self.offset + slot * self.layout.span() * 2;
                let mirror = first + self.layout.span();
                words[first..first + tail.len()].copy_from_slice(tail);
                words[mirror..mirror + tail.len()].copy_from_slice(tail);
                #[cfg(debug_assertions)]
                record_traffic(tail.len(), 2 * tail.len());
            }
        }
        let kernel = self.kernel_at();
        words[kernel..kernel + seed.kernel.len()].copy_from_slice(seed.kernel);
        #[cfg(debug_assertions)]
        record_traffic(seed.kernel.len(), seed.kernel.len());
    }

    fn kernel_at(&self) -> usize {
        self.offset + self.layout.span() * 2 * usize::from(self.layout.slots)
    }

    fn tail<'a>(&self, words: &'a [f64], slot: usize, cursor: Cursor) -> Option<&'a [f64]> {
        if slot >= usize::from(self.layout.slots) {
            return None;
        }
        let span = self.layout.span();
        let start = self.offset + slot * span * 2 + (span + cursor.next - cursor.count) % span;
        Some(&words[start..start + cursor.count])
    }

    fn kernel<'a>(&self, words: &'a [f64], cursor: Cursor) -> &'a [f64] {
        let start = self.kernel_at() + usize::from(cursor.kernel) * self.layout.kernel_words;
        &words[start..start + self.kernel_len]
    }

    fn discard(&mut self, words: &mut [f64]) {
        let Some((cell, old)) = self.trial.take().and_then(|trial| trial.undo) else { return; };
        let span = self.layout.span();
        #[cfg(debug_assertions)]
        record_traffic(0, 2 * usize::from(self.layout.slots));
        for (slot, value) in old.into_iter().take(usize::from(self.layout.slots)).enumerate() {
            let at = self.offset + slot * span * 2 + cell;
            words[at] = value;
            words[at + span] = value;
        }
    }
}

/// A read-only node of one committed endpoint.
pub struct RingNode<'a> {
    pub layout: RingLayout,
    pub tails: [Option<&'a [f64]>; 8],
    pub kernel: &'a [f64],
    pub count: usize,
    pub cursor: usize,
}

/// The logical, oldest-first spans presented to the canonical encoder.
pub struct RingSnapshot<'a> {
    buffer: &'a RingBuffer,
    row: Row,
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
            tails: std::array::from_fn(|slot| node.tail(words, slot, cursor)),
            kernel: node.kernel(words, cursor),
            count: cursor.count,
            cursor: cursor.next,
        })
    }
}

pub(super) struct RingBuffer {
    nodes: Vec<Node>,
    words: Vec<f64>,
    snapshot_words: usize,
    encode: Encode,
    has_previous: bool,
    staged_from: Option<Row>,
}

impl RingBuffer {
    pub(super) fn snapshot_len(&self) -> usize { self.snapshot_words }

    pub(super) fn write_snapshot(&self, row: Row, output: &mut [f64]) {
        (self.encode)(RingSnapshot { buffer: self, row }, output);
    }

    pub(super) fn has_previous(&self) -> bool { self.has_previous }

    pub(super) fn commit_staged(&mut self) -> bool {
        let Some(from) = self.staged_from.take() else { return false; };
        for node in &mut self.nodes {
            let mut next = node.trial.take().expect("each rolling node staged").cursor;
            next.count = next.count.min(node.layout.reach);
            node.previous = node.cursor(from);
            node.last = next;
        }
        self.has_previous = true;
        true
    }

    pub(super) fn discard_staged(&mut self) {
        self.staged_from = None;
        for node in &mut self.nodes {
            node.discard(&mut self.words);
        }
    }
}

/// The private staging of a single rolling row.
pub struct RingStep<'a> {
    buffer: &'a mut RingBuffer,
    row: Row,
    prepared: bool,
}

impl RingStep<'_> {
    pub(in crate::dataframe) fn matches(&self, layouts: &[RingLayout]) -> bool {
        self.buffer.nodes.len() == layouts.len()
            && self.buffer.nodes.iter().zip(layouts).all(|(node, layout)| node.layout == *layout)
    }

    /// Write the entering operand in each mirror. Its old cell is kept for rollback.
    pub fn push_row(&mut self, node: usize, values: [f64; 8]) -> Result<()> {
        self.begin(node, Some(values))
    }

    /// Stage a row with no change to the selected endpoint, discarding any trial input.
    pub fn hold_row(&mut self, node: usize) -> Result<()> {
        if let Some(node) = self.buffer.nodes.get_mut(node) {
            node.discard(&mut self.buffer.words);
        }
        self.begin(node, None)
    }

    /// Last retained value of a committed operand.
    pub fn prior_value(&self, index: usize, slot: usize) -> Option<f64> {
        let node = self.buffer.nodes.get(index)?;
        let value = *node.tail(&self.buffer.words, slot, node.cursor(self.row))?.last()?;
        #[cfg(debug_assertions)]
        record_traffic(1, 0);
        Some(value)
    }

    fn begin(&mut self, index: usize, values: Option<[f64; 8]>) -> Result<()> {
        let node = self.buffer.nodes.get_mut(index).filter(|node| node.trial.is_none())
            .ok_or_else(|| VolasError::Value("rolling state node cannot stage a row".into()))?;
        let prior = node.cursor(self.row);
        let spare = (0..3).find(|&slot| slot != node.last.kernel
            && (!self.buffer.has_previous || slot != node.previous.kernel))
            .expect("a rolling kernel has a spare slot");
        let offset = node.kernel_at();
        let width = node.layout.kernel_words;
        let start = offset + usize::from(prior.kernel) * width;
        self.buffer.words.copy_within(start..start + node.kernel_len, offset + usize::from(spare) * width);
        #[cfg(debug_assertions)]
        record_traffic(node.kernel_len, node.kernel_len);

        let mut cursor = Cursor { kernel: spare, ..prior };
        let undo = values.map(|values| {
            let span = node.layout.span();
            cursor.next = (prior.next + 1) % span;
            cursor.count += 1;
            let mut undo = [0.0; 8];
            #[cfg(debug_assertions)]
            record_traffic(usize::from(node.layout.slots), 2 * usize::from(node.layout.slots));
            for (slot, value) in values.into_iter().take(usize::from(node.layout.slots)).enumerate() {
                let at = node.offset + slot * span * 2 + prior.next;
                undo[slot] = self.buffer.words[at];
                self.buffer.words[at] = value;
                self.buffer.words[at + span] = value;
            }
            (prior.next, undo)
        });
        node.trial = Some(Trial { cursor, undo });
        Ok(())
    }

    pub fn operands(&mut self, index: usize) -> Option<RingOperands<'_>> {
        let node = self.buffer.nodes.get(index)?;
        let trial = node.trial.as_ref()?;
        let prev = node.cursor(self.row).kernel;
        let next = trial.cursor.kernel;
        let len = node.kernel_len;
        let width = node.layout.kernel_words;
        let kernel_at = node.kernel_at();
        let (words, kernels) = self.buffer.words.split_at_mut(kernel_at);
        let words: &[f64] = words;
        let tails = std::array::from_fn(|slot| node.tail(words, slot, trial.cursor));
        let (prev_kernel, next_kernel) = if prev < next {
            let (early, late) = kernels.split_at_mut(usize::from(next) * width);
            (&early[usize::from(prev) * width..][..len], &mut late[..len])
        } else {
            let (early, late) = kernels.split_at_mut(usize::from(prev) * width);
            (&late[..len], &mut early[usize::from(next) * width..][..len])
        };
        Some(RingOperands { tails, prev_kernel, next_kernel, count: node.cursor(self.row).count })
    }

    /// Read a staged output, counting backward from the entering row.
    pub fn tail_value(&self, index: usize, slot: usize, back: usize) -> Option<f64> {
        let node = self.buffer.nodes.get(index)?;
        let cursor = node.trial.as_ref()?.cursor;
        if back >= node.layout.reach {
            return None;
        }
        let tail = node.tail(&self.buffer.words, slot, cursor)?;
        let value = *tail.get(tail.len().checked_sub(back + 1)?)?;
        #[cfg(debug_assertions)]
        record_traffic(1, 0);
        Some(value)
    }

    /// Number of retained rows at the selected endpoint.
    pub fn prior_count(&self, index: usize) -> Option<usize> {
        Some(self.buffer.nodes.get(index)?.cursor(self.row).count)
    }

    /// Size of the admitted kernel at the selected endpoint.
    pub fn kernel_len(&self, index: usize) -> Option<usize> {
        Some(self.buffer.nodes.get(index)?.kernel_len)
    }

    pub(in crate::dataframe) fn prepare(mut self) -> bool {
        self.prepared = self.buffer.nodes.iter().all(|node| node.trial.is_some());
        if self.prepared {
            self.buffer.staged_from = Some(self.row);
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

impl StateBuffer {
    pub(super) fn ring_mut(&mut self) -> Option<&mut RingBuffer> {
        let StateStorage::Ring { buffer, .. } = self.0.get_mut()? else { return None; };
        Some(buffer)
    }

    pub(in crate::dataframe) fn ring_is_exclusive(&mut self) -> bool {
        self.ring_mut().is_some()
    }

    pub(in crate::dataframe) fn exclusive_ring(&mut self) -> Option<RingStep<'_>> {
        let row = self.1;
        Some(RingStep { buffer: self.ring_mut()?, row, prepared: false })
    }

    pub(in crate::dataframe) fn open_ring(
        &self, layouts: &[RingLayout], snapshot_words: usize,
        decode: impl for<'a> FnOnce(&'a [f64], &mut [RingSeed<'a>]) -> Option<()>,
        encode: Encode, resident: u128, workspace: Option<&AdmittedWorkspace>,
    ) -> Result<Option<Self>> {
        if layouts.is_empty() {
            return Ok(None);
        }
        let shared = match self.0.get() {
            StateStorage::Ring { buffer, .. } => Some(RingSnapshot { buffer, row: self.1 }),
            _ => None,
        };
        if shared.as_ref().is_some_and(|snapshot| {
            snapshot.len() != layouts.len()
                || snapshot.buffer.nodes.iter().zip(layouts).any(|(node, layout)| node.layout != *layout)
        }) {
            return Ok(None);
        }
        let mut bytes = RingLayout::HEADER_BYTES;
        let mut word_count = 0usize;
        for layout in layouts {
            bytes += layout.live_bytes()?;
            word_count = word_count.checked_add(layout.storage_words()?)
                .ok_or_else(|| VolasError::Memory("rolling state capacity overflows".into()))?;
        }
        let encoded = if workspace.is_none() && shared.is_none() && self.words().is_none() {
            self.snapshot_bytes()
        } else {
            0
        };
        let words = if shared.is_none() {
            let extra = resident.saturating_sub(self.workspace_resident(workspace));
            Some(match workspace {
                Some(workspace) => self.snapshot_in(extra, workspace)?,
                None => self.snapshot(extra, &mut crate::MemoryBudget::host_default())?,
            })
        } else {
            None
        };
        let seed_bytes = layouts.len() as u128 * RingLayout::SEED_BYTES_PER_NODE;
        let mut workspace = match workspace {
            Some(workspace) => StateWorkspace::within("rolling continuation state", &workspace.with_resident(resident + encoded)),
            None => StateWorkspace::admit_host("rolling continuation state", resident + encoded, bytes + seed_bytes)?,
        };
        let mut reservation = workspace.claim(layouts.len(), bytes + seed_bytes)?;
        let mut seeds = reservation.alloc_vec(layouts.len())?;
        seeds.resize(layouts.len(), RingSeed::default());
        if let Some(shared) = shared {
            for (index, seed) in seeds.iter_mut().enumerate() {
                let node = shared.node(index).expect("matched rolling layouts");
                *seed = RingSeed { tails: node.tails, kernel: node.kernel };
            }
        } else if decode(words.as_deref().expect("canonical rolling state"), &mut seeds).is_none() {
            return Ok(None);
        }
        if !seeds.iter().zip(layouts).all(|(seed, layout)| seed.fits(*layout)) {
            return Ok(None);
        }

        let mut nodes = reservation.alloc_vec(layouts.len())?;
        let mut storage = reservation.alloc_vec(word_count)?;
        storage.resize(word_count, 0.0);
        let mut offset = 0;
        for (&layout, seed) in layouts.iter().zip(seeds) {
            let mut node = Node {
                layout, offset, kernel_len: 0,
                last: Cursor::default(), previous: Cursor::default(), trial: None,
            };
            node.seed(seed, &mut storage);
            nodes.push(node);
            offset += layout.storage_words()?;
        }
        let bytes = RingLayout::HEADER_BYTES + vec_bytes(&nodes) + vec_bytes(&storage);
        let buffer = reservation.alloc_box(RingBuffer {
            nodes, words: storage, snapshot_words, encode, has_previous: false, staged_from: None,
        })?;
        reservation.share(StateStorage::Ring { buffer, bytes }).map(|state| Some(Self(state, Row::Last)))
    }
}
