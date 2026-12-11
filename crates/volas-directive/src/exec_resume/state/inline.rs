//! Compact fixed-width recurrence endpoints owned by one live session.

use volas_core::materialization::StateWorkspace;
use volas_core::Result;

use crate::live::StateBuffer;
use crate::operands::Frame;

const CAPACITY: usize = 64;
type Words = [f64; CAPACITY];

#[derive(Clone, Copy)]
pub(crate) struct InlineRecurrence {
    len: usize,
    current: Words,
    before: Option<(usize, Words)>,
}

impl InlineRecurrence {
    /// True when the indicator needs no ring nodes and its state fits inline.
    #[inline]
    pub(crate) fn supports(ring_nodes: usize, len: usize) -> bool {
        ring_nodes == 0 && len <= CAPACITY
    }

    pub(crate) fn from_words(current: &[f64], before: Option<&[f64]>) -> Self {
        let copy = |words: &[f64]| {
            let mut inline = [0.0; CAPACITY];
            inline[..words.len()].copy_from_slice(words);
            inline
        };
        Self {
            len: current.len(),
            current: copy(current),
            before: before.map(|words| (words.len(), copy(words))),
        }
    }

    #[inline]
    pub(crate) fn snapshot_len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) fn current(&self) -> &[f64] {
        &self.current[..self.len]
    }

    #[inline]
    pub(crate) fn previous(&self) -> Option<Self> {
        self.before.map(|(len, current)| Self { len, current, before: None })
    }

    pub(super) fn advance<T>(
        &mut self,
        len: usize,
        advance: impl FnOnce(&[f64], &mut [f64]) -> Result<T>,
    ) -> Result<T> {
        let mut next = self.current;
        let result = advance(self.current(), &mut next[..len])?;
        self.before = Some((self.len, std::mem::replace(&mut self.current, next)));
        self.len = len;
        Ok(result)
    }
}

pub(in crate::exec_resume) const HEADER_BYTES: u128 = StateBuffer::INLINE_HEADER_BYTES;

pub(in crate::exec_resume) fn cache_endpoints(
    frame: Frame<'_>,
    after: &Vec<f64>,
    before: Option<&Vec<f64>>,
) -> Result<[Option<StateBuffer>; 2]> {
    let words = (after.capacity() as u128 + before.map_or(0, Vec::capacity) as u128) * 8;
    let storage = frame.storage().expect("cache execution is admitted");
    let mut workspace = StateWorkspace::admit_in(&mut storage.state_credit("cache recurrence endpoints", words, HEADER_BYTES)?)?;
    let mut committed = None;
    StateBuffer::stage_inline(
        &mut committed,
        InlineRecurrence::from_words(after, before.map(Vec::as_slice)),
        &mut workspace,
    )?;
    let previous = committed.as_ref().and_then(StateBuffer::previous);
    Ok([committed, previous])
}
