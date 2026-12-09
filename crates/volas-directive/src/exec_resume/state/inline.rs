//! Compact fixed-width recurrence endpoints owned by one Core live session.

use volas_core::dataframe::{LiveState, StateBuffer};
use volas_core::materialization::StateWorkspace;
use volas_core::Result;

use crate::operands::Frame;

const CAPACITY: usize = 64;
type Words = [f64; CAPACITY];

#[derive(Clone, Copy)]
pub(in crate::exec_resume) struct InlineRecurrence {
    len: usize,
    current: Words,
    before: Option<(usize, Words)>,
}

impl InlineRecurrence {
    pub(in crate::exec_resume) fn supports(name: &str, len: usize) -> bool {
        matches!(name, "ema" | "atr") && len <= CAPACITY
    }

    pub(in crate::exec_resume) fn from_words(current: &[f64], before: Option<&[f64]>) -> Self {
        let copy = |words: &[f64]| {
            let mut inline = [0.0; CAPACITY];
            inline[..words.len()].copy_from_slice(words);
            inline
        };
        Self { len: current.len(), current: copy(current), before: before.map(|words| (words.len(), copy(words))) }
    }

    pub(super) fn current(&self) -> &[f64] {
        &self.current[..self.len]
    }

    pub(super) fn advance<T>(
        &mut self, len: usize, advance: impl FnOnce(&[f64], &mut [f64]) -> Result<T>,
    ) -> Result<T> {
        let mut next = self.current;
        let result = advance(self.current(), &mut next[..len])?;
        self.before = Some((self.len, std::mem::replace(&mut self.current, next)));
        self.len = len;
        Ok(result)
    }
}

impl LiveState for InlineRecurrence {
    type Item = ();

    fn snapshot_len(&self) -> usize { self.len }

    fn write_snapshot(&self, _: &[()], output: &mut [f64]) {
        output.copy_from_slice(self.current());
    }

    fn previous(&self) -> Option<Self> {
        self.before.map(|(len, current)| Self { len, current, before: None })
    }

    fn storage_len(&self) -> usize { 0 }

    fn seed_storage(&self, _: &[f64], storage: &mut [()]) -> Option<()> {
        storage.is_empty().then_some(())
    }
}

pub(in crate::exec_resume) const HEADER_BYTES: u128 = StateBuffer::live_bytes::<InlineRecurrence>() as u128;

pub(in crate::exec_resume) fn cache_endpoints(
    frame: Frame<'_>, after: &Vec<f64>, before: Option<&Vec<f64>>,
) -> Result<[Option<StateBuffer>; 2]> {
    let words = (after.capacity() as u128 + before.map_or(0, Vec::capacity) as u128) * 8;
    let storage = frame.storage().expect("cache execution is admitted");
    let mut workspace = StateWorkspace::admit_in(&mut storage.state_credit("cache recurrence endpoints", words, HEADER_BYTES)?)?;
    let mut committed = None;
    StateBuffer::stage_live(&mut committed, 0, &mut workspace, |_| {
        InlineRecurrence::from_words(after, before.map(Vec::as_slice))
    })?;
    let previous = committed.as_ref().and_then(StateBuffer::previous);
    Ok([committed, previous])
}
