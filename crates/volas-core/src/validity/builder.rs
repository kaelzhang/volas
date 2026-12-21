//! Budget-admitted validity mask builder with lazy `Dense` / `Prefix` / `Packed` storage.

use crate::error::Result;
use crate::materialization::AllocSink;

use super::{words_for, Validity};

enum AdmittedValidityState {
    Dense,
    Prefix { missing: usize, seen_valid: bool },
    Packed(crate::materialization::AdmittedVec<u64>),
}

/// Budget-admitted validity mask builder with lazy `Dense` / `Prefix` / `Packed` storage.
pub struct AdmittedValidityBuilder<'s, 'b> {
    len: usize,
    written: usize,
    state: AdmittedValidityState,
    sink: AllocSink<'s, 'b>,
}

impl<'s, 'b> AdmittedValidityBuilder<'s, 'b> {
    /// Create a lazy validity builder funded from `sink`.
    pub fn new(len: usize, sink: AllocSink<'s, 'b>) -> Result<Self> {
        Ok(Self { len, written: 0, state: AdmittedValidityState::Dense, sink })
    }

    fn alloc_packed(&mut self, valid_start: usize, valid_end: usize) -> Result<()> {
        let count = words_for(self.len);
        let mut words = self.sink.with_role("validity words").vec::<u64>(count)?;
        words.resize_within_capacity(count, 0);
        set_bit_range(words.as_mut_slice(), valid_start, valid_end);
        self.state = AdmittedValidityState::Packed(words);
        Ok(())
    }

    /// Push one validity flag (`true` = present, `false` = missing).
    pub fn push(&mut self, valid: bool) -> Result<()> {
        if self.written >= self.len { return Ok(()); }
        let i = self.written;
        match &mut self.state {
            AdmittedValidityState::Dense if !valid => {
                if i == 0 {
                    self.state = AdmittedValidityState::Prefix { missing: 1, seen_valid: false };
                } else {
                    self.alloc_packed(0, i)?;
                }
            }
            AdmittedValidityState::Dense => {}
            AdmittedValidityState::Prefix { missing, seen_valid } => {
                if valid {
                    *seen_valid = true;
                } else if !*seen_valid {
                    *missing += 1;
                } else {
                    let start = *missing;
                    self.alloc_packed(start, i)?;
                }
            }
            AdmittedValidityState::Packed(words) => {
                if valid { words.as_mut_slice()[i / 64] |= 1u64 << (i % 64); }
            }
        }
        self.written = i + 1;
        Ok(())
    }

    /// Extend the builder from an iterator of validity flags up to `len`.
    pub fn extend(&mut self, iter: impl IntoIterator<Item = bool>) -> Result<()> {
        for valid in iter {
            if self.written >= self.len { break; }
            self.push(valid)?;
        }
        Ok(())
    }

    /// Finish the mask. Any unwritten trailing entries are treated as missing.
    pub fn finish(mut self) -> Result<Validity> {
        if self.written < self.len {
            match self.state {
                AdmittedValidityState::Dense if self.written == 0 => return Ok(Validity::missing_prefix(self.len, self.len)),
                AdmittedValidityState::Dense => { let end = self.written; self.alloc_packed(0, end)?; }
                AdmittedValidityState::Prefix { seen_valid: false, .. } => return Ok(Validity::missing_prefix(self.len, self.len)),
                AdmittedValidityState::Prefix { missing, seen_valid: true } => { let end = self.written; self.alloc_packed(missing, end)?; }
                AdmittedValidityState::Packed(_) => {}
            }
        }
        match self.state {
            AdmittedValidityState::Dense => Ok(Validity::dense()),
            AdmittedValidityState::Prefix { missing, .. } => Ok(Validity::missing_prefix(self.len, missing)),
            AdmittedValidityState::Packed(words) => {
                Validity::from_admitted_words(words, self.len, &mut self.sink)
            }
        }
    }
}

fn set_bit_range(words: &mut [u64], start: usize, end: usize) {
    if start >= end { return; }
    let (first, last) = (start / 64, (end - 1) / 64);
    let start_mask = u64::MAX << (start % 64);
    let end_mask = if end.is_multiple_of(64) { u64::MAX } else { (1u64 << (end % 64)) - 1 };
    if first == last {
        words[first] |= start_mask & end_mask;
    } else {
        words[first] |= start_mask;
        words[first + 1..last].fill(u64::MAX);
        words[last] |= end_mask;
    }
}
