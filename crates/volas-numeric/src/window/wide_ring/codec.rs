//! Window frames store physical FIFO slots followed by the finite sum's state.

use crate::state_words::{decode_u64, decode_unsigned, encode_u64};

use super::{
    COMPACT_TERMS, MAX_COUNT, SlidingWideSum, Wide, WideWindowError, admitted, finite_term,
    fits_compact, least_bit, sparse::{Record, record_limit},
};
use super::super::charge;

const HEADER: usize = 9;
const VALUE_WORDS: usize = 3;
const RECORD_WORDS: usize = 6;

fn count(word: f64, max: usize) -> Result<usize, WideWindowError> {
    decode_unsigned(word, (max as u64).min(MAX_COUNT))
        .map(|count| count as usize)
        .ok_or(WideWindowError::Invalid)
}

fn value(words: &[f64]) -> Result<Wide, WideWindowError> {
    let term = Wide::from_state_words(words.try_into().map_err(|_| WideWindowError::Invalid)?)
        .ok_or(WideWindowError::Invalid)?;
    admitted(term).then_some(term).ok_or(WideWindowError::Invalid)
}

fn record_words(record: Record) -> [f64; RECORD_WORDS] {
    let [first_lo, first_hi] = encode_u64(record.first as u64);
    let [len_lo, len_hi] = encode_u64(record.len);
    let [bits_lo, bits_hi] = encode_u64(record.bits);
    [first_lo, first_hi, len_lo, len_hi, bits_lo, bits_hi]
}

fn checked_len(len: usize, count: usize, sparse: bool) -> Option<usize> {
    HEADER.checked_add(VALUE_WORDS.checked_mul(len)?)?
        .checked_add(count.checked_mul(if sparse { RECORD_WORDS } else { VALUE_WORDS })?)
}

impl SlidingWideSum {
    /// Maximum frame words. Use compact pricing only for input domains proved
    /// to never promote, including transient update terms.
    pub fn max_words(window: usize, compact_only: bool) -> Option<usize> {
        Self::compact_storage(window)?;
        let compact = checked_len(window, COMPACT_TERMS, false)?;
        if compact_only {
            Some(compact)
        } else {
            Some(compact.max(checked_len(window, record_limit(window)?, true)?))
        }
    }

    fn expansion_count(&self) -> usize {
        if self.sparse.is_active() {
            let mut count = 0;
            self.sparse.records(|_| count += 1);
            count
        } else {
            self.sum.word_count()
        }
    }

    /// The current frame length without padding the unused FIFO or expansion capacity.
    pub fn encoded_len(&self) -> usize {
        checked_len(self.len(), self.expansion_count(), self.sparse.is_active()).unwrap()
    }

    /// Write the entire frame in caller-owned storage. A wrong-size buffer
    /// is rejected before any word is written.
    pub fn encode_into(&self, words: &mut [f64]) -> Result<(), WideWindowError> {
        let records = self.expansion_count();
        let sparse_mode = self.sparse.is_active();
        if checked_len(self.len(), records, sparse_mode) != Some(words.len()) {
            return Err(WideWindowError::Invalid);
        }
        let [nan, positive_inf, negative_inf] = self.cursor.counts.special.counts();
        let [lo, hi] = encode_u64(records as u64);
        words[..HEADER].copy_from_slice(&[
            f64::from(sparse_mode), self.len() as f64, self.cursor.head as f64,
            nan as f64, positive_inf as f64, negative_inf as f64,
            self.cursor.counts.negative_zero as f64, lo, hi,
        ]);
        let (queue, expansion) = words[HEADER..].split_at_mut(VALUE_WORDS * self.len());
        for (&term, slot) in self.values[..self.len()].iter().zip(queue.chunks_exact_mut(VALUE_WORDS)) {
            slot.copy_from_slice(&term.state_words());
        }
        if self.sparse.is_active() {
            let mut chunks = expansion.chunks_exact_mut(RECORD_WORDS);
            self.sparse.records(|record| chunks.next().unwrap().copy_from_slice(&record_words(record)));
        } else {
            for (&term, slot) in self.sum.words_slice().iter().zip(expansion.chunks_exact_mut(VALUE_WORDS)) {
                slot.copy_from_slice(&term.state_words());
            }
        }
        Ok(())
    }

    /// Restore one exact frame. Validate its arithmetic and classification
    /// against the queue before returning live state. Indexed cursors belong
    /// to callers and are not part of this FIFO frame.
    pub fn decode(window: usize, words: &[f64], storage: usize) -> Result<Self, WideWindowError> {
        Self::max_words(window, false).ok_or(WideWindowError::Invalid)?;
        let header = words.first_chunk::<HEADER>().ok_or(WideWindowError::Invalid)?;
        let &[mode, len, head, nan, positive_inf, negative_inf, negative_zero, lo, hi] = header;
        let sparse_mode = count(mode, 1)? != 0;
        let len = count(len, window)?;
        let head = count(head, if len == window { window - 1 } else { 0 })?;
        let expected = [count(nan, len)?, count(positive_inf, len)?, count(negative_inf, len)?, count(negative_zero, len)?];
        let records = decode_u64([lo, hi]).and_then(|n| usize::try_from(n).ok()).ok_or(WideWindowError::Invalid)?;
        let limit = if sparse_mode { record_limit(len).unwrap() } else { COMPACT_TERMS };
        if records > limit || checked_len(len, records, sparse_mode) != Some(words.len()) {
            return Err(WideWindowError::Invalid);
        }
        let (queue, expansion) = words[HEADER..].split_at(VALUE_WORDS * len);
        let mut state = Self::try_new(window, storage)?;
        if sparse_mode {
            state.promote()?;
        }
        for slot in queue.chunks_exact(VALUE_WORDS) {
            let term = value(slot)?;
            if !sparse_mode && !fits_compact(term) {
                return Err(WideWindowError::Invalid);
            }
            state.try_push(term)?;
        }
        let [nan, positive_inf, negative_inf] = state.cursor.counts.special.counts();
        if expected != [nan, positive_inf, negative_inf, state.cursor.counts.negative_zero] {
            return Err(WideWindowError::Invalid);
        }
        if state.sparse.is_active() {
            let mut chunks = expansion.chunks_exact(RECORD_WORDS);
            let mut exact = true;
            state.sparse.records(|record| {
                exact &= chunks.next().is_some_and(|chunk| {
                    chunk.iter().map(|word| word.to_bits()).eq(record_words(record).map(f64::to_bits))
                });
            });
            if !exact || chunks.next().is_some() {
                return Err(WideWindowError::Invalid);
            }
        } else {
            state.restore_compact(expansion)?;
        }
        state.cursor.head = head;
        Ok(state)
    }

    fn restore_compact(&mut self, expansion: &[f64]) -> Result<(), WideWindowError> {
        let mut terms = [Wide::default(); COMPACT_TERMS];
        let mut previous_power = i64::MIN;
        for (index, chunk) in expansion.chunks_exact(VALUE_WORDS).enumerate() {
            let term = value(chunk)?;
            let power = term.parts().1;
            // Contributions and carries stay within the compact input bounds
            // plus 53 bits for the number of terms and one normalization bit.
            if !finite_term(term) || power > 1254 || least_bit(term) < -1400
                || least_bit(term) <= previous_power
            {
                return Err(WideWindowError::Invalid);
            }
            terms[index] = term;
            previous_power = power;
            self.add_finite(-term, None);
            charge(1);
        }
        if !self.sum.is_empty() {
            return Err(WideWindowError::Invalid);
        }
        self.sum.restore_words(&terms[..expansion.len() / VALUE_WORDS]);
        Ok(())
    }
}
