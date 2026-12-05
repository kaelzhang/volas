use crate::wide::{Wide, WideSum};

use super::super::{charge, csum_from_wide};

/// Removable exact expansions for a fixed number of channels. Re-read only the
/// entering and leaving rows, and keep a separate missing count per channel.
pub struct SlidingWideSums<const K: usize> {
    window: usize,
    next: Option<usize>,
    sums: [WideSum; K],
    missing: [usize; K],
}

impl<const K: usize> SlidingWideSums<K> {
    /// Create a window with no retained rows.
    pub fn new(window: usize) -> Self {
        assert!(window > 0);
        Self {
            window,
            next: None,
            sums: std::array::from_fn(|_| WideSum::default()),
            missing: [0; K],
        }
    }

    /// Read at most the intervening rows and their evictions. A gap at least
    /// as long as the window makes only the current window relevant.
    pub fn step(&mut self, row: usize, mut at: impl FnMut(usize) -> [Option<WideSum>; K]) {
        let start = (row + 1).saturating_sub(self.window);
        let next = match self.next {
            Some(next) if (start + 1..=row + 1).contains(&next) => next,
            _ => {
                self.sums = std::array::from_fn(|_| WideSum::default());
                self.missing = [0; K];
                for i in start..=row {
                    self.update(at(i), true);
                }
                row + 1
            }
        };
        for i in next..=row {
            if let Some(old) = i.checked_sub(self.window) {
                self.update(at(old), false);
            }
            self.update(at(i), true);
        }
        self.next = Some(row + 1);
    }

    fn update(&mut self, terms: [Option<WideSum>; K], entering: bool) {
        charge(1);
        for (k, term) in terms.into_iter().enumerate() {
            if let Some(term) = term {
                self.sums[k].add_signed_sum(&term, if entering { 1.0 } else { -1.0 });
            } else if entering {
                self.missing[k] += 1;
            } else {
                self.missing[k] -= 1;
            }
        }
    }

    /// The exact sum of one channel, absent while it holds missing rows.
    pub fn sum(&self, channel: usize) -> Option<&WideSum> {
        (self.missing[channel] == 0).then_some(&self.sums[channel])
    }

    /// Round each complete channel once to float64.
    pub fn values(&self) -> [f64; K] {
        std::array::from_fn(|k| self.sum(k).map_or(f64::NAN, WideSum::rounded_value))
    }

    /// Advance through float64 terms, with non-finite values marked missing.
    pub fn step_values(&mut self, row: usize, at: impl Fn(usize) -> [f64; K]) {
        self.step(row, |i| at(i).map(|x| x.is_finite().then(|| WideSum::of(x))));
    }

    /// Canonical compensated words of complete finite channels.
    pub fn csum_states(&self) -> [crate::exact::Csum; K] {
        self.sums.each_ref().map(csum_from_wide)
    }
}

impl SlidingWideSums<1> {
    /// A count followed by the two-word encoding of each partial. Even a
    /// sum of `usize::MAX` finite float64 values spans at most 2162 bits:
    /// from 2^-1074 through 2^1087 on a 64-bit host. Compressed words are
    /// at least 53 bits apart.
    pub const FINITE_CHECKPOINT_WORDS: usize = 1 + 2 * 42;

    /// Publish an exact finite float64 window for indexed continuation.
    #[cold]
    #[inline(never)]
    pub fn write_finite_checkpoint(&mut self, words: &mut [f64]) {
        debug_assert_eq!(words.len(), Self::FINITE_CHECKPOINT_WORDS);
        debug_assert_eq!(self.missing[0], 0);
        let sum = &mut self.sums[0];
        sum.compress();
        words.fill(0.0);
        words[0] = sum.word_count() as f64;
        for (chunk, word) in words[1..].chunks_exact_mut(2).zip(sum.words_slice()) {
            chunk.copy_from_slice(&word.try_words().unwrap());
        }
    }

    /// Restore a finite window whose next local index is `next`.
    #[cold]
    #[inline(never)]
    pub fn from_finite_checkpoint(window: usize, next: usize, words: &[f64]) -> Option<Self> {
        if words.len() != Self::FINITE_CHECKPOINT_WORDS || window == 0 {
            return None;
        }
        let count = words[0];
        if count.fract() != 0.0 || !(0.0..=42.0).contains(&count) {
            return None;
        }
        let mut state = Self::new(window);
        let mut last_power = -1127;
        for pair in words[1..1 + 2 * count as usize].chunks_exact(2) {
            let word = Wide::from_words([pair[0], pair[1]])?;
            let power = word.parts().1;
            if !word.is_finite() || word.is_zero() || power < last_power + 53 || power > 1087 {
                return None;
            }
            state.sums[0].add_bounded(word);
            last_power = power;
        }
        state.next = Some(next);
        Some(state)
    }
}
