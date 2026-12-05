//! Expansion storage: common sums stay inline; precision is never capacity-bound.
use std::ops::{Deref, DerefMut};

pub(crate) const INLINE: usize = 16;

#[derive(Clone, Debug)]
pub(crate) struct Partials<T = f64> {
    inline: [T; INLINE],
    len: usize,
    spill: Option<Vec<T>>,
}

impl<T: Copy + Default> Default for Partials<T> {
    fn default() -> Self {
        Self {
            inline: [T::default(); INLINE],
            len: 0,
            spill: None,
        }
    }
}

impl<T> Deref for Partials<T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        match &self.spill {
            Some(v) => v,
            None => &self.inline[..self.len],
        }
    }
}

impl<T> DerefMut for Partials<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        match &mut self.spill {
            Some(v) => v,
            None => &mut self.inline[..self.len],
        }
    }
}

impl<T: Copy> Partials<T> {
    pub(crate) fn try_reserve(&mut self, capacity: usize) -> Result<(), std::collections::TryReserveError> {
        if let Some(words) = &mut self.spill {
            words.try_reserve_exact(capacity.saturating_sub(words.len()))?;
        } else if capacity > INLINE {
            let mut words = Vec::new();
            words.try_reserve_exact(capacity)?;
            words.extend_from_slice(&self.inline[..self.len]);
            self.spill = Some(words);
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn push(&mut self, x: T) {
        if let Some(v) = &mut self.spill {
            v.push(x);
        } else if self.len < INLINE {
            self.inline[self.len] = x;
        } else {
            let mut v = Vec::with_capacity(INLINE * 2);
            v.extend_from_slice(&self.inline);
            v.push(x);
            self.spill = Some(v);
        }
        self.len += 1;
    }

    #[inline]
    pub(crate) fn truncate(&mut self, len: usize) {
        if let Some(v) = &mut self.spill {
            v.truncate(len);
        }
        self.len = self.len.min(len);
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.truncate(0);
    }

    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.len
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spill_preserves_every_word_and_reuses_its_capacity() {
        let mut p = Partials::<f64>::default();
        p.truncate(2);
        for i in 0..INLINE {
            p.push(i as f64);
        }
        assert!(p.spill.is_none());
        p.push(-0.0);
        assert!(p.spill.is_some());
        assert_eq!(p[INLINE].to_bits(), (-0.0f64).to_bits());
        assert_eq!(
            p.clone()[..INLINE],
            (0..INLINE).map(|i| i as f64).collect::<Vec<_>>()
        );
        p[0] = -1.0;
        assert_eq!(p[0], -1.0);
        p.truncate(INLINE);
        p.clear();
        p.push(9.0);
        p.push(10.0);
        assert_eq!(&*p, &[9.0, 10.0]);
        assert_eq!(p.len(), 2);
        assert!(p.spill.is_some());
    }

    #[test]
    fn exact_expansions_can_exceed_the_inline_capacity() {
        let words: Vec<_> = (0..2 * INLINE)
            .map(|i| 2.0_f64.powi(-1000 + 60 * i as i32))
            .collect();
        let mut exact = crate::exact::Exact::default();
        for &w in &words {
            exact.add(w);
        }
        assert!(exact.partials_spilled());
        assert_eq!(exact.partials_len(), words.len());
        let a = exact.csum_words();
        let mut reverse = crate::exact::Exact::default();
        for &w in words.iter().rev() {
            reverse.add(w);
        }
        assert_eq!(a, reverse.csum_words());
        for &w in &words {
            exact.add(-w);
        }
        assert_eq!(exact.csum_words().0.to_bits(), 0.0f64.to_bits());
    }

    #[test]
    fn reserving_partials_preserves_inline_and_spilled_terms() {
        let mut words = Partials::default();
        words.push(-0.0_f64);
        words.try_reserve(INLINE).unwrap();
        assert!(words.spill.is_none());
        words.try_reserve(INLINE + 1).unwrap();
        words.try_reserve(INLINE * 3).unwrap();
        assert!(words.spill.as_ref().unwrap().capacity() >= INLINE * 3);
        assert_eq!(words[0].to_bits(), (-0.0_f64).to_bits());
    }
}
