use crate::{SpillBudget, SpillDeque, SpillExhausted};

/// Monotone maximum of the current finite window.
pub struct PeakWindow<'a> {
    deque: SpillDeque<'a, (usize, f64)>,
}

impl<'a> PeakWindow<'a> {
    pub fn with_budget(budget: &'a SpillBudget) -> Self {
        Self { deque: SpillDeque::new(budget) }
    }

    pub fn try_rebuild(
        &mut self,
        start: usize,
        end_inclusive: usize,
        sq: impl Fn(usize) -> f64,
    ) -> Result<(), SpillExhausted> {
        let count = end_inclusive + 1 - start;
        if count <= self.deque.capacity() {
            self.deque.clear();
            for j in start..=end_inclusive {
                self.try_push(j, sq(j)).expect("the whole window fits the existing deque");
            }
        } else {
            let mut staged = Self::with_budget(self.deque.budget());
            for j in start..=end_inclusive {
                staged.try_push(j, sq(j))?;
            }
            *self = staged;
        }
        Ok(())
    }

    #[inline]
    pub fn try_advance(&mut self, j: usize, period: usize, sq: f64) -> Result<(), SpillExhausted> {
        let start = (j + 1).saturating_sub(period);
        while self.deque.front().is_some_and(|&(idx, _)| idx < start) {
            self.deque.pop_front();
        }
        self.try_push(j, sq)
    }

    #[inline]
    fn try_push(&mut self, j: usize, sq: f64) -> Result<(), SpillExhausted> {
        let sq = if sq.is_nan() { f64::INFINITY } else { sq };
        while self.deque.back().is_some_and(|&(_, back)| back <= sq) {
            self.deque.pop_back();
        }
        self.deque.try_push_back((j, sq))
    }

    #[inline]
    pub fn peak(&self) -> f64 {
        self.deque.front().map_or(0.0, |&(_, v)| v)
    }
}
