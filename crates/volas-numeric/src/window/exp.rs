use std::collections::VecDeque;

use super::{charge, win_start, unbiased_exponent, lsb_msb_exponent};

/// Tracks exact `(min_exp, max_exp)` of finite nonzero values in a trailing
/// `period`-row window in O(1) amortized per row.
#[derive(Default)]
pub struct ExpWindow {
    min_q: VecDeque<(usize, i32)>,
    max_q: VecDeque<(usize, i32)>,
}

impl ExpWindow {
    pub(super) fn rebuild(&mut self, start: usize, end_inclusive: usize, row: &impl Fn(usize) -> f64) {
        self.min_q.clear();
        self.max_q.clear();
        charge(end_inclusive + 1 - start);
        for j in start..=end_inclusive {
            self.push(j, row(j));
        }
    }

    #[inline]
    pub(super) fn advance(&mut self, i: usize, period: usize, val: f64) {
        let start = win_start(i, period);
        while self.min_q.front().is_some_and(|&(idx, _)| idx < start) {
            self.min_q.pop_front();
        }
        while self.max_q.front().is_some_and(|&(idx, _)| idx < start) {
            self.max_q.pop_front();
        }
        self.push(i, val);
    }

    #[inline]
    fn push(&mut self, idx: usize, val: f64) {
        if let Some(e) = unbiased_exponent(val) {
            while self.min_q.back().is_some_and(|&(_, back)| back >= e) {
                self.min_q.pop_back();
            }
            self.min_q.push_back((idx, e));
            while self.max_q.back().is_some_and(|&(_, back)| back <= e) {
                self.max_q.pop_back();
            }
            self.max_q.push_back((idx, e));
        }
    }

    /// `(min_exp, max_exp)` of finite nonzero values currently in the window.
    #[inline]
    pub(super) fn bounds(&self) -> Option<(i32, i32)> {
        Some((self.min_q.front()?.1, self.max_q.front()?.1))
    }
}

/// Tracks exact `(min_lsb, max_exp)` of finite nonzero values in a trailing
/// `period`-row window in O(1) amortized per row for lossless power-of-two scaling.
#[derive(Default)]
pub struct LsbExpWindow {
    min_lsb_q: VecDeque<(usize, i32)>,
    max_exp_q: VecDeque<(usize, i32)>,
}

impl LsbExpWindow {
    pub(super) fn rebuild(&mut self, start: usize, end_inclusive: usize, row: &impl Fn(usize) -> f64) {
        self.min_lsb_q.clear();
        self.max_exp_q.clear();
        charge(end_inclusive + 1 - start);
        for j in start..=end_inclusive {
            self.push(j, row(j));
        }
    }

    #[inline]
    pub(super) fn advance(&mut self, i: usize, period: usize, val: f64) {
        let start = win_start(i, period);
        while self.min_lsb_q.front().is_some_and(|&(idx, _)| idx < start) {
            self.min_lsb_q.pop_front();
        }
        while self.max_exp_q.front().is_some_and(|&(idx, _)| idx < start) {
            self.max_exp_q.pop_front();
        }
        self.push(i, val);
    }

    #[inline]
    fn push(&mut self, idx: usize, val: f64) {
        if let Some((lsb, e)) = lsb_msb_exponent(val) {
            while self.min_lsb_q.back().is_some_and(|&(_, back)| back >= lsb) {
                self.min_lsb_q.pop_back();
            }
            self.min_lsb_q.push_back((idx, lsb));
            while self.max_exp_q.back().is_some_and(|&(_, back)| back <= e) {
                self.max_exp_q.pop_back();
            }
            self.max_exp_q.push_back((idx, e));
        }
    }

    #[inline]
    pub(super) fn bounds(&self) -> Option<(i32, i32)> {
        Some((self.min_lsb_q.front()?.1, self.max_exp_q.front()?.1))
    }
}

/// Monotone maximum of the current finite window.

#[derive(Default)]
pub struct PeakWindow {
    deque: VecDeque<(usize, f64)>,
}

impl PeakWindow {
    pub fn rebuild(&mut self, start: usize, end_inclusive: usize, sq: impl Fn(usize) -> f64) {
        self.deque.clear();
        charge(end_inclusive + 1 - start);
        for j in start..=end_inclusive {
            self.push(j, sq(j));
        }
    }

    #[inline]
    pub fn advance(&mut self, j: usize, period: usize, sq: f64) {
        let start = (j + 1).saturating_sub(period);
        while self.deque.front().is_some_and(|&(idx, _)| idx < start) {
            self.deque.pop_front();
        }
        self.push(j, sq);
    }

    #[inline]
    fn push(&mut self, j: usize, sq: f64) {
        let sq = if sq.is_nan() { f64::INFINITY } else { sq };
        while self.deque.back().is_some_and(|&(_, back)| back <= sq) {
            self.deque.pop_back();
        }
        self.deque.push_back((j, sq));
    }

    #[inline]
    pub fn peak(&self) -> f64 {
        self.deque.front().map_or(0.0, |&(_, v)| v)
    }
}

