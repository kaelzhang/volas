//! Running-window schedules and the streamed sliding mean over exact sums.

use super::Csum;

/// Whether the row at absolute position `pos` re-anchors a running sum over a window
/// of `period` rows: its position is a multiple of the window length.
#[inline(always)]
pub fn anchors_at(pos: usize, period: usize) -> bool {
    period != 0 && pos.is_multiple_of(period)
}

/// The re-anchoring schedule of a running sum over `period`-row windows, row by row
/// from a given absolute position — [`anchors_at`] without a division per row.
#[derive(Clone, Copy, Debug)]
pub struct Anchors {
    period: usize,
    left: usize,
}

impl Anchors {
    /// The schedule for rows from absolute position `pos` on (`period > 0`).
    #[inline]
    pub fn from(pos: usize, period: usize) -> Self {
        let r = pos % period;
        Anchors { period, left: if r == 0 { 0 } else { period - r } }
    }

    /// Advance one row: whether it re-anchors ([`anchors_at`] of its position).
    #[inline(always)]
    pub fn step(&mut self) -> bool {
        let hit = self.left == 0;
        self.left = if hit { self.period - 1 } else { self.left - 1 };
        hit
    }
}

/// A compensated sliding mean over a series that arrives one value at a time from its
/// first finite value on — for fused kernels that smooth a line they produce
/// themselves. A `W`-row window: add the new value, drop the one `W` back, re-sum the
/// window where the sum went inexact, and read the mean once `W` values are in.
/// Bit-identical to `sma` over the same series.
#[derive(Clone, Copy, Debug)]
pub struct StreamMean<const W: usize> {
    ring: [f64; W],
    count: usize,
    sum: Csum,
    clean: bool,
}

impl<const W: usize> Default for StreamMean<W> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const W: usize> StreamMean<W> {
    /// No values yet.
    pub fn new() -> Self {
        StreamMean { ring: [0.0; W], count: 0, sum: Csum::default(), clean: true }
    }

    /// Take the next value. The mean once the window is full.
    #[inline(always)]
    pub fn push(&mut self, x: f64) -> Option<f64> {
        let slot = self.count % W;
        self.sum.add(x);
        if self.count >= W {
            self.sum.sub(self.ring[slot]);
        }
        self.ring[slot] = x;
        self.count += 1;
        if !self.sum.is_exact() {
            self.clean &= self.sum.value().is_finite();
            let m = self.count.min(W);
            self.sum = Csum::of((0..m).map(|k| self.ring[(self.count - m + k) % W]));
        }
        self.mean()
    }

    /// The current mean once the window is full.
    #[inline(always)]
    pub fn mean(&self) -> Option<f64> {
        (self.count >= W).then(|| self.sum.mean(W as f64))
    }

    /// Whether the sum never went non-finite (the fast path's validity).
    pub fn finite(&self) -> bool {
        self.clean && self.sum.value().is_finite()
    }
}
