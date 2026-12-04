//! Amortized segment recovery for sliding window sums, means, variances,
//! weighted averages, linear regression, correlation and beta.
//!
//! When a window first leaves the trusted `f64` range (squares/sums overflow
//! or centred moments underflow), this module chooses a common binary scale
//! for the next segment of `W` rows (or doubling segments `max(i, 64)` for
//! expanding windows), rebuilds the sliding sums once in `O(W)`, and slides
//! `O(1)` per row for the segment. Where no common scale holds the segment
//! (e.g. extreme spikes mixed with ordinary prices), it slides compressed
//! `WideSum` expansions whose reads combine a bounded number of top words.
//! At most `O(1)` rebuilds occur per `W` rows, so total work is `O(n)`.

use std::collections::VecDeque;
use std::ops::Range;

use volas_numeric::exact::{Csum, comoment, square_terms};
use volas_numeric::exact::Center;
use volas_numeric::ieee::{lsb_msb_exponent, mean_of_words, shift, unbiased_exponent};
use volas_numeric::wide::{Wide, WideSum};

pub(crate) mod dispersion;
pub(crate) mod pair;
pub(crate) mod shifted;
pub(crate) mod weighted;
pub(crate) use dispersion::{
    AmortizedShiftedVariance, window_shifted_mean_std, window_shifted_var_stat,
};
pub(crate) use pair::{AmortizedBeta, AmortizedCorrel, correl_window_recover};
pub(crate) use shifted::AmortizedShiftedSums;
pub(crate) use weighted::{
    AmortizedLinreg, AmortizedWma, LinregExactLine, linreg_exact_from_wide, linreg_recover_read,
};

/// Max binary exponent span for linear sums (`x * 2^-e` in `[2^-900, 2)`).
pub(super) const LINEAR_SPAN: i32 = 900;
/// Max binary exponent span for quadratic sums (`(x * 2^-e)^2 >= 2^-800`).
pub(super) const QUAD_SPAN: i32 = 400;

/// True binary exponent of a finite nonzero `f64` (including subnormals down to `-1074`).
#[inline(always)]
pub(super) fn value_exponent(x: f64) -> Option<i32> {
    unbiased_exponent(x)
}

/// `(lsb_exp, msb_exp)` of a finite nonzero `f64` (each in `-1074..=1023`),
/// or `None` for zero and non-finite values.
#[inline(always)]
pub(super) fn value_lsb_exp(x: f64) -> Option<(i32, i32)> {
    lsb_msb_exponent(x)
}

/// Largest binary exponent among finite nonzero values in `rows`, or `0` if none.
#[inline]
pub(crate) fn window_max_exp(rows: impl Iterator<Item = f64>) -> i32 {
    let mut hi = i32::MIN;
    for x in rows {
        if let Some(e) = value_exponent(x) {
            hi = hi.max(e);
        }
    }
    if hi == i32::MIN { 0 } else { hi }
}

/// Binary scale exponent `s = max_exp.max(-1022)` when dividing every nonzero
/// window row by `2^s` preserves every input bit (including exact subnormals),
/// or `None` when scaling would drop low-order bits or all rows are zero.
#[inline]
pub(crate) fn lossless_scale_exp(bounds: Option<(i32, i32)>) -> Option<i32> {
    bounds.and_then(|(min_lsb, max_exp)| {
        let s = max_exp.max(-1022);
        (s - min_lsb <= 1074).then_some(s)
    })
}

/// Scan `(min_lsb, max_exp)` across finite nonzero rows of a single window.
pub(crate) fn window_lsb_exp_bounds(rows: &[f64]) -> Option<(i32, i32)> {
    charge(rows.len());
    let mut min_lsb = i32::MAX;
    let mut max_exp = i32::MIN;
    for &x in rows {
        if let Some((lsb, msb)) = value_lsb_exp(x) {
            min_lsb = min_lsb.min(lsb);
            max_exp = max_exp.max(msb);
        }
    }
    (min_lsb <= max_exp).then_some((min_lsb, max_exp))
}

/// Exclusive end of the amortized segment starting at row `i`.
/// Rolling windows use `W` rows; expanding windows double (`max(i, 64)`),
/// keeping total rebuild work `O(n)` via a geometric series.
#[inline]
pub(super) fn segment_end(i: usize, window: usize, n: usize) -> usize {
    let span = if window == usize::MAX { i.max(64) } else { window };
    i.saturating_add(span).min(n)
}

#[inline(always)]
pub(super) fn win_start(i: usize, window: usize) -> usize {
    (i + 1).saturating_sub(window)
}

#[inline(always)]
pub(super) fn charge(visits: usize) {
    #[cfg(test)]
    volas_numeric::exact::work::count_work(visits);
    #[cfg(not(test))]
    let _ = visits;
}

/// Binary scale decision for a segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ScaleChoice {
    Common(i32),
    Wide,
}

/// Scan finite nonzero exponents in `range` and return `(min_exp, max_exp)`,
/// or `None` when every row in `range` is zero or missing.
pub(super) fn scan_exponents(range: Range<usize>, row: &impl Fn(usize) -> f64) -> Option<(i32, i32)> {
    charge(range.len());
    let mut lo = i32::MAX;
    let mut hi = i32::MIN;
    for j in range {
        if let Some(e) = value_exponent(row(j)) {
            lo = lo.min(e);
            hi = hi.max(e);
        }
    }
    (lo <= hi).then_some((lo, hi))
}

/// Pick a common binary scale `2^e` for `range` if its exponent span fits `max_span`.
pub(super) fn pick_scale(range: Range<usize>, max_span: i32, row: &impl Fn(usize) -> f64) -> ScaleChoice {
    scan_exponents(range, row).map_or(ScaleChoice::Common(0), |(lo, hi)| {
        if hi - lo <= max_span { ScaleChoice::Common(hi) } else { ScaleChoice::Wide }
    })
}

/// Whether every finite nonzero value in `range` fits inside `[exp - max_span, exp]`.
pub(super) fn fits_scale(exp: i32, max_span: i32, range: Range<usize>, row: &impl Fn(usize) -> f64) -> bool {
    charge(range.len());
    for j in range {
        if let Some(e) = value_exponent(row(j)) {
            if e > exp || exp - e > max_span {
                return false;
            }
        }
    }
    true
}

/// Exact correctly-rounded quotient `(sum * 2^exp) / denom` from an exact scaled `Csum`.
#[inline]
pub(crate) fn exact_mean_from_csum(sum: Csum, exp: i32, denom: f64) -> f64 {
    let (hi, lo) = sum.words();
    let mut wide = WideSum::default();
    if hi != 0.0 {
        wide.add(Wide::new(hi, i64::from(exp)));
    }
    if lo != 0.0 {
        wide.add(Wide::new(lo, i64::from(exp)));
    }
    wide.divided_by_wide(Wide::of(denom))
}

/// Exact 53-bit `Wide` mean `(sum * 2^exp) / denom` from an exact scaled `Csum`,
/// normalized to `[1, 2)` before `mean_of_words` so subnormal remainders never round early.
#[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline)]
#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(always))]
pub(super) fn wide_mean_from_csum(sum: Csum, exp: i32, denom: f64) -> Wide {
    let (hi, lo) = sum.words();
    if hi == 0.0 {
        return Wide::of(0.0);
    }
    let e = unbiased_exponent(hi).unwrap_or(0);
    let m = mean_of_words((shift(hi, -e), shift(lo, -e)), denom);
    Wide::new(m, i64::from(exp) + i64::from(e))
}

/// Convert a scaled exact `Csum` at `2^exp` into an unscaled `Csum` (for sum output
/// and continuation state publication).
pub(crate) fn csum_from_scaled(sum: Csum, exp: i32) -> Csum {
    let (hi, lo) = sum.words();
    if hi == 0.0 {
        return Csum::default();
    }
    let hi_val = shift(hi, exp);
    if !hi_val.is_finite() {
        return Csum::from_parts(hi_val, 0.0, false);
    }
    let lo_val = shift(lo, exp);
    let exact = sum.is_exact() && (lo == 0.0 || (shift(lo_val, -exp) == lo && hi_val + lo_val == hi_val));
    Csum::from_parts(hi_val, lo_val, exact)
}

/// Convert a `WideSum` into an unscaled `Csum` matching `Csum::from_exact`.
#[inline]
pub(crate) fn csum_from_wide(sum: &WideSum) -> Csum {
    let (h, l, exact) = sum.csum_words();
    Csum::from_parts(h, l, exact)
}

/// Evaluate a homogeneous variance statistic (`degree = 2` for variance, `1` for std/sem)
/// from the exact rounded comoment `n·Σx² − (Σx)²`. Shared by scaled `Csum`, sliding
/// `WideSum`, and single-window recovery so every path produces identical bits.
#[inline]
pub(crate) fn variance_from_moment(
    moment: Wide,
    n: usize,
    ddof: usize,
    degree: u8,
    read: &impl Fn(f64, usize) -> f64,
) -> f64 {
    let (sig, exp) = moment.parts();
    if sig <= 0.0 {
        return read(0.0, n);
    }
    let norm = if exp & 1 == 0 { sig } else { sig * 2.0 };
    let variance = norm / (n as f64 * (n - ddof) as f64);
    Wide::new(read(variance, n), exp.div_euclid(2) * i64::from(degree)).value()
}

// --- Monotonic exponent tracker (O(1) amortized exact window min/max exp) -------

/// Tracks exact `(min_exp, max_exp)` of finite nonzero values in a trailing
/// `period`-row window in O(1) amortized per row.
#[derive(Default)]
pub(super) struct ExpWindow {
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
        if let Some(e) = value_exponent(val) {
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
pub(super) struct LsbExpWindow {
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
        if let Some((lsb, e)) = value_lsb_exp(val) {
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

// --- 1. AmortizedSum (window::sum/mean, math_ops::sum, sma, cci) --------------

enum SumMode {
    Scaled { exp: i32, sum: Csum },
    Wide { sum: Box<WideSum> },
}

/// Amortized O(n) sliding exact sum over rolling or expanding windows.
pub(crate) struct AmortizedSum {
    mode: SumMode,
    next_row: usize,
    seg_end: usize,
    count: usize,
}

impl Default for AmortizedSum {
    fn default() -> Self {
        Self {
            mode: SumMode::Scaled { exp: 0, sum: Csum::default() },
            next_row: usize::MAX,
            seg_end: 0,
            count: 0,
        }
    }
}

impl AmortizedSum {
    /// Ensure the sliding sum covers `[win_start(i, window)..=i]` (skipping missing rows),
    /// sliding across gaps smaller than `window` so arbitrary sparse triggers stay amortized O(n).
    pub(crate) fn advance(&mut self, i: usize, window: usize, n: usize, row: &impl Fn(usize) -> f64) {
        if self.next_row < i && i - self.next_row < window {
            for k in self.next_row..i {
                self.step(k, window, n, row);
            }
        }
        self.step(i, window, n, row);
    }

    /// Ensure the sliding sum covers `[win_start(i, window)..=i]` (skipping missing rows).
    pub(crate) fn step(&mut self, i: usize, window: usize, n: usize, row: &impl Fn(usize) -> f64) {
        let rolling = window != usize::MAX;
        if self.next_row == i && i < self.seg_end {
            self.slide_one(i, window, n, rolling, row);
            return;
        }
        if self.next_row == i && i >= self.seg_end {
            let next_end = segment_end(i, window, n);
            match &self.mode {
                SumMode::Scaled { exp, .. } if fits_scale(*exp, LINEAR_SPAN, i..next_end, row) => {
                    self.seg_end = next_end;
                    self.slide_one(i, window, n, rolling, row);
                    return;
                }
                SumMode::Wide { .. } => {
                    self.seg_end = if rolling { next_end } else { n };
                    self.slide_one(i, window, n, rolling, row);
                    return;
                }
                SumMode::Scaled { .. } => {}
            }
        }
        self.rebuild(i, window, n, row);
    }

    #[inline]
    fn slide_one(&mut self, i: usize, window: usize, n: usize, rolling: bool, row: &impl Fn(usize) -> f64) {
        let entering = row(i);
        let leaving = if rolling && i >= window { row(i - window) } else { f64::NAN };
        let has_in = !crate::missing::is_missing(entering);
        let has_out = rolling && i >= window && !crate::missing::is_missing(leaving);
        if has_out {
            self.count -= 1;
        }
        if has_in {
            self.count += 1;
        }
        match &mut self.mode {
            SumMode::Scaled { exp, sum } => {
                charge(1);
                let e = *exp;
                if has_in {
                    sum.add(shift(entering, -e));
                }
                if has_out {
                    sum.sub(shift(leaving, -e));
                }
                if !sum.is_exact() {
                    self.promote_wide(i, window, n, row);
                    return;
                }
            }
            SumMode::Wide { sum } => {
                charge(1);
                if has_in {
                    sum.add_bounded(Wide::of(entering));
                }
                if has_out {
                    sum.add_bounded(Wide::of(-leaving));
                }
            }
        }
        self.next_row = i + 1;
    }

    #[cold]
    #[inline(never)]
    fn rebuild(&mut self, i: usize, window: usize, n: usize, row: &impl Fn(usize) -> f64) {
        let start = win_start(i, window);
        let seg_end = segment_end(i, window, n);
        match pick_scale(start..seg_end, LINEAR_SPAN, row) {
            ScaleChoice::Common(exp) => {
                let mut sum = Csum::default();
                let mut count = 0usize;
                charge(i + 1 - start);
                for j in start..=i {
                    let x = row(j);
                    if !crate::missing::is_missing(x) {
                        count += 1;
                        sum.add(shift(x, -exp));
                    }
                }
                self.count = count;
                if sum.is_exact() {
                    self.mode = SumMode::Scaled { exp, sum };
                    self.seg_end = seg_end;
                    self.next_row = i + 1;
                    return;
                }
            }
            ScaleChoice::Wide => {}
        }
        self.promote_wide(i, window, n, row);
    }

    #[cold]
    #[inline(never)]
    fn promote_wide(&mut self, i: usize, window: usize, n: usize, row: &impl Fn(usize) -> f64) {
        let start = win_start(i, window);
        let mut sum = WideSum::default();
        let mut count = 0usize;
        charge(i + 1 - start);
        for j in start..=i {
            let x = row(j);
            if !crate::missing::is_missing(x) {
                count += 1;
                sum.add_bounded(Wide::of(x));
            }
        }
        sum.compress();
        self.count = count;
        self.mode = SumMode::Wide { sum: Box::new(sum) };
        self.seg_end = if window == usize::MAX { n } else { segment_end(i, window, n) };
        self.next_row = i + 1;
    }

    /// Number of finite present rows currently in the window.
    #[inline]
    pub(crate) fn count(&self) -> usize {
        self.count
    }

    /// Exact rounded sum of the current window (`±inf` if the sum itself overflows).
    pub(crate) fn sum_value(&self) -> f64 {
        match &self.mode {
            SumMode::Scaled { exp, sum } => csum_from_scaled(*sum, *exp).value(),
            SumMode::Wide { sum } => sum.rounded_value(),
        }
    }

    /// Exact correctly-rounded mean of the current window divided by `denom`.
    pub(crate) fn mean_value(&self, denom: f64) -> f64 {
        match &self.mode {
            SumMode::Scaled { exp, sum } => exact_mean_from_csum(*sum, *exp, denom),
            SumMode::Wide { sum } => sum.divided_by_wide(Wide::of(denom)),
        }
    }

    /// Exact 53-bit `Wide` mean of the current window divided by `denom`.
    pub(crate) fn wide_mean(&self, denom: f64) -> Wide {
        volas_numeric::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn wide_mean(this: &AmortizedSum, denom: f64) -> Wide {
            match &this.mode {
                SumMode::Scaled { exp, sum } => wide_mean_from_csum(*sum, *exp, denom),
                SumMode::Wide { sum } => sum.mean_by(denom),
            }
        }
        }
        wide_mean(self, denom)
    }

    /// Materialize the unscaled `Csum` for continuation-state publication.
    pub(crate) fn csum_state(&self) -> Csum {
        match &self.mode {
            SumMode::Scaled { exp, sum } => csum_from_scaled(*sum, *exp),
            SumMode::Wide { sum } => csum_from_wide(sum),
        }
    }

    /// Materialize the post-drop unscaled `Csum` (current window minus `leaving`)
    /// for `Order::AddReadDrop` continuation-state publication (`sum`, `cci`).
    pub(crate) fn csum_state_without(&self, leaving: f64) -> Csum {
        if crate::missing::is_missing(leaving) {
            return self.csum_state();
        }
        match &self.mode {
            SumMode::Scaled { exp, sum } => {
                let mut wide = WideSum::default();
                let (h, l) = sum.words();
                if h != 0.0 {
                    wide.add_bounded(Wide::new(h, i64::from(*exp)));
                }
                if l != 0.0 {
                    wide.add_bounded(Wide::new(l, i64::from(*exp)));
                }
                wide.add_bounded(Wide::of(-leaving));
                csum_from_wide(&wide)
            }
            SumMode::Wide { sum } => {
                let mut w = (**sum).clone();
                w.add_bounded(Wide::of(-leaving));
                csum_from_wide(&w)
            }
        }
    }

    /// Express the current window's center in binary units `2^unit` (where `unit`
    /// is chosen solely from the current window, never from future rows).
    pub(crate) fn scaled_center_at(&self, unit: i32, period: f64) -> Center {
        volas_numeric::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn scaled_center_at(this: &AmortizedSum, unit: i32, period: f64) -> Center {
            let words = match &this.mode {
                SumMode::Scaled { exp, sum } => {
                    let (h, l) = sum.words();
                    let d = *exp - unit;
                    (shift(h, d), shift(l, d))
                }
                SumMode::Wide { sum } => sum.shifted_csum_words(unit),
            };
            Center::from_sum(words, period)
        }
        }
        scaled_center_at(self, unit, period)
    }
}

/// Single-window companion to [`AmortizedSum::scaled_center_at`] for step recovery.
#[cold]
#[inline(never)]
pub(crate) fn window_scaled_center(rows: impl Iterator<Item = f64> + Clone, period: f64) -> (i32, Center) {
    let mut lo = i32::MAX;
    let mut hi = i32::MIN;
    for x in rows.clone() {
        if let Some(e) = value_exponent(x) {
            lo = lo.min(e);
            hi = hi.max(e);
        }
    }
    if lo > hi {
        return (0, Center::from_sum((0.0, 0.0), period));
    }
    let words = if hi - lo <= LINEAR_SPAN {
        Csum::of(rows.map(|x| shift(x, -hi))).words()
    } else {
        let mut wide = WideSum::default();
        for x in rows {
            if !crate::missing::is_missing(x) {
                wide.add_bounded(Wide::of(x));
            }
        }
        wide.compress();
        wide.shifted_csum_words(hi)
    };
    (hi, Center::from_sum(words, period))
}

// --- 2. AmortizedVariance (window::var/std/sem, dispersion, statistic::var) ---

enum VarMode {
    Scaled { exp: i32, sums: [Csum; 3] },
    Wide { sum: Box<WideSum>, sq: Box<WideSum> },
}

/// Amortized O(n) sliding exact `(Σx, Σx²)` for variance, std, sem and mean+std.
pub(crate) struct AmortizedVariance {
    mode: VarMode,
    next_row: usize,
    seg_end: usize,
    count: usize,
}

impl Default for AmortizedVariance {
    fn default() -> Self {
        Self {
            mode: VarMode::Scaled { exp: 0, sums: [Csum::default(); 3] },
            next_row: usize::MAX,
            seg_end: 0,
            count: 0,
        }
    }
}

impl AmortizedVariance {
    /// Ensure the sliding second-moment state covers `[win_start(i, window)..=i]`.
    pub(crate) fn step(&mut self, i: usize, window: usize, n: usize, row: &impl Fn(usize) -> f64) {
        let rolling = window != usize::MAX;
        if self.next_row == i && i < self.seg_end {
            self.slide_one(i, window, n, rolling, row);
            return;
        }
        if self.next_row == i && i >= self.seg_end {
            let next_end = segment_end(i, window, n);
            match &self.mode {
                VarMode::Scaled { exp, .. } if fits_scale(*exp, QUAD_SPAN, i..next_end, row) => {
                    self.seg_end = next_end;
                    self.slide_one(i, window, n, rolling, row);
                    return;
                }
                VarMode::Wide { .. } => {
                    self.seg_end = if rolling { next_end } else { n };
                    self.slide_one(i, window, n, rolling, row);
                    return;
                }
                _ => {}
            }
        }
        self.rebuild(i, window, n, row);
    }

    #[inline]
    fn slide_one(&mut self, i: usize, window: usize, n: usize, rolling: bool, row: &impl Fn(usize) -> f64) {
        volas_numeric::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn slide_variance(this: &mut AmortizedVariance, i: usize, window: usize, n: usize, rolling: bool, row: &impl Fn(usize) -> f64) {
            let entering = row(i);
            let leaving = if rolling && i >= window { row(i - window) } else { f64::NAN };
            let has_in = !crate::missing::is_missing(entering);
            let has_out = rolling && i >= window && !crate::missing::is_missing(leaving);
            if has_out {
                this.count -= 1;
            }
            if has_in {
                this.count += 1;
            }
            match &mut this.mode {
                VarMode::Scaled { exp, sums } => {
                    charge(1);
                    let e = *exp;
                    if has_in {
                        for (s, t) in sums.iter_mut().zip(square_terms(shift(entering, -e))) {
                            s.add(t);
                        }
                    }
                    if has_out {
                        for (s, t) in sums.iter_mut().zip(square_terms(shift(leaving, -e))) {
                            s.sub(t);
                        }
                    }
                    if !sums.iter().all(Csum::is_exact) {
                        this.promote_wide(i, window, n, row);
                        return;
                    }
                }
                VarMode::Wide { sum, sq } => {
                    charge(1);
                    if has_in {
                        let w = Wide::of(entering);
                        sum.add_bounded(w);
                        sq.add_float_product_bounded(w, w);
                    }
                    if has_out {
                        let w = Wide::of(leaving);
                        let neg = Wide::of(-leaving);
                        sum.add_bounded(neg);
                        sq.add_float_product_bounded(neg, w);
                    }
                }
            }
            this.next_row = i + 1;
        }
        }
        slide_variance(self, i, window, n, rolling, row)
    }

    #[cold]
    #[inline(never)]
    fn rebuild(&mut self, i: usize, window: usize, n: usize, row: &impl Fn(usize) -> f64) {
        let start = win_start(i, window);
        let seg_end = segment_end(i, window, n);
        match pick_scale(start..seg_end, QUAD_SPAN, row) {
            ScaleChoice::Common(exp) => {
                let mut sums = [Csum::default(); 3];
                let mut count = 0usize;
                charge(i + 1 - start);
                for j in start..=i {
                    let x = row(j);
                    if !crate::missing::is_missing(x) {
                        count += 1;
                        for (s, t) in sums.iter_mut().zip(square_terms(shift(x, -exp))) {
                            s.add(t);
                        }
                    }
                }
                self.count = count;
                if sums.iter().all(Csum::is_exact) {
                    self.mode = VarMode::Scaled { exp, sums };
                    self.seg_end = seg_end;
                    self.next_row = i + 1;
                } else {
                    self.promote_wide(i, window, n, row);
                }
            }
            ScaleChoice::Wide => self.promote_wide(i, window, n, row),
        }
    }

    #[cold]
    #[inline(never)]
    fn promote_wide(&mut self, i: usize, window: usize, n: usize, row: &impl Fn(usize) -> f64) {
        let start = win_start(i, window);
        let (mut sum, mut sq) = (WideSum::default(), WideSum::default());
        let mut count = 0usize;
        charge(i + 1 - start);
        for j in start..=i {
            let x = row(j);
            if !crate::missing::is_missing(x) {
                count += 1;
                let w = Wide::of(x);
                sum.add_bounded(w);
                sq.add_float_product_bounded(w, w);
            }
        }
        sum.compress();
        sq.compress();
        self.count = count;
        self.mode = VarMode::Wide { sum: Box::new(sum), sq: Box::new(sq) };
        self.seg_end = if window == usize::MAX { n } else { segment_end(i, window, n) };
        self.next_row = i + 1;
    }

    #[inline]
    pub(crate) fn count(&self) -> usize {
        self.count
    }

    /// Comoment `count·Σx² − (Σx)²` in O(1), matching `window::variance_moment`
    /// bit for bit on scaled segments.
    pub(crate) fn moment(&self) -> Wide {
        volas_numeric::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn moment(this: &AmortizedVariance) -> Wide {
            let n = this.count as f64;
            match &this.mode {
                VarMode::Scaled { exp, sums } => {
                    let s = sums[0].words();
                    let m = comoment(n, s, s, &sums[1..]);
                    Wide::new(m, 2 * i64::from(*exp))
                }
                VarMode::Wide { sum, sq } => sq.comoment_wide_bounded(sum, sum, n),
            }
        }
        }
        moment(self)
    }
}
