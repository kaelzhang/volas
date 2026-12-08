//! Amortized O(n) recovery for anchor-shifted dispersion kernels
//! (`var`, `stddev`, `rolling_std`, `rolling_mean_std`, `boll`, `bbw`, `hv`).
//!
//! Ordinary dispersion kernels shift each window by its anchor row `k` and read
//! `spread(p, Σx, k, Σ(x − k)²)`. While the current window's finite nonzero
//! exponents span at most [`SHIFTED_WIN_SPAN`] bits, scaling rows and `k` by a
//! segment power of two `2^-exp` keeps every shifted square and residual normal
//! without changing any significand, so `Scaled` mode preserves the ordinary
//! rounding bit for bit in amortized `O(1)` per row. When a window's exponent span exceeds
//! [`SHIFTED_WIN_SPAN`], both batch and single-window recovery switch to exact
//! unscaled `WideSum` comoments.

use crate::exact::{Csum, shift_row, spread};
use crate::exact::{shifted_terms, square_terms, try_comoment};
use crate::ieee::shift;
use crate::wide::{Wide, WideExpansion, WideSum};
use crate::partials::ordinary;
use crate::exact::RecoveryBox;
use crate::{SpillBudget, SpillExhausted};

use super::{
    ExpWindow, QUAD_SPAN, charge, fits_scale, segment_end, unbiased_exponent,
    variance_from_moment, pick_scale, wide_mean_from_csum, win_start, ScaleChoice,
};

/// Window exponent span within which anchor-shifted scaled recovery preserves
/// ordinary `spread` rounding bit for bit.
const SHIFTED_WIN_SPAN: i32 = 300;

#[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline)]
#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(always))]
fn read_scaled_var_stat(
    sums: &[Csum; 2],
    ks: f64,
    exp: i32,
    period: usize,
    stddev: Option<f64>,
) -> f64 {
    let p = period as f64;
    let c = spread(p, &sums[0], ks, &sums[1]).1;
    let variance = c / p;
    match stddev {
        None => Wide::new(variance, 2 * i64::from(exp)).value(),
        Some(nbdev) if variance > 0.0 => {
            (Wide::new(variance.sqrt(), i64::from(exp)) * Wide::of(nbdev)).value()
        }
        Some(_) => 0.0,
    }
}

#[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline)]
#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(always))]
fn read_scaled_mean_std(
    sums: &[Csum; 2],
    ks: f64,
    exp: i32,
    period: usize,
    ddof: usize,
) -> (f64, f64) {
    let p = period as f64;
    let denom = (period - ddof) as f64;
    let (mean_s, c) = spread(p, &sums[0], ks, &sums[1]);
    let mean = Wide::new(mean_s, i64::from(exp)).value();
    let std = if c > 0.0 {
        Wide::new((c / denom).sqrt(), i64::from(exp)).value()
    } else {
        0.0
    };
    (mean, std)
}

#[inline]
fn var_stat_from_moment(moment: Wide, period: usize, stddev: Option<f64>) -> f64 {
    let (sig, exp) = moment.parts();
    let norm = if exp & 1 == 0 { sig } else { sig * 2.0 };
    let p = period as f64;
    let variance = norm / (p * p);
    match stddev {
        None => Wide::new(variance, exp.div_euclid(2) * 2).value(),
        Some(nbdev) => (Wide::new(variance.sqrt(), exp.div_euclid(2)) * Wide::of(nbdev)).value(),
    }
}

fn scaled_shifted_window(
    rows: impl Iterator<Item = f64> + Clone,
    k: f64,
) -> Option<(i32, [Csum; 2])> {
    let mut lo = i32::MAX;
    let mut hi = i32::MIN;
    let mut count = 0usize;
    for x in rows.clone() {
        count += 1;
        if let Some(e) = unbiased_exponent(x) {
            lo = lo.min(e);
            hi = hi.max(e);
        }
    }
    charge(count);
    if lo > hi {
        return Some((0, [Csum::default(); 2]));
    }
    if hi - lo <= SHIFTED_WIN_SPAN {
        let ks = shift(k, -hi);
        let sums = Csum::of_rows(rows.map(|x| shifted_terms(shift(x, -hi), ks)));
        return Some((hi, sums));
    }
    None
}

fn wide_window_sums(rows: impl Iterator<Item = f64>) -> (WideSum, WideSum) {
    let (mut sum, mut sq) = (WideSum::default(), WideSum::default());
    let mut visited = 0usize;
    for x in rows {
        visited += 1;
        let w = Wide::of(x);
        sum.add_bounded(w);
        sq.add_float_product_bounded(w, w);
    }
    charge(visited);
    sum.compress();
    sq.compress();
    (sum, sq)
}

/// Single-window `var` / `stddev` recovery using the exact same span rule as
/// [`SlidingVariance`], so single-row `var_step` resumes match batch bit for bit.
#[cold]
#[inline(never)]
pub fn window_shifted_var_stat(
    rows: impl Iterator<Item = f64> + Clone,
    k: f64,
    period: usize,
    stddev: Option<f64>,
) -> f64 {
    if let Some((exp, sums)) = scaled_shifted_window(rows.clone(), k) {
        return read_scaled_var_stat(&sums, shift(k, -exp), exp, period, stddev);
    }
    let (sum, sq) = wide_window_sums(rows);
    let moment = sq.comoment_wide_bounded(&sum, &sum, period as f64);
    var_stat_from_moment(moment, period, stddev)
}

/// Single-window `(mean, std)` recovery using the exact same span rule as
/// [`SlidingVariance`], so `mean_std_row` resumes match batch bit for bit.
#[cold]
#[inline(never)]
pub fn window_shifted_mean_std(
    rows: impl Iterator<Item = f64> + Clone,
    k: f64,
    period: usize,
    ddof: usize,
) -> (f64, f64) {
    if let Some((exp, sums)) = scaled_shifted_window(rows.clone(), k) {
        return read_scaled_mean_std(&sums, shift(k, -exp), exp, period, ddof);
    }
    let (sum, sq) = wide_window_sums(rows);
    let p = period as f64;
    let moment = sq.comoment_wide_bounded(&sum, &sum, p);
    let std = variance_from_moment(moment, period, ddof, 1, &|v, _| v.sqrt());
    (sum.divided_by_wide(Wide::of(p)), std)
}

/// Recovery for full finite windows with a periodically renewed anchor.
/// Storage stays in extended units across exponent-span changes. A narrow
/// window reads the same rounded shifted-square terms as a scaled scan; a
/// wide window reads the second moment from exact unshifted products.
#[derive(Default)]
struct AnchoredVariance {
    sum: WideSum,
    squares: WideSum,
    shifted: WideSum,
    exps: ExpWindow,
    anchor: f64,
    next: Option<usize>,
}

impl AnchoredVariance {
    /// Advance to a full window. The anchor may change at each period boundary.
    fn step(&mut self, i: usize, period: usize, k: f64, row: &impl Fn(usize) -> f64) {
        let start = i + 1 - period;
        let anchor = Wide::of(k);
        let consecutive = self.next == Some(i);
        let reanchor = !consecutive || self.anchor.to_bits() != k.to_bits();
        if consecutive {
            let entered = row(i);
            let left = row(i - period);
            charge(2);
            self.exps.advance(i, period, entered);
            self.update(entered, 1.0);
            self.update(left, -1.0);
            if !reanchor {
                self.shifted.add_bounded(Self::square(entered, anchor));
                self.shifted.add_bounded(-Self::square(left, anchor));
            }
        } else {
            self.exps.rebuild(start, i, row);
            (self.sum, self.squares) = wide_window_sums((start..=i).map(row));
        }
        if reanchor {
            self.anchor = k;
            self.shifted = WideSum::default();
            charge(period);
            for j in start..=i {
                self.shifted.add_bounded(Self::square(row(j), anchor));
            }
        }
        self.next = Some(i + 1);
    }

    fn update(&mut self, value: f64, sign: f64) {
        let x = Wide::of(value);
        let signed = Wide::of(value * sign);
        self.sum.add_bounded(signed);
        self.squares.add_float_product_bounded(signed, x);
    }

    fn square(value: f64, anchor: Wide) -> Wide {
        let difference = Wide::of(value) - anchor;
        difference * difference
    }

    fn scaled(&self) -> Option<(i32, [Csum; 2])> {
        let (lo, hi) = self.exps.bounds().unwrap_or((0, 0));
        if hi - lo > SHIFTED_WIN_SPAN {
            return None;
        }
        let words = |sum: &WideSum, exp| {
            let (high, low) = sum.shifted_csum_words(exp);
            Csum::from_parts(high, low, true)
        };
        Some((hi, [words(&self.sum, hi), words(&self.shifted, 2 * hi)]))
    }

    /// Read population variance or a multiple of its standard deviation.
    fn read_var_stat(&self, period: usize, stddev: Option<f64>) -> f64 {
        crate::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn read_var_stat(this: &AnchoredVariance, period: usize, stddev: Option<f64>) -> f64 {
            if let Some((exp, sums)) = this.scaled() {
                read_scaled_var_stat(&sums, shift(this.anchor, -exp), exp, period, stddev)
            } else {
                let moment = this.squares.comoment_wide_bounded(&this.sum, &this.sum, period as f64);
                var_stat_from_moment(moment, period, stddev)
            }
        }
        }
        read_var_stat(self, period, stddev)
    }

    /// Read the mean and standard deviation with the given degrees of freedom.
    fn read_mean_std(&self, period: usize, ddof: usize) -> (f64, f64) {
        crate::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn read_mean_std(this: &AnchoredVariance, period: usize, ddof: usize) -> (f64, f64) {
            if let Some((exp, sums)) = this.scaled() {
                read_scaled_mean_std(&sums, shift(this.anchor, -exp), exp, period, ddof)
            } else {
                let p = period as f64;
                let moment = this.squares.comoment_wide_bounded(&this.sum, &this.sum, p);
                let std = variance_from_moment(moment, period, ddof, 1, &|v, _| v.sqrt());
                (this.sum.divided_by_wide(Wide::of(p)), std)
            }
        }
        }
        read_mean_std(self, period, ddof)
    }
}

enum VarMode<'a> {
    Scaled { exp: i32, sums: [Csum; 3] },
    Wide { sum: RecoveryBox<'a, WideExpansion<'a>>, sq: RecoveryBox<'a, WideExpansion<'a>> },
}

/// Amortized O(n) sliding exact `(Σx, Σx²)` for variance, std, sem and mean+std.
pub struct UnanchoredVariance<'a> {
    budget: Option<&'a SpillBudget>,
    mode: VarMode<'a>,
    next_row: usize,
    seg_end: usize,
    count: usize,
}

impl<'a> UnanchoredVariance<'a> {
    pub fn with_budget(budget: Option<&'a SpillBudget>) -> Self {
        Self {
            budget,
            mode: VarMode::Scaled { exp: 0, sums: [Csum::default(); 3] },
            next_row: usize::MAX,
            seg_end: 0,
            count: 0,
        }
    }

    pub fn count(&self) -> usize {
        self.count
    }

    pub fn try_advance(
        &mut self, i: usize, period: usize, len: usize, row: &impl Fn(usize) -> f64,
    ) -> Result<(), SpillExhausted> {
        if self.next_row <= i && i - self.next_row < period {
            for j in self.next_row..i {
                self.step(j, period, len, row)?;
            }
        }
        if self.next_row != i + 1 {
            self.step(i, period, len, row)?;
        }
        Ok(())
    }

    /// Ensure the sliding second-moment state covers `[win_start(i, window)..=i]`.
    fn step(&mut self, i: usize, window: usize, n: usize, row: &impl Fn(usize) -> f64) -> Result<(), SpillExhausted> {
        let rolling = window != usize::MAX;
        if self.next_row == i && i < self.seg_end {
            return self.slide_one(i, window, n, rolling, row);
        }
        if self.next_row == i && i >= self.seg_end {
            let next_end = segment_end(i, window, n);
            match &self.mode {
                VarMode::Scaled { exp, .. } if fits_scale(*exp, QUAD_SPAN, i..next_end, row) => {
                    self.seg_end = next_end;
                    return self.slide_one(i, window, n, rolling, row);
                }
                VarMode::Wide { .. } => {
                    self.seg_end = if rolling { next_end } else { n };
                    return self.slide_one(i, window, n, rolling, row);
                }
                _ => {}
            }
        }
        self.rebuild(i, window, n, row)
    }

    #[cold]
    #[inline(never)]
    fn slide_one(&mut self, i: usize, window: usize, n: usize, rolling: bool, row: &impl Fn(usize) -> f64) -> Result<(), SpillExhausted> {
        crate::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn slide_variance(this: &mut UnanchoredVariance<'_>, i: usize, window: usize, n: usize, rolling: bool, row: &impl Fn(usize) -> f64) -> Result<(), SpillExhausted> {
            let entering = row(i);
            let leaving = if rolling && i >= window { row(i - window) } else { f64::NAN };
            let has_in = entering.is_finite();
            let has_out = rolling && i >= window && leaving.is_finite();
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
                        return this.promote_wide(i, window, n, row);
                    }
                }
                VarMode::Wide { sum, sq } => {
                    charge(1);
                    if has_in {
                        let w = Wide::of(entering);
                        sum.try_add_bounded(w)?;
                        sq.try_add_float_product_bounded(w, w)?;
                    }
                    if has_out {
                        let w = Wide::of(leaving);
                        let neg = Wide::of(-leaving);
                        sum.try_add_bounded(neg)?;
                        sq.try_add_float_product_bounded(neg, w)?;
                    }
                }
            }
            this.next_row = i + 1;
            Ok(())
        }
        }
        slide_variance(self, i, window, n, rolling, row)
    }

    #[cold]
    #[inline(never)]
    fn rebuild(&mut self, i: usize, window: usize, n: usize, row: &impl Fn(usize) -> f64) -> Result<(), SpillExhausted> {
        let start = win_start(i, window);
        let seg_end = segment_end(i, window, n);
        match pick_scale(start..seg_end, QUAD_SPAN, row) {
            ScaleChoice::Common(exp) => {
                let mut sums = [Csum::default(); 3];
                let mut count = 0usize;
                charge(i + 1 - start);
                for j in start..=i {
                    let x = row(j);
                    if x.is_finite() {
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
                    Ok(())
                } else {
                    self.promote_wide(i, window, n, row)
                }
            }
            ScaleChoice::Wide => self.promote_wide(i, window, n, row),
        }
    }

    #[cold]
    #[inline(never)]
    fn promote_wide(&mut self, i: usize, window: usize, n: usize, row: &impl Fn(usize) -> f64) -> Result<(), SpillExhausted> {
        let start = win_start(i, window);
        let (mut sum, mut sq) = (WideExpansion::with_budget(self.budget), WideExpansion::with_budget(self.budget));
        let mut count = 0usize;
        charge(i + 1 - start);
        for j in start..=i {
            let x = row(j);
            if x.is_finite() {
                count += 1;
                let w = Wide::of(x);
                sum.try_add_bounded(w)?;
                sq.try_add_float_product_bounded(w, w)?;
            }
        }
        sum.compress();
        sq.compress();
        let mode = VarMode::Wide {
            sum: RecoveryBox::try_new(sum, self.budget)?,
            sq: RecoveryBox::try_new(sq, self.budget)?,
        };
        self.count = count;
        self.mode = mode;
        self.seg_end = if window == usize::MAX { n } else { segment_end(i, window, n) };
        self.next_row = i + 1;
        Ok(())
    }

    /// Comoment `count·Σx² − (Σx)²` in O(1), matching `window::variance_moment`
    /// bit for bit on scaled segments.
    pub fn try_moment(&self) -> Result<Wide, SpillExhausted> {
        crate::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn moment(this: &UnanchoredVariance<'_>) -> Result<Wide, SpillExhausted> {
            let n = this.count as f64;
            match &this.mode {
                VarMode::Scaled { exp, sums } => {
                    let s = sums[0].words();
                    let m = try_comoment(n, s, s, &sums[1..], this.budget)?;
                    Ok(Wide::new(m, 2 * i64::from(*exp)))
                }
                VarMode::Wide { sum, sq } => sq.try_comoment_wide_bounded(sum, sum, n),
            }
        }
        }
        moment(self)
    }
}

enum VarianceState {
    Unanchored { len: usize, window: UnanchoredVariance<'static> },
    Anchored { origin: usize, window: Box<AnchoredVariance> },
}

/// Sliding second moments with optional absolute-position anchors.
pub struct SlidingVariance {
    state: VarianceState,
    count: usize,
}

impl SlidingVariance {
    /// Variance over finite samples in rolling or expanding windows.
    pub fn new(len: usize) -> Self {
        Self { state: VarianceState::Unanchored { len, window: UnanchoredVariance::with_budget(None) }, count: 0 }
    }

    /// Fixed full-window variance with the same anchors as the ordinary
    /// rolling dispersion kernels.
    pub fn anchored(origin: usize) -> Self {
        Self { state: VarianceState::Anchored { origin, window: Box::default() }, count: 0 }
    }

    /// Advance the current window to `i`. An unanchored window can start
    /// partway through its warm-up and skips missing terms. Anchored callers
    /// provide full finite windows.
    pub fn step(&mut self, i: usize, period: usize, row: &impl Fn(usize) -> f64) {
        match &mut self.state {
            VarianceState::Unanchored { len, window } => {
                ordinary(window.try_advance(i, period, *len, row));
                self.count = window.count;
            }
            VarianceState::Anchored { origin, window } => {
                if window.next != Some(i + 1) {
                    let anchor = row(shift_row(i, *origin + i, period));
                    window.step(i, period, anchor, row);
                }
                self.count = period;
            }
        }
    }

    /// Keep an activated recovery in sync while the ordinary kernel supplies
    /// the row's output.
    pub fn advance_passthrough(&mut self, i: usize, period: usize, row: &impl Fn(usize) -> f64) {
        if self.count != 0 {
            self.step(i, period, row);
        }
    }

    /// Number of finite samples in the current window.
    #[inline]
    pub fn count(&self) -> usize {
        self.count
    }

    /// Comoment `count·Σx² − (Σx)²` in extended exponent units.
    #[cold]
    #[inline(never)]
    pub fn moment(&self) -> Wide {
        match &self.state {
            VarianceState::Unanchored { window, .. } => ordinary(window.try_moment()),
            VarianceState::Anchored { window, .. } => {
                window.squares.comoment_wide_bounded(&window.sum, &window.sum, self.count as f64)
            }
        }
    }

    /// Return the mean and comoment without narrowing their exponents.
    pub fn mean_and_moment(&self) -> (Wide, Wide) {
        crate::fma_dispatch! {
        fn mean_and_moment(this: &SlidingVariance) -> (Wide, Wide) {
            let mean = match &this.state {
                VarianceState::Unanchored { window, .. } => match &window.mode {
                    VarMode::Scaled { exp, sums } => wide_mean_from_csum(sums[0], *exp, this.count as f64),
                    VarMode::Wide { sum, .. } => sum.mean(this.count),
                },
                VarianceState::Anchored { window, .. } => window.sum.mean(this.count),
            };
            (mean, this.moment())
        }
        }
        mean_and_moment(self)
    }

    /// Read the population standard deviation without narrowing its exponent.
    pub fn population_std_wide(&self) -> Wide {
        let (sig, exp) = self.moment().parts();
        let norm = if exp & 1 == 0 { sig } else { sig * 2.0 };
        let p = self.count as f64;
        Wide::new((norm / (p * p)).sqrt(), exp.div_euclid(2))
    }

    /// Read population variance or a multiple of its standard deviation with
    /// the rounding of the anchored dispersion kernel when using anchors.
    #[cold]
    #[inline(never)]
    pub fn read_var_stat(&self, stddev: Option<f64>) -> f64 {
        match &self.state {
            VarianceState::Anchored { window, .. } => window.read_var_stat(self.count, stddev),
            VarianceState::Unanchored { .. } => var_stat_from_moment(self.moment(), self.count, stddev),
        }
    }

    /// Read the mean and standard deviation with the given degrees of freedom.
    #[cold]
    #[inline(never)]
    pub fn read_mean_std(&self, ddof: usize) -> (f64, f64) {
        match &self.state {
            VarianceState::Anchored { window, .. } => window.read_mean_std(self.count, ddof),
            VarianceState::Unanchored { .. } => {
                let (mean, moment) = self.mean_and_moment();
                let std = variance_from_moment(moment, self.count, ddof, 1, &|v, _| v.sqrt());
                (mean.value(), std)
            }
        }
    }
}
