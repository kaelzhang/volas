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

use crate::exact::RecoveryBox;
use crate::exact::{shift_row, spread, Csum};
use crate::exact::{shifted_terms, square_terms};
use crate::ieee::{shift, two_diff, two_prod, two_sum};
use crate::wide::{Wide, WideExpansion};
use crate::{SpillBudget, SpillExhausted};

use super::{
    charge, decide_segment, fits_scale, pick_scale, segment_end, unbiased_exponent,
    variance_from_moment, wide_mean_from_csum, win_start, ExpWindow, ScaleChoice, SegmentAction,
    QUAD_SPAN,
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
    budget: &SpillBudget,
) -> Result<Option<(i32, [Csum; 2])>, SpillExhausted> {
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
        return Ok(Some((0, [Csum::default(); 2])));
    }
    if hi - lo <= SHIFTED_WIN_SPAN {
        let ks = shift(k, -hi);
        let sums = Csum::try_of_rows(rows.map(|x| shifted_terms(shift(x, -hi), ks)), Some(budget))?;
        return Ok(Some((hi, sums)));
    }
    Ok(None)
}

fn try_wide_window_sums_in<'a>(
    rows: impl Iterator<Item = f64>,
    budget: Option<&'a SpillBudget>,
) -> Result<(WideExpansion<'a>, WideExpansion<'a>), SpillExhausted> {
    let mut sum = WideExpansion::with_budget(budget);
    let mut sq = WideExpansion::with_budget(budget);
    let mut visited = 0usize;
    for x in rows {
        visited += 1;
        let w = Wide::of(x);
        sum.try_add_bounded(w)?;
        sq.try_add_float_product_bounded(w, w)?;
    }
    charge(visited);
    sum.compress();
    sq.compress();
    Ok((sum, sq))
}

/// Single-window `var` / `stddev` recovery using the exact same span rule as
/// [`SlidingVariance`], bounded by `budget`, so single-row `var_step` resumes
/// match batch bit for bit.
#[cold]
#[inline(never)]
pub fn try_window_shifted_var_stat_in(
    rows: impl Iterator<Item = f64> + Clone,
    k: f64,
    period: usize,
    stddev: Option<f64>,
    budget: &SpillBudget,
) -> Result<f64, SpillExhausted> {
    if let Some((exp, sums)) = scaled_shifted_window(rows.clone(), k, budget)? {
        return Ok(read_scaled_var_stat(&sums, shift(k, -exp), exp, period, stddev));
    }
    let (sum, sq) = try_wide_window_sums_in(rows, Some(budget))?;
    let moment = sq.try_comoment_wide_bounded(&sum, &sum, period as f64)?;
    Ok(var_stat_from_moment(moment, period, stddev))
}

/// Single-window `(mean, std)` recovery using the exact same span rule as
/// [`SlidingVariance`], bounded by `budget`, so `mean_std_row` resumes match
/// batch bit for bit.
#[cold]
#[inline(never)]
pub fn try_window_shifted_mean_std_in(
    rows: impl Iterator<Item = f64> + Clone,
    k: f64,
    period: usize,
    ddof: usize,
    budget: &SpillBudget,
) -> Result<(f64, f64), SpillExhausted> {
    if let Some((exp, sums)) = scaled_shifted_window(rows.clone(), k, budget)? {
        return Ok(read_scaled_mean_std(&sums, shift(k, -exp), exp, period, ddof));
    }
    let (sum, sq) = try_wide_window_sums_in(rows, Some(budget))?;
    let p = period as f64;
    let moment = sq.try_comoment_wide_bounded(&sum, &sum, p)?;
    let std = variance_from_moment(moment, period, ddof, 1, &|v, _| v.sqrt());
    Ok((sum.try_divided_by_wide(Wide::of(p))?, std))
}

/// Recovery for full finite windows with a periodically renewed anchor.
/// Storage stays in extended units across exponent-span changes. A narrow
/// window reads the same rounded shifted-square terms as a scaled scan; a
/// wide window reads the second moment from exact unshifted products.
struct AnchoredVariance<'a> {
    budget: Option<&'a SpillBudget>,
    sum: WideExpansion<'a>,
    squares: WideExpansion<'a>,
    shifted: WideExpansion<'a>,
    exps: ExpWindow<'a>,
    anchor: f64,
    next: Option<usize>,
}

impl<'a> AnchoredVariance<'a> {
    fn with_budget(budget: Option<&'a SpillBudget>) -> Self {
        Self {
            budget,
            sum: WideExpansion::with_budget(budget),
            squares: WideExpansion::with_budget(budget),
            shifted: WideExpansion::with_budget(budget),
            exps: ExpWindow::with_budget(budget),
            anchor: 0.0,
            next: None,
        }
    }

    /// Advance to a full window. The anchor may change at each period boundary.
    fn try_step(
        &mut self,
        i: usize,
        period: usize,
        k: f64,
        row: &impl Fn(usize) -> f64,
    ) -> Result<(), SpillExhausted> {
        let start = i + 1 - period;
        let anchor = Wide::of(k);
        let consecutive = self.next == Some(i);
        let reanchor = !consecutive || self.anchor.to_bits() != k.to_bits();
        if consecutive {
            let entered = row(i);
            let left = row(i - period);
            charge(2);
            self.exps.try_advance(i, period, entered)?;
            self.try_update(entered, 1.0)?;
            self.try_update(left, -1.0)?;
            if !reanchor {
                self.shifted.try_add_bounded(Self::square(entered, anchor))?;
                self.shifted.try_add_bounded(-Self::square(left, anchor))?;
            }
        } else {
            self.exps.try_rebuild(start, i, row)?;
            let (sum, squares) = try_wide_window_sums_in((start..=i).map(row), self.budget)?;
            self.sum = sum;
            self.squares = squares;
        }
        if reanchor {
            let mut shifted = WideExpansion::with_budget(self.budget);
            charge(period);
            for j in start..=i {
                shifted.try_add_bounded(Self::square(row(j), anchor))?;
            }
            self.anchor = k;
            self.shifted = shifted;
        }
        self.next = Some(i + 1);
        Ok(())
    }

    fn try_update(&mut self, value: f64, sign: f64) -> Result<(), SpillExhausted> {
        let x = Wide::of(value);
        let signed = Wide::of(value * sign);
        self.sum.try_add_bounded(signed)?;
        self.squares.try_add_float_product_bounded(signed, x)
    }

    fn square(value: f64, anchor: Wide) -> Wide {
        let difference = Wide::of(value) - anchor;
        difference * difference
    }

    fn try_scaled(&self) -> Result<Option<(i32, [Csum; 2])>, SpillExhausted> {
        let (lo, hi) = self.exps.bounds().unwrap_or((0, 0));
        if hi - lo > SHIFTED_WIN_SPAN {
            return Ok(None);
        }
        let words = |sum: &WideExpansion<'_>, exp| -> Result<Csum, SpillExhausted> {
            let (high, low) = sum.try_shifted_csum_words(exp)?;
            Ok(Csum::from_parts(high, low, true))
        };
        Ok(Some((hi, [words(&self.sum, hi)?, words(&self.shifted, 2 * hi)?])))
    }

    /// Read population variance or a multiple of its standard deviation.
    fn try_read_var_stat(&self, period: usize, stddev: Option<f64>) -> Result<f64, SpillExhausted> {
        crate::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn read_var_stat(this: &AnchoredVariance<'_>, period: usize, stddev: Option<f64>) -> Result<f64, SpillExhausted> {
            if let Some((exp, sums)) = this.try_scaled()? {
                Ok(read_scaled_var_stat(&sums, shift(this.anchor, -exp), exp, period, stddev))
            } else {
                let moment = this.squares.try_comoment_wide_bounded(&this.sum, &this.sum, period as f64)?;
                Ok(var_stat_from_moment(moment, period, stddev))
            }
        }
        }
        read_var_stat(self, period, stddev)
    }

    /// Read the mean and standard deviation with the given degrees of freedom.
    fn try_read_mean_std(&self, period: usize, ddof: usize) -> Result<(f64, f64), SpillExhausted> {
        crate::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn read_mean_std(this: &AnchoredVariance<'_>, period: usize, ddof: usize) -> Result<(f64, f64), SpillExhausted> {
            if let Some((exp, sums)) = this.try_scaled()? {
                Ok(read_scaled_mean_std(&sums, shift(this.anchor, -exp), exp, period, ddof))
            } else {
                let p = period as f64;
                let moment = this.squares.try_comoment_wide_bounded(&this.sum, &this.sum, p)?;
                let std = variance_from_moment(moment, period, ddof, 1, &|v, _| v.sqrt());
                Ok((this.sum.try_divided_by_wide(Wide::of(p))?, std))
            }
        }
        }
        read_mean_std(self, period, ddof)
    }
}

enum VarMode<'a> {
    Scaled {
        exp: i32,
        sums: [Csum; 3],
    },
    Wide {
        sum: RecoveryBox<'a, WideExpansion<'a>>,
        sq: RecoveryBox<'a, WideExpansion<'a>>,
    },
}

/// Amortized O(n) sliding exact `(Σx, Σx²)` for variance, std, sem and mean+std.
pub struct UnanchoredVariance<'a> {
    budget: Option<&'a SpillBudget>,
    mode: VarMode<'a>,
    next_row: usize,
    seg_end: usize,
    count: usize,
    pos_inf: usize,
    neg_inf: usize,
}

impl<'a> UnanchoredVariance<'a> {
    pub fn with_budget(budget: Option<&'a SpillBudget>) -> Self {
        Self {
            budget,
            mode: VarMode::Scaled {
                exp: 0,
                sums: [Csum::default(); 3],
            },
            next_row: usize::MAX,
            seg_end: 0,
            count: 0,
            pos_inf: 0,
            neg_inf: 0,
        }
    }

    pub fn count(&self) -> usize {
        self.count
    }

    pub fn try_advance(
        &mut self,
        i: usize,
        period: usize,
        len: usize,
        row: &impl Fn(usize) -> f64,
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
    fn step(
        &mut self,
        i: usize,
        window: usize,
        n: usize,
        row: &impl Fn(usize) -> f64,
    ) -> Result<(), SpillExhausted> {
        let rolling = window != usize::MAX;
        let is_wide = matches!(self.mode, VarMode::Wide { .. });
        let exp = match self.mode {
            VarMode::Scaled { exp, .. } => exp,
            VarMode::Wide { .. } => 0,
        };
        if matches!(
            decide_segment(
                self.next_row,
                &mut self.seg_end,
                i,
                window,
                n,
                is_wide,
                |range| { fits_scale(exp, QUAD_SPAN, range, row) }
            ),
            SegmentAction::Slide
        ) {
            return self.slide_one(i, window, n, rolling, row);
        }
        self.rebuild(i, window, n, row)
    }

    #[cold]
    #[inline(never)]
    fn slide_one(
        &mut self,
        i: usize,
        window: usize,
        n: usize,
        rolling: bool,
        row: &impl Fn(usize) -> f64,
    ) -> Result<(), SpillExhausted> {
        crate::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn slide_variance(this: &mut UnanchoredVariance<'_>, i: usize, window: usize, n: usize, rolling: bool, row: &impl Fn(usize) -> f64) -> Result<(), SpillExhausted> {
            let entering = row(i);
            let leaving = if rolling && i >= window { row(i - window) } else { f64::NAN };
            let has_in = entering.is_finite();
            let has_out = rolling && i >= window && leaving.is_finite();
            if rolling && i >= window && !leaving.is_nan() {
                this.count -= 1;
                if leaving.is_infinite() {
                    if leaving.is_sign_positive() { this.pos_inf -= 1; } else { this.neg_inf -= 1; }
                }
            }
            if !entering.is_nan() {
                this.count += 1;
                if entering.is_infinite() {
                    if entering.is_sign_positive() { this.pos_inf += 1; } else { this.neg_inf += 1; }
                }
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
    fn rebuild(
        &mut self,
        i: usize,
        window: usize,
        n: usize,
        row: &impl Fn(usize) -> f64,
    ) -> Result<(), SpillExhausted> {
        let start = win_start(i, window);
        let seg_end = segment_end(i, window, n);
        match pick_scale(start..seg_end, QUAD_SPAN, row) {
            ScaleChoice::Common(exp) => {
                let mut sums = [Csum::default(); 3];
                let mut count = 0usize;
                let (mut pos_inf, mut neg_inf) = (0usize, 0usize);
                charge(i + 1 - start);
                for j in start..=i {
                    let x = row(j);
                    if x.is_finite() {
                        count += 1;
                        for (s, t) in sums.iter_mut().zip(square_terms(shift(x, -exp))) {
                            s.add(t);
                        }
                    } else if x.is_infinite() {
                        count += 1;
                        if x.is_sign_positive() { pos_inf += 1; } else { neg_inf += 1; }
                    }
                }
                self.count = count;
                self.pos_inf = pos_inf;
                self.neg_inf = neg_inf;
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
    fn promote_wide(
        &mut self,
        i: usize,
        window: usize,
        n: usize,
        row: &impl Fn(usize) -> f64,
    ) -> Result<(), SpillExhausted> {
        let start = win_start(i, window);
        let (mut sum, mut sq) = (
            WideExpansion::with_budget(self.budget),
            WideExpansion::with_budget(self.budget),
        );
        let mut count = 0usize;
        let (mut pos_inf, mut neg_inf) = (0usize, 0usize);
        charge(i + 1 - start);
        for j in start..=i {
            let x = row(j);
            if x.is_finite() {
                count += 1;
                let w = Wide::of(x);
                sum.try_add_bounded(w)?;
                sq.try_add_float_product_bounded(w, w)?;
            } else if x.is_infinite() {
                count += 1;
                if x.is_sign_positive() { pos_inf += 1; } else { neg_inf += 1; }
            }
        }
        sum.compress();
        sq.compress();
        let mode = VarMode::Wide {
            sum: RecoveryBox::try_new(sum, self.budget)?,
            sq: RecoveryBox::try_new(sq, self.budget)?,
        };
        self.count = count;
        self.pos_inf = pos_inf;
        self.neg_inf = neg_inf;
        self.mode = mode;
        self.seg_end = if window == usize::MAX {
            n
        } else {
            segment_end(i, window, n)
        };
        self.next_row = i + 1;
        Ok(())
    }

    /// Comoment `count·Σx² − (Σx)²` in O(1), matching the exact rounded `Wide`
    /// comoment bit for bit across both `VarMode::Scaled` and `VarMode::Wide`.
    pub fn try_moment(&self) -> Result<Wide, SpillExhausted> {
        crate::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn moment(this: &UnanchoredVariance<'_>) -> Result<Wide, SpillExhausted> {
            if this.pos_inf != 0 || this.neg_inf != 0 {
                return Ok(Wide::of(f64::NAN));
            }
            let n = this.count as f64;
            match &this.mode {
                VarMode::Scaled { exp, sums } => {
                    if let Some(certified) = certified_scaled_moment(n, *exp, sums) {
                        return Ok(certified);
                    }
                    scaled_moment_exact(n, *exp, sums, this.budget)
                }
                VarMode::Wide { sum, sq } => sq.try_comoment_wide_bounded(sum, sum, n),
            }
        }
        }
        moment(self)
    }

    /// Mean and comoment without narrowing their exponents.
    pub fn try_mean_and_moment(&self) -> Result<(Wide, Wide), SpillExhausted> {
        crate::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn mean_and_moment(this: &UnanchoredVariance<'_>) -> Result<(Wide, Wide), SpillExhausted> {
            if this.pos_inf != 0 || this.neg_inf != 0 {
                let mean = match (this.pos_inf > 0, this.neg_inf > 0) {
                    (true, true) => f64::NAN,
                    (true, false) => f64::INFINITY,
                    (false, true) => f64::NEG_INFINITY,
                    (false, false) => unreachable!(),
                };
                return Ok((Wide::of(mean), Wide::of(f64::NAN)));
            }
            let mean = match &this.mode {
                VarMode::Scaled { exp, sums } => wide_mean_from_csum(sums[0], *exp, this.count as f64),
                VarMode::Wide { sum, .. } => sum.try_mean(this.count)?,
            };
            Ok((mean, this.try_moment()?))
        }
        }
        mean_and_moment(self)
    }

    /// Read the population standard deviation without narrowing its exponent.
    pub fn try_population_std_wide(&self) -> Result<Wide, SpillExhausted> {
        Ok(population_std_from_moment(self.try_moment()?, self.count))
    }
}

/// Fast-path certified rounding of `n·Σx² − (Σx)²` from exact scaled `Csum`s.
/// Returns `Some(exact_rounded_wide)` only when the error bound proves the result
/// is strictly closer to `est` than to any rounding midpoint, guaranteeing bit-for-bit
/// agreement with `VarMode::Wide::try_comoment_wide_bounded`.
#[inline(always)]
fn certified_scaled_moment(n: f64, exp: i32, sums: &[Csum; 3]) -> Option<Wide> {
    const MIN_SCALE: f64 = f64::from_bits((1023 - 850) << 52);
    const MIN_EST: f64 = f64::from_bits((1023 - 900) << 52);
    const ERR_FACTOR: f64 = f64::from_bits((1023 - 90) << 52);

    let (sh, sl) = sums[0].words();
    let (q1h, q1l) = sums[1].words();
    let (q2h, q2l) = sums[2].words();

    let (np1_hi, np1_lo) = two_prod(n, q1h);
    let (s2_hi, s2_lo) = two_prod(sh, sh);
    let scale = np1_hi.abs().max(s2_hi.abs());
    if !scale.is_finite() || scale < MIN_SCALE {
        return None;
    }

    let (d_hi, d_lo) = two_diff(np1_hi, s2_hi);
    let q_lo = (q1l + q2h) + q2l;
    let tail = ((d_lo + (np1_lo - s2_lo)) + n.mul_add(q_lo, (-2.0 * sh) * sl)) - sl * sl;
    if !tail.is_finite() {
        return None;
    }

    let (est, rem) = two_sum(d_hi, tail);
    if !est.is_finite() || est < MIN_EST {
        return None;
    }
    let half_step = 0.5 * (est - est.next_down());
    let bound = scale * ERR_FACTOR;
    if rem.abs() + bound < half_step {
        Some(Wide::new(est, 2 * i64::from(exp)))
    } else {
        None
    }
}

#[cold]
#[inline(never)]
fn scaled_moment_exact(
    n: f64,
    exp: i32,
    sums: &[Csum; 3],
    budget: Option<&SpillBudget>,
) -> Result<Wide, SpillExhausted> {
    let sum = super::csum_to_wide(sums[0], exp, budget);
    let mut sq = super::csum_to_wide(sums[1], 2 * exp, budget);
    let (h2, l2) = sums[2].words();
    if h2 != 0.0 {
        sq.try_add_bounded(Wide::new(h2, 2 * i64::from(exp)))?;
    }
    if l2 != 0.0 {
        sq.try_add_bounded(Wide::new(l2, 2 * i64::from(exp)))?;
    }
    sq.compress();
    sq.try_comoment_wide_bounded(&sum, &sum, n)
}

#[inline]
fn population_std_from_moment(moment: Wide, count: usize) -> Wide {
    let (sig, exp) = moment.parts();
    let norm = if exp & 1 == 0 { sig } else { sig * 2.0 };
    let p = count as f64;
    Wide::new((norm / (p * p)).sqrt(), exp.div_euclid(2))
}

enum VarianceState<'a> {
    #[cfg(any(test, volas_test_work))]
    Unanchored {
        len: usize,
        window: UnanchoredVariance<'a>,
    },
    Anchored {
        origin: usize,
        budget: Option<&'a SpillBudget>,
        window: Option<RecoveryBox<'a, AnchoredVariance<'a>>>,
    },
}

/// Sliding second moments with optional absolute-position anchors.
pub struct SlidingVariance<'a> {
    state: VarianceState<'a>,
    count: usize,
}

impl<'a> SlidingVariance<'a> {
    /// Variance over finite samples in rolling or expanding windows.
    #[cfg(any(test, volas_test_work))]
    pub fn new(len: usize) -> Self {
        Self {
            state: VarianceState::Unanchored {
                len,
                window: UnanchoredVariance::with_budget(None),
            },
            count: 0,
        }
    }

    /// Fixed full-window variance with the same anchors as the ordinary
    /// rolling dispersion kernels.
    pub fn anchored(origin: usize, budget: Option<&'a SpillBudget>) -> Self {
        Self {
            state: VarianceState::Anchored {
                origin,
                budget,
                window: None,
            },
            count: 0,
        }
    }

    /// Advance the current window to `i`. An unanchored window can start
    /// partway through its warm-up and skips missing terms. Anchored callers
    /// provide full finite windows.
    pub fn try_step(
        &mut self,
        i: usize,
        period: usize,
        row: &impl Fn(usize) -> f64,
    ) -> Result<(), SpillExhausted> {
        match &mut self.state {
            #[cfg(any(test, volas_test_work))]
            VarianceState::Unanchored { len, window } => {
                window.try_advance(i, period, *len, row)?;
                self.count = window.count;
            }
            VarianceState::Anchored { origin, budget, window } => {
                let state = match window {
                    Some(state) => state,
                    None => window.insert(RecoveryBox::try_new(
                        AnchoredVariance::with_budget(*budget),
                        *budget,
                    )?),
                };
                if state.next != Some(i + 1) {
                    let anchor = row(shift_row(i, *origin + i, period));
                    state.try_step(i, period, anchor, row)?;
                }
                self.count = period;
            }
        }
        Ok(())
    }

    /// Keep an activated recovery in sync while the ordinary kernel supplies
    /// the row's output.
    pub fn try_advance_passthrough(
        &mut self,
        i: usize,
        period: usize,
        row: &impl Fn(usize) -> f64,
    ) -> Result<(), SpillExhausted> {
        if self.count != 0 {
            self.try_step(i, period, row)?;
        }
        Ok(())
    }

    /// Number of finite samples in the current window.
    #[inline]
    pub fn count(&self) -> usize {
        self.count
    }

    /// Comoment `count·Σx² − (Σx)²` in extended exponent units.
    #[cold]
    #[inline(never)]
    pub fn try_moment(&self) -> Result<Wide, SpillExhausted> {
        match &self.state {
            #[cfg(any(test, volas_test_work))]
            VarianceState::Unanchored { window, .. } => window.try_moment(),
            VarianceState::Anchored { window, .. } => match window {
                Some(window) => window
                    .squares
                    .try_comoment_wide_bounded(&window.sum, &window.sum, self.count as f64),
                None => Ok(Wide::default()),
            },
        }
    }

    /// Return the mean and comoment without narrowing their exponents.
    pub fn try_mean_and_moment(&self) -> Result<(Wide, Wide), SpillExhausted> {
        match &self.state {
            #[cfg(any(test, volas_test_work))]
            VarianceState::Unanchored { window, .. } => window.try_mean_and_moment(),
            VarianceState::Anchored { window, .. } => match window {
                Some(window) => Ok((window.sum.try_mean(self.count)?, self.try_moment()?)),
                None => Ok((Wide::default(), Wide::default())),
            },
        }
    }

    /// Read the population standard deviation without narrowing its exponent.
    pub fn try_population_std_wide(&self) -> Result<Wide, SpillExhausted> {
        match &self.state {
            #[cfg(any(test, volas_test_work))]
            VarianceState::Unanchored { window, .. } => window.try_population_std_wide(),
            VarianceState::Anchored { .. } => {
                Ok(population_std_from_moment(self.try_moment()?, self.count))
            }
        }
    }

    /// Read population variance or a multiple of its standard deviation with
    /// the rounding of the anchored dispersion kernel when using anchors.
    #[cold]
    #[inline(never)]
    pub fn try_read_var_stat(&self, stddev: Option<f64>) -> Result<f64, SpillExhausted> {
        match &self.state {
            VarianceState::Anchored { window, .. } => match window {
                Some(window) => window.try_read_var_stat(self.count, stddev),
                None => Ok(0.0),
            },
            #[cfg(any(test, volas_test_work))]
            VarianceState::Unanchored { .. } => {
                Ok(var_stat_from_moment(self.try_moment()?, self.count, stddev))
            }
        }
    }

    /// Read the mean and standard deviation with the given degrees of freedom.
    #[cold]
    #[inline(never)]
    pub fn try_read_mean_std(&self, ddof: usize) -> Result<(f64, f64), SpillExhausted> {
        match &self.state {
            VarianceState::Anchored { window, .. } => match window {
                Some(window) => window.try_read_mean_std(self.count, ddof),
                None => Ok((0.0, 0.0)),
            },
            #[cfg(any(test, volas_test_work))]
            VarianceState::Unanchored { .. } => {
                let (mean, moment) = self.try_mean_and_moment()?;
                let std = variance_from_moment(moment, self.count, ddof, 1, &|v, _| v.sqrt());
                Ok((mean.value(), std))
            }
        }
    }
}
