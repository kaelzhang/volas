//! Amortized O(n) recovery for anchor-shifted dispersion kernels
//! (`var`, `stddev`, `rolling_std`, `rolling_mean_std`, `boll`, `bbw`, `hv`).
//!
//! Ordinary dispersion kernels shift each window by its anchor row `k` and read
//! `spread(p, Σx, k, Σ(x − k)²)`. While the current window's finite nonzero
//! exponents span at most [`SHIFTED_WIN_SPAN`] bits, scaling rows and `k` by a
//! segment power of two `2^-exp` keeps every shifted square and residual normal
//! without changing any significand, so `Scaled` mode preserves the ordinary
//! rounding bit for bit in amortized `O(1)` per row (even across 3+-word sums
//! via [`AmortizedShiftedSums`]). When a window's exponent span exceeds
//! [`SHIFTED_WIN_SPAN`], both batch and single-window recovery switch to exact
//! unscaled `WideSum` comoments.

use volas_numeric::exact::{Csum, spread};
use crate::raw::kernels::shifted_terms;
use volas_numeric::ieee::shift;
use volas_numeric::wide::{Wide, WideSum};

use super::{
    AmortizedShiftedSums, ExpWindow, QUAD_SPAN, charge, fits_scale, segment_end, value_exponent,
    variance_from_moment,
};

/// Window exponent span within which anchor-shifted scaled recovery preserves
/// ordinary `spread` rounding bit for bit; segments allow up to [`QUAD_SPAN`]
/// (100 bits of headroom) so gradual ramps stay amortized `O(n)`.
const SHIFTED_WIN_SPAN: i32 = 300;
const SHIFTED_SEG_SPAN: i32 = QUAD_SPAN;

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
        if let Some(e) = value_exponent(x) {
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
/// [`AmortizedShiftedVariance`], so single-row `var_step` resumes match batch bit for bit.
#[cold]
#[inline(never)]
pub(crate) fn window_shifted_var_stat(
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
/// [`AmortizedShiftedVariance`], so `mean_std_row` resumes match batch bit for bit.
#[cold]
#[inline(never)]
pub(crate) fn window_shifted_mean_std(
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

enum ShiftedVarMode {
    Scaled {
        exp: i32,
        k: f64,
        shifted: Box<AmortizedShiftedSums<2>>,
    },
    Wide {
        sum: Box<WideSum>,
        sq: Box<WideSum>,
    },
}

/// Amortized `O(n)` anchor-shifted dispersion recovery for clean rolling windows.
pub(crate) struct AmortizedShiftedVariance {
    mode: ShiftedVarMode,
    exps: ExpWindow,
    next_row: usize,
    seg_end: usize,
}

impl Default for AmortizedShiftedVariance {
    fn default() -> Self {
        Self {
            mode: ShiftedVarMode::Scaled {
                exp: 0,
                k: 0.0,
                shifted: Box::default(),
            },
            exps: ExpWindow::default(),
            next_row: usize::MAX,
            seg_end: 0,
        }
    }
}

impl AmortizedShiftedVariance {
    /// Ensure state covers the clean full window `[i + 1 - period ..= i]` under anchor `k`.
    pub(crate) fn step(
        &mut self,
        i: usize,
        period: usize,
        n: usize,
        k: f64,
        row: &impl Fn(usize) -> f64,
    ) {
        if self.next_row == i && i < self.seg_end {
            self.slide_one(i, period, n, k, row);
            return;
        }
        if self.next_row == i && i >= self.seg_end {
            let next_end = segment_end(i, period, n);
            match &self.mode {
                ShiftedVarMode::Scaled { exp, .. }
                    if fits_scale(*exp, SHIFTED_SEG_SPAN, i..next_end, row) =>
                {
                    self.seg_end = next_end;
                    self.slide_one(i, period, n, k, row);
                    return;
                }
                ShiftedVarMode::Wide { .. } => {
                    self.seg_end = next_end;
                    self.slide_one(i, period, n, k, row);
                    return;
                }
                ShiftedVarMode::Scaled { .. } => {}
            }
        }
        self.rebuild(i, period, n, k, row);
    }

    #[inline]
    fn window_is_narrow(&self) -> bool {
        self.exps.bounds().is_none_or(|(lo, hi)| hi - lo <= SHIFTED_WIN_SPAN)
    }

    fn slide_one(
        &mut self,
        i: usize,
        period: usize,
        n: usize,
        k: f64,
        row: &impl Fn(usize) -> f64,
    ) {
        self.exps.advance(i, period, row(i));
        let narrow = self.window_is_narrow();
        match &mut self.mode {
            ShiftedVarMode::Scaled { exp, k: cur_k, shifted } => {
                if !narrow {
                    self.promote_wide(i, period, n, row);
                    return;
                }
                let e = *exp;
                let anchor = cur_k.to_bits() != k.to_bits();
                if anchor {
                    *cur_k = k;
                }
                let ks = shift(k, -e);
                let start = i + 1 - period;
                let leaving = Some(shifted_terms(shift(row(i - period), -e), ks));
                let entering = Some(shifted_terms(shift(row(i), -e), ks));
                charge(1);
                shifted.step(anchor, true, start..=i, leaving, entering, |j| {
                    Some(shifted_terms(shift(row(j), -e), ks))
                });
            }
            ShiftedVarMode::Wide { sum, sq } => {
                if narrow {
                    self.rebuild(i, period, n, k, row);
                    return;
                }
                charge(1);
                let entering = row(i);
                let w_in = Wide::of(entering);
                sum.add_bounded(w_in);
                sq.add_float_product_bounded(w_in, w_in);
                let leaving = row(i - period);
                let w_out = Wide::of(leaving);
                let neg_out = Wide::of(-leaving);
                sum.add_bounded(neg_out);
                sq.add_float_product_bounded(neg_out, w_out);
            }
        }
        self.next_row = i + 1;
    }

    #[cold]
    #[inline(never)]
    fn rebuild(
        &mut self,
        i: usize,
        period: usize,
        n: usize,
        k: f64,
        row: &impl Fn(usize) -> f64,
    ) {
        let start = i + 1 - period;
        self.exps.rebuild(start, i, row);
        if self.window_is_narrow() {
            let limit = segment_end(i, period, n);
            let (mut lo, mut hi) = self.exps.bounds().unwrap_or((i32::MAX, i32::MIN));
            let mut seg_end = i + 1;
            charge(limit.saturating_sub(i + 1));
            for j in (i + 1)..limit {
                let v = row(j);
                if let Some(e) = value_exponent(v) {
                    let n_lo = lo.min(e);
                    let n_hi = hi.max(e);
                    if n_hi - n_lo > SHIFTED_SEG_SPAN {
                        break;
                    }
                    lo = n_lo;
                    hi = n_hi;
                }
                seg_end = j + 1;
            }
            let exp = if lo <= hi { hi } else { 0 };
            let ks = shift(k, -exp);
            let mut shifted = Box::<AmortizedShiftedSums<2>>::default();
            shifted.step(true, true, start..=i, None, None, |j| {
                Some(shifted_terms(shift(row(j), -exp), ks))
            });
            self.mode = ShiftedVarMode::Scaled { exp, k, shifted };
            self.seg_end = seg_end;
            self.next_row = i + 1;
        } else {
            self.promote_wide(i, period, n, row);
        }
    }

    #[cold]
    #[inline(never)]
    fn promote_wide(
        &mut self,
        i: usize,
        period: usize,
        n: usize,
        row: &impl Fn(usize) -> f64,
    ) {
        let start = i + 1 - period;
        let (sum, sq) = wide_window_sums((start..=i).map(row));
        self.mode = ShiftedVarMode::Wide { sum: Box::new(sum), sq: Box::new(sq) };
        self.seg_end = segment_end(i, period, n);
        self.next_row = i + 1;
    }

    /// Read population `var` (`None`) or `stddev` (`Some(nbdev)`) for the current window.
    pub(crate) fn read_var_stat(&self, period: usize, stddev: Option<f64>) -> f64 {
        volas_numeric::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn read_var_stat(this: &AmortizedShiftedVariance, period: usize, stddev: Option<f64>) -> f64 {
            match &this.mode {
                ShiftedVarMode::Scaled { exp, k, shifted } => {
                    let sums = shifted.state_sums();
                    read_scaled_var_stat(&sums, shift(*k, -*exp), *exp, period, stddev)
                }
                ShiftedVarMode::Wide { sum, sq } => {
                    let moment = sq.comoment_wide_bounded(sum, sum, period as f64);
                    var_stat_from_moment(moment, period, stddev)
                }
            }
        }
        }
        read_var_stat(self, period, stddev)
    }

    /// Read `(mean, std)` with `ddof` for the current window.
    pub(crate) fn read_mean_std(&self, period: usize, ddof: usize) -> (f64, f64) {
        volas_numeric::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn read_mean_std(this: &AmortizedShiftedVariance, period: usize, ddof: usize) -> (f64, f64) {
            match &this.mode {
                ShiftedVarMode::Scaled { exp, k, shifted } => {
                    let sums = shifted.state_sums();
                    read_scaled_mean_std(&sums, shift(*k, -*exp), *exp, period, ddof)
                }
                ShiftedVarMode::Wide { sum, sq } => {
                    let p = period as f64;
                    let moment = sq.comoment_wide_bounded(sum, sum, p);
                    let std = variance_from_moment(moment, period, ddof, 1, &|v, _| v.sqrt());
                    (sum.divided_by_wide(Wide::of(p)), std)
                }
            }
        }
        }
        read_mean_std(self, period, ddof)
    }
}
