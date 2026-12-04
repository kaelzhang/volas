//! Amortized segment recovery for two-series rolling statistics (`correl`, `beta`).

use std::collections::VecDeque;

use super::{
    AmortizedShiftedSums, ExpWindow, QUAD_SPAN, ScaleChoice, charge, fits_scale, pick_scale,
    segment_end, value_exponent,
};
use volas_numeric::exact::{Csum, centred};
use volas_numeric::ieee::two_prod;
use volas_numeric::ieee::shift;
use volas_numeric::quotient::{CenteredQuotientSums, Quotient};
use volas_numeric::wide::{Wide, WideSum};

/// Window exponent span below which `correl` preserves the ordinary shifted-sum
/// rounding; segments allow up to `CORREL_SEG_SPAN` (100 bits of headroom) so
/// gradual ramps still amortize.
const CORREL_WIN_SPAN: i32 = 300;
const CORREL_SEG_SPAN: i32 = 400;

#[inline(always)]
fn correl_terms(x: f64, y: f64, (kx, ky): (f64, f64)) -> [f64; 5] {
    let (dx, dy) = (x - kx, y - ky);
    [x, y, dx * dx, dy * dy, dx * dy]
}

#[inline(always)]
fn correl_read_shifted(s: &[Csum; 5], (kx, ky): (f64, f64), p: f64) -> Option<f64> {
    let cxx = centred(p, (&s[0], kx), (&s[0], kx), &s[2]);
    let cyy = centred(p, (&s[1], ky), (&s[1], ky), &s[3]);
    if cxx <= 0.0 || cyy <= 0.0 {
        return Some(0.0);
    }
    let cxy = centred(p, (&s[0], kx), (&s[1], ky), &s[4]);
    let value = (cxy / (cxx.sqrt() * cyy.sqrt())).clamp(-1.0, 1.0);
    (value.abs() > f64::EPSILON).then_some(value)
}

#[derive(Default)]
struct WideCorrel {
    sx: WideSum,
    sy: WideSum,
    sxx: WideSum,
    syy: WideSum,
    sxy: WideSum,
}

impl WideCorrel {
    fn from_window(x: &[f64], y: &[f64], start: usize, end_inclusive: usize) -> Self {
        let mut wc = Self::default();
        charge(end_inclusive + 1 - start);
        for j in start..=end_inclusive {
            if !crate::missing::is_missing(x[j]) && !crate::missing::is_missing(y[j]) {
                wc.add_pair(x[j], y[j], true);
            }
        }
        wc.compress();
        wc
    }

    #[inline]
    fn add_pair(&mut self, xv: f64, yv: f64, enter: bool) {
        let sx = Wide::of(if enter { xv } else { -xv });
        let sy = Wide::of(if enter { yv } else { -yv });
        let wx = Wide::of(xv);
        let wy = Wide::of(yv);
        self.sx.add_bounded(sx);
        self.sy.add_bounded(sy);
        self.sxx.add_float_product_bounded(sx, wx);
        self.syy.add_float_product_bounded(sy, wy);
        self.sxy.add_float_product_bounded(sx, wy);
    }

    fn compress(&mut self) {
        self.sx.compress();
        self.sy.compress();
        self.sxx.compress();
        self.syy.compress();
        self.sxy.compress();
    }

    fn read(&self, p: f64) -> f64 {
        let xx = self.sxx.comoment_wide_bounded(&self.sx, &self.sx, p);
        let yy = self.syy.comoment_wide_bounded(&self.sy, &self.sy, p);
        if xx.parts().0 <= 0.0 || yy.parts().0 <= 0.0 {
            return 0.0;
        }
        let divisor = xx.sqrt() * yy.sqrt();
        self.sxy.comoment_divided_by_wide(&self.sx, &self.sy, p, divisor).clamp(-1.0, 1.0)
    }
}

/// Single-window `correl` recovery using the exact same `CORREL_WIN_SPAN` rule as
/// [`AmortizedCorrel`], so `correl_step` and batch `correl` agree bit for bit.
#[cold]
#[inline(never)]
pub(crate) fn correl_window_recover(x: &[f64], y: &[f64], k: (f64, f64)) -> f64 {
    let n = x.len();
    let span = |rows: &[f64]| -> Option<(i32, i32)> {
        let (mut lo, mut hi) = (i32::MAX, i32::MIN);
        for &v in rows {
            if let Some(e) = value_exponent(v) {
                lo = lo.min(e);
                hi = hi.max(e);
            }
        }
        (lo <= hi).then_some((lo, hi))
    };
    charge(n);
    let (sx, sy) = (span(x), span(y));
    let (Some((xl, xh)), Some((yl, yh))) = (sx, sy) else {
        return 0.0;
    };
    let p = n as f64;
    if xh - xl <= CORREL_WIN_SPAN && yh - yl <= CORREL_WIN_SPAN {
        let ks = (shift(k.0, -xh), shift(k.1, -yh));
        let sums = Csum::of_rows(
            x.iter()
                .zip(y)
                .map(|(&a, &b)| correl_terms(shift(a, -xh), shift(b, -yh), ks)),
        );
        if sums.iter().all(Csum::is_exact) {
            if let Some(value) = correl_read_shifted(&sums, ks, p) {
                return value;
            }
        }
    }
    WideCorrel::from_window(x, y, 0, n - 1).read(p)
}

enum CorrelMode {
    Scaled {
        ex: i32,
        ey: i32,
        k: (f64, f64),
        shifted: Box<AmortizedShiftedSums<5>>,
        wide: Option<Box<WideCorrel>>,
    },
    Wide(Box<WideCorrel>),
}

/// Amortized O(n) recovery for rolling Pearson correlation (`correl`).
pub(crate) struct AmortizedCorrel {
    mode: CorrelMode,
    exps_x: ExpWindow,
    exps_y: ExpWindow,
    next_row: usize,
    seg_end: usize,
}

impl Default for AmortizedCorrel {
    fn default() -> Self {
        Self {
            mode: CorrelMode::Scaled {
                ex: 0,
                ey: 0,
                k: (0.0, 0.0),
                shifted: Box::default(),
                wide: None,
            },
            exps_x: ExpWindow::default(),
            exps_y: ExpWindow::default(),
            next_row: usize::MAX,
            seg_end: 0,
        }
    }
}

impl AmortizedCorrel {
    pub(crate) fn step(
        &mut self,
        i: usize,
        period: usize,
        x: &[f64],
        y: &[f64],
        k: (f64, f64),
    ) -> f64 {
        volas_numeric::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn step_correlation(this: &mut AmortizedCorrel, i: usize, period: usize, x: &[f64], y: &[f64], k: (f64, f64)) -> f64 {
            let p = period as f64;
            if this.next_row == i && i < this.seg_end {
                this.slide_one(i, period, x, y, k);
            } else if this.next_row == i && i >= this.seg_end {
                let next_end = segment_end(i, period, x.len());
                let rx = |j: usize| x[j];
                let ry = |j: usize| y[j];
                match &this.mode {
                    CorrelMode::Scaled { ex, ey, .. }
                        if fits_scale(*ex, CORREL_SEG_SPAN, i..next_end, &rx)
                            && fits_scale(*ey, CORREL_SEG_SPAN, i..next_end, &ry) =>
                    {
                        this.seg_end = next_end;
                        this.slide_one(i, period, x, y, k);
                    }
                    CorrelMode::Wide(_) => {
                        this.seg_end = next_end;
                        this.slide_one(i, period, x, y, k);
                    }
                    _ => this.rebuild(i, period, x, y, k),
                }
            } else {
                this.rebuild(i, period, x, y, k);
            }
            this.read_current(i, period, x, y, p)
        }
        }
        step_correlation(self, i, period, x, y, k)
    }

    fn slide_one(&mut self, i: usize, period: usize, x: &[f64], y: &[f64], k: (f64, f64)) {
        // Callers invoke `step` only on clean windows (`bad == 0`), so consecutive
        // calls guarantee both entering row `i` and leaving row `i - period` are finite.
        self.exps_x.advance(i, period, x[i]);
        self.exps_y.advance(i, period, y[i]);

        let win_narrow = self.window_is_narrow();
        match &mut self.mode {
            CorrelMode::Scaled { ex, ey, k: cur_k, shifted, wide } => {
                charge(1);
                let (ex_v, ey_v) = (*ex, *ey);
                let anchor = cur_k.0.to_bits() != k.0.to_bits() || cur_k.1.to_bits() != k.1.to_bits();
                if anchor {
                    *cur_k = k;
                }
                let ks = (shift(k.0, -ex_v), shift(k.1, -ey_v));
                let start = i + 1 - period;
                let leaving = Some(correl_terms(shift(x[i - period], -ex_v), shift(y[i - period], -ey_v), ks));
                let entering = Some(correl_terms(shift(x[i], -ex_v), shift(y[i], -ey_v), ks));
                shifted.step(anchor, true, start..=i, leaving, entering, |j| {
                    Some(correl_terms(shift(x[j], -ex_v), shift(y[j], -ey_v), ks))
                });
                if let Some(wc) = wide {
                    wc.add_pair(x[i - period], y[i - period], false);
                    wc.add_pair(x[i], y[i], true);
                }
            }
            CorrelMode::Wide(wc) => {
                if win_narrow {
                    // Window returned to narrow span: switch back to Scaled so
                    // batch stays bit-identical to single-row `correl_step`.
                    self.rebuild(i, period, x, y, k);
                    return;
                }
                charge(1);
                wc.add_pair(x[i - period], y[i - period], false);
                wc.add_pair(x[i], y[i], true);
            }
        }
        self.next_row = i + 1;
    }

    fn window_is_narrow(&self) -> bool {
        let narrow = |b: Option<(i32, i32)>| b.is_none_or(|(lo, hi)| hi - lo <= CORREL_WIN_SPAN);
        narrow(self.exps_x.bounds()) && narrow(self.exps_y.bounds())
    }

    #[cold]
    #[inline(never)]
    fn rebuild(&mut self, i: usize, period: usize, x: &[f64], y: &[f64], k: (f64, f64)) {
        let start = i + 1 - period;
        self.exps_x.rebuild(start, i, &|j| x[j]);
        self.exps_y.rebuild(start, i, &|j| y[j]);

        if self.window_is_narrow() {
            // Find longest prefix of `[i + 1 .. (i + period).min(n)]` staying inside
            // a 400-bit band on each side.
            let limit = segment_end(i, period, x.len());
            let (mut xlo, mut xhi) = self.exps_x.bounds().unwrap_or((i32::MAX, i32::MIN));
            let (mut ylo, mut yhi) = self.exps_y.bounds().unwrap_or((i32::MAX, i32::MIN));
            let mut seg_end = i + 1;
            charge(limit.saturating_sub(i + 1));
            for j in (i + 1)..limit {
                let mut n_xlo = xlo;
                let mut n_xhi = xhi;
                let mut n_ylo = ylo;
                let mut n_yhi = yhi;
                if !crate::missing::is_missing(x[j]) && !crate::missing::is_missing(y[j]) {
                    if let Some(e) = value_exponent(x[j]) {
                        n_xlo = n_xlo.min(e);
                        n_xhi = n_xhi.max(e);
                    }
                    if let Some(e) = value_exponent(y[j]) {
                        n_ylo = n_ylo.min(e);
                        n_yhi = n_yhi.max(e);
                    }
                }
                let x_ok = n_xlo > n_xhi || n_xhi - n_xlo <= CORREL_SEG_SPAN;
                let y_ok = n_ylo > n_yhi || n_yhi - n_ylo <= CORREL_SEG_SPAN;
                if !x_ok || !y_ok {
                    break;
                }
                (xlo, xhi, ylo, yhi) = (n_xlo, n_xhi, n_ylo, n_yhi);
                seg_end = j + 1;
            }
            let ex = if xlo <= xhi { xhi } else { 0 };
            let ey = if ylo <= yhi { yhi } else { 0 };
            let ks = (shift(k.0, -ex), shift(k.1, -ey));
            let mut shifted = Box::<AmortizedShiftedSums<5>>::default();
            shifted.step(true, true, start..=i, None, None, |j| {
                Some(correl_terms(shift(x[j], -ex), shift(y[j], -ey), ks))
            });
            self.mode = CorrelMode::Scaled { ex, ey, k, shifted, wide: None };
            self.seg_end = seg_end;
            self.next_row = i + 1;
        } else {
            self.promote_wide(i, period, x, y);
        }
    }

    #[cold]
    #[inline(never)]
    fn promote_wide(&mut self, i: usize, period: usize, x: &[f64], y: &[f64]) {
        let start = i + 1 - period;
        let wc = WideCorrel::from_window(x, y, start, i);
        self.mode = CorrelMode::Wide(Box::new(wc));
        self.seg_end = segment_end(i, period, x.len());
        self.next_row = i + 1;
    }

    #[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(always))]
    fn read_current(&mut self, i: usize, period: usize, x: &[f64], y: &[f64], p: f64) -> f64 {
        let win_narrow = self.window_is_narrow();
        match &mut self.mode {
            CorrelMode::Scaled { ex, ey, k, shifted, wide } => {
                if win_narrow {
                    let sums = shifted.state_sums();
                    if sums.iter().all(Csum::is_exact) {
                        let ks = (shift(k.0, -*ex), shift(k.1, -*ey));
                        if let Some(value) = correl_read_shifted(&sums, ks, p) {
                            return value;
                        }
                    }
                }
                let wc = wide.get_or_insert_with(|| {
                    Box::new(WideCorrel::from_window(x, y, i + 1 - period, i))
                });
                wc.read(p)
            }
            CorrelMode::Wide(wc) => wc.read(p),
        }
    }
}

// --- AmortizedBeta + O(1) monotonic y_peak tracker ----------------------------

/// O(1) amortized sliding maximum of `(ry - ky)^2` over the current anchor's window.
#[derive(Default)]
pub(crate) struct PeakWindow {
    deque: VecDeque<(usize, f64)>,
}

impl PeakWindow {
    pub(crate) fn rebuild(&mut self, start: usize, end_inclusive: usize, sq: impl Fn(usize) -> f64) {
        self.deque.clear();
        charge(end_inclusive + 1 - start);
        for j in start..=end_inclusive {
            self.push(j, sq(j));
        }
    }

    #[inline]
    pub(crate) fn advance(&mut self, j: usize, period: usize, sq: f64) {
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
    pub(crate) fn peak(&self) -> f64 {
        self.deque.front().map_or(0.0, |&(_, v)| v)
    }
}

enum BetaMode {
    Scaled { ex: i32, ey: i32, sums: [Csum; 6] },
    Wide(Box<CenteredQuotientSums>),
}

#[inline(always)]
fn beta_scaled_terms(rx: f64, ry: f64) -> [f64; 6] {
    let (xx_h, xx_l) = two_prod(rx, rx);
    let (xy_h, xy_l) = two_prod(rx, ry);
    [rx, ry, xx_h, xx_l, xy_h, xy_l]
}

fn csum_pair_to_wide(s: Csum, exp: i32) -> WideSum {
    let mut w = WideSum::default();
    let (hi, lo) = s.words();
    if hi != 0.0 {
        w.add(Wide::new(hi, i64::from(exp)));
    }
    if lo != 0.0 {
        w.add(Wide::new(lo, i64::from(exp)));
    }
    w
}

/// Amortized O(n) recovery for rolling `beta` over return indices `j`.
pub(crate) struct AmortizedBeta {
    mode: BetaMode,
    next_j: usize,
    seg_end: usize,
}

impl Default for AmortizedBeta {
    fn default() -> Self {
        Self {
            mode: BetaMode::Scaled { ex: 0, ey: 0, sums: [Csum::default(); 6] },
            next_j: usize::MAX,
            seg_end: 0,
        }
    }
}

impl AmortizedBeta {
    /// Ensure recovery state covers return window `[j + 1 - period ..= j]`
    /// and return `beta = cross / variance` (bit-identical to `beta_recover`).
    pub(crate) fn step(
        &mut self,
        j: usize,
        period: usize,
        n_returns: usize,
        plain_return: &impl Fn(usize) -> (f64, f64, bool),
        wide_return: &impl Fn(usize) -> (Quotient, Quotient),
    ) -> f64 {
        if self.next_j == j && j < self.seg_end {
            self.slide_one(j, period, n_returns, plain_return, wide_return);
        } else if self.next_j == j && j >= self.seg_end {
            let next_end = segment_end(j, period, n_returns);
            match &self.mode {
                BetaMode::Scaled { ex, ey, .. }
                    if self.fits_returns(*ex, *ey, j..next_end, plain_return) =>
                {
                    self.seg_end = next_end;
                    self.slide_one(j, period, n_returns, plain_return, wide_return);
                }
                BetaMode::Wide(_) => {
                    self.seg_end = next_end;
                    self.slide_one(j, period, n_returns, plain_return, wide_return);
                }
                _ => self.rebuild(j, period, n_returns, plain_return, wide_return),
            }
        } else {
            self.rebuild(j, period, n_returns, plain_return, wide_return);
        }
        self.read(j, period, wide_return)
    }

    fn fits_returns(
        &self,
        ex: i32,
        ey: i32,
        range: std::ops::Range<usize>,
        plain_return: &impl Fn(usize) -> (f64, f64, bool),
    ) -> bool {
        let rx = |t: usize| {
            let (a, _, ok) = plain_return(t);
            if ok { a } else { f64::NAN }
        };
        let ry = |t: usize| {
            let (_, b, ok) = plain_return(t);
            if ok { b } else { f64::NAN }
        };
        // Also ensure no overflowing return exists in `range`.
        for t in range.clone() {
            let (a, b, ok) = plain_return(t);
            if ok && (!a.is_finite() || !b.is_finite()) {
                return false;
            }
        }
        fits_scale(ex, QUAD_SPAN, range.clone(), &rx) && fits_scale(ey, QUAD_SPAN, range, &ry)
    }

    #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
    fn slide_one(
        &mut self,
        j: usize,
        period: usize,
        n_returns: usize,
        plain_return: &impl Fn(usize) -> (f64, f64, bool),
        wide_return: &impl Fn(usize) -> (Quotient, Quotient),
    ) {
        volas_numeric::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(never))]
        fn slide_beta(this: &mut AmortizedBeta, j: usize, period: usize, n_returns: usize, plain_return: &impl Fn(usize) -> (f64, f64, bool), wide_return: &impl Fn(usize) -> (Quotient, Quotient)) {
            // Callers invoke `step` only on clean windows (`bad == 0`), so consecutive
            // calls guarantee both entering return `j` and leaving return `j - period` are complete.
            let (ax, ay, _) = plain_return(j);
            let (ox, oy, _) = plain_return(j - period);
            match &mut this.mode {
                BetaMode::Scaled { ex, ey, sums } => {
                    charge(1);
                    let (ex_v, ey_v) = (*ex, *ey);
                    for (s, t) in sums.iter_mut().zip(beta_scaled_terms(shift(ax, -ex_v), shift(ay, -ey_v))) {
                        s.add(t);
                    }
                    for (s, t) in sums.iter_mut().zip(beta_scaled_terms(shift(ox, -ex_v), shift(oy, -ey_v))) {
                        s.sub(t);
                    }
                    if !sums.iter().all(Csum::is_exact) {
                        this.promote_wide(j, period, n_returns, plain_return, wide_return);
                        return;
                    }
                }
                BetaMode::Wide(wb) => {
                    charge(1);
                    let (rx, ry) = wide_return(j);
                    wb.add(rx, ry);
                    let (rx, ry) = wide_return(j - period);
                    wb.sub(rx, ry);
                }
            }
            this.next_j = j + 1;
        }
        }
        slide_beta(self, j, period, n_returns, plain_return, wide_return)
    }

    #[cold]
    #[inline(never)]
    fn rebuild(
        &mut self,
        j: usize,
        period: usize,
        n_returns: usize,
        plain_return: &impl Fn(usize) -> (f64, f64, bool),
        wide_return: &impl Fn(usize) -> (Quotient, Quotient),
    ) {
        let start = j + 1 - period;
        let seg_end = segment_end(j, period, n_returns);
        let mut all_finite_returns = true;
        charge(seg_end - start);
        for t in start..seg_end {
            let (a, b, ok) = plain_return(t);
            if ok && (!a.is_finite() || !b.is_finite()) {
                all_finite_returns = false;
                break;
            }
        }
        if all_finite_returns {
            let rx = |t: usize| {
                let (a, _, ok) = plain_return(t);
                if ok { a } else { f64::NAN }
            };
            let ry = |t: usize| {
                let (_, b, ok) = plain_return(t);
                if ok { b } else { f64::NAN }
            };
            if let (ScaleChoice::Common(ex), ScaleChoice::Common(ey)) = (
                pick_scale(start..seg_end, QUAD_SPAN, &rx),
                pick_scale(start..seg_end, QUAD_SPAN, &ry),
            ) {
                let mut sums = [Csum::default(); 6];
                charge(period);
                for t in start..=j {
                    let (a, b, _) = plain_return(t);
                    for (s, term) in sums.iter_mut().zip(beta_scaled_terms(shift(a, -ex), shift(b, -ey))) {
                        s.add(term);
                    }
                }
                if sums.iter().all(Csum::is_exact) {
                    self.mode = BetaMode::Scaled { ex, ey, sums };
                    self.seg_end = seg_end;
                    self.next_j = j + 1;
                } else {
                    self.promote_wide(j, period, n_returns, plain_return, wide_return);
                }
            } else {
                self.promote_wide(j, period, n_returns, plain_return, wide_return);
            }
        } else {
            self.promote_wide(j, period, n_returns, plain_return, wide_return);
        }
    }

    #[cold]
    #[inline(never)]
    fn promote_wide(
        &mut self,
        j: usize,
        period: usize,
        n_returns: usize,
        plain_return: &impl Fn(usize) -> (f64, f64, bool),
        wide_return: &impl Fn(usize) -> (Quotient, Quotient),
    ) {
        let start = j + 1 - period;
        let mut wb = Box::<CenteredQuotientSums>::default();
        charge(period);
        for t in start..=j {
            if plain_return(t).2 {
                let (rx, ry) = wide_return(t);
                wb.add(rx, ry);
            }
        }
        wb.compress();
        self.mode = BetaMode::Wide(wb);
        self.seg_end = segment_end(j, period, n_returns);
        self.next_j = j + 1;
    }

    fn read(
        &mut self,
        j: usize,
        period: usize,
        wide_return: &impl Fn(usize) -> (Quotient, Quotient),
    ) -> f64 {
        let p = period as f64;
        match &mut self.mode {
            BetaMode::Scaled { ex, ey, sums } => {
                let sx = csum_pair_to_wide(sums[0], *ex);
                let sy = csum_pair_to_wide(sums[1], *ey);
                let mut sxx = csum_pair_to_wide(sums[2], 2 * *ex);
                let (l_hi, l_lo) = sums[3].words();
                if l_hi != 0.0 {
                    sxx.add(Wide::new(l_hi, 2 * i64::from(*ex)));
                }
                if l_lo != 0.0 {
                    sxx.add(Wide::new(l_lo, 2 * i64::from(*ex)));
                }
                let mut sxy = csum_pair_to_wide(sums[4], *ex + *ey);
                let (c_hi, c_lo) = sums[5].words();
                if c_hi != 0.0 {
                    sxy.add(Wide::new(c_hi, i64::from(*ex + *ey)));
                }
                if c_lo != 0.0 {
                    sxy.add(Wide::new(c_lo, i64::from(*ex + *ey)));
                }
                let variance = sxx.comoment_numerator(&sx, &sx, p);
                let cross = sxy.comoment_numerator(&sx, &sy, p);
                cross.divided_by_exact_ref(&variance).unwrap_or(0.0)
            }
            BetaMode::Wide(wb) => wb.try_ratio(period).unwrap_or_else(|| {
                charge(period);
                let start = j + 1 - period;
                CenteredQuotientSums::exact_ratio((start..=j).map(wide_return))
            }),
        }
    }
}
