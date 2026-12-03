//! Rolling dispersion: sliding standard deviation, alone and fused with the mean
//! (Bollinger bands / bandwidth need both).

use crate::accum::{spread, Anchors, Csum};
use crate::guard::Slide;
use crate::range::Flat;

/// Rolling standard deviation with `ddof` degrees of freedom; row 0 is at absolute
/// position `origin` (see [`crate::accum`]).
///
/// O(n) sliding exact sums of `x` and of the squared deviations `(x − K)²` from the
/// window's shift `K` (the value at its anchor row, see [`crate::accum`]'s second
/// moments): `var = (Σd² − (Σd)²/n) / (n − ddof)` — within `(36n + 2)·2⁻⁵³` of the exact
/// variance however the window's level dwarfs its spread, exactly zero for a flat
/// window — emitted only for fully-populated windows.
#[inline]
pub fn rolling_std(data: &[f64], period: usize, ddof: usize, origin: usize) -> Vec<f64> {
    rolling_dispersion_pass(data, period, ddof, origin, &mut (), |_, std| std)
}

/// The terms of a window's `[Σx, Σ(x − k)²]` for the row value `x` under the shift `k`.
#[inline(always)]
pub(crate) fn shifted_terms(x: f64, k: f64) -> [f64; 2] {
    let d = x - k;
    [x, d * d]
}

/// The mean and standard deviation of a window of `p` rows from its exact sums
/// `[Σx, Σ(x − k)²]` ([`shifted_terms`]) where the centred sum of squares is in the
/// trusted range ([`crate::range`] — the sums are then finite, and so is the mean), else
/// whatever `doubt` settles `(mean, centred sum)` as.
#[inline(always)]
pub(crate) fn mean_std_of_sums([sum, sq]: &[Csum; 2], k: f64, p: f64, denom: f64, doubt: impl FnOnce(f64, f64) -> (f64, f64)) -> (f64, f64) {
    let (mean, c) = spread(p, sum, k, sq);
    if crate::range::trusted(c) { (mean, (c / denom).sqrt()) } else { doubt(mean, c) }
}

/// The IEEE reading of sums outside the trusted range: a flat window's zero deviation;
/// for a window holding a non-finite value the sum's infinity (or NaN) over `p` as
/// mean, NaN as deviation.
#[inline(always)]
fn mean_std_as_read(sum: &Csum, mean: f64, c: f64, p: f64, denom: f64) -> (f64, f64) {
    let variance = c / denom;
    let total = sum.value();
    let mean = if total.is_finite() { mean } else { total / p };
    (mean, if variance.is_nan() { f64::NAN } else { variance.max(0.0).sqrt() })
}

/// Mean and std of the window `rows` (shifted by `k`) evaluated on its own rows — the
/// value of a window holding a non-finite row: its exact sums' IEEE reading.
pub(crate) fn window_mean_std_of(
    rows: impl Iterator<Item = f64> + Clone,
    k: f64,
    p: f64,
    denom: f64,
) -> (f64, f64) {
    let [sum, sq] = Csum::of_rows(rows.map(|x| shifted_terms(x, k)));
    let (mean, c) = spread(p, &sum, k, &sq);
    mean_std_as_read(&sum, mean, c, p, denom)
}

/// The window of finite rows `term(i + 1 - period..=i)` whose centred sum of squares
/// `c` read outside the trusted range.
pub(crate) struct Doubted<'a, F> {
    pub(crate) term: F,
    pub(crate) i: usize,
    pub(crate) period: usize,
    pub(crate) k: f64,
    pub(crate) denom: f64,
    pub(crate) run: &'a mut Flat,
}

impl<F: Fn(usize) -> f64> Doubted<'_, F> {
    /// Its mean and standard deviation: a constant window's reading stands; any other
    /// window keeps the exact mean and scales its dispersion into range.
    #[cold]
    #[inline(never)]
    pub(crate) fn mean_std(self, sum: &Csum, mean: f64, c: f64) -> (f64, f64) {
        let Doubted { term, i, period, k, denom, run } = self;
        let p = period as f64;
        if c.is_finite() && crate::range::constant(k, || run.equal(i, period, k, &term)) {
            return mean_std_as_read(sum, mean, c, p, denom);
        }
        let ddof = period - denom as usize;
        let rows = (i + 1 - period..=i).map(&term);
        let moment = crate::range::amortized::window_variance_moment(rows.clone());
        let std = crate::range::amortized::variance_from_moment(moment, period, ddof, 1, &|v, _| v.sqrt());
        let mean = crate::range::mean_of(rows.map(|v| (1.0, v)), p);
        (mean, std)
    }
}

/// Fused rolling **mean and std** in a single pass — one sliding accumulation of Σx
/// and Σ(x − K)² (row 0 at absolute position `origin`). Bollinger bands / bandwidth need
/// both, so this halves the rolling work.
#[inline]
pub fn rolling_mean_std(
    data: &[f64],
    period: usize,
    ddof: usize,
    origin: usize,
) -> (Vec<f64>, Vec<f64>) {
    rolling_mean_std_pass(data, period, ddof, origin, &mut ())
}

/// The fused batch pass with terminal-state publication.
#[inline]
pub fn rolling_mean_std_pass(data: &[f64], period: usize, ddof: usize, origin: usize, states: &mut impl crate::pass::StateSink) -> (Vec<f64>, Vec<f64>) {
    let mut mean = vec![f64::NAN; data.len()];
    let mut std = vec![f64::NAN; data.len()];
    rolling_mean_std_each(data, period, ddof, origin, states, |i, m, d| { mean[i] = m; std[i] = d; });
    (mean, std)
}

/// Project mean/std directly into one owned output column, including the original
/// warm-up arithmetic, without materializing either intermediate column.
#[inline]
pub fn rolling_dispersion_pass(data: &[f64], period: usize, ddof: usize, origin: usize, states: &mut impl crate::pass::StateSink, project: impl Fn(f64, f64) -> f64) -> Vec<f64> {
    let mut out = vec![project(f64::NAN, f64::NAN); data.len()];
    rolling_mean_std_each(data, period, ddof, origin, states, |i, m, d| out[i] = project(m, d));
    out
}

volas_core::fma_dispatch! {
fn rolling_mean_std_each(data: &[f64], period: usize, ddof: usize, origin: usize, states: &mut impl crate::pass::StateSink, emit: impl FnMut(usize, f64, f64)) {
    let mut emit = emit;
    let n = data.len();
    if period == 0 || period > n || period <= ddof || origin.checked_add(n).is_none() {
        return;
    }
    let p = period as f64;
    let denom = (period - ddof) as f64;
    // Fast path — one clean sliding pass emitting both outputs, no per-element NaN
    // bookkeeping: the careful slide's arithmetic ([`mean_std_row`]) on clean data. The
    // shift is the value at the latest anchor row (the first row before one), and the
    // sums are rebuilt at every anchor. A non-finite value poisons the sums (and marks
    // them inexact); that is checked at every re-anchoring and at the end, and then the
    // careful path takes over.
    'fast: {
        let src = data;
        let mut sums = [Csum::default(); 2];
        let mut anchors = Anchors::from(origin, period);
        let mut k = src[0];
        let mut clean = true;
        // whether every shift so far was at an ordinary level (see `crate::range`)
        let mut level = true;
        {
            for i in 0..n {
                let anchor = anchors.tick();
                if anchor {
                    k = src[i];
                }
                for (s, t) in sums.iter_mut().zip(shifted_terms(src[i], k)) {
                    s.add(t);
                }
                if i >= period {
                    for (s, t) in sums.iter_mut().zip(shifted_terms(src[i - period], k)) {
                        s.sub(t);
                    }
                }
                if anchor || (i + 1 >= period && !sums.iter().all(Csum::is_exact)) {
                    level &= crate::range::level(k);
                    clean &= sums.iter().all(|s| s.value().is_finite());
                    if clean {
                        let rows = &src[(i + 1).saturating_sub(period)..=i];
                        sums = Csum::of_rows(rows.iter().map(|&x| shifted_terms(x, k)));
                        clean = sums.iter().all(Csum::is_exact);
                    }
                }
                if i + 1 >= period {
                    let (mean, c) = spread(p, &sums[0], k, &sums[1]);
                    // A non-finite sum would also poison the centering
                    // product. A finite moment proves the fast read, without
                    // rereading the sum or carrying a per-row flag.
                    if !c.is_finite() {
                        break 'fast;
                    }
                    emit(i, mean, (c / denom).max(0.0).sqrt());
                }
                states.record(i, n, |out| Slide::append_components(out, sums, 0, origin + i + 1));
            }
        }
        if clean && sums.iter().all(|s| s.value().is_finite()) && (level || crate::range::ordinary(src)) {
            return;
        }
    }
    states.restart();
    rolling_mean_std_careful(data, period, ddof, origin, states, emit);
}
}

#[cold]
#[inline(never)]
fn rolling_mean_std_careful(
    data: &[f64],
    period: usize,
    ddof: usize,
    origin: usize,
    states: &mut impl crate::pass::StateSink,
    mut emit: impl FnMut(usize, f64, f64),
) {
    let n = data.len();
    let p = period as f64;
    let denom = (period - ddof) as f64;
    let mut shifted = crate::range::amortized::AmortizedShiftedSums::<2>::default();
    let mut anchors = Anchors::from(origin, period);
    let mut k = data[0];
    let mut bad = 0usize;
    let (mut nan_cnt, mut pos_inf, mut neg_inf) = (0usize, 0usize, 0usize);
    let mut run = Flat::default();
    let mut amort = crate::range::amortized::AmortizedVariance::default();
    let mut amort_active = false;
    let row = |j: usize| data[j];
    for i in 0..n {
        let anchor = anchors.tick();
        if anchor {
            k = data[i];
        }
        let x = data[i];
        let entering = if !crate::missing::is_missing(x) {
            Some(shifted_terms(x, k))
        } else {
            bad += 1;
            if x.is_nan() {
                nan_cnt += 1;
            } else if x.is_sign_positive() {
                pos_inf += 1;
            } else {
                neg_inf += 1;
            }
            None
        };
        let leaving = if i >= period {
            let old = data[i - period];
            if !crate::missing::is_missing(old) {
                Some(shifted_terms(old, k))
            } else {
                bad -= 1;
                if old.is_nan() {
                    nan_cnt -= 1;
                } else if old.is_sign_positive() {
                    pos_inf -= 1;
                } else {
                    neg_inf -= 1;
                }
                None
            }
        } else {
            None
        };
        let full = i + 1 >= period;
        let start = (i + 1).saturating_sub(period);
        let cur_sums = shifted.step_add_drop(anchor, full, start..=i, leaving, entering, |j| {
            let v = data[j];
            (!crate::missing::is_missing(v)).then(|| shifted_terms(v, k))
        });
        if amort_active {
            amort.step(i, period, n, &row);
        }
        let mut recover = || {
            if !amort_active {
                amort.step(i, period, n, &row);
                amort_active = true;
            }
            let std = crate::range::amortized::variance_from_moment(
                amort.moment(),
                period,
                ddof,
                1,
                &|v, _| v.sqrt(),
            );
            (amort.mean(), std)
        };
        let (m, d) = if !full {
            (f64::NAN, f64::NAN)
        } else if bad != 0 {
            let bad_mean = if nan_cnt > 0 || (pos_inf > 0 && neg_inf > 0) {
                f64::NAN
            } else if pos_inf > 0 {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            };
            (bad_mean, f64::NAN)
        } else if let Some(sums) = cur_sums {
            let (mean, c) = spread(p, &sums[0], k, &sums[1]);
            if crate::range::trusted(c) {
                (mean, (c / denom).sqrt())
            } else if c.is_finite() && crate::range::constant(k, || run.equal(i, period, k, row)) {
                mean_std_as_read(&sums[0], mean, c, p, denom)
            } else {
                recover()
            }
        } else {
            recover()
        };
        emit(i, m, d);
        states.record(i, n, |out| {
            let sums = shifted.publish_sums(start..=i, None, |j| {
                let v = data[j];
                (!crate::missing::is_missing(v)).then(|| shifted_terms(v, k))
            });
            Slide::append_components(out, sums, bad, origin + i + 1);
        });
    }
}
