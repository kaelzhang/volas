use crate::accum::{centred, deviation, shift_row, spread, Accumulator, Anchors, Csum};
use crate::raw::kernels::shifted_terms;
use crate::guard::{state_after, Order, Slide, Window};
use crate::guard::{NonFiniteRows, RowGuard, Unguarded};
use crate::range::Flat;
use volas_core::float::{Wide, exact_centered_cross};

mod admits; mod linreg_recovery; pub use admits::*;

// ---------------------------------------------------------------------------
// Statistic — rolling regression & dispersion
// ---------------------------------------------------------------------------

/// Compute only the requested regression line, using the shared exact sliding fit.
fn linreg_fit_pass<const BOUNDED: bool>(data: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink, line: LinregLine, project: impl Fn(f64, f64) -> f64) -> Vec<f64> {
    let (out, finite) = linreg_fit_with::<Unguarded, BOUNDED>(data, period, origin, states, line, &project);
    if BOUNDED || finite { out } else {
        linreg_nonfinite(data, period, origin, states, line, &project)
    }
}

#[cold]
#[inline(never)]
fn linreg_nonfinite(data: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink, line: LinregLine, project: &impl Fn(f64, f64) -> f64) -> Vec<f64> {
    states.restart();
    linreg_fit_with::<NonFiniteRows, false>(data, period, origin, states, line, project).0
}

volas_core::fma_dispatch! {
/// A guarded regression slide. A non-finite window is fitted directly on its rows.
/// The exact running sums are `Σy` and `Σ age·y` (newest age zero, products
/// from [`Csum::add_prod`]). Updating the weighted sum adds the old `Σy` and
/// removes `period·leaving` before updating `Σy`. The fit shifts both at the
/// window anchor ([`linreg_fit_of`]) to preserve the trend through cancellation.
/// The pass also reports whether its running sums and fits stayed finite.
fn linreg_fit_with[G: RowGuard, const BOUNDED: bool]::[G, BOUNDED](data: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink, line: LinregLine, project: &impl Fn(f64, f64) -> f64) -> (Vec<f64>, bool) {
    let n = data.len();
    if period == 0 || period > n || origin.checked_add(n).is_none() {
        return (vec![project(f64::NAN, f64::NAN); n], true);
    }
    let p = period as f64;
    let (sum_x, divisor) = linreg_x_sums(period);
    // Single-write: NaN warm-up `[0, period-1)`, each valid row written once.
    let mut out = crate::buf::OutBuf::warmup(n, period - 1);
    let mut guard = G::default();
    let mut anchors = Anchors::from(origin, period);
    let mut k = data[0];
    let mut finite = true;
    let (mut sum_d, mut sum_ad) = (Csum::default(), Csum::default());
    for i in 0..n {
        if anchors.tick() {
            k = data[i];
        }
        let entering = data[i];
        let came_in = guard.enter(!crate::missing::is_missing(entering));
        let leaving = (i >= period).then(|| data[i - period]);
        let went_out = leaving.is_some_and(|l| guard.leave(!crate::missing::is_missing(l)));
        linreg_slide(&mut sum_d, &mut sum_ad, p, came_in.then_some(entering), leaving.filter(|_| went_out));
        let full = i + 1 >= period;
        let rows = &data[(i + 1).saturating_sub(period)..=i];
        if full && !(sum_d.is_exact() && sum_ad.is_exact()) {
            // The fast pass stops once a non-finite row has poisoned it (the careful
            // pass recomputes every row); the careful pass always re-sums.
            if !BOUNDED { finite &= sum_d.value().is_finite() && sum_ad.value().is_finite(); }
            if finite || !guard.counts(false) {
                (sum_d, sum_ad) = linreg_sums(rows, |y| guard.counts(!crate::missing::is_missing(y)));
            }
        }
        states.record(i, n, |out| {
            Slide::append_components(out, [sum_d, sum_ad], guard.bad(), (i + 1).min(period));
            out.push((origin + i + 1) as f64);
        });
        if !full {
            continue;
        }
        let value = if BOUNDED {
            let (m, b) = linreg_fit_of::<true>(p, sum_x, divisor, k, &sum_d, &sum_ad);
            project(m, b)
        } else if guard.clean() {
            let fit = linreg_fit_of::<false>(p, sum_x, divisor, k, &sum_d, &sum_ad);
            let fitted = fit_is_finite(fit);
            if guard.counts(false) {
                finite &= fitted;
            } else if !fitted {
                unsafe { out.set(i, linreg_recovery::read(rows, line, k, sum_x, divisor, project)) }; // SAFETY: `i < n`, the buffer's length.
                continue;
            }
            project(fit.0, fit.1)
        } else {
            project(f64::NAN, f64::NAN)
        };
        unsafe { out.set(i, value) }; // SAFETY: `i < n`, the buffer's length.
    }
    let finite = BOUNDED || (finite && sum_d.value().is_finite() && sum_ad.value().is_finite());
    (out.finish(), finite)
}
}

/// The fit sums `(Σy, Σ age·y)` of one window's `rows` (oldest first, the newest at age
/// 0), of the rows `admit` keeps — every re-sum, and a window holding a bad row (out of
/// the slide's loop).
#[cold]
#[inline(never)]
fn linreg_sums(rows: &[f64], admit: impl Fn(f64) -> bool) -> (Csum, Csum) {
    let [sum_y, sum_xy] = Csum::settle(linreg_sums_in(rows, &admit), || linreg_sums_in(rows, &admit));
    (sum_y, sum_xy)
}

volas_core::fma_dispatch! {
/// [`linreg_sums`] over an [`Accumulator`].
fn linreg_sums_in[A: Accumulator]::[A](rows: &[f64], admit: &impl Fn(f64) -> bool) -> [A; 2] {
    let (mut sum_y, mut sum_xy) = (A::default(), A::default());
    for (j, &y) in rows.iter().enumerate() {
        if admit(y) {
            sum_y.add(y);
            sum_xy.add_prod((rows.len() - 1 - j) as f64, y);
        }
    }
    [sum_y, sum_xy]
}
}

/// The fit `(m, b)` of a window of `p` rows from its exact sums `Σy`, `Σ age·y`
/// (`sum_x`, `divisor` from [`linreg_x_sums`]), read on the data shifted by `k`, the
/// window's anchor-row value ([`deviation`]): `m = (p·Σ age·(y − k) − Σage·Σ(y − k)) /
/// divisor`, `b = k + (Σ(y − k) − m·Σage) / p` — within `90·2⁻⁵³·R/(p + 1) + 2⁻⁵³·|m|`
/// of the exact slope for a window of range `R`, exactly 0 for a flat window. A window
/// holding a non-finite value reads its IEEE value.
#[inline(always)]
fn linreg_fit_of<const BOUNDED: bool>(p: f64, sum_x: f64, divisor: f64, k: f64, sum_y: &Csum, sum_xy: &Csum) -> (f64, f64) {
    let total = sum_y.value();
    let total_xy = sum_xy.value();
    // Self-subtraction is zero exactly for finite sums; unlike is_finite this
    // needs no integer infinity threshold materialized on each full window.
    #[allow(clippy::eq_op)]
    let finite = total - total == 0.0;
    if !BOUNDED && !finite {
        return linreg_ieee_fit(p, sum_x, divisor, total, total_xy);
    }
    let dy = deviation(sum_y, p, k);
    let m = (p * deviation(sum_xy, sum_x, k) - sum_x * dy) / divisor;
    (m, k + (dy - m * sum_x) / p)
}

#[inline(always)]
fn fit_is_finite(fit: (f64, f64)) -> bool {
    // Self-subtraction is zero exactly for a finite value.
    #[allow(clippy::eq_op)]
    { (fit.0 - fit.0 == 0.0) & (fit.1 - fit.1 == 0.0) }
}

#[cold]
#[inline(never)]
fn linreg_ieee_fit(p: f64, sum_x: f64, divisor: f64, total: f64, total_xy: f64) -> (f64, f64) {
    let m = (p * total_xy - sum_x * total) / divisor;
    (m, (total - m * sum_x) / p)
}

/// The fit's closed-form `x` sums over ages `0..period`: `(Σx, Σx·Σx − period·Σx²)`.
/// `Σx² = (period−1)·period·(2·period−1)/6` is formed in `u128` — exact for every
/// period a series can have (in `usize` it overflows from period 2,097,153) — and
/// rounded to `f64` once. Past 2⁴² the product leaves `u128` too: a period no series
/// meets, whose sums are formed in `f64` so the function stays total.
fn linreg_x_sums(period: usize) -> (f64, f64) {
    let p = period as f64;
    let sum_x = p * period.saturating_sub(1) as f64 * 0.5;
    let q = period as u128;
    let sum_x_sqr = q
        .checked_mul(q.saturating_sub(1))
        .and_then(|v| v.checked_mul((2 * q).saturating_sub(1)))
        .map_or_else(|| (p - 1.0) * p * (2.0 * p - 1.0) / 6.0, |v| (v / 6) as f64);
    (sum_x, sum_x * sum_x - p * sum_x_sqr)
}

/// Slide `(Σy, Σ age·y)` one bar: every retained point ages by one (`Σ age·y` gains
/// the old `Σy`), the leaving point (if it was in the sums) drops its `period·y`, then
/// `Σy` takes the entering point and drops the leaving one.
#[inline(always)]
fn linreg_slide(sum_y: &mut Csum, sum_xy: &mut Csum, p: f64, entering: Option<f64>, leaving: Option<f64>) {
    sum_xy.add_sum(sum_y);
    if let Some(l) = leaving {
        sum_xy.sub_prod(p, l);
    }
    if let Some(e) = entering {
        sum_y.add(e);
    }
    if let Some(l) = leaving {
        sum_y.sub(l);
    }
}

/// Linear regression value at the current bar: `b + m·(period-1)` (TA-Lib LINEARREG).
pub fn linearreg(data: &[f64], period: usize, origin: usize) -> Vec<f64> {
    linreg_pass(data, period, LinregLine::Value, origin, &mut ())
}

/// Linear regression slope `m` (TA-Lib LINEARREG_SLOPE).
pub fn linearreg_slope(data: &[f64], period: usize, origin: usize) -> Vec<f64> {
    linreg_pass(data, period, LinregLine::Slope, origin, &mut ())
}

/// Linear regression intercept `b` (TA-Lib LINEARREG_INTERCEPT).
pub fn linearreg_intercept(data: &[f64], period: usize, origin: usize) -> Vec<f64> {
    linreg_pass(data, period, LinregLine::Intercept, origin, &mut ())
}

/// Linear regression angle in degrees: `atan(m)·180/π` (TA-Lib LINEARREG_ANGLE).
pub fn linearreg_angle(data: &[f64], period: usize, origin: usize) -> Vec<f64> {
    linreg_pass(data, period, LinregLine::Angle, origin, &mut ())
}

/// Time series forecast — regression value one bar ahead: `b + m·period` (TA-Lib TSF).
pub fn tsf(data: &[f64], period: usize, origin: usize) -> Vec<f64> {
    linreg_pass(data, period, LinregLine::Forecast, origin, &mut ())
}

/// Rolling population variance over `period`: `(Σd² − (Σd)²/p) / p` on the data shifted
/// by the window's anchor-row value (`d = x − K`, see [`crate::accum`]'s second moments),
/// O(n) via sliding exact sums of `x` and `d²` in TA-Lib's operation order (add the
/// current row, read, drop the trailing one) — within `(36p + 2)·2⁻⁵³` of the exact
/// variance however the window's level dwarfs its spread, never negative, exactly zero
/// for a flat window (TA-Lib's one-pass `Σx²/p − (Σx/p)²` instead cancels to rounding
/// noise, which can be negative). NaN during warm-up. Shared by `var` and
/// `stddev`. Window-local: a non-finite row affects only the windows holding it (a
/// window holding one is NaN — see [`crate::guard`]).
fn rolling_var(data: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink, stddev: Option<f64>) -> Vec<f64> {
    // the fast pass reads variances; a deviation is read from each afterwards
    let (mut out, finite) = rolling_var_with::<Unguarded>(data, period, origin, states, None);
    if !finite {
        return var_nonfinite(data, period, origin, states, stddev);
    }
    if stddev.is_some() {
        for v in &mut out {
            *v = var_read(*v, stddev);
        }
    }
    out
}

/// Variance batch pass with terminal-state publication.
pub fn var_pass(data: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    rolling_var(data, period, origin, states, None)
}

/// Standard-deviation batch pass ([`stddev`]) with terminal-state publication: the
/// variance pass, each row read as `nbdev` standard deviations.
pub fn stddev_pass(data: &[f64], period: usize, nbdev: f64, origin: usize, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    rolling_var(data, period, origin, states, Some(nbdev))
}

#[cold]
#[inline(never)]
fn var_nonfinite(data: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink, stddev: Option<f64>) -> Vec<f64> {
    states.restart();
    rolling_var_with::<NonFiniteRows>(data, period, origin, states, stddev).0
}

volas_core::fma_dispatch! {
/// A guarded variance slide over `[Σx, Σ(x − K)²]`, with an exactness report.
/// Rebuild the sums at each absolute period boundary (where `K` changes) or
/// when a sum goes inexact. See [`shift_row`] and [`var_read`].
fn rolling_var_with[G: RowGuard]::[G](data: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink, stddev: Option<f64>) -> (Vec<f64>, bool) {
    let n = data.len();
    if period == 0 || period > n || origin.checked_add(n).is_none() {
        return (vec![f64::NAN; n], true);
    }
    let p = period as f64;
    let mut guard = G::default();
    let mut sums = [Csum::default(); 2];
    let mut anchors = Anchors::from(origin, period);
    let mut k = data[0];
    let mut finite = true;
    // the careful pass's constant-window run; whether every shift was at an ordinary level
    let (mut run, mut level) = (Flat::default(), true);
    let mut out = crate::buf::OutBuf::warmup(n, period - 1);
    for i in 0..n {
        let x = data[i];
        let anchor = anchors.tick();
        if anchor {
            k = x;
        }
        if guard.enter(!crate::missing::is_missing(x)) {
            for (s, t) in sums.iter_mut().zip(shifted_terms(x, k)) {
                s.add(t);
            }
        }
        let full = i + 1 >= period;
        let rows = &data[(i + 1).saturating_sub(period)..=i];
        if anchor || (full && !sums.iter().all(Csum::is_exact)) {
            level &= crate::range::level(k);
            // the fast pass stops re-summing once poisoned (see `linreg_fit_with`)
            finite &= sums.iter().all(|s| s.value().is_finite());
            if finite || !guard.counts(false) {
                let window = rows.iter().filter(|&&x| guard.counts(!crate::missing::is_missing(x)));
                sums = Csum::of_rows(window.map(|&x| shifted_terms(x, k)));
            }
        }
        if !full {
            states.record(i, n, |out| Slide::append_components(out, sums, guard.bad(), origin + i + 1));
            continue;
        }
        let value = if !guard.clean() {
            var_read(var_of_window(rows, k, p), stddev)
        } else if guard.counts(false) {
            // the fast pass reads every window's variance as it is (see `crate::range`)
            let (_, c) = spread(p, &sums[0], k, &sums[1]);
            finite &= c.is_finite();
            c / p
        } else {
            var_of_sums(&sums, k, p, stddev, |c| var_doubted(data, i, period, k, c, stddev, &mut run))
        };
        let old = data[i + 1 - period];
        if guard.leave(!crate::missing::is_missing(old)) {
            for (s, t) in sums.iter_mut().zip(shifted_terms(old, k)) {
                s.sub(t);
            }
        }
        states.record(i, n, |out| Slide::append_components(out, sums, guard.bad(), origin + i + 1));
        unsafe { out.set(i, value) }; // SAFETY: `i < n`, the buffer's length.
    }
    let finite = finite && sums.iter().all(|s| s.value().is_finite());
    (out.finish(), finite && (level || crate::range::ordinary(data)))
}
}

/// The statistic a variance kernel emits for the population variance `variance`: the
/// variance itself, or with `Some(nbdev)` that many standard deviations (0 for a flat
/// window, whose variance is not positive).
#[inline(always)]
fn var_read(variance: f64, stddev: Option<f64>) -> f64 {
    match stddev {
        None => variance,
        Some(_) if variance.is_nan() => f64::NAN,
        Some(nbdev) if variance > 0.0 => variance.sqrt() * nbdev,
        Some(_) => 0.0,
    }
}

/// The variance statistic ([`var_read`]) of a window of `p` rows from its exact sums
/// `[Σx, Σ(x − k)²]` ([`shifted_terms`]): `(Σd² − (Σd)²/p) / p` where that centred sum
/// is in the trusted range ([`crate::range`]), else whatever `doubt` settles it as.
#[inline(always)]
fn var_of_sums([sum, sq]: &[Csum; 2], k: f64, p: f64, stddev: Option<f64>, doubt: impl FnOnce(f64) -> f64) -> f64 {
    let c = spread(p, sum, k, sq).1;
    if crate::range::trusted(c) { var_read(c / p, stddev) } else { doubt(c) }
}

/// The population variance of a window holding a non-finite row, on its own rows: its
/// exact sums' reading (the IEEE value of that window: NaN).
fn var_of_window(rows: &[f64], k: f64, p: f64) -> f64 {
    let [sum, sq] = Csum::of_rows(rows.iter().map(|&x| shifted_terms(x, k)));
    spread(p, &sum, k, &sq).1 / p
}

/// The variance statistic of the window of finite rows ending at `i` whose centred sum
/// `c` read outside the trusted range: a constant window's reading stands; any other is
/// read from its rows scaled into range ([`crate::range`]) and scaled back — a standard
/// deviation is a number wherever the variance it is the root of leaves the range.
#[cold]
#[inline(never)]
fn var_doubted(data: &[f64], i: usize, period: usize, k: f64, c: f64, stddev: Option<f64>, run: &mut Flat) -> f64 {
    let p = period as f64;
    if c.is_finite() && crate::range::constant(k, || run.equal(i, period, k, |j| data[j])) {
        return var_read(c / p, stddev);
    }
    let (rows, scale) = crate::range::scaled(data[i + 1 - period..=i].iter().copied());
    let variance = var_of_window(&rows, k / scale, p);
    match stddev {
        None => variance * scale * scale,
        Some(nbdev) if variance > 0.0 => volas_core::float::Wide::of(variance.sqrt()).mul(volas_core::float::Wide::of(scale)).mul(volas_core::float::Wide::of(nbdev)).value(),
        Some(_) => var_read(variance, stddev),
    }
}

/// Rolling population variance over `period` (TA-Lib VAR). Lookback period-1.
/// (TA-Lib's `nbdev` parameter is a no-op on the variance; it is dropped here.)
pub fn var(data: &[f64], period: usize, origin: usize) -> Vec<f64> {
    var_pass(data, period, origin, &mut ())
}

/// Rolling standard deviation: `nbdev · sqrt(variance)` over `period` (TA-Lib STDDEV),
/// the variance of [`rolling_var`]; a flat window (zero variance) yields 0. Lookback
/// period-1.
pub fn stddev(data: &[f64], period: usize, nbdev: f64, origin: usize) -> Vec<f64> {
    stddev_pass(data, period, nbdev, origin, &mut ())
}

// ---------------------------------------------------------------------------
// Statistic — two-series relationships
// ---------------------------------------------------------------------------

/// Rolling Pearson correlation of `x` and `y` over `period`: `Σ(x−x̄)(y−ȳ) /
/// sqrt(Σ(x−x̄)²·Σ(y−ȳ)²)` over each window, from exact sums of the data shifted by the
/// window's anchor-row values ([`crate::accum`]'s second moments) — no cancellation
/// between the level and the spread, `|r| ≤ 1`, and a flat window is not rounding
/// noise. A window where `x` or `y` is constant (zero variance, tested exactly) yields
/// 0 — TA-Lib CORREL's result there, which TA-Lib reaches through an absolute `1e-14`
/// threshold on the raw-moment denominator instead (a deliberate divergence: TA-Lib's
/// raw moments also give `|r| > 1`, and `±1` for some flat windows). Row 0 is at
/// absolute position `origin`. Lookback `period-1`.
pub fn correl(x: &[f64], y: &[f64], period: usize, origin: usize) -> Vec<f64> {
    correl_pass(x, y, period, origin, &mut ())
}

volas_core::fma_dispatch! {
/// Batch computation with terminal-state publication.
pub fn correl_pass[S: crate::pass::StateSink](x: &[f64], y: &[f64], period: usize, origin: usize, states: &mut S) -> Vec<f64> {
    if !super::same_len(&[x, y]) {
        return Vec::new();
    }
    let n = x.len();
    if period == 0 || period > n || origin.checked_add(n).is_none() {
        return vec![f64::NAN; n];
    }
    let p = period as f64;
    // Fast path: drop the trailing row, then add the new one (TA-Lib's order) — the
    // careful slide's arithmetic ([`correl_row`]) on clean data.
    let mut out = crate::buf::OutBuf::warmup(n, period - 1);
    let mut s = [Csum::default(); 5];
    let mut anchors = Anchors::from(origin, period);
    let mut k = (x[0], y[0]);
    let mut clean = true;
    // whether every shift so far was at an ordinary level (see `crate::range`)
    let mut level = true;
    for i in 0..n {
        let anchor = anchors.tick();
        if anchor {
            k = (x[i], y[i]);
        }
        if i >= period {
            for (a, t) in s.iter_mut().zip(correl_terms(x[i - period], y[i - period], k)) {
                a.sub(t);
            }
        }
        for (a, t) in s.iter_mut().zip(correl_terms(x[i], y[i], k)) {
            a.add(t);
        }
        let full = i + 1 >= period;
        if anchor || (full && !s.iter().all(Csum::is_exact)) {
            level &= crate::range::level(k.0) && crate::range::level(k.1);
            clean &= s.iter().all(|a| a.value().is_finite());
            if clean {
                let rows = (i + 1).saturating_sub(period)..i + 1;
                s = Csum::of_rows(rows.map(|j| correl_terms(x[j], y[j], k)));
            }
        }
        if full {
            // the fast pass reads every window as it is (see `crate::range`)
            let (cxx, cyy) = correl_moments(&s, k, p);
            clean &= cxx.is_finite() && cyy.is_finite();
            let value = if cxx <= 0.0 || cyy <= 0.0 {
                0.0
            } else {
                let cxy = correl_cross(&s, k, p);
                clean &= cxy.is_finite();
                correl_ratio(cxy, (cxx, cyy))
            };
            unsafe { out.set(i, value) }; // SAFETY: `i < n`, the buffer's length.
        }
        states.record(i, n, |out| Slide::append_components(out, s, 0, origin + i + 1));
    }
    if clean && s.iter().all(|a| a.value().is_finite()) && (level || (crate::range::ordinary(x) && crate::range::ordinary(y))) {
        return out.finish();
    }
    correl_nonfinite(x, y, period, origin, states)
}
}

#[cold]
#[inline(never)]
fn correl_nonfinite(x: &[f64], y: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    let n = x.len();
    states.restart();
    // A non-finite row entered: window-local careful path (see `crate::guard`).
    let mut slide = Slide::<5>::at(origin);
    (0..n).map(|i| {
        let v = correl_row(&mut slide, x, y, period, i);
        states.record(i, n, |out| slide.append_state(out));
        v
    }).collect()
}

/// The per-row terms of [`correl`]'s exact sums under the shift `(kx, ky)`: `x`, `y`,
/// and the shifted `dx²`, `dy²`, `dx·dy`.
#[inline(always)]
fn correl_terms(x: f64, y: f64, (kx, ky): (f64, f64)) -> [f64; 5] {
    let (dx, dy) = (x - kx, y - ky);
    [x, y, dx * dx, dy * dy, dx * dy]
}

/// Pearson's r of a window of `p` rows from its exact sums ([`correl_terms`]) where both
/// variances' centred sums are in the trusted range ([`crate::range`]), else whatever
/// `doubt` settles the window as (0 when either variance is exactly zero). Clamped to
/// `[-1, 1]` as a last resort: each centred moment is within `(36p + 2)·2⁻⁵³` of exact
/// relative to `sqrt(Cxx·Cyy)`, so Cauchy–Schwarz can only be overshot by that rounding.
#[inline]
fn correl_of_sums(s: &[Csum; 5], k: (f64, f64), p: f64, doubt: impl FnOnce((f64, f64)) -> f64) -> f64 {
    let (cxx, cyy) = correl_moments(s, k, p);
    let cxy = correl_cross(s, k, p);
    if !(crate::range::trusted(cxx) && crate::range::trusted(cyy) && cxy.is_finite()) {
        return doubt((cxx, cyy));
    }
    correl_ratio(cxy, (cxx, cyy))
}

/// The two variances' centred sums `(Cxx, Cyy)` of a window from its exact sums.
#[inline(always)]
fn correl_moments(s: &[Csum; 5], (kx, ky): (f64, f64), p: f64) -> (f64, f64) {
    (centred(p, (&s[0], kx), (&s[0], kx), &s[2]), centred(p, (&s[1], ky), (&s[1], ky), &s[3]))
}

#[inline(always)]
fn correl_cross(s: &[Csum; 5], (kx, ky): (f64, f64), p: f64) -> f64 {
    centred(p, (&s[0], kx), (&s[1], ky), &s[4])
}

/// `Cxy / sqrt(Cxx·Cyy)` for positive variances' sums, clamped to `[-1, 1]`.
#[inline(always)]
fn correl_ratio(cxy: f64, (cxx, cyy): (f64, f64)) -> f64 {
    (cxy / (cxx.sqrt() * cyy.sqrt())).clamp(-1.0, 1.0)
}

/// Pearson's r of the window of finite rows ending at `i` one of whose variances'
/// centred sums `(cxx, cyy)` read outside the trusted range: 0 when that side is a
/// constant window (TA-Lib CORREL's result there); else r of the window's own rows, each
/// side scaled into range ([`crate::range`] — r does not depend on either scale).
#[cold]
#[inline(never)]
fn correl_doubted(x: &[f64], y: &[f64], i: usize, period: usize, (kx, ky): (f64, f64), (cxx, cyy): (f64, f64), runs: &mut [Flat; 2]) -> f64 {
    let [run_x, run_y] = runs;
    let flat = |c: f64, k: f64, data: &[f64], run: &mut Flat| {
        !crate::range::trusted(c)
            && ((c.is_finite() && crate::range::level(k)) || run.equal(i, period, k, |j| data[j]))
    };
    if flat(cxx, kx, x, run_x) || flat(cyy, ky, y, run_y) {
        return 0.0;
    }
    let (x, y) = (&x[i + 1 - period..=i], &y[i + 1 - period..=i]);
    let (xs, sx) = crate::range::scaled(x.iter().copied());
    let (ys, sy) = crate::range::scaled(y.iter().copied());
    let k = (kx / sx, ky / sy);
    let s = Csum::of_rows(xs.iter().zip(&ys).map(|(&a, &b)| correl_terms(a, b, k)));
    let p = period as f64;
    let (xx, yy) = correl_moments(&s, k, p);
    let value = correl_ratio(correl_cross(&s, k, p), (xx, yy));
    // A nearly cancelled cross moment can lose terms even on losslessly scaled rows.
    if value.abs() > f64::EPSILON && crate::range::scaling_preserves_rows(x, &xs, sx) && crate::range::scaling_preserves_rows(y, &ys, sy) {
        return value;
    }
    let norm = |rows: &[f64]| exact_centered_cross(rows.iter().map(|&v| (v, v)), p).words().0.sqrt();
    let divisor = Wide::of(norm(&xs) * norm(&ys)).mul(Wide::of(sx)).mul(Wide::of(sy));
    exact_centered_cross(x.iter().copied().zip(y.iter().copied()), p).divided_by(divisor).clamp(-1.0, 1.0)
}

volas_core::fma_dispatch! {
/// One row of [`correl`] at `i`, resumed from `slide` (drop, then add) — the careful
/// slide, which the fast loop follows on clean windows. A window holding a missing
/// row is missing: its zero-variance result (0) is a value of complete windows only.
fn correl_row(slide: &mut Slide<5>, x: &[f64], y: &[f64], period: usize, i: usize) -> f64 {
    let a = shift_row(i, slide.pos(), period);
    let k = (x[a], y[a]);
    let term = |j: usize| correl_terms(x[j], y[j], k);
    match slide.row_shifted(Order::DropAdd, period, i, |j| (term(j), !crate::missing::is_missing(x[j]) && !crate::missing::is_missing(y[j]))) {
        Window::Partial => f64::NAN,
        Window::Sums(s) => correl_of_sums(&s, k, period as f64, |c| correl_doubted(x, y, i, period, k, c, &mut [Flat::default(), Flat::default()])),
        Window::Bad => f64::NAN,
    }
}
}

/// Rolling beta of `x` against `y` over `period` (TA-Lib BETA): the slope
/// `Σ(rx−r̄x)(ry−r̄y) / Σ(rx−r̄x)²` of the two series' one-bar **returns**
/// `(p[i]−p[i-1])/p[i-1]` (a zero prior price gives a 0 return), from exact sums of the
/// returns shifted by the window's anchor-row returns ([`crate::accum`]'s second
/// moments). A window whose `x` returns are constant (zero variance, tested exactly)
/// gives 0 — TA-Lib's result, reached there through an absolute `1e-14` threshold
/// instead. Row 0 is at absolute position `origin` (return `j`, of bar `j + 1`, at
/// `origin + j`). First value at index `period` (lookback = period).
pub fn beta(x: &[f64], y: &[f64], period: usize, origin: usize) -> Vec<f64> {
    beta_pass(x, y, period, origin, &mut ())
}

volas_core::fma_dispatch! {
/// Batch computation with terminal-state publication.
pub fn beta_pass[S: crate::pass::StateSink](x: &[f64], y: &[f64], period: usize, origin: usize, states: &mut S) -> Vec<f64> {
    let Some(n) = (x.len() == y.len()).then_some(x.len()) else { return Vec::new() };
    if period == 0 || period >= n || origin.checked_add(n - 1).is_none() {
        return vec![f64::NAN; n];
    }
    let p = period as f64;
    // Fast path: add the new return, read, drop the one the next window loses — the
    // careful slide's arithmetic ([`beta_row`]) on clean data. The returns in the window
    // are kept, so a leaving one is not divided out again.
    let mut out = crate::buf::OutBuf::warmup(n, period);
    let mut ring = vec![(0.0, 0.0); period];
    let mut s = [Csum::default(); 4];
    states.record(0, n, |out| Slide::append_components(out, s, 0, origin));
    let mut anchors = Anchors::from(origin, period);
    let mut k = beta_returns::<false>(x, y, 0);
    let mut clean = true;
    for j in 0..n - 1 {
        let r = beta_returns::<false>(x, y, j);
        ring[j % period] = r;
        let anchor = anchors.tick();
        if anchor {
            k = r;
        }
        for (a, v) in s.iter_mut().zip(beta_terms(r, k)) {
            a.add(v);
        }
        let full = j + 1 >= period;
        if anchor || (full && !s.iter().all(Csum::is_exact)) {
            clean &= s.iter().all(|a| a.value().is_finite());
            if clean {
                let rows = (j + 1).saturating_sub(period)..j + 1;
                s = Csum::of_rows(rows.map(|t| beta_terms(ring[t % period], k)));
            }
        }
        if !full {
            states.record(j + 1, n, |out| Slide::append_components(out, s, 0, origin + j + 1));
            continue;
        }
        // the fast pass reads every window as it is (see `crate::range`)
        let (cxx, cxy) = beta_moments(&s, k, p);
        clean &= cxx.is_finite() && cxy.is_finite();
        unsafe { out.set(j + 1, if cxx <= 0.0 { 0.0 } else { cxy / cxx }) }; // SAFETY: `j < n - 1`, so `j + 1 < n`, the buffer's length.
        for (a, v) in s.iter_mut().zip(beta_terms(ring[(j + 1 - period) % period], k)) {
            a.sub(v);
        }
        states.record(j + 1, n, |out| Slide::append_components(out, s, 0, origin + j + 1));
    }
    // Finite nonzero returns are at least 2⁻⁵³ (see beta_doubted). Their
    // differences and products have headroom even when a return anchors at zero.
    // The accumulators and centred moments witness arithmetic exceeding the upper range.
    if clean && s.iter().all(|a| a.value().is_finite()) {
        return out.finish();
    }
    beta_nonfinite(x, y, period, origin, states)
}
}

#[cold]
#[inline(never)]
fn beta_nonfinite(x: &[f64], y: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    let n = x.len();
    states.restart();
    // A non-finite return entered: window-local careful path (see `crate::guard`).
    let mut out = crate::buf::OutBuf::warmup(n, period);
    let mut slide = Slide::<4>::at(origin);
    states.record(0, n, |out| slide.append_state(out));
    for j in 0..n - 1 {
        let v = beta_row(&mut slide, x, y, period, j);
        states.record(j + 1, n, |out| slide.append_state(out));
        if j + 1 >= period {
            unsafe { out.set(j + 1, v) }; // SAFETY: `j < n - 1`, so `j + 1 < n`, the buffer's length.
        }
    }
    out.finish()
}

/// The one-bar return of `arr` at bar `i` (`>= 1`); 0 after a zero price (tested exactly:
/// TA-Lib's `|price| < 1e-14` would zero every return of prices below it). A
/// missing price on either side is a missing return: the zero-price branch reads the
/// current price too (the division carries a missing value by itself).
#[inline(always)]
fn beta_return<const RECOVER: bool>(arr: &[f64], i: usize) -> f64 {
    let (current, prev) = (arr[i], arr[i - 1]);
    if prev == 0.0 {
        return crate::missing::term(&[current], 0.0);
    }
    let change = current - prev;
    if RECOVER && change.is_infinite() {
        return crate::range::widened([current, prev], 0, |[c, p]| (c - p) / p);
    }
    change / prev
}

/// The returns `(rx, ry)` of return `j` (bar `j + 1`).
#[inline(always)]
fn beta_returns<const RECOVER: bool>(x: &[f64], y: &[f64], j: usize) -> (f64, f64) {
    (beta_return::<RECOVER>(x, j + 1), beta_return::<RECOVER>(y, j + 1))
}

/// The terms of [`beta`]'s exact sums for the returns `(rx, ry)` under the shift `(kx,
/// ky)`: `rx`, `ry`, and the shifted `drx²`, `drx·dry`.
#[inline(always)]
fn beta_terms((rx, ry): (f64, f64), (kx, ky): (f64, f64)) -> [f64; 4] {
    let (dx, dy) = (rx - kx, ry - ky);
    [rx, ry, dx * dx, dx * dy]
}

/// Beta of a window of `p` returns from its exact sums ([`beta_terms`]) where the `x`
/// returns' centred sum of squares and the cross moment are in the trusted range
/// ([`crate::range`]), else whatever `doubt` settles the window as (0 when the `x`
/// returns' variance is exactly zero).
#[inline]
fn beta_of_sums(s: &[Csum; 4], k: (f64, f64), p: f64, doubt: impl FnOnce((f64, f64)) -> f64) -> f64 {
    let (cxx, cxy) = beta_moments(s, k, p);
    if !(crate::range::trusted(cxx) && crate::range::trusted(cxy.abs())) {
        return doubt((cxx, cxy));
    }
    cxy / cxx
}

/// The `x` returns' centred sum of squares and the cross moment `(Cxx, Cxy)` of a window
/// from its exact sums.
#[inline(always)]
fn beta_moments(s: &[Csum; 4], (kx, ky): (f64, f64), p: f64) -> (f64, f64) {
    (centred(p, (&s[0], kx), (&s[0], kx), &s[2]), centred(p, (&s[0], kx), (&s[1], ky), &s[3]))
}

/// Beta of the window of finite returns ending at return `j` whose moments `(cxx, cxy)`
/// read outside the trusted range: 0 when the `x` returns are constant (TA-Lib BETA's
/// result there), the reading itself when the `y` returns are (a zero cross moment);
/// else beta of the window's own returns, each side scaled into range and the slope
/// scaled back ([`crate::range`]).
///
/// A return of finite prices is 0 or at least `2⁻⁵³` in magnitude (the price change is
/// at least an ulp of the prior price, or the prior price is zero and the
/// return 0), so two distinct returns differ by more than `2⁻¹⁰⁶`: a finite `Cxx` below
/// the trusted range is the zero of constant `x` returns.
#[cold]
#[inline(never)]
fn beta_doubted(x: &[f64], y: &[f64], j: usize, period: usize, (kx, ky): (f64, f64), (cxx, cxy): (f64, f64), run_y: &mut Flat) -> f64 {
    if cxx.is_finite() && !crate::range::trusted(cxx) {
        return 0.0;
    }
    if run_y.equal(j, period, ky, |t| beta_returns::<true>(x, y, t).1) {
        return if cxx.is_finite() && cxy.is_finite() { cxy / cxx } else { 0.0 };
    }
    let returns = || (j + 1 - period..=j).map(|t| beta_returns::<true>(x, y, t));
    let (rx, sx) = crate::range::scaled(returns().map(|r| r.0));
    if rx.iter().all(|&value| value == rx[0]) { return 0.0; }
    let [sum, sq] = Csum::of_rows(rx.into_iter().map(|value| shifted_terms(value, kx / sx)));
    let p = period as f64;
    let xx = centred(p, (&sum, kx / sx), (&sum, kx / sx), &sq);
    let divisor = Wide::of(p * xx).mul(Wide::of(sx)).mul(Wide::of(sx));
    exact_centered_cross(returns(), p).divided_by(divisor)
}

volas_core::fma_dispatch! {
/// One row of [`beta`] over return `j`, resumed from `slide` (add, read, drop).
fn beta_row(slide: &mut Slide<4>, x: &[f64], y: &[f64], period: usize, j: usize) -> f64 {
    let k = beta_returns::<true>(x, y, shift_row(j, slide.pos(), period));
    let term = |t: usize| beta_terms(beta_returns::<true>(x, y, t), k);
    let finite = |t: usize| {
        let (rx, ry) = beta_returns::<true>(x, y, t);
        !crate::missing::is_missing(rx) && !crate::missing::is_missing(ry)
    };
    match slide.row_shifted(Order::AddReadDrop, period, j, |t| (term(t), finite(t))) {
        Window::Partial => f64::NAN,
        Window::Sums(s) => beta_of_sums(&s, k, period as f64, |c| beta_doubted(x, y, j, period, k, c, &mut Flat::default())),
        Window::Bad => f64::NAN,
    }
}
}

// ---------------------------------------------------------------------------
// Resumable forms: the running sums of each full computation, in its exact operation
// order, so a resume of one row at a time is bit-identical to recomputing the column.
// ---------------------------------------------------------------------------

/// Which value of the least-squares fit a linear-regression command emits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LinregLine {
    /// `b + m·(period-1)` ([`linearreg`]).
    Value,
    /// `m` ([`linearreg_slope`]).
    Slope,
    /// `b` ([`linearreg_intercept`]).
    Intercept,
    /// `atan(m)` in degrees ([`linearreg_angle`]).
    Angle,
    /// `b + m·period` ([`tsf`]).
    Forecast,
}

/// The length of [`linreg_fit_pass`]'s resumable state: `[Σy, Σage·y]` (each a [`Csum`]),
/// the non-finite rows in the window, the rows of the first window seen, the absolute
/// position of the next row (for re-anchoring).
pub(super) const LINREG_STATE: usize = 2 * Csum::STATE + 3;

/// [`linreg_fit_pass`]'s state after the rows of `data` (shared by the whole family).
pub fn linreg_state(data: &[f64], period: usize, origin: usize) -> Option<Vec<f64>> {
    if period == 0 { return None; }
    let mut init = vec![0.0; LINREG_STATE];
    init[6] = origin as f64;
    state_after(init, data.len(), |row, prev, next| {
        linreg_step(data, period, LinregLine::Slope, row, prev, next)
    })
}

volas_core::fma_dispatch! {
/// One row of the linear-regression `line` at `row` — the careful [`linreg_fit_with`]
/// loop's row — from `state` into `next`.
pub fn linreg_step(
    data: &[f64],
    period: usize,
    line: LinregLine,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if period == 0 || row >= data.len() || next.len() != LINREG_STATE {
        return None;
    }
    if state.len() != LINREG_STATE {
        return None;
    }
    let mut sum_d = Csum::from_state(&state[..2])?;
    let mut sum_ad = Csum::from_state(&state[2..4])?;
    let (mut bad, seen, pos) = (
        crate::guard::decode_state_count(state[4])?,
        crate::guard::decode_state_count(state[5])?,
        crate::guard::decode_state_count(state[6])?,
    );
    if !crate::guard::holds_window(row, seen, period) {
        return None;
    }
    let p = period as f64;
    let (sum_x, divisor) = linreg_x_sums(period);
    let k = data[shift_row(row, pos, period)];
    let y = data[row];
    let leaving = (seen >= period).then(|| data[row - period]);
    if leaving.is_some_and(crate::missing::is_missing) {
        // a state counting no non-finite row against one leaving is not this window's
        bad = bad.checked_sub(1)?;
    }
    if crate::missing::is_missing(y) {
        bad += 1;
    }
    linreg_slide(&mut sum_d, &mut sum_ad, p, (!crate::missing::is_missing(y)).then_some(y), leaving.filter(|&l| !crate::missing::is_missing(l)));
    let full = seen + 1 >= period;
    let rows = &data[(row + 1).saturating_sub(period)..=row];
    if full && !(sum_d.is_exact() && sum_ad.is_exact()) {
        (sum_d, sum_ad) = linreg_sums(rows, |v| !crate::missing::is_missing(v));
    }
    let value = if !full || bad != 0 {
        f64::NAN
    } else {
        let fit = linreg_fit_of::<false>(p, sum_x, divisor, k, &sum_d, &sum_ad);
        let project = |m: f64, b| match line {
            LinregLine::Value => linreg_point(m, b, period.saturating_sub(1) as f64),
            LinregLine::Slope => m,
            LinregLine::Intercept => b,
            LinregLine::Angle => m.atan() * (180.0 / std::f64::consts::PI),
            LinregLine::Forecast => linreg_point(m, b, p),
        };
        if fit_is_finite(fit) { project(fit.0, fit.1) }
        else { linreg_recovery::read(rows, line, k, sum_x, divisor, project) }
    };
    sum_d.write_state(&mut next[..2]);
    sum_ad.write_state(&mut next[2..4]);
    next[4] = bad as f64;
    next[5] = (seen + 1).min(period) as f64;
    next[6] = (pos + 1) as f64;
    Some(value)
}
}

/// [`rolling_var`]'s state after the rows of `data`: the [`Slide`] of `[Σx, Σ(x − K)²]`
/// (see [`rolling_var_with`]).
pub fn var_state(data: &[f64], period: usize, origin: usize) -> Option<Vec<f64>> {
    if period == 0 { return None; }
    state_after(Slide::<2>::initial(origin), data.len(), |row, prev, next| {
        var_step(data, period, None, row, prev, next)
    })
}

volas_core::fma_dispatch! {
/// One row of [`var`] (or, with `Some(nbdev)`, [`stddev`]) at `row`, from `state` into
/// `next` — the careful [`rolling_var_with`] loop's row.
pub fn var_step(
    data: &[f64],
    period: usize,
    stddev_nbdev: Option<f64>,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if period == 0 || row >= data.len() || next.len() != Slide::<2>::STATE {
        return None;
    }
    let p = period as f64;
    let mut slide = Slide::<2>::from_state(state)?.counting(Order::AddReadDrop, period, row, |j| !crate::missing::is_missing(data[j]))?;
    let k = data[shift_row(row, slide.pos(), period)];
    let value = match slide.row_shifted(Order::AddReadDrop, period, row, |j| {
        let x = data[j];
        (shifted_terms(x, k), !crate::missing::is_missing(x))
    }) {
        Window::Partial => f64::NAN,
        Window::Sums(sums) => var_of_sums(&sums, k, p, stddev_nbdev, |c| var_doubted(data, row, period, k, c, stddev_nbdev, &mut Flat::default())),
        Window::Bad => var_read(var_of_window(&data[row + 1 - period..=row], k, p), stddev_nbdev),
    };
    slide.write_state(next);
    Some(value)
}
}

/// [`correl`]'s state after the rows of `x` / `y`: the [`Slide`] of its exact shifted
/// sums ([`correl_terms`]).
pub fn correl_state(x: &[f64], y: &[f64], period: usize, origin: usize) -> Option<Vec<f64>> {
    if x.len() != y.len() || period == 0 { return None; }
    state_after(Slide::<5>::initial(origin), x.len(), |row, prev, next| {
        correl_step(x, y, period, row, prev, next)
    })
}

/// One row of [`correl`] at `row`, from `state` into `next` (drop the trailing row, then
/// add the new one — TA-Lib's order, on every path).
pub fn correl_step(
    x: &[f64],
    y: &[f64],
    period: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if x.len() != y.len() || period == 0 || row >= x.len() || next.len() != Slide::<5>::STATE {
        return None;
    }
    let finite = |j: usize| !crate::missing::is_missing(x[j]) && !crate::missing::is_missing(y[j]);
    let mut slide = Slide::<5>::from_state(state)?.counting(Order::DropAdd, period, row, finite)?;
    let out = correl_row(&mut slide, x, y, period, row);
    slide.write_state(next);
    Some(out)
}

/// [`beta`]'s state after the rows of `x` / `y`: the [`Slide`] of its exact sums
/// ([`beta_terms`]).
pub fn beta_state(x: &[f64], y: &[f64], period: usize, origin: usize) -> Option<Vec<f64>> {
    if x.len() != y.len() || period == 0 { return None; }
    state_after(Slide::<4>::initial(origin), x.len(), |row, prev, next| {
        beta_step(x, y, period, row, prev, next)
    })
}

/// One row of [`beta`] at `row`, from `state` into `next`.
pub fn beta_step(
    x: &[f64],
    y: &[f64],
    period: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if x.len() != y.len() || period == 0 || row >= x.len() || next.len() != Slide::<4>::STATE || state.len() != next.len() {
        return None;
    }
    let slide = Slide::<4>::from_state(state)?;
    if row == 0 {
        next.copy_from_slice(state);
        return Some(f64::NAN);
    }
    let finite = |t: usize| {
        let (rx, ry) = beta_returns::<true>(x, y, t);
        !crate::missing::is_missing(rx) && !crate::missing::is_missing(ry)
    };
    let mut slide = slide.counting(Order::AddReadDrop, period, row - 1, finite)?;
    let out = beta_row(&mut slide, x, y, period, row - 1);
    slide.write_state(next);
    Some(out)
}
/// The fitted line `b + m·x` at age `x` (LINEARREG at `period − 1`, TSF at `period`), the
/// one owner for the batch pass and the step: a fit of finite `m`, `b` whose point
/// overflows on the way although it is a number is formed scaled into range.
#[inline(always)]
fn linreg_point(m: f64, b: f64, x: f64) -> f64 {
    let value = b + m * x;
    if value.is_finite() { value } else { linreg_point_wide(m, b, x) }
}

#[cold]
#[inline(never)]
fn linreg_point_wide(m: f64, b: f64, x: f64) -> f64 {
    crate::range::widened([m, b], 1, |[m, b]| b + m * x)
}

/// Linear-regression batch pass with the same fit and terminal-state publication.
pub fn linreg_pass(data: &[f64], period: usize, line: LinregLine, origin: usize, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    linreg_pass_with(data, period, line, origin, false, states)
}

/// Linear regression with prices known bounded when `bounded` is true.
pub fn linreg_pass_with(data: &[f64], period: usize, line: LinregLine, origin: usize, bounded: bool, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    if bounded { linreg_project::<true>(data, period, line, origin, states) }
    else { linreg_project::<false>(data, period, line, origin, states) }
}

fn linreg_project<const BOUNDED: bool>(data: &[f64], period: usize, line: LinregLine, origin: usize, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    let point = |m, b, x| if BOUNDED { b + m * x } else { linreg_point(m, b, x) };
    match line {
        LinregLine::Value => linreg_fit_pass::<BOUNDED>(data, period, origin, states, line, |m, b| point(m, b, period.saturating_sub(1) as f64)),
        LinregLine::Slope => linreg_fit_pass::<BOUNDED>(data, period, origin, states, line, |m, _| m),
        LinregLine::Intercept => linreg_fit_pass::<BOUNDED>(data, period, origin, states, line, |_, b| b),
        LinregLine::Angle => linreg_fit_pass::<BOUNDED>(data, period, origin, states, line, |m, _| m.atan() * (180.0 / std::f64::consts::PI)),
        LinregLine::Forecast => linreg_fit_pass::<BOUNDED>(data, period, origin, states, line, |m, b| point(m, b, period as f64)),
    }
}
