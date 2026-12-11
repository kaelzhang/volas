//! Rolling dispersion: sliding standard deviation, alone and fused with the mean
//! (Bollinger bands / bandwidth need both).

use volas_numeric::exact::{shifted_terms, spread, Anchors, Csum};
use crate::guard::Slide;
use volas_numeric::wide::Wide;
use volas_numeric::window::FlatRun;

/// Rolling standard deviation with `ddof` degrees of freedom; row 0 is at absolute
/// position `origin` (see [`volas_numeric::exact`]).
///
/// O(n) sliding exact sums of `x` and of the squared deviations `(x − K)²` from the
/// window's shift `K` (the value at its anchor row, see [`volas_numeric::exact`]'s second
/// moments): `var = (Σd² − (Σd)²/n) / (n − ddof)` — within `(36n + 2)·2⁻⁵³` of the exact
/// variance however the window's level dwarfs its spread, exactly zero for a flat
/// window — emitted only for fully-populated windows.
#[inline]
#[cfg(test)]
pub fn rolling_std(data: &[f64], period: usize, ddof: usize, origin: usize) -> Vec<f64> {
    rolling_dispersion_pass(data, period, ddof, origin, &mut (), |_, std| std)
}

/// The mean and standard deviation of a window of `p` rows from its exact sums
/// `[Σx, Σ(x − k)²]` ([`shifted_terms`]) where the centred sum of squares is in the
/// trusted range ([`volas_numeric::window`] — the sums are then finite, and so is the mean), else
/// whatever `doubt` settles `(mean, centred sum)` as.
#[inline(always)]
#[cfg(test)]
pub(crate) fn mean_std_of_sums([sum, sq]: &[Csum; 2], k: f64, p: f64, denom: f64, doubt: impl FnOnce(f64, f64) -> (f64, f64)) -> (f64, f64) {
    let (mean, c) = spread(p, sum, k, sq);
    if volas_numeric::ieee::trusted(c) { (mean, (c / denom).sqrt()) } else { doubt(mean, c) }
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
#[cfg(test)]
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
#[cfg(test)]
pub(crate) struct Doubted<'a, F> {
    pub(crate) term: F,
    pub(crate) i: usize,
    pub(crate) period: usize,
    pub(crate) k: f64,
    pub(crate) denom: f64,
    pub(crate) run: &'a mut FlatRun,
}

#[cfg(test)]
impl<F: Fn(usize) -> f64> Doubted<'_, F> {
    /// Its mean and standard deviation: a constant window's reading stands; any other
    /// window keeps the exact mean and scales its dispersion into range.
    #[cold]
    #[inline(never)]
    #[cfg(test)]
    pub(crate) fn mean_std(self, sum: &Csum, mean: f64, c: f64) -> (f64, f64) {
        let Doubted { term, i, period, k, denom, run } = self;
        let p = period as f64;
        if c.is_finite() && volas_numeric::window::constant(k, || run.equal(i, period, k, &term)) {
            return mean_std_as_read(sum, mean, c, p, denom);
        }
        let ddof = period - denom as usize;
        let rows = (i + 1 - period..=i).map(&term);
        volas_numeric::window::window_shifted_mean_std(rows, k, period, ddof)
    }
}

/// Fused rolling **mean and std** in a single pass — one sliding accumulation of Σx
/// and Σ(x − K)² (row 0 at absolute position `origin`). Bollinger bands / bandwidth need
/// both, so this halves the rolling work.
#[inline]
#[cfg(test)]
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
#[cfg(test)]
pub fn rolling_mean_std_pass(data: &[f64], period: usize, ddof: usize, origin: usize, states: &mut impl crate::pass::StateSink) -> (Vec<f64>, Vec<f64>) {
    let mut mean = vec![f64::NAN; data.len()];
    let mut std = vec![f64::NAN; data.len()];
    rolling_mean_std_each::<false>(data, period, ddof, origin, states, |i, m, d, _| { mean[i] = m; std[i] = d; });
    (mean, std)
}

/// Project mean/std directly into one owned output column, including the original
/// warm-up arithmetic, without materializing either intermediate column.
#[inline]
#[cfg(test)]
pub fn rolling_dispersion_pass(data: &[f64], period: usize, ddof: usize, origin: usize, states: &mut impl crate::pass::StateSink, project: impl Fn(f64, f64) -> f64) -> Vec<f64> {
    let Some(mut out) = states.output(data.len(), project(f64::NAN, f64::NAN)) else { return Vec::new(); };
    rolling_mean_std_each::<false>(data, period, ddof, origin, states, |i, m, d, _| out[i] = project(m, d));
    out
}

/// Apply a dispersion projection while the input window is available for recovery.
pub(crate) fn rolling_dispersion_projected(
    data: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink,
    project: impl Fn(f64, f64) -> f64,
    needs_wide: impl Fn(f64, f64) -> bool,
    project_wide: impl Fn(Wide, Wide) -> f64,
) -> Vec<f64> {
    let Some(mut out) = states.output(data.len(), project(f64::NAN, f64::NAN)) else {
        return Vec::new();
    };
    let live = crate::pass::output_resident(states, &out);
    let workspace = states.workspace();
    let spill = match crate::admission::admit_wide_spill(
        period, workspace.as_ref(), live, "dispersion recovery",
    ) {
        Ok(budget) => budget,
        Err(error) => {
            states.allocation_failed(error);
            return Vec::new();
        }
    };
    let mut variance = None;
    let mut failed = false;
    rolling_mean_std_each::<true>(data, period, 0, origin, states, |i, mean, std, flat| {
        if failed {
            return;
        }
        out[i] = if !flat && needs_wide(mean, std) {
            match try_project_dispersion_wide(data, period, i, &mut variance, Some(&spill), &project_wide) {
                Ok(v) => v,
                Err(_) => { failed = true; f64::NAN }
            }
        } else {
            project(mean, std)
        };
    });
    if failed {
        states.allocation_failed(volas_core::VolasError::Memory("cannot reserve dispersion recovery".into()));
        return Vec::new();
    }
    out
}

#[cold]
#[inline(never)]
pub(crate) fn try_project_dispersion_wide<'a>(
    data: &[f64], period: usize, row: usize,
    variance: &mut Option<volas_numeric::window::UnanchoredVariance<'a>>,
    budget: Option<&'a volas_numeric::SpillBudget>,
    project: impl FnOnce(Wide, Wide) -> f64,
) -> Result<f64, volas_numeric::SpillExhausted> {
    let variance = variance.get_or_insert_with(|| volas_numeric::window::UnanchoredVariance::with_budget(budget));
    variance.try_advance(row, period, data.len(), &|i| {
        #[cfg(all(test, volas_test_work))]
        volas_numeric::exact::work::count_statistic_work(1);
        data[i]
    })?;
    let (mean, moment) = variance.try_mean_and_moment()?;
    Ok(project(mean, moment.sqrt() / Wide::of(period as f64)))
}

volas_numeric::fma_dispatch! {
fn rolling_mean_std_each[const FLAT: bool]::[FLAT](data: &[f64], period: usize, ddof: usize, origin: usize, states: &mut impl crate::pass::StateSink, emit: impl FnMut(usize, f64, f64, bool)) {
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
        // whether every shift so far was at an ordinary level (see `volas_numeric::window`)
        let mut level = true;
        let mut run = 0;
        {
            for i in 0..n {
                if FLAT { run = super::flat_run_length(data, i, run, period); }
                let anchor = anchors.step();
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
                    level &= volas_numeric::ieee::level(k);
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
                    if FLAT && run == period {
                        emit(i, data[i], 0.0, true);
                    } else {
                        emit(i, mean, (c / denom).max(0.0).sqrt(), false);
                    }
                }
                states.record_sized(i, n, Slide::<2>::STATE + usize::from(FLAT), |out| {
                    Slide::append_components(out, sums, 0, origin + i + 1);
                    if FLAT { out.push(run as f64); }
                });
            }
        }
        if clean && sums.iter().all(|s| s.value().is_finite()) && (level || volas_numeric::ieee::slice_is_ordinary(src)) {
            return;
        }
    }
    states.restart();
    rolling_mean_std_careful::<FLAT>(data, period, ddof, origin, states, emit);
}
}

#[cold]
#[inline(never)]
fn rolling_mean_std_careful<const FLAT: bool>(
    data: &[f64],
    period: usize,
    ddof: usize,
    origin: usize,
    states: &mut impl crate::pass::StateSink,
    mut emit: impl FnMut(usize, f64, f64, bool),
) {
    let n = data.len();
    let p = period as f64;
    let denom = (period - ddof) as f64;
    let workspace = states.workspace();
    let live = states.resident_bytes();
    let spill = match crate::admission::admit_wide_spill(period, workspace.as_ref(), live, "dispersion recovery") {
        Ok(spill) => spill,
        Err(err) => {
            states.allocation_failed(err);
            return;
        }
    };
    let memory = || volas_core::VolasError::Memory("cannot reserve dispersion recovery".into());
    let mut shifted = volas_numeric::window::SlidingShiftedSums::<2>::with_budget(Some(&spill));
    let mut anchors = Anchors::from(origin, period);
    let mut k = data[0];
    let mut bad = super::NonFiniteCounts::default();
    let mut run = FlatRun::default();
    let mut equal = 0;
    let mut amort = volas_numeric::window::SlidingVariance::anchored(origin, Some(&spill));
    let row = |j: usize| data[j];
    for i in 0..n {
        if FLAT { equal = super::flat_run_length(data, i, equal, period); }
        let anchor = anchors.step();
        if anchor {
            k = data[i];
        }
        let x = data[i];
        let entering = if x.is_finite() {
            Some(shifted_terms(x, k))
        } else {
            bad.add(x);
            None
        };
        let leaving = if i >= period {
            let old = data[i - period];
            if old.is_finite() {
                Some(shifted_terms(old, k))
            } else {
                bad.remove(old);
                None
            }
        } else {
            None
        };
        let full = i + 1 >= period;
        let start = (i + 1).saturating_sub(period);
        let cur_sums = match shifted.try_step_add_drop(anchor, full, start..=i, leaving, entering, |j| {
            let v = data[j];
            (v.is_finite()).then(|| shifted_terms(v, k))
        }) {
            Ok(sums) => sums,
            Err(_) => {
                states.allocation_failed(memory());
                return;
            }
        };
        let flat = FLAT && equal == period;
        if full && !bad.has_any() && !flat && amort.try_advance_passthrough(i, period, &row).is_err() {
            states.allocation_failed(memory());
            return;
        }
        let mut recover_err = false;
        let mut recover = || match amort
            .try_step(i, period, &row)
            .and_then(|()| amort.try_read_mean_std(ddof))
        {
            Ok(v) => v,
            Err(_) => {
                recover_err = true;
                (f64::NAN, f64::NAN)
            }
        };
        let (m, d) = if !full {
            (f64::NAN, f64::NAN)
        } else if bad.has_any() {
            (bad.sum_value(), f64::NAN)
        } else if flat {
            (x, 0.0)
        } else if let Some(sums) = cur_sums {
            let (mean, c) = spread(p, &sums[0], k, &sums[1]);
            if volas_numeric::ieee::trusted(c) {
                (mean, (c / denom).sqrt())
            } else if c.is_finite() && volas_numeric::window::constant(k, || run.equal(i, period, k, row)) {
                mean_std_as_read(&sums[0], mean, c, p, denom)
            } else {
                recover()
            }
        } else {
            recover()
        };
        if recover_err {
            states.allocation_failed(memory());
            return;
        }
        emit(i, m, d, flat);
        states.record_sized(i, n, Slide::<2>::STATE + usize::from(FLAT), |out| {
            Slide::append_components(out, shifted.state_sums(), bad.total(), origin + i + 1);
            if FLAT { out.push(equal as f64); }
        });
    }
}

/// Sum deviations only when the supplied center certifies the rounded quotient.
pub(crate) fn checked_absolute_deviations(
    values: impl Iterator<Item = f64>,
    center: volas_numeric::exact::Center,
) -> Option<volas_numeric::exact::Csum> {
    certified_absolute_deviations(values, center, None, None).expect("ordinary expansion can grow")
}

volas_numeric::fma_dispatch! {
#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
pub(crate) fn certified_absolute_deviations(
    values: impl Iterator<Item = f64>,
    center: volas_numeric::exact::Center,
    total: Option<volas_numeric::exact::Csum>,
    budget: Option<&volas_numeric::SpillBudget>,
) -> Result<Option<volas_numeric::exact::Csum>, volas_numeric::SpillExhausted> {
    use volas_numeric::exact::Csum;
    use volas_numeric::ieee::two_diff;
    use volas_numeric::wide::{Wide, WideExpansion};

    let mut sum = Csum::default();
    let mut input = total.unwrap_or_default();
    let mut count = 0usize;
    for value in values {
        if total.is_none() {
            input.add(value);
        }
        let (diff, err) = two_diff(value, center.high());
        let (deviation, tail) = two_diff(diff, center.low());
        let (deviation, residual) = two_diff(deviation, -err);
        let mut delta = Csum::from_parts(deviation, residual, true);
        delta.add(tail);
        if !delta.is_exact() || !delta.is_finite() {
            return Ok(None);
        }
        let sign = 1.0_f64.copysign(delta.value());
        let (high, low) = delta.words();
        sum.add(sign * high);
        sum.add(sign * low);
        count += 1;
    }
    if count == 0 || !sum.is_exact() || !sum.is_finite() || !input.is_exact() || !input.is_finite() {
        return Ok(None);
    }
    // An exact sum of nonnegative terms is zero only when every row equals
    // the supplied center, which is then also the exact mean.
    if sum.value() == 0.0 {
        return Ok(Some(sum));
    }

    // Each |x - center| changes by at most the center error. Multiplying
    // that error by the count gives the residual of the exact input sum.
    let count = count as f64;
    let (high, low) = input.words();
    let mut error = WideExpansion::with_budget(budget);
    error.try_add_f64(high)?;
    error.try_add_f64(low)?;
    for word in [center.high(), center.low()] {
        error.try_add_float_product(Wide::of(word), Wide::of(-count))?;
    }
    // Form the endpoints exactly and round each quotient once. The true MAD
    // is nonnegative, so a negative lower endpoint can be clipped to zero.
    let (high, low) = sum.words();
    let mut upper = WideExpansion::with_budget(budget);
    upper.try_add_f64(high)?;
    upper.try_add_f64(low)?;
    let mut lower = upper.try_clone()?;
    let sign = if error.is_negative() { -1.0 } else { 1.0 };
    lower.try_add_signed_sum(&error, -sign)?;
    upper.try_add_signed_sum(&error, sign)?;
    let divisor = Wide::of(count);
    let lo = lower.try_divided_by_wide(divisor)?.max(0.0);
    let hi = upper.try_divided_by_wide(divisor)?;
    let rounded = sum.mean(count);
    Ok((lo.to_bits() == hi.to_bits() && lo.to_bits() == rounded.to_bits()).then_some(sum))
}
}
