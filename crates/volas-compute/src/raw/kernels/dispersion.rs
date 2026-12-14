//! Rolling dispersion: sliding standard deviation, alone and fused with the mean
//! (Bollinger bands / bandwidth need both).

use volas_core::materialization::AdmittedWorkspace;
use volas_core::Result as VolasResult;
use volas_numeric::exact::{certified_comoment, square_terms, Csum};
use volas_numeric::wide::Wide;

/// Apply a dispersion projection while the input window is available for recovery.
///
/// Both the dense batch path and the ring resume path read `(mean, std)` through
/// [`read_certified_mean_std`] (backed by [`volas_numeric::exact::certified_comoment`]
/// and [`volas_numeric::window::UnanchoredVariance`]), so every window's output depends
/// only on its own rows and is bit-identical across batch, incremental resume, and slices.
pub(crate) fn rolling_dispersion_projected(
    data: &[f64], period: usize, origin: usize, workspace: &AdmittedWorkspace,
    project: impl Fn(f64, f64) -> f64,
    needs_wide: impl Fn(f64, f64) -> bool,
    project_wide: impl Fn(Wide, Wide) -> f64,
) -> VolasResult<Vec<f64>> {
    let _ = origin;
    let mut out = crate::pass::alloc_filled(workspace, data.len(), project(f64::NAN, f64::NAN), 0)?;
    let live = out.capacity() as u128 * 8;
    let spill = crate::admission::admit_wide_spill(period, workspace, live)?;
    let mut variance = None;
    let mut failed = None;
    rolling_mean_std_each::<true>(data, period, 0, workspace, &spill, |i, mean, std, flat| {
        if failed.is_some() {
            return;
        }
        out[i] = if !flat && needs_wide(mean, std) {
            match try_project_dispersion_wide(data, period, i, &mut variance, Some(&spill), &project_wide) {
                Ok(v) => v,
                Err(err) => { failed = Some(err); f64::NAN }
            }
        } else {
            project(mean, std)
        };
    })?;
    if failed.is_some() {
        return Err(crate::admission::spill_error(workspace, "dispersion recovery"));
    }
    Ok(out)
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

/// Shared certified per-window `(mean, std)` readout from unshifted
/// `[Σx, Σx²_hi, Σx²_lo]` sums, routed through [`volas_numeric::exact::certified_comoment`].
/// Used by both dense batch (`rolling_dispersion_projected`) and ring resume
/// (`resume::ring::projection`).
pub(crate) fn read_certified_mean_std(
    sums: &[Csum; 3],
    period: usize,
    ddof: usize,
    recover: impl FnOnce() -> VolasResult<(f64, f64)>,
) -> VolasResult<(f64, f64)> {
    volas_numeric::fma_dispatch! {
    #[inline]
    fn fast_read(sums: &[Csum; 3], period: usize, ddof: usize) -> Option<(f64, f64)> {
        if !sums.iter().all(Csum::is_exact) {
            return None;
        }
        let p = period as f64;
        let x = sums[0].words();
        let moment = certified_comoment(p, x, x, &sums[1..])?;
        if !volas_numeric::ieee::trusted(moment) {
            return None;
        }
        let mean = sums[0].mean(p);
        if !mean.is_finite() || (mean != 0.0 && mean.abs() <= f64::MIN_POSITIVE) {
            return None;
        }
        Some((mean, (moment / (p * (period - ddof) as f64)).sqrt()))
    }
    }
    if let Some(pair) = fast_read(sums, period, ddof) {
        return Ok(pair);
    }
    recover()
}

volas_numeric::fma_dispatch! {
fn rolling_mean_std_each[const FLAT: bool]::[FLAT](
    data: &[f64],
    period: usize,
    ddof: usize,
    workspace: &AdmittedWorkspace,
    spill: &volas_numeric::SpillBudget,
    emit: impl FnMut(usize, f64, f64, bool),
) -> VolasResult<()> {
    let mut emit = emit;
    let n = data.len();
    if period == 0 || period > n || period <= ddof {
        return Ok(());
    }
    let memory = || crate::admission::spill_error(workspace, "dispersion recovery");
    let mut sums = [Csum::default(); 3];
    let mut bad = super::NonFiniteCounts::default();
    let mut run = 0usize;
    let mut amort: Option<volas_numeric::window::UnanchoredVariance<'_>> = None;
    for i in 0..n {
        if FLAT { run = super::flat_run_length(data, i, run, period); }
        let x = data[i];
        let old_finite = sums[0].is_finite() && sums[1].is_finite();
        if x.is_finite() {
            for (s, t) in sums.iter_mut().zip(square_terms(x)) {
                s.add(t);
            }
        } else {
            bad.add(x);
        }
        let mut leaving_overflow = false;
        if i >= period {
            let old = data[i - period];
            if old.is_finite() {
                leaving_overflow = !old_finite && !(old * old).is_finite();
                for (s, t) in sums.iter_mut().zip(square_terms(old)) {
                    s.sub(t);
                }
            } else {
                bad.remove(old);
            }
        }
        let full = i + 1 >= period;
        if full
            && !bad.has_any()
            && !(FLAT && run == period)
            && x.is_finite()
            && (x * x).is_finite()
            && (i.is_multiple_of(period) || (i >= period && old_finite) || leaving_overflow)
            && !sums.iter().all(Csum::is_exact)
        {
            let rows = &data[i + 1 - period..=i];
            sums = Csum::try_of_rows(rows.iter().copied().map(square_terms), Some(spill))
                .map_err(|_| memory())?;
        }
        if !full {
            continue;
        }
        let flat = FLAT && run == period;
        let (m, d) = if bad.has_any() {
            (bad.sum_value(), f64::NAN)
        } else if flat {
            (x, 0.0)
        } else {
            read_certified_mean_std(&sums, period, ddof, || {
                let variance = amort.get_or_insert_with(|| {
                    volas_numeric::window::UnanchoredVariance::with_budget(Some(spill))
                });
                variance
                    .try_advance(i, period, n, &|j| data[j])
                    .and_then(|()| variance.try_mean_and_moment())
                    .map(|(mean, moment)| {
                        let std = volas_numeric::window::variance_from_moment(
                            moment,
                            period,
                            ddof,
                            1,
                            &|v, _| v.sqrt(),
                        );
                        (mean.value(), std)
                    })
                    .map_err(|_| memory())
            })?
        };
        emit(i, m, d, flat);
    }
    Ok(())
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
