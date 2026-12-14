//! Rolling dispersion: sliding standard deviation, alone and fused with the mean
//! (Bollinger bands / bandwidth need both).

use crate::raw::exact_average::DispersionMoments;
use volas_core::materialization::AdmittedWorkspace;
use volas_core::Result as VolasResult;
use volas_numeric::exact::{anchors_at, read_certified_variance, square_terms, Csum};
use volas_numeric::window::{variance_from_moment, UnanchoredVariance};
use volas_numeric::wide::Wide;

/// Apply a dispersion projection while the input window is available for recovery.
///
/// Both the dense batch path and the ring resume path read `(mean, std)` through
/// [`read_certified_mean_std`] (backed by [`read_certified_variance`]
/// and [`volas_numeric::window::UnanchoredVariance`]), so every window's output depends
/// only on its own rows and is bit-identical across batch, incremental resume, and slices.
pub(crate) fn rolling_dispersion_projected(
    data: &[f64], period: usize, workspace: &AdmittedWorkspace,
    project: impl Fn(f64, f64, bool, &mut dyn FnMut() -> VolasResult<(Wide, Wide)>) -> VolasResult<f64>,
) -> VolasResult<Vec<f64>> {
    let mut unavailable = || unreachable!("missing dispersion has no moment");
    let missing = project(f64::NAN, f64::NAN, true, &mut unavailable)?;
    let mut out = crate::pass::alloc_filled(workspace, data.len(), missing, 0)?;
    if period != 0 && period <= data.len() {
        let spill = crate::admission::admit_wide_spill(period, workspace, out.capacity() as u128 * 8)?;
        rolling_mean_std_each::<true>(data, period, 0, workspace, &spill, |i, mean, std, flat, recover| {
            out[i] = project(mean, std, flat, recover)?;
            Ok(())
        })?;
    }
    Ok(out)
}

/// Apply the multiplier to the deviation before projecting back to binary64.
pub(crate) fn read_scaled_deviation(
    sums: &[Csum; 3], n: usize, ddof: usize, multiplier: f64,
    recover: impl FnOnce() -> VolasResult<Wide>,
) -> VolasResult<f64> {
    let from_moment = |moment: Wide| {
        let (sig, exponent) = moment.parts();
        let significand = if exponent & 1 == 0 { sig } else { 2.0 * sig };
        let normalized = significand / (n as f64 * (n - ddof) as f64);
        Wide::new(normalized.sqrt(), exponent.div_euclid(2))
    };
    let mut recover = Some(recover);
    let mut wide = None;
    let words = sums[0].words();
    let variance = read_certified_variance(
        n, ddof, sums.iter().all(Csum::is_exact), words, words, &sums[1..],
        || {
            let moment = recover.take().expect("single moment recovery")()?;
            wide = Some(from_moment(moment));
            Ok::<_, volas_core::VolasError>(moment)
        },
    )?;
    let deviation = match wide {
        Some(deviation) => deviation,
        None if variance.is_normal() => Wide::of(variance.sqrt()),
        None => from_moment(recover.expect("moment not recovered")()?),
    };
    Ok((deviation * multiplier).value())
}

volas_numeric::fma_dispatch! {
/// Apply a statistic to the certified variance. Degree-one statistics apply
/// their square root in normalized units when the variance needs wide recovery.
#[inline]
pub(crate) fn read_variance_statistic[E, F: FnOnce() -> Result<Wide, E>, R: Fn(f64, usize) -> f64]::[E, F, R](
    sums: &[Csum; 3],
    n: usize,
    ddof: usize,
    degree: u8,
    read: &R,
    recover: F,
) -> Result<f64, E> {
    let (sum, squares) = sums.split_first().expect("sum and square terms");
    let words = sum.words();
    let mut recovered = None;
    let variance = read_certified_variance(
        n, ddof, sums.iter().all(Csum::is_exact), words, words, squares,
        || {
            let moment = recover()?;
            recovered = Some(moment);
            Ok::<_, E>(moment)
        },
    )?;
    Ok(match recovered {
        Some(moment) if degree == 1 => variance_from_moment(moment, n, ddof, degree, read),
        _ => read(variance, n),
    })
}
}

/// Read the window's mean and deviation. Reuse the same wide accumulator
/// for the mean when the second moment needs recovery.
pub(crate) fn read_certified_mean_std(
    sums: &[Csum; 3],
    period: usize,
    ddof: usize,
    recover: impl FnOnce() -> VolasResult<(Wide, Wide)>,
) -> VolasResult<(f64, f64)> {
    let mut mean = sums[0].mean(period as f64);
    let mut recover = Some(recover);
    let std = read_variance_statistic(sums, period, ddof, 1, &|v, _| v.sqrt(), || {
        let (wide_mean, moment) = recover.take().expect("first recovery")()?;
        mean = wide_mean.value();
        Ok::<_, volas_core::VolasError>(moment)
    })?;
    if !sums[0].is_exact() || !mean.is_finite() || (mean != 0.0 && mean.abs() <= f64::MIN_POSITIVE) {
        if let Some(recover) = recover {
            mean = recover()?.0.value();
        }
    }
    Ok((mean, std))
}

/// Population deviation of each complete, finite window.
pub(crate) fn rolling_population_deviation(
    data: &[f64],
    period: usize,
    workspace: &AdmittedWorkspace,
) -> VolasResult<Vec<f64>> {
    let mut out = crate::pass::alloc_filled(workspace, data.len(), f64::NAN, 0)?;
    if period != 0 && period <= data.len() {
        let spill = crate::admission::admit_wide_spill(period, workspace, out.capacity() as u128 * 8)?;
        rolling_mean_std_each::<false>(data, period, 0, workspace, &spill, |i, _, std, _, _| {
            out[i] = std;
            Ok(())
        })?;
    }
    Ok(out)
}

volas_numeric::fma_dispatch! {
fn rolling_mean_std_each[const BOLLINGER: bool]::[BOLLINGER](
    data: &[f64],
    period: usize,
    ddof: usize,
    workspace: &AdmittedWorkspace,
    spill: &volas_numeric::SpillBudget,
    emit: impl FnMut(usize, f64, f64, bool, &mut dyn FnMut() -> VolasResult<(Wide, Wide)>) -> VolasResult<()>,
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
    let mut overflow_count = 0usize;
    let mut amort: Option<UnanchoredVariance<'_>> = None;
    let mut exact: Option<DispersionMoments> = None;
    for i in 0..n {
        run = super::flat_run_length(data, i, run, period);
        let x = data[i];
        if x.is_finite() {
            let terms = square_terms(x);
            overflow_count += usize::from(!terms[1].is_finite());
            for (s, t) in sums.iter_mut().zip(terms) {
                s.add(t);
            }
        } else {
            bad.add(x);
        }
        let mut leaving_overflow = false;
        if i >= period {
            let old = data[i - period];
            if old.is_finite() {
                let terms = square_terms(old);
                leaving_overflow = !terms[1].is_finite();
                overflow_count -= usize::from(leaving_overflow);
                for (s, t) in sums.iter_mut().zip(terms) {
                    s.sub(t);
                }
            } else {
                bad.remove(old);
            }
        }
        if let Some(moments) = &mut exact {
            let outgoing = data[i - period];
            if outgoing.is_finite() { moments.update(outgoing, false); }
            if x.is_finite() { moments.update(x, true); }
        }
        let full = i + 1 >= period;
        if full
            && !bad.has_any()
            && run != period
            && overflow_count == 0
            // Once wide recovery exists, limit narrow re-sums to block boundaries.
            && (anchors_at(i, period) || (leaving_overflow && amort.is_none() && exact.is_none()))
            && !sums.iter().all(Csum::is_exact)
        {
            let rows = &data[i + 1 - period..=i];
            sums = Csum::try_of_rows(rows.iter().copied().map(square_terms), Some(spill))
                .map_err(|_| memory())?;
        }
        if !full {
            continue;
        }
        let flat = run == period;
        let mut cached = None;
        let mut recover = || {
            if let Some(moment) = cached {
                return Ok(moment);
            }
            let moment = if BOLLINGER {
                let moments = exact.get_or_insert_with(|| {
                    let mut moments = DispersionMoments::default();
                    for &value in &data[i + 1 - period..=i] {
                        moments.update(value, true);
                    }
                    moments
                });
                moments.try_readout(period, spill)
            } else {
                let variance = amort.get_or_insert_with(|| UnanchoredVariance::with_budget(Some(spill)));
                variance.try_advance(i, period, n, &|j| data[j])
                    .and_then(|()| variance.try_mean_and_moment())
            }.map_err(|_| memory())?;
            cached = Some(moment);
            Ok(moment)
        };
        let (m, d) = if bad.has_any() {
            (bad.sum_value(), f64::NAN)
        } else if flat {
            (x, 0.0)
        } else {
            read_certified_mean_std(&sums, period, ddof, &mut recover)?
        };
        emit(i, m, d, flat, &mut recover)?;
    }
    Ok(())
}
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
