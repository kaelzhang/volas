//! Dense rolling dispersion and Bollinger readouts.

use volas_core::materialization::AdmittedWorkspace;
use volas_core::Result as VolasResult;
use volas_numeric::moments::{CertifiedMoments, Dispersion, FixedVariance};

pub(crate) fn rolling_dispersion_projected(
    data: &[f64], period: usize, workspace: &AdmittedWorkspace,
    project: impl Fn(f64, f64, bool, Option<&CertifiedMoments>) -> f64,
) -> VolasResult<Vec<f64>> {
    let mut out = crate::pass::alloc_filled(workspace, data.len(), f64::NAN, 0)?;
    if period == 0 || period > data.len() {
        return Ok(out);
    }

    let mut moments = FixedVariance::new();
    let mut bad = super::NonFiniteCounts::default();
    let mut run = 0;
    for (row, &value) in data.iter().enumerate() {
        run = super::flat_run_length(data, row, run, period);
        if row >= period {
            let old = data[row - period];
            if old.is_finite() {
                moments.update(old, false);
            } else {
                bad.remove(old);
            }
        }
        if value.is_finite() {
            moments.update(value, true);
        } else {
            bad.add(value);
        }
        if row + 1 < period { continue; }
        out[row] = if bad.has_any() {
            project(bad.sum_value(), f64::NAN, false, None)
        } else if run == period {
            project(value, 0.0, true, None)
        } else {
            let sample = moments.readout(period).expect("complete finite window");
            let deviation = sample.project(0, Dispersion::StandardDeviation)
                .expect("positive period");
            project(sample.mean_wide().value(), deviation, false, Some(&sample))
        };
    }
    Ok(out)
}

/// Population deviation of each complete, finite window.
pub(crate) fn rolling_population_deviation(
    data: &[f64],
    period: usize,
    workspace: &AdmittedWorkspace,
) -> VolasResult<Vec<f64>> {
    rolling_dispersion_projected(data, period, workspace, |_, deviation, _, _| deviation)
}

volas_numeric::fma_dispatch! {
#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
pub(crate) fn certified_absolute_deviations(
    values: impl Iterator<Item = f64>,
    center: volas_numeric::exact::Center,
    total: Option<volas_numeric::exact::Csum>,
    budget: &volas_numeric::SpillBudget,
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
