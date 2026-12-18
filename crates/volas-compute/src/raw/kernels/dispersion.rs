//! Dense rolling dispersion and Bollinger readouts.

use volas_core::materialization::{AdmittedVec, AdmittedWorkspace};
use volas_core::Result as VolasResult;
use volas_numeric::moments::{CertifiedMoments, Dispersion, FixedVariance};

pub(crate) fn rolling_dispersion_projected(
    data: &[f64], period: usize, workspace: &AdmittedWorkspace,
    project: impl Fn(f64, f64, bool, Option<&CertifiedMoments>) -> f64,
) -> VolasResult<AdmittedVec<f64>> {
    let mut out = crate::buf::alloc_filled(workspace, data.len(), f64::NAN)?;
    if period == 0 || period > data.len() {
        return Ok(out);
    }

    let mut moments = FixedVariance::new();
    let mut bad = super::NonFiniteCounts::default();
    let mut run = 0;
    let dst = out.as_mut_slice();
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
        dst[row] = if bad.has_any() {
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
        .map(|out| out.into_parts().0)
}

pub(crate) use volas_numeric::certified_absolute_deviations;
