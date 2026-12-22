//! Dense rolling dispersion and Bollinger readouts.

use volas_core::budget::MemoryReservation;
use volas_core::Result as VolasResult;
use volas_numeric::moments::{
    rolling_dispersion_slice, rolling_mean_std_slice, CertifiedMoments, Dispersion,
    SlidingDispersion,
};

volas_numeric::fma_dispatch! {
#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
fn run_dispersion_try(
    data: &[f64],
    period: usize,
    dst: &mut [f64],
    try_fast: impl Fn(f64, f64) -> Option<f64>,
    project_exact: impl Fn(f64, f64, bool, Option<&CertifiedMoments>) -> f64,
) {
    let mut moments = SlidingDispersion::new();
    let mut bad = super::NonFiniteCounts::default();
    let mut finite_count = 0usize;
    let mut run = 0usize;
    for (row, &value) in data.iter().enumerate() {
        run = super::flat_run_length(data, row, run, period);
        let leaving = if row >= period {
            let old = data[row - period];
            if old.is_finite() {
                finite_count -= 1;
                Some(old)
            } else {
                bad.remove(old);
                None
            }
        } else {
            None
        };
        let entering = if value.is_finite() {
            finite_count += 1;
            Some(value)
        } else {
            bad.add(value);
            None
        };
        if finite_count == 0 {
            if leaving.is_some() {
                moments.reset();
            }
        } else {
            moments.update(leaving, entering);
        }
        if row + 1 < period {
            continue;
        }
        dst[row] = if bad.has_any() {
            project_exact(bad.sum_value(), f64::NAN, false, None)
        } else if run == period {
            let mean = if value == 0.0 { 0.0 } else { value };
            project_exact(mean, 0.0, true, None)
        } else {
            let start = row + 1 - period;
            let fast = moments
                .readout_mean_std_fast(period, 0, |f| {
                    for &x in &data[start..=row] {
                        f(x);
                    }
                })
                .and_then(|(mean, deviation)| try_fast(mean, deviation));
            if let Some(projected) = fast {
                projected
            } else {
                let sample = moments
                    .readout_exact(period, |f| {
                        for &x in &data[start..=row] {
                            f(x);
                        }
                    })
                    .expect("complete finite window");
                let deviation = sample
                    .project(0, Dispersion::StandardDeviation)
                    .expect("positive period");
                project_exact(sample.mean_wide().value(), deviation, false, Some(&sample))
            }
        };
    }
}
}

volas_numeric::fma_dispatch! {
#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
fn run_population_deviation(data: &[f64], period: usize, dst: &mut [f64]) {
    let mut moments = SlidingDispersion::new();
    let mut bad = super::NonFiniteCounts::default();
    let mut finite_count = 0usize;
    let mut run = 0usize;
    for (row, &value) in data.iter().enumerate() {
        run = super::flat_run_length(data, row, run, period);
        let leaving = if row >= period {
            let old = data[row - period];
            if old.is_finite() {
                finite_count -= 1;
                Some(old)
            } else {
                bad.remove(old);
                None
            }
        } else {
            None
        };
        let entering = if value.is_finite() {
            finite_count += 1;
            Some(value)
        } else {
            bad.add(value);
            None
        };
        if finite_count == 0 {
            if leaving.is_some() {
                moments.reset();
            }
        } else {
            moments.update(leaving, entering);
        }
        if row + 1 < period {
            continue;
        }
        dst[row] = if bad.has_any() {
            f64::NAN
        } else if run == period {
            0.0
        } else {
            let start = row + 1 - period;
            moments.project_certified(period, 0, Dispersion::StandardDeviation, |f| {
                for &x in &data[start..=row] {
                    f(x);
                }
            })
        };
    }
}
}

/// Fast-path rolling dispersion projection using [`SlidingDispersion`].
///
/// On non-flat finite windows, calls `try_fast(mean, std)` whenever certified
/// `(mean, std)` are available; falls back to exact [`CertifiedMoments`] only
/// when `try_fast` declines or certification misses.
pub(crate) fn rolling_dispersion_try_projected(
    data: &[f64],
    period: usize,
    res: &mut MemoryReservation,
    try_fast: impl Fn(f64, f64) -> Option<f64>,
    project_exact: impl Fn(f64, f64, bool, Option<&CertifiedMoments>) -> f64,
) -> VolasResult<Vec<f64>> {
    let mut out = crate::buf::alloc_filled(res, data.len(), f64::NAN, "rolling dispersion")?;
    if period == 0 || period > data.len() {
        return Ok(out);
    }
    if period <= 256 {
        rolling_mean_std_slice(data, period, 0, out.as_mut_slice(), try_fast, project_exact);
    } else {
        run_dispersion_try(data, period, out.as_mut_slice(), try_fast, project_exact);
    }
    Ok(out)
}

/// Population deviation of each complete, finite window.
pub(crate) fn rolling_population_deviation(
    data: &[f64],
    period: usize,
    res: &mut MemoryReservation,
) -> VolasResult<Vec<f64>> {
    let mut out = crate::buf::alloc_filled(res, data.len(), f64::NAN, "rolling dispersion")?;
    if period == 0 || period > data.len() {
        return Ok(out);
    }
    if period <= 256 {
        rolling_dispersion_slice(data, period, 0, Dispersion::StandardDeviation, out.as_mut_slice());
    } else {
        run_population_deviation(data, period, out.as_mut_slice());
    }
    Ok(out)
}

pub(crate) use volas_numeric::certified_absolute_deviations;
