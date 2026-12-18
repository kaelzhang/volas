//! Exact removable power sums for third and fourth central moments. Reading
//! the centered polynomial is an exact rebase around the present sample's
//! own mean. An expired outlier cannot affect the summary of later windows.

use super::{is_constant, win_start, try_window_center};
use crate::missing::is_nan;
use volas_numeric::moments;
use volas_numeric::{SpillBudget, SpillExhausted};
use volas_numeric::window::{read_kurt, SlidingPowerState};

/// Two passes over a bounded sample keep the reference rounding and avoid
/// building expansions for small windows. This also bounds warm-up work.
pub(super) const DIRECT_ROWS: usize = 256;

fn direct<const KURTOSIS: bool, const FINITE: bool>(
    rows: &[f64], present: &mut [f64], normalized: &mut [f64], minimum: usize, budget: &SpillBudget,
) -> Result<f64, SpillExhausted> {
    if !FINITE && crate::missing::any_nan(rows) {
        let mut count = 0;
        for &x in rows {
            if !is_nan(x) {
                present[count] = x;
                count += 1;
            }
        }
        return direct_present::<KURTOSIS>(&present[..count], normalized, minimum, budget);
    }
    direct_rows::<KURTOSIS, FINITE>(rows, normalized, minimum, budget)
}

pub(super) fn direct_present<const KURTOSIS: bool>(
    rows: &[f64], normalized: &mut [f64], minimum: usize, budget: &SpillBudget,
) -> Result<f64, SpillExhausted> {
    direct_rows::<KURTOSIS, false>(rows, normalized, minimum, budget)
}

fn direct_rows<const KURTOSIS: bool, const FINITE: bool>(
    rows: &[f64], normalized: &mut [f64], minimum: usize, budget: &SpillBudget,
) -> Result<f64, SpillExhausted> {
    if rows.len() < minimum || (!FINITE && rows.iter().any(|x| x.is_infinite())) {
        return Ok(f64::NAN);
    }
    if !KURTOSIS {
        return moments::try_skew_present(rows, budget);
    }
    if is_constant(rows) {
        return Ok(-3.0);
    }
    let n = rows.len() as f64;
    let powers = |b: &[f64]| -> Result<_, SpillExhausted> {
        let (m2, higher) = try_window_center(b, budget)?.fourth_powers(b.iter().copied());
        Ok((m2 / n, higher / n))
    };
    let read = |m2, higher| read_kurt(n, m2, higher);
    moments::try_scale_free(rows, powers, read, || recover_kurt_direct(rows, normalized, budget, powers, read))
}

/// Read the fourth moments again from the rows scaled into the reusable buffer.
#[cold]
#[inline(never)]
fn recover_kurt_direct(
    rows: &[f64], normalized: &mut [f64], budget: &SpillBudget,
    powers: impl Fn(&[f64]) -> Result<(f64, f64), SpillExhausted>, read: impl Fn(f64, f64) -> f64,
) -> Result<f64, SpillExhausted> {
    if normalized.len() >= rows.len() {
        let dst = &mut normalized[..rows.len()];
        dst.copy_from_slice(rows);
        moments::scale_in_place(dst);
        let (m2, higher) = powers(dst)?;
        return Ok(read(m2, higher));
    }
    let mut scratch = volas_numeric::SpillVec::try_with_capacity(rows.len(), budget)?;
    for &x in rows {
        scratch.try_push(x)?;
    }
    moments::scale_in_place(scratch.as_mut_slice());
    let (m2, higher) = powers(scratch.as_slice())?;
    Ok(read(m2, higher))
}

pub(super) fn slide_into<const KURTOSIS: bool, const FINITE: bool>(
    data: &[f64],
    window: usize,
    minimum: usize,
    out: &mut [f64],
    present: &mut [f64],
    normalized: &mut [f64],
    budget: &SpillBudget,
) -> Result<(), SpillExhausted> {
    if window.min(data.len()) <= DIRECT_ROWS {
        for i in 0..data.len() {
            out[i] = direct::<KURTOSIS, FINITE>(&data[win_start(i, window)..=i], present, normalized, minimum, budget)?;
        }
        return Ok(());
    }

    let mut sums = SlidingPowerState::with_budget(budget);
    for (i, &value) in data.iter().enumerate() {
        if i >= window {
            sums.try_update::<KURTOSIS>(data[i - window], false)?;
        }
        sums.try_update::<KURTOSIS>(value, true)?;
        let start = win_start(i, window);
        out[i] = if sums.count() < minimum {
            f64::NAN
        } else if i - start < DIRECT_ROWS || !sums.can_slide::<KURTOSIS>() {
            direct::<KURTOSIS, FINITE>(&data[start..=i], present, normalized, minimum, budget)?
        } else {
            sums.try_read::<KURTOSIS>()?
        };
    }
    Ok(())
}
