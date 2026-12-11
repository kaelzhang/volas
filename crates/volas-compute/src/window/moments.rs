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
    rows: &[f64], present: &mut Vec<f64>, normalized: &mut Vec<f64>, minimum: usize, budget: Option<&SpillBudget>,
) -> Result<f64, SpillExhausted> {
    #[cfg(all(test, volas_test_work))]
    super::tests::count_statistic_work(rows.len());
    if !FINITE && crate::missing::any_nan(rows) {
        present.clear();
        present.extend(rows.iter().copied().filter(|&x| !is_nan(x)));
        return direct_present::<KURTOSIS>(present, normalized, minimum, budget);
    }
    direct_rows::<KURTOSIS, FINITE>(rows, normalized, minimum, budget)
}

pub(super) fn direct_present<const KURTOSIS: bool>(
    rows: &[f64], normalized: &mut Vec<f64>, minimum: usize, budget: Option<&SpillBudget>,
) -> Result<f64, SpillExhausted> {
    direct_rows::<KURTOSIS, false>(rows, normalized, minimum, budget)
}

fn direct_rows<const KURTOSIS: bool, const FINITE: bool>(
    rows: &[f64], normalized: &mut Vec<f64>, minimum: usize, budget: Option<&SpillBudget>,
) -> Result<f64, SpillExhausted> {
    if rows.len() < minimum || (!FINITE && rows.iter().any(|x| x.is_infinite())) {
        return Ok(f64::NAN);
    }
    if !KURTOSIS {
        return moments::try_skew_present_with_scratch(rows, normalized, budget);
    }
    if is_constant(rows) {
        return Ok(-3.0);
    }
    let n = rows.len() as f64;
    let powers = |b: &[f64]| -> Result<_, SpillExhausted> {
        let (m2, higher) = try_window_center(b, budget)?.fourth_powers(b);
        Ok((m2 / n, higher / n))
    };
    let read = |m2, higher| read_kurt(n, m2, higher);
    moments::try_scale_free(rows, powers, read, || recover_kurt_direct(rows, normalized, powers, read))
}

/// Read the fourth moments again from the rows scaled into the reusable buffer.
#[cold]
#[inline(never)]
fn recover_kurt_direct(
    rows: &[f64], normalized: &mut Vec<f64>,
    powers: impl Fn(&[f64]) -> Result<(f64, f64), SpillExhausted>, read: impl Fn(f64, f64) -> f64,
) -> Result<f64, SpillExhausted> {
    normalized.clear();
    normalized.extend_from_slice(rows);
    moments::scale_in_place(normalized);
    let (m2, higher) = powers(normalized)?;
    Ok(read(m2, higher))
}

pub(super) fn slide_into<const KURTOSIS: bool, const FINITE: bool>(
    data: &[f64],
    window: usize,
    minimum: usize,
    mut out: Vec<f64>,
    mut present: Vec<f64>,
    mut normalized: Vec<f64>,
    budget: Option<&SpillBudget>,
) -> Result<Vec<f64>, SpillExhausted> {
    let minimum = minimum.max(if KURTOSIS { 4 } else { 3 });
    if window.min(data.len()) <= DIRECT_ROWS {
        for i in 0..data.len() {
            out.push(direct::<KURTOSIS, FINITE>(&data[win_start(i, window)..=i], &mut present, &mut normalized, minimum, budget)?);
        }
        return Ok(out);
    }

    let mut sums = SlidingPowerState::with_budget(budget);
    for (i, &value) in data.iter().enumerate() {
        if i >= window {
            sums.try_update::<KURTOSIS>(data[i - window], false)?;
        }
        sums.try_update::<KURTOSIS>(value, true)?;
        let start = win_start(i, window);
        let value = if sums.count() < minimum {
            f64::NAN
        } else if i - start < DIRECT_ROWS || !sums.can_slide::<KURTOSIS>() {
            direct::<KURTOSIS, FINITE>(&data[start..=i], &mut present, &mut normalized, minimum, budget)?
        } else {
            sums.try_read::<KURTOSIS>()?
        };
        out.push(value);
    }
    Ok(out)
}
