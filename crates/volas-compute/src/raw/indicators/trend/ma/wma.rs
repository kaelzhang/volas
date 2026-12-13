//! Amortized O(n) careful pass for weighted moving average (`wma`).

use volas_core::materialization::AdmittedWorkspace;
use volas_core::Result as VolasResult;
use volas_numeric::exact::Csum;
use volas_numeric::{SpillBudget, SpillExhausted};

use super::{wma_seed, wma_slide, wma_sums_in_budget, wma_weight_sum};

volas_numeric::fma_dispatch! {
#[cold]
#[inline(never)]
pub(super) fn wma_careful(
    data: &[f64],
    period: usize,
    workspace: &AdmittedWorkspace,
) -> VolasResult<Vec<f64>> {
    let n = data.len();
    let mut out = crate::pass::alloc_filled(workspace, n, f64::NAN, 0)?;
    let live = out.capacity() as u128 * 8;
    let spill = crate::admission::admit_wide_spill(period, workspace, live)?;
    let memory = || {
        crate::admission::spill_error(workspace, "weighted moving average recovery", volas_numeric::SpillExhausted)
    };
    let denom = wma_weight_sum(period);
    let pf = period as f64;
    let mut bad = 0usize;
    let (mut sum, mut wsum) = (Csum::default(), Csum::default());
    let mut amort: Option<volas_numeric::window::SlidingWmaState<'_>> = None;
    for (j, &price) in data[..period].iter().enumerate() {
        if !crate::missing::is_nan(price) {
            wma_seed(&mut sum, &mut wsum, j, price);
        } else {
            bad += 1;
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn settle_read<'a>(
        data: &[f64],
        period: usize,
        denom: f64,
        i: usize,
        bad: usize,
        sum: &mut Csum,
        wsum: &mut Csum,
        amort: &mut Option<volas_numeric::window::SlidingWmaState<'a>>,
        spill: &'a SpillBudget,
    ) -> Result<f64, SpillExhausted> {
        if let Some(a) = amort.as_mut() {
            a.try_step(i, period, data)?;
            if bad != 0 {
                return Ok(f64::NAN);
            }
            let (_, wc) = a.try_csum_states()?;
            let m = wc.mean(denom);
            return if m.is_finite() { Ok(m) } else { a.try_mean(denom) };
        }
        if !(sum.is_exact() && wsum.is_exact()) {
            (*sum, *wsum) = wma_sums_in_budget(
                data[i + 1 - period..=i].iter().copied(),
                |x| !crate::missing::is_nan(x),
                Some(spill),
            )?;
            if !(sum.is_exact() && wsum.is_exact()) {
                let mut a = volas_numeric::window::SlidingWmaState::with_budget(Some(spill));
                a.try_step(i, period, data)?;
                *amort = Some(a);
            }
        }
        if bad != 0 {
            return Ok(f64::NAN);
        }
        match amort.as_ref() {
            Some(a) => {
                let (_, wc) = a.try_csum_states()?;
                let m = wc.mean(denom);
                if m.is_finite() { Ok(m) } else { a.try_mean(denom) }
            }
            None => {
                let m = wsum.mean(denom);
                if m.is_finite() {
                    Ok(m)
                } else {
                    let mut a = volas_numeric::window::SlidingWmaState::with_budget(Some(spill));
                    a.try_step(i, period, data)?;
                    let val = a.try_mean(denom)?;
                    *amort = Some(a);
                    Ok(val)
                }
            }
        }
    }
    let first = settle_read(data, period, denom, period - 1, bad, &mut sum, &mut wsum, &mut amort, &spill)
        .map_err(|_| memory())?;
    // SAFETY: `period <= n`, so `period - 1` is in range.
    out[period - 1] = first;
    for i in period..n {
        let entering = data[i];
        let leaving = data[i - period];
        let came_in = !crate::missing::is_nan(entering);
        let went_out = !crate::missing::is_nan(leaving);
        if !came_in {
            bad += 1;
        }
        if !went_out {
            bad -= 1;
        }
        if amort.is_none() {
            wma_slide(
                &mut sum,
                &mut wsum,
                pf,
                came_in.then_some(entering),
                went_out.then_some(leaving),
            );
        }
        out[i] = settle_read(data, period, denom, i, bad, &mut sum, &mut wsum, &mut amort, &spill)
            .map_err(|_| memory())?;
    }
    Ok(out)
}
}

/// Reversible integer numerators keep the full binary64 span without growing
/// spill storage after a finite pass has left the two-word lattice.
#[cold]
pub(super) fn wma_finite_wide(data: &[f64], period: usize, reserved: Vec<f64>) -> Vec<f64> {
    use crate::raw::exact_average::RollingNumerator;
    let divisor = wma_weight_sum(period) as u128;
    let mut average = RollingNumerator::new(data, period, Some(crate::raw::indicators::FiniteKind::Wma)).expect("finite weighted average");
    let mut out = crate::buf::OutBuf::from_reserved(reserved, data.len(), period - 1);
    for row in 0..data.len() {
        if let Some((weighted, _)) = average.advance(row) {
            // SAFETY: the output has the input's length.
            unsafe { out.set(row, weighted.divide(divisor)) };
        }
    }
    // SAFETY: every slot in `(period - 1)..data.len()` was written above.
    unsafe { out.finish() }
}
