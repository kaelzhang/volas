//! Amortized O(n) careful pass for weighted moving average (`wma`).

use volas_numeric::exact::Csum;
use volas_numeric::{SpillBudget, SpillExhausted};
use crate::guard::Slide;

use super::{wma_seed, wma_slide, wma_sums_in_budget, wma_weight_sum};

volas_numeric::fma_dispatch! {
#[cold]
#[inline(never)]
pub(super) fn wma_careful[S: crate::pass::StateSink](
    data: &[f64],
    period: usize,
    states: &mut S,
    start: usize,
    len: usize,
) -> Vec<f64> {
    let n = data.len();
    let Some(mut out) = states.output(n, f64::NAN) else { return Vec::new(); };
    let live = crate::pass::output_resident(states, &out);
    let spill = match crate::admission::require_workspace(states.workspace(), "wma recovery")
        .and_then(|ws| crate::admission::admit_wide_spill(period, &ws, live, "wma recovery"))
    {
        Ok(spill) => spill,
        Err(err) => {
            states.allocation_failed(err);
            return Vec::new();
        }
    };
    let memory = || volas_core::VolasError::Memory("cannot reserve wma recovery".into());
    let denom = wma_weight_sum(period);
    let pf = period as f64;
    let mut bad = 0usize;
    let (mut sum, mut wsum) = (Csum::default(), Csum::default());
    let mut amort: Option<volas_numeric::window::SlidingWmaState<'_>> = None;
    let mut seeded = 0;
    if S::CAPTURE {
        let mut end = states.next_end(start + 1, len);
        while end < start + period {
            for (j, &price) in data.iter().enumerate().take(end - start).skip(seeded) {
                if !crate::missing::is_nan(price) {
                    wma_seed(&mut sum, &mut wsum, j, price);
                } else {
                    bad += 1;
                }
            }
            seeded = end - start;
            states.record(end - 1, len, |out| Slide::append_components(out, [sum, wsum], bad, seeded));
            end = states.next_end(end + 1, len);
        }
    }
    for (j, &price) in data[..period].iter().enumerate().skip(seeded) {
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
    let first = match settle_read(data, period, denom, period - 1, bad, &mut sum, &mut wsum, &mut amort, &spill) {
        Ok(value) => value,
        Err(_) => {
            states.allocation_failed(memory());
            return Vec::new();
        }
    };
    // SAFETY: `period <= n`, so `period - 1` is in range.
    out[period - 1] = first;
    let first_states = match amort.as_ref() {
        Some(a) => match a.try_csum_states() {
            Ok(pair) => pair,
            Err(_) => {
                states.allocation_failed(memory());
                return Vec::new();
            }
        },
        None => (sum, wsum),
    };
    states.record(start + period - 1, len, |out| {
        Slide::append_components(out, [first_states.0, first_states.1], bad, period);
    });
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
        let val = match settle_read(data, period, denom, i, bad, &mut sum, &mut wsum, &mut amort, &spill) {
            Ok(value) => value,
            Err(_) => {
                states.allocation_failed(memory());
                return Vec::new();
            }
        };
        out[i] = val;
        let row_states = match amort.as_ref() {
            Some(a) => match a.try_csum_states() {
                Ok(pair) => pair,
                Err(_) => {
                    states.allocation_failed(memory());
                    return Vec::new();
                }
            },
            None => (sum, wsum),
        };
        states.record(start + i, len, |out| {
            Slide::append_components(out, [row_states.0, row_states.1], bad, period);
        });
    }
    out
}
}

/// Reversible integer numerators keep the full binary64 span without growing
/// spill storage after a finite pass has left the two-word lattice.
#[cold]
pub(super) fn wma_finite_wide(data: &[f64], period: usize, reserved: Vec<f64>) -> Vec<f64> {
    use crate::raw::exact_average::RollingNumerator;
    let divisor = wma_weight_sum(period) as u128;
    let mut average = RollingNumerator::new(data, period, 2).expect("finite weighted average");
    let mut out = crate::buf::OutBuf::from_reserved(reserved, data.len(), period - 1);
    for row in 0..data.len() {
        if let Some((weighted, _)) = average.advance(row) {
            // SAFETY: the output has the input's length.
            unsafe { out.set(row, weighted.divide(divisor)) };
        }
    }
    out.finish()
}
