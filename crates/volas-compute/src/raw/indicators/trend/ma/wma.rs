//! Amortized O(n) careful pass for weighted moving average (`wma`).

use volas_numeric::exact::Csum;
use crate::guard::Slide;

use super::{wma_seed, wma_slide, wma_sums, wma_weight_sum};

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
    let denom = wma_weight_sum(period);
    let pf = period as f64;
    let mut bad = 0usize;
    let (mut sum, mut wsum) = (Csum::default(), Csum::default());
    let mut amort: Option<volas_numeric::window::SlidingWmaState<'static>> = None;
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
    let settle_read = |i: usize,
                       bad: usize,
                       sum: &mut Csum,
                       wsum: &mut Csum,
                       amort: &mut Option<volas_numeric::window::SlidingWmaState<'static>>|
     -> f64 {
        if let Some(a) = amort.as_mut() {
            a.step(i, period, data);
            if bad != 0 {
                return f64::NAN;
            }
            let (_, wc) = a.csum_states();
            let m = wc.mean(denom);
            return if m.is_finite() { m } else { a.mean(denom) };
        }
        if !(sum.is_exact() && wsum.is_exact()) {
            (*sum, *wsum) = wma_sums(data[i + 1 - period..=i].iter().copied(), |x| {
                !crate::missing::is_nan(x)
            });
            if !(sum.is_exact() && wsum.is_exact()) {
                let mut a = volas_numeric::window::SlidingWmaState::default();
                a.step(i, period, data);
                *amort = Some(a);
            }
        }
        if bad != 0 {
            return f64::NAN;
        }
        match amort.as_ref() {
            Some(a) => {
                let (_, wc) = a.csum_states();
                let m = wc.mean(denom);
                if m.is_finite() { m } else { a.mean(denom) }
            }
            None => {
                let m = wsum.mean(denom);
                if m.is_finite() {
                    m
                } else {
                    let mut a = volas_numeric::window::SlidingWmaState::default();
                    a.step(i, period, data);
                    let val = a.mean(denom);
                    *amort = Some(a);
                    val
                }
            }
        }
    };
    let first = settle_read(period - 1, bad, &mut sum, &mut wsum, &mut amort);
    // SAFETY: `period <= n`, so `period - 1` is in range.
    out[period - 1] = first;
    states.record(start + period - 1, len, |out| {
        let (sc, wc) = amort.as_ref().map_or((sum, wsum), |a| a.csum_states());
        Slide::append_components(out, [sc, wc], bad, period);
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
        let val = settle_read(i, bad, &mut sum, &mut wsum, &mut amort);
        out[i] = val;
        states.record(start + i, len, |out| {
            let (sc, wc) = amort.as_ref().map_or((sum, wsum), |a| a.csum_states());
            Slide::append_components(out, [sc, wc], bad, period);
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
