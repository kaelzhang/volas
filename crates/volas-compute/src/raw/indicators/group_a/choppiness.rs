use crate::buf::admit_wide_rings;
use crate::raw::kernels;
use volas_core::budget::MemoryReservation;
use volas_core::missing::InputFact;
use volas_numeric::wide::Wide;
use volas_numeric::window::SlidingWideSum;

/// CHOP Choppiness Index: `100 * log10( sum_n(TR) / (HHV_n(high) - LLV_n(low)) ) / log10(n)`.
/// Source: TradingView — Choppiness Index.
pub(crate) fn chop_in(
    high: &[f64], low: &[f64], close: &[f64], n: usize,
    fact: Option<InputFact>, res: &mut MemoryReservation,
) -> volas_core::Result<Vec<f64>> {
    if !crate::missing::same_len(&[high, low, close]) { return Ok(Vec::new()); }
    let complete = fact.is_some_and(|fact| fact != InputFact::NonFinite);
    let tr = super::super::tr_in(high, low, close, complete, res, 0)?;
    let mut ratios = match super::super::sum_internal(tr.as_slice(), n, res, 0) {
        Ok(v) => v,
        Err(err) => {
            crate::buf::drop_vec(tr, res);
            return Err(err);
        }
    };
    let (hh, ll) = match kernels::rolling_max_min_in(&high[..close.len()], &low[..close.len()], n, res, 0) {
        Ok(pair) => pair,
        Err(err) => {
            crate::buf::drop_vec(ratios, res);
            crate::buf::drop_vec(tr, res);
            return Err(err);
        }
    };
    let denom = (n as f64).log10();
    let first = n.min(ratios.len());
    let ready = &mut ratios[first..];
    let extents = hh[first..].iter().zip(&ll[first..]);
    // TR starts at row 1. Form and mark quotients in a separate arithmetic
    // pass so the division can vectorize and the ordinary log loop stays plain.
    for (total, (&high, &low)) in ready.iter_mut().zip(extents) {
        let ratio = *total / (high - low);
        // An overflowing width gives a zero quotient (or NaN if the total also
        // overflowed). A subnormal sum can lose precision even for a normal ratio.
        let recover = total.is_infinite()
            | (total.abs() < f64::MIN_POSITIVE)
            | (ratio.abs() < f64::MIN_POSITIVE);
        *total = std::hint::select_unpredictable(recover, f64::INFINITY, ratio);
    }
    if volas_core::missing::any_nonfinite(ready) {
        if let Err(err) = chop_finish_wide([high, low, close], tr.as_slice(), [&hh, &ll], n, denom, ready, res) {
            crate::buf::drop_vec(ll, res);
            crate::buf::drop_vec(hh, res);
            crate::buf::drop_vec(ratios, res);
            crate::buf::drop_vec(tr, res);
            return Err(err);
        }
    } else {
        for ratio in ready {
            *ratio = 100.0 * ratio.log10() / denom;
        }
    }
    crate::buf::drop_vec(ll, res);
    crate::buf::drop_vec(hh, res);
    crate::buf::drop_vec(tr, res);
    Ok(ratios)
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn chop_finish_wide(
    [high, low, close]: [&[f64]; 3], tr: &[f64], [hh, ll]: [&[f64]; 2], n: usize, denom: f64,
    ratios: &mut [f64], res: &mut MemoryReservation,
) -> volas_core::Result<()> {
    let spill = crate::buf::dynamic_spill(res, "choppiness recovery")?;
    let memory = |_| res.spill_refusal_error("choppiness recovery");
    let width = n.max(1);
    let mut ranges: Option<SlidingWideSum<'_>> = None;
    let mut fitted: Option<SlidingWideSum<'_>> = None;
    let scale = volas_numeric::algebra::fit(n.saturating_mul(2));
    for (i, ratio) in (n..).zip(ratios) {
        let log = if ratio.is_infinite() {
            if ranges.is_none() {
                let [ring] = admit_wide_rings::<1>(width, &spill, res, "choppiness recovery")?;
                ranges = Some(ring);
            }
            let ranges = ranges.as_mut().expect("admitted chop ranges");
            ranges.try_step(i, |j| Wide::of(tr[j])).map_err(memory)?;
            let plain = ranges.total();
            let total = if plain.is_finite() || plain.value().is_nan() {
                plain
            } else {
                if fitted.is_none() {
                    let [ring] = admit_wide_rings::<1>(width, &spill, res, "choppiness recovery")?;
                    fitted = Some(ring);
                }
                let fitted = fitted.as_mut().expect("admitted chop fitted");
                fitted.try_step(i, |j| Wide::of(super::super::tr_scaled([high[j], low[j], close[j - 1]], scale))).map_err(memory)?;
                Wide::of(fitted.total().value()) / Wide::of(scale)
            };
            (total / Wide::difference(hh[i], ll[i])).log10()
        } else {
            ratio.log10()
        };
        *ratio = 100.0 * log / denom;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use volas_core::test_support::ar7_capped_budget_with_quantum;
    use volas_core::VolasError;

    #[test]
    fn chop_with_workspace_admits_sum_output() {
        let high = [12.0; 16];
        let low = [10.0; 16];
        let close = [11.0; 16];
        let budget = ar7_capped_budget_with_quantum(64, 1);
        let mut res = budget.try_reserve(0, "chop test").unwrap();
        let err = chop_in(&high, &low, &close, 4, None, &mut res)
            .expect_err("ratios output buffer must fail admission under a 64-byte workspace");
        assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err:?}");
        drop(res);
        assert_eq!(budget.report().reserved_bytes, 0);
        assert!(budget.report().refusal_count >= 1);
    }
}
