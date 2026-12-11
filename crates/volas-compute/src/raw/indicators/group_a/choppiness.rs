use crate::raw::kernels;
use crate::admission::admit_wide_rings;
use volas_core::materialization::AdmittedWorkspace;
use volas_core::missing::InputFact;
use volas_numeric::wide::Wide;
use volas_numeric::window::SlidingWideSum;

/// CHOP Choppiness Index: `100 * log10( sum_n(TR) / (HHV_n(high) - LLV_n(low)) ) / log10(n)`.
/// Source: TradingView — Choppiness Index.
pub(crate) fn chop_with_workspace(
    high: &[f64], low: &[f64], close: &[f64], n: usize, origin: usize,
    fact: Option<InputFact>, workspace: Option<&AdmittedWorkspace>,
) -> volas_core::Result<Vec<f64>> {
    if !crate::missing::same_len(&[high, low, close]) { return Ok(Vec::new()); }
    let complete = fact.is_some_and(|fact| fact != InputFact::NonFinite);
    let tr = super::super::tr_with_workspace(high, low, close, complete, workspace, 0)?;
    let tr_bytes = tr.capacity() as u128 * 8;
    let mut ratios = super::super::sum_internal(&tr, n, origin, workspace, tr_bytes)?;
    let extrema_live = tr_bytes + ratios.capacity() as u128 * 8;
    let (hh, ll) = kernels::rolling_max_min_in(&high[..close.len()], &low[..close.len()], n, workspace, extrema_live)?;
    let denom = (n as f64).log10();
    let first = n.min(ratios.len());
    let live = (tr.capacity() + ratios.capacity() + hh.capacity() + ll.capacity()) as u128 * 8;
    let ready = &mut ratios[first..];
    let extents = hh[first..].iter().zip(&ll[first..]);
    // In-band prices lie on a 2^-452 grid. A nonzero TR sum is between
    // 2^-452 and 2^465, and a nonzero width is between 2^-452 and 2^401.
    // All nonzero finite quotients are normal.
    if fact == Some(InputFact::WithinBand) {
        for (total, (&high, &low)) in ready.iter_mut().zip(extents) {
            *total = 100.0 * (*total / (high - low)).log10() / denom;
        }
        return Ok(ratios);
    }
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
        let workspace = workspace.ok_or_else(|| volas_core::VolasError::Memory("cannot reserve choppiness recovery".into()))?;
        chop_finish_wide([high, low, close], &tr, [&hh, &ll], n, denom, ready, workspace, live)?;
    } else {
        for ratio in ready {
            *ratio = 100.0 * ratio.log10() / denom;
        }
    }
    Ok(ratios)
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn chop_finish_wide(
    [high, low, close]: [&[f64]; 3], tr: &[f64], [hh, ll]: [&[f64]; 2], n: usize, denom: f64,
    ratios: &mut [f64], workspace: &AdmittedWorkspace, live: u128,
) -> volas_core::Result<()> {
    let memory = |_| volas_core::VolasError::Memory("cannot reserve choppiness recovery".into());
    let width = n.max(1);
    let mut ranges: Option<SlidingWideSum> = None;
    let mut fitted: Option<SlidingWideSum> = None;
    let mut recovery_bytes = 0u128;
    let scale = volas_numeric::algebra::fit(n.saturating_mul(2));
    for (i, ratio) in (n..).zip(ratios) {
        let log = if ratio.is_infinite() {
            if ranges.is_none() {
                let ([ring], bytes) = admit_wide_rings::<1>(width, workspace, live + recovery_bytes, "choppiness recovery")?;
                recovery_bytes += bytes;
                ranges = Some(ring);
            }
            let ranges = ranges.as_mut().expect("admitted chop ranges");
            ranges.try_step(i, |j| Wide::of(tr[j])).map_err(memory)?;
            let plain = ranges.total();
            let total = if plain.is_finite() || plain.value().is_nan() {
                plain
            } else {
                if fitted.is_none() {
                    let ([ring], bytes) = admit_wide_rings::<1>(width, workspace, live + recovery_bytes, "choppiness recovery")?;
                    recovery_bytes += bytes;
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
    use volas_core::{MemoryBudget, VolasError};
    use volas_core::materialization::MaterializationPlan;

    #[test]
    fn chop_with_workspace_admits_sum_output() {
        let high = [12.0; 16];
        let low = [10.0; 16];
        let close = [11.0; 16];
        let mut budget = MemoryBudget::with_cap(Some(64));
        let mut plan = MaterializationPlan::new("chop test", high.len());
        let scratch = plan.push_workspace(0, 64);
        let mut scope = budget.scope();
        let (_admitted, workspace) = plan
            .admit_with_conditional_workspace(&mut scope, scratch)
            .expect("tiny workspace admits");
        let err = chop_with_workspace(
            &high, &low, &close, 4, 0, Some(InputFact::WithinBand), Some(&workspace),
        )
        .expect_err("ratios output buffer must fail admission under a 64-byte workspace");
        assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err:?}");
    }
}
