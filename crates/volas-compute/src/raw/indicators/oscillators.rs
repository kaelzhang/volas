use crate::missing;
use crate::raw::kernels::{self};
use volas_numeric::algebra::fit;
use volas_numeric::exact::{Accumulator, Csum};

// ---------------------------------------------------------------------------
// Overbought / oversold
// ---------------------------------------------------------------------------

/// Fallible workspace-admitted version of [`rsv`].
pub(crate) fn rsv_with_workspace(
    high: &[f64], low: &[f64], close: &[f64], period: usize,
    workspace: &volas_core::materialization::AdmittedWorkspace,
) -> volas_core::Result<Vec<f64>> {
    let Some(n) = crate::missing::same_len(&[high, low, close]).then_some(close.len()) else {
        return Ok(Vec::new());
    };
    let start = period.saturating_sub(1);
    if start >= n {
        return crate::pass::alloc_filled(workspace, n, f64::NAN, 0);
    }
    let llv = kernels::rolling_min_in(low, period, workspace)?;
    let llv_live = llv.capacity() as u128 * size_of::<f64>() as u128;
    let hhv = kernels::rolling_max_in(high, period, &workspace.with_resident(llv_live))?;
    let both_live = llv_live + hhv.capacity() as u128 * size_of::<f64>() as u128;
    let mut out = workspace.alloc_vec(n, both_live)?;
    out.resize(start, f64::NAN);
    let mut recover = false;
    for ((&c, &hh), &ll) in close[start..].iter().zip(&hhv[start..n]).zip(&llv[start..n]) {
        let (delta, width) = (c - ll, hh - ll);
        let value = if width != 0.0 { delta / width * 100.0 } else { 0.0 };
        let normal = delta.is_finite()
            && width.is_finite()
            && value.is_finite()
            && (value == 0.0 || value.abs() >= f64::MIN_POSITIVE);
        recover |= !normal;
        out.push(if normal { value } else { f64::NAN });
    }
    if recover {
        for (i, slot) in out[start..].iter_mut().enumerate() {
            if slot.is_nan() {
                let row = start + i;
                *slot = rsv_value(close[row], hhv[row], llv[row]);
            }
        }
    }
    Ok(out)
}

/// The raw stochastic value of `close` in a window whose highest high is `hh` and
/// lowest low `ll`: `100·(close − ll)/(hh − ll)`, `0` for a flat range (`hh − ll == 0`,
/// exactly, as TA-Lib's STOCHF tests it — an absolute threshold would zero the real
/// ranges of a tiny-priced series). The one
/// owner of the RSV formula — [`rsv`] and KDJ both evaluate it. Missing when any of the
/// three is (the per-row term rule, [`missing::term`]): a missing range would otherwise
/// fall to the flat-range `0`.
#[inline]
pub(crate) fn rsv_value(close: f64, hh: f64, ll: f64) -> f64 {
    let (delta, width) = (close - ll, hh - ll);
    // Two finite differences prove all three prices were present.
    if delta.is_finite() & width.is_finite() { rsv_ratio(delta, width) }
    else { rsv_wide([close, hh, ll], delta, width) }
}

#[inline(always)]
fn rsv_ratio(delta: f64, width: f64) -> f64 {
    if width != 0.0 { volas_numeric::algebra::ratio_product(delta, width, 100.0) } else { 0.0 }
}

#[cold]
#[inline(never)]
fn rsv_wide(reads: [f64; 3], delta: f64, width: f64) -> f64 {
    missing::term(&reads, volas_numeric::algebra::read_span(reads, delta, width, rsv_ratio))
}

#[inline(always)]
pub(crate) fn cmo_change(&[prior, current]: &[f64; 2]) -> f64 {
    // Period one has at most one nonzero Wilder side. When both prices are
    // finite, their ordering determines the result even if their difference
    // would overflow; any non-finite input yields NaN by IEEE arithmetic.
    if !prior.is_finite() || !current.is_finite() {
        return f64::NAN;
    }
    if current > prior { 100.0 } else if current < prior { -100.0 } else { 0.0 }
}

mod gain_loss;
pub(crate) use gain_loss::{GainLoss, RSI_STATE};

/// `-num / den`, `NaN` for a window whose prices sum to zero.
#[inline]
fn cog_value(num: f64, den: f64) -> f64 {
    if den != 0.0 {
        -num / den
    } else {
        f64::NAN
    }
}

#[cold]
#[inline(never)]
fn cog_sums_newest_first(
    prices: impl Iterator<Item = f64> + Clone,
    budget: &volas_numeric::SpillBudget,
) -> std::result::Result<[Csum; 2], volas_numeric::SpillExhausted> {
    let fast: [Csum; 2] = cog_seed(prices.clone());
    if fast.iter().all(Csum::is_exact) {
        return Ok(fast);
    }
    let mut num = volas_numeric::exact::ExactExpansion::with_budget(Some(budget));
    let mut den = volas_numeric::exact::ExactExpansion::with_budget(Some(budget));
    for (age, price) in prices.enumerate() {
        num.try_add_product((age + 1) as f64, price)?;
        den.try_add(price)?;
    }
    let settle = |c: Csum, ex: &volas_numeric::exact::ExactExpansion<'_>| {
        if c.is_exact() {
            Ok(c)
        } else {
            let (s, comp, exact) = ex.try_csum_words()?;
            Ok(Csum::from_parts(s, comp, exact))
        }
    };
    Ok([settle(fast[0], &num)?, settle(fast[1], &den)?])
}

#[cold]
pub(crate) fn cog_window(
    prices: impl Iterator<Item = f64> + Clone,
    period: usize,
    budget: &volas_numeric::SpillBudget,
    workspace: &volas_core::materialization::AdmittedWorkspace,
) -> volas_core::Result<f64> {
    let [num, den] = cog_sums_newest_first(prices.clone(), budget)
        .map_err(|_| crate::admission::spill_error(workspace, "center of gravity recovery"))?;
    let (n, d) = (num.value(), den.value());
    if n.is_finite() && d.is_finite() && (d != 0.0 || den.is_exact()) {
        Ok(cog_value(n, d))
    } else {
        cog_recover(prices, period, budget, workspace)
    }
}

/// Fit at most `period` prices of at most `period` units of weight each, then
/// round the two sums and divide in the same order as the ordinary path.
#[cold]
#[inline(never)]
fn cog_recover(
    prices: impl Iterator<Item = f64> + Clone,
    period: usize,
    budget: &volas_numeric::SpillBudget,
    workspace: &volas_core::materialization::AdmittedWorkspace,
) -> volas_core::Result<f64> {
    use volas_numeric::ieee::{shift, unbiased_exponent};
    use volas_numeric::wide::{try_wide_mean_in, Wide};

    let scale = fit(period) * fit(period);
    let inverse = 1.0 / scale;
    let memory = |_| crate::admission::spill_error(workspace, "center of gravity recovery");
    if prices.clone().all(|p| (p * scale) * inverse == p) {
        let [num, den] = cog_sums_newest_first(prices.map(|p| p * scale), budget).map_err(memory)?;
        return Ok(cog_value(num.value(), den.value()));
    }
    // An input lost on lowering can survive cancellation. Lower each product
    // at its own scale and keep both words until the wide sums are rounded.
    let den = try_wide_mean_in(prices.clone().map(Wide::of), 1, budget).map_err(memory)?;
    if den.is_zero() { return Ok(f64::NAN); }
    let num = try_wide_mean_in(prices.enumerate().flat_map(|(age, price)| {
        let power = unbiased_exponent(price).unwrap_or(0);
        let (hi, lo) = volas_numeric::ieee::two_prod((age + 1) as f64, shift(price, -power));
        [Wide::new(hi, i64::from(power)), Wide::new(lo, i64::from(power))]
    }), 1, budget).map_err(memory)?;
    Ok(-(num / den).value())
}

volas_numeric::fma_dispatch! {
/// [`cog_sums`] over an [`Accumulator`], of the prices `price(j)`.
fn cog_seed[A: Accumulator, P: Iterator<Item = f64>]::[A, P](prices: P) -> [A; 2] {
    let (mut num, mut den) = (A::default(), A::default());
    for (age, price) in prices.enumerate() {
        num.add_prod((1 + age) as f64, price);
        den.add(price);
    }
    [num, den]
}
}

/// Fallible workspace-admitted version of [`rci`].
pub(crate) fn rci_with_workspace(
    close: &[f64], period: usize,
    workspace: &volas_core::materialization::AdmittedWorkspace,
) -> volas_core::Result<Vec<f64>> {
    let n = close.len();
    let mut out = crate::pass::alloc_filled(workspace, n, f64::NAN, 0)?;
    if period < 2 || period > n {
        return Ok(out);
    }
    // time ranks 1..=period (ascending = chronological); their mean and variance
    // are constant across windows.
    let p = period as f64;
    let t_mean = (p + 1.0) / 2.0;
    let t_ss: f64 = (1..=period).map(|t| (t as f64 - t_mean).powi(2)).sum();
    let out_live = out.capacity() as u128 * size_of::<f64>() as u128;
    let mut idx: Vec<usize> = workspace.alloc_vec(period, out_live)?;
    let idx_live = out_live + idx.capacity() as u128 * size_of::<usize>() as u128;
    let mut prank: Vec<f64> = workspace.alloc_vec(period, idx_live)?;
    prank.resize(period, 0.0);
    for i in (period - 1)..n {
        let w = &close[i + 1 - period..=i];
        // A missing value makes the rank order undefined — disqualify the window (NaN
        // out), matching the other window indicators; never let the sort fallback turn
        // a NaN window into a confident signal.
        if missing::any_nan(w) {
            continue;
        }
        // average ranks of the window values (ascending)
        idx.clear();
        idx.extend(0..period);
        idx.sort_by(|&a, &b| w[a].partial_cmp(&w[b]).unwrap_or(std::cmp::Ordering::Equal));
        let mut k = 0;
        while k < period {
            let mut j = k + 1;
            while j < period && w[idx[j]] == w[idx[k]] {
                j += 1;
            }
            // ranks k+1..=j share the average rank (1-based)
            let avg = ((k + 1 + j) as f64) / 2.0;
            for &pos in &idx[k..j] {
                prank[pos] = avg;
            }
            k = j;
        }
        // Pearson(prank, time-rank). prank mean == t_mean (both are 1..=period).
        let mut cov = 0.0;
        let mut p_ss = 0.0;
        for (t, &pr) in prank.iter().enumerate() {
            let dp = pr - t_mean;
            let dt = (t + 1) as f64 - t_mean;
            cov += dp * dt;
            p_ss += dp * dp;
        }
        let denom = (p_ss * t_ss).sqrt();
        out[i] = if denom > 0.0 { cov / denom * 100.0 } else { f64::NAN };
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use crate::raw::indicators::test_support::*;

    #[test]
    fn pivot_compares_infinity_with_finite_prices() {
        let hi = values(crate::indicators::pivot(&col(&[1.0, f64::INFINITY, 2.0]), 1, 1, true, 0, prop_options(), &mut budget()).unwrap());
        let lo = values(crate::indicators::pivot(&col(&[1.0, f64::NEG_INFINITY, 2.0]), 1, 1, false, 0, prop_options(), &mut budget()).unwrap());
        assert_eq!(hi[2], f64::INFINITY);
        assert_eq!(lo[2], f64::NEG_INFINITY);
    }

    #[test]
    fn rci_nan_in_window_disqualifies() {
        let out = values(crate::indicators::rci(&col(&[1.0, f64::NAN, 3.0, 4.0, 5.0]), 3, 0, prop_options(), &mut budget()).unwrap());
        assert!(out[2].is_nan(), "window [1, NaN, 3] must be NaN, got {}", out[2]);
        assert!(out[3].is_nan(), "window [NaN, 3, 4] must be NaN, got {}", out[3]);
        assert!(out[4].is_finite(), "window [3, 4, 5] is clean -> finite, got {}", out[4]);
    }

    #[test]
    fn stochrsi_resume_is_bit_identical_to_full() {
        use crate::raw::codec_test_support::{capture_words, resume_batch, resume_one};
        use crate::raw::indicators::MaStage;
        use crate::IndicatorKernel;
        let close = series(200);
        let (rp, fk, fd) = (14usize, 14usize, 3usize);
        let cc = col(&close);
        let k_full = values(crate::indicators::stochrsi_fastk(&cc, rp, fk, obs_options(), &mut budget()).unwrap());
        let d_full = values(crate::indicators::stochrsi_d_sma(&cc, rp, fk, fd, 0, obs_options(), &mut budget()).unwrap());
        let k_kernel = IndicatorKernel::Stochastic { period: fk, stages: [None, None], rsi_period: Some(rp) };
        let d_kernel = IndicatorKernel::Stochastic { period: fk, stages: [Some(MaStage::new(fd, 0).unwrap()), None], rsi_period: Some(rp) };
        let d_default = values(crate::indicators::stochrsi_d_default_sma(&cc, 0, obs_options(), &mut budget()).unwrap().unwrap());
        let d_def_kernel = IndicatorKernel::Stochastic { period: 5, stages: [Some(MaStage::new(3, 0).unwrap()), None], rsi_period: Some(14) };

        for &from in &[60usize, 70, 120, 199] {
            let head = &close[..from];
            let st = capture_words(k_kernel.clone(), &[head], 0).unwrap();
            let (tail, _) = resume_batch(k_kernel.clone(), &[&close], 0, from, &st).unwrap();
            assert_bits(&tail, &k_full[from..], "stochrsi.k");

            let st = capture_words(d_kernel.clone(), &[head], 0).unwrap();
            let (tail, _) = resume_batch(d_kernel.clone(), &[&close], 0, from, &st).unwrap();
            assert_bits(&tail, &d_full[from..], "stochrsi.d");
            let mut st = st;
            for row in from..close.len() {
                let (one, next) = resume_one(d_kernel.clone(), &[&close], 0, row, &st).unwrap();
                assert_bits(&[one], &d_full[row..=row], "stochrsi.d chained");
                st = next;
            }
            let st = capture_words(d_def_kernel.clone(), &[head], 0).unwrap();
            let (tail, _) = resume_batch(d_def_kernel.clone(), &[&close], 0, from, &st).unwrap();
            assert_bits(&tail, &d_default[from..], "stochrsi.d default");
        }
    }

    #[test]
    fn stochrsi_guards_decline() {
        use crate::raw::codec_test_support::{capture_words, capture_words_with, resume_batch, resume_batch_with};
        use crate::IndicatorKernel;
        use volas_core::NanPolicy;
        use crate::IndicatorOptions;
        let (rp, fk, fd) = (14usize, 14usize, 3usize);
        let _ = fd;
        let k_kernel = IndicatorKernel::Stochastic { period: fk, stages: [None, None], rsi_period: Some(rp) };

        let close = series(200);
        let st = capture_words(k_kernel.clone(), &[&close[..120]], 0).unwrap();
        assert!(resume_batch(k_kernel.clone(), &[&close], 0, 120, &[0.0]).is_err());
        assert!(resume_batch(k_kernel.clone(), &[&close], 0, 0, &st).is_err());

        let prop = IndicatorOptions { nan_policy: NanPolicy::Propagate, ..IndicatorOptions::default() };
        let mut nanclose = series(200);
        nanclose[150] = f64::NAN;
        let st = capture_words_with(k_kernel.clone(), prop, &[&nanclose[..140]], 0).unwrap();
        let (tail, _) = resume_batch_with(k_kernel, prop, &[&nanclose], 0, 140, &st).unwrap();
        let full = values(crate::indicators::stochrsi_fastk(&col(&nanclose), rp, fk, prop, &mut budget()).unwrap());
        assert!(tail.iter().zip(&full[140..]).all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())));
        assert!(tail[10..].iter().all(|v| v.is_nan()));
    }

    #[test]
    fn rsi_cmo_resume_and_flat_window_arms() {
        use crate::column_kernel::gain_loss::GainLossCodec;
        use crate::raw::codec_test_support::{capture_words, resume_batch};
        use crate::IndicatorKernel;
        let close = series(120);
        let p = 14usize;
        let cc = col(&close);
        let rsi_full = values(crate::indicators::rsi(&cc, p, obs_options(), &mut budget()).unwrap());
        let cmo_full = values(crate::indicators::cmo(&cc, p, obs_options(), &mut budget()).unwrap());
        let rsi_k = IndicatorKernel::GainLoss(GainLossCodec::rsi(p));
        let cmo_k = IndicatorKernel::GainLoss(GainLossCodec::cmo(p));
        for &from in &[p + 1, 30, 60, 119] {
            let st = capture_words(rsi_k.clone(), &[&close[..from]], 0).unwrap();
            let (tail, _) = resume_batch(rsi_k.clone(), &[&close], 0, from, &st).unwrap();
            assert_bits(&tail, &rsi_full[from..], "rsi");

            let st = capture_words(cmo_k.clone(), &[&close[..from]], 0).unwrap();
            let (tail, _) = resume_batch(cmo_k.clone(), &[&close], 0, from, &st).unwrap();
            assert_bits(&tail, &cmo_full[from..], "cmo");
        }

        let st = capture_words(rsi_k.clone(), &[&close], 0).unwrap();
        assert!(resume_batch(rsi_k.clone(), &[&close], 0, 0, &st).is_err());
        let st = capture_words(cmo_k.clone(), &[&close], 0).unwrap();
        assert!(resume_batch(cmo_k.clone(), &[&close], 0, 0, &st).is_err());

        let up: Vec<f64> = (0..40).map(|i| i as f64).collect();
        let st = capture_words(rsi_k.clone(), &[&up[..20]], 0).unwrap();
        let (tail, _) = resume_batch(rsi_k, &[&up], 0, 20, &st).unwrap();
        assert!(tail.iter().all(|&x| x == 100.0), "rsi flat-loss -> 100");

        let flat = vec![7.0; 40];
        let st = capture_words(cmo_k.clone(), &[&flat[..20]], 0).unwrap();
        let (tail, _) = resume_batch(cmo_k, &[&flat], 0, 20, &st).unwrap();
        assert!(tail.iter().all(|&x| x == 0.0), "cmo flat-window -> 0");
    }
}
