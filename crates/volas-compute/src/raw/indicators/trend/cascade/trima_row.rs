use super::{Csum, TrimaNumerator, kernels, trima_delayed, trima_windows};
use crate::guard::Slide;

/// Three SMA slides followed by the exact triangular projection.
pub(in crate::raw::indicators::trend) const TRIMA_STATE_WORDS: usize = 3 * kernels::SMA_STATE + TrimaNumerator::WORDS;

pub(in crate::raw::indicators::trend) fn trima_write_initial(origin: usize, state: &mut [f64]) {
    let (slides, numerator) = state.split_at_mut(3 * kernels::SMA_STATE);
    for slide in slides.chunks_exact_mut(kernels::SMA_STATE) {
        Slide::<1>::at(origin).write_state(slide);
    }
    numerator.fill(0.0);
}

pub(in crate::raw::indicators::trend) fn trima_admits(period: usize, state: &[f64]) -> bool {
    use crate::guard::Order;
    let (a, b) = trima_windows(period);
    let (slides, numerator) = state.split_at(3 * kernels::SMA_STATE);
    slides.chunks_exact(kernels::SMA_STATE).zip([a, b, a])
        .all(|(words, p)| Slide::<1>::from_state_for(Order::AddDrop, p, words).is_some())
        && TrimaNumerator::read(numerator, period).is_some()
}

pub(super) fn trima_can_restore_difference(slides: &[f64]) -> bool {
    const S: usize = kernels::SMA_STATE;
    [&slides[..Csum::STATE], &slides[2 * S..2 * S + Csum::STATE]]
        .into_iter().all(|words| {
            let sum = Csum::from_state(words).expect("two sum words");
            sum.is_exact() && sum.is_finite()
        })
}

volas_numeric::fma_dispatch! {
/// One row of [`super::trima`] over the series `term` at `row` — `sma(sma(term, a), b)`, which
/// the fused pass is bit-identical to — from `state` into `next`.
///
/// The outer SMA adds the inner mean of `row` and drops that of `row − b`. Both come
/// from slides of the series: the inner one, and the same slide over the series delayed
/// by `b − 1` rows ([`trima_delayed`]), which as of the row before holds the window of
/// `row − b`. An inner mean is a function of its window's rows alone (an exact sum,
/// [`volas_numeric::exact`]), so that slide gives the very value the inner slide gave `b` rows
/// before: three slides carry the state, whatever the period, a row costs `O(1)`, and
/// no row older than the one an SMA over the whole period drops is read. The
/// unrounded numerator moves using the same boundary rows. Only
/// re-summing an outer window (its exact sum went inexact) reads the window's other
/// inner means, each from its rows.
pub(crate) fn trima_row(
    period: usize,
    row: usize,
    term: &impl Fn(usize) -> f64,
    state: &[f64],
    next: &mut [f64],
    budget: &volas_numeric::SpillBudget,
) -> Result<Option<f64>, volas_numeric::SpillExhausted> {
    const S: usize = kernels::SMA_STATE;
    if period <= 1 || state.len() != TRIMA_STATE_WORDS || next.len() != state.len() {
        return Ok(None);
    }
    let (a, b) = trima_windows(period);
    let (slides, projection) = state.split_at(3 * S);
    if row >= period {
        if let [ih, il, 0.0, pos, oh, ol, 0.0, out_pos, lh, ll, 0.0, lag_pos] = *slides {
            if pos == out_pos && pos == lag_pos && pos >= 0.0
                && pos < crate::guard::EXACT_POS_LIMIT as f64 && pos.trunc() == pos
            {
                if let Some(numerator) = TrimaNumerator::clean_words(period, projection) {
                    let lag_at = row - (b - 1);
                    let [incoming, inner_drop, lag_drop] = [term(row), term(row - a), term(row - period)];
                    let lag_enter = if a == b { term(lag_at) } else { inner_drop };
                    if let Some(result) = trima_clean(
                        a, b, [ih, il, oh, ol, lh, ll], [incoming, inner_drop, lag_enter, lag_drop], numerator,
                    ) {
                        let pos = pos + 1.0;
                        let [ih, il, oh, ol, lh, ll] = result.slides;
                        let (next_slides, next_projection) = next.split_at_mut(3 * S);
                        next_slides.copy_from_slice(&[ih, il, 0.0, pos, oh, ol, 0.0, pos, lh, ll, 0.0, pos]);
                        TrimaNumerator::write_narrow_words(next_projection, period, result.numerator);
                        return Ok(Some(result.value));
                    }
                    let cached = |j| {
                        if j == row { incoming }
                        else if j == row - a { inner_drop }
                        else if j == lag_at { lag_enter }
                        else if j == row - period { lag_drop }
                        else { term(j) }
                    };
                    return trima_row_checked(period, row, &cached, state, next, budget);
                }
            }
        }
    }
    trima_row_checked(period, row, term, state, next, budget)
}
}

struct CleanRow {
    value: f64,
    slides: [f64; 6],
    numerator: [f64; 2],
}

#[inline(always)]
fn trima_clean(
    a: usize, b: usize, words: [f64; 6], taps: [f64; 4], numerator: [f64; 2],
) -> Option<CleanRow> {
    use volas_numeric::ieee::mean_of_words;
    let [ih, il, oh, ol, lh, ll] = words;
    let [incoming, inner_drop, lag_enter, lag_drop] = taps;
    let [nh, nl] = numerator;
    let mut inner = Csum::from_parts(ih, il, true);
    let old_lag = Csum::from_parts(lh, ll, true);
    let mut lag = old_lag;
    let mut numerator = Csum::from_parts(nh, nl, true);
    inner.add(incoming);
    inner.sub(inner_drop);
    // N advances by the new inner sum minus the lagging sum from the
    // previous row. Both sums are also needed for the outer SMA.
    numerator.add_sum(&inner);
    numerator.sub_sum(&old_lag);
    lag.add(lag_enter);
    lag.sub(lag_drop);
    if !inner.is_exact() || !lag.is_exact() || !numerator.is_exact()
        || !inner.is_finite() || !lag.is_finite() || !numerator.is_finite()
    {
        return None;
    }
    let [ih, il] = inner.state();
    let [lh, ll] = lag.state();
    let numerator = numerator.state();
    let af = a as f64;
    let new_mean = mean_of_words((ih, il), af);
    let old_mean = old_lag.mean(af);
    let mut outer = Csum::from_parts(oh, ol, true);
    outer.add(new_mean);
    outer.sub(old_mean);
    if !outer.is_exact() { return None; }
    let [oh, ol] = outer.state();
    let value = mean_of_words((oh, ol), b as f64);
    if !value.is_finite() { return None; }
    let [nh, nl] = numerator;
    let value = if value.abs() <= f64::MIN_POSITIVE {
        TrimaNumerator::correct_narrow(Csum::from_parts(nh, nl, true), value, a, b)
    } else {
        value
    };
    Some(CleanRow { value, slides: [ih, il, oh, ol, lh, ll], numerator })
}

volas_numeric::fma_dispatch! {
#[cold]
#[inline(never)]
fn trima_row_checked(
    period: usize, row: usize, term: &dyn Fn(usize) -> f64, state: &[f64], next: &mut [f64],
    budget: &volas_numeric::SpillBudget,
) -> Result<Option<f64>, volas_numeric::SpillExhausted> {
    use crate::guard::{Order, Window};
    const S: usize = kernels::SMA_STATE;
    let (a, b) = trima_windows(period);
    let (slides, projection) = state.split_at(3 * S);
    let (s_in, rest) = slides.split_at(S);
    let (s_out, s_lag) = rest.split_at(S);
    let mut staged = [0.0; 3 * S];
    let (n_in, nrest) = staged.split_at_mut(S);
    let (n_out, n_lag) = nrest.split_at_mut(S);
    // The ordinary slides and the exact numerator share most of their taps.
    let offsets = [0, a, a - 1, b - 1, period];
    let cache = offsets.map(|_| std::cell::Cell::new(None));
    let term = &|j| {
        if let Some(slot) = offsets.iter().position(|&offset| row - j == offset) {
            if let Some(value) = cache[slot].get() { return value; }
            let value = term(j);
            cache[slot].set(Some(value));
            value
        } else {
            term(j)
        }
    };
    let Some(inner) = kernels::sma_step(a, row, term, s_in, n_in, budget)? else { return Ok(None); };
    // the window of `row − b` as of the row before; then one row on. The step admits the
    // slide first: a count of missing rows its window holds — the delayed series' first
    // `b − 1` rows until the window of `row − b` is full — is checked against those rows
    // ([`Slide::counting`]) before a clean window is read by its start.
    let Some(ahead) = Slide::<1>::from_state(s_lag) else { return Ok(None); };
    if kernels::sma_step(a, row, |j| trima_delayed(j, b - 1, term), s_lag, n_lag, budget)?.is_none() {
        return Ok(None);
    }
    let leaving = if row >= period { trima_window_mean(ahead, a, row - b, term, budget)? } else { f64::NAN };
    let exhausted = std::cell::Cell::new(false);
    let means = |j: usize| {
        if j == row {
            inner
        } else if j + b == row {
            leaving
        } else {
            match trima_inner_mean(a, j, term, budget) {
                Ok(v) => v,
                Err(_) => {
                    exhausted.set(true);
                    f64::NAN
                }
            }
        }
    };
    let finite = |j: usize| means(j).is_finite();
    let Some(mut slide) = Slide::<1>::from_state(s_out).and_then(|s| s.counting(Order::AddDrop, b, row, finite)) else {
        return if exhausted.get() { Err(volas_numeric::SpillExhausted) } else { Ok(None) };
    };
    let value = match slide.row(Order::AddDrop, b, row, |j| { let x = means(j); ([x], x.is_finite()) }, Some(budget))? {
        Window::Partial => f64::NAN,
        Window::Bad => crate::guard::own_sums(row + 1 - b..=row, |j| [means(j)])[0] / b as f64,
        Window::Sums([sum]) => kernels::mean_from_sum(&sum, b, || (row + 1 - b..=row).map(means), budget)?,
    };
    if exhausted.get() {
        return Err(volas_numeric::SpillExhausted);
    }
    slide.write_state(n_out);
    let (next_slides, next_projection) = next.split_at_mut(3 * S);
    let Some(mut numerator) = TrimaNumerator::read(projection, period) else { return Ok(None); };
    if TrimaNumerator::is_compact(projection) {
        let Some(inner) = Csum::from_state(&s_in[..Csum::STATE]) else { return Ok(None); };
        let Some(lag) = Csum::from_state(&s_lag[..Csum::STATE]) else { return Ok(None); };
        let leaving = row.checked_sub(a).map(term).filter(|x| x.is_finite()).unwrap_or(0.0);
        if numerator.restore_difference(inner, lag, leaving).is_none() { return Ok(None); }
    }
    if numerator.advance(period, row, term).is_none() { return Ok(None); }
    next_slides.copy_from_slice(&staged);
    numerator.write(next_projection, trima_can_restore_difference(&staged));
    Ok(Some(numerator.correct(value, a, b)))
}
}

/// The inner mean of the window ending at row `j` read from a slide over it: missing for a
/// window holding a missing row, else the mean of its exact sum (re-summed by the slide if
/// carried inexact; see [`trima_row`]).
#[inline(always)]
fn trima_window_mean(
    slide: Slide<1>, a: usize, j: usize, term: &impl Fn(usize) -> f64, budget: &volas_numeric::SpillBudget,
) -> Result<f64, volas_numeric::SpillExhausted> {
    let rows = j + 1 - a..=j;
    match slide.window(rows.clone(), |k| [term(k)], Some(budget))? {
        Some([sum]) => kernels::mean_from_sum(&sum, a, || rows.map(term), budget),
        None => Ok(crate::guard::own_sums(rows, |k| [term(k)])[0] / a as f64),
    }
}

/// The inner mean the inner slide gives at row `j` (see [`trima_row`]): missing before a
/// full window or for a window holding a missing row, else the mean of its exact sum.
#[cold]
#[inline(never)]
fn trima_inner_mean(
    a: usize, j: usize, term: &impl Fn(usize) -> f64, budget: &volas_numeric::SpillBudget,
) -> Result<f64, volas_numeric::SpillExhausted> {
    if j + 1 < a || (j + 1 - a..=j).any(|k| crate::missing::is_nan(term(k))) {
        return Ok(f64::NAN);
    }
    let sum = Csum::try_of((j + 1 - a..=j).map(term), Some(budget))?;
    kernels::mean_from_sum(&sum, a, || (j + 1 - a..=j).map(term), budget)
}
