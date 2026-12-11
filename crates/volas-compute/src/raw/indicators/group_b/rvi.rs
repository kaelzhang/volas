//! Relative Vigor Index and its signal, with batch continuation states.

use super::resume;
use crate::guard::Slide;
use crate::raw::kernels::SMA_STATE;
use volas_numeric::algebra::{ratio_needs_recovery, WEIGHTED_FLOOR};
use volas_numeric::quotient::QuotientSum;
use volas_numeric::wide::{Wide, WideSum};

/// Relative Vigor Index = `SMAₙ(swma4(C − O)) / SMAₙ(swma4(H − L))`.
/// Source: Fidelity / MetaTrader — Relative Vigor Index.
#[cfg(test)]
pub fn relative_vigor(
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    n: usize,
    origin: usize,
) -> Vec<f64> {
    relative_vigor_pass(open, high, low, close, n, origin, &mut ())
}

/// Batch computation with terminal-state publication.
pub fn relative_vigor_pass<S: crate::pass::StateSink>(
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    n: usize,
    origin: usize,
    states: &mut S,
) -> Vec<f64> {
    relative_vigor_pass_with(open, high, low, close, n, origin, false, states)
}

/// Batch pass whose original prices are inside the magnitude band when `bounded` is true.
#[allow(clippy::too_many_arguments)]
pub fn relative_vigor_pass_with<S: crate::pass::StateSink>(
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    n: usize,
    origin: usize,
    bounded: bool,
    states: &mut S,
) -> Vec<f64> {
    relative_vigor_batch(
        [open, high, low, close],
        n,
        origin,
        Some(bounded),
        false,
        states,
    )
}

/// Materialize an RVI line and its continuation states with the caller's range proof.
pub fn relative_vigor_batch<S: crate::pass::StateSink>(
    prices @ [open, high, low, close]: [&[f64]; 4],
    n: usize,
    origin: usize,
    band: Option<bool>,
    signal: bool,
    states: &mut S,
) -> Vec<f64> {
    if !crate::missing::same_len(&prices) {
        return Vec::new();
    }
    let rows = close.len();
    let Some(slide) = Slide::<1>::for_unshifted::<S>(origin, rows).filter(|_| n > 0) else {
        return states.output(rows, f64::NAN).unwrap_or_default();
    };
    let mut previous = [0.0; 2 * SMA_STATE + 3];
    let mut next = [0.0; 2 * SMA_STATE + 3];
    for leg in previous[..2 * SMA_STATE].chunks_exact_mut(SMA_STATE) {
        slide.write_state(leg);
    }
    let words = resume::rvi_state_len(signal);
    crate::raw::working_set::row_pass(
        rows,
        states,
        &mut previous[..words],
        &mut next[..words],
        0,
        |row, prev, next| {
            if band == Some(true) {
                resume::relative_vigor_row::<true>(
                    open, high, low, close, n, signal, row, prev, next,
                )
            } else {
                resume::relative_vigor_row::<false>(
                    open, high, low, close, n, signal, row, prev, next,
                )
            }
        },
    )
}

#[inline]
pub(super) fn rvi_ratio([num, den]: [f64; 2], prices: [&[f64]; 4], n: usize, row: usize) -> f64 {
    if n == 0 || row < n.saturating_add(2) {
        return f64::NAN;
    }
    rvi_project_ratio([num, den], || {
        rvi_wide_parts_with(|i| prices.map(|values| values[i]), n, row)
    })
}

#[inline(always)]
fn rvi_project_ratio(
    [num, den]: [f64; 2],
    recover: impl FnOnce() -> Option<(WideSum, WideSum)>,
) -> f64 {
    let ratio = num / den;
    if !num.is_finite()
        || !den.is_finite()
        || num.abs() <= WEIGHTED_FLOOR
        || den.abs() <= WEIGHTED_FLOOR
        || ratio_needs_recovery(ratio, num, den)
    {
        recover().map_or(ratio, |(num, den)| QuotientSum::ratio_of_sums(num, den))
    } else {
        ratio
    }
}

#[cold]
fn rvi_wide_parts_with(
    bar: impl Fn(usize) -> [f64; 4],
    n: usize,
    row: usize,
) -> Option<(WideSum, WideSum)> {
    let (mut num, mut den) = (WideSum::default(), WideSum::default());
    for i in row + 1 - n..=row {
        for (lag, weight) in [1.0, 2.0, 2.0, 1.0].into_iter().enumerate() {
            let prices @ [open, high, low, close] = bar(i - lag);
            if prices.iter().any(|price| !price.is_finite()) {
                return None;
            }
            num.add(Wide::difference(close, open) * Wide::of(weight));
            den.add(Wide::difference(high, low) * Wide::of(weight));
        }
    }
    Some((num, den))
}

#[cold]
#[inline(never)]
pub(super) fn rvi_signal_wide(rows: [f64; 4], prices: [&[f64]; 4], n: usize, row: usize) -> f64 {
    rvi_signal_wide_with(rows, n, row, |i| prices.map(|values| values[i]))
}

#[cold]
fn rvi_signal_wide_with(
    rows: [f64; 4],
    n: usize,
    row: usize,
    bar: impl Fn(usize) -> [f64; 4],
) -> f64 {
    if rows.iter().all(|v| v.is_finite()) {
        return resume::swma4_wide(rows);
    }
    let spill = crate::admission::admit_wide_spill(n, None, 0, "rvi quotient recovery")
        .expect("rvi quotient recovery budget");
    let mut sum = QuotientSum::default();
    for (lag, (value, weight)) in rows.into_iter().zip([1.0, 2.0, 2.0, 1.0]).enumerate() {
        let weight = Wide::of(weight);
        if value.is_finite() {
            sum.add_product(Wide::of(value), weight);
        } else if let Some((num, den)) = rvi_wide_parts_with(&bar, n, row - lag) {
            sum.try_add_weighted_sum_ratio_in(num, den, weight, &spill)
                .expect("rvi quotient recovery within budget");
        } else {
            return resume::swma4_wide(rows);
        }
    }
    sum.divided_by(Wide::of(6.0), Some(&spill))
        .expect("rvi quotient recovery within budget")
}

volas_numeric::fma_dispatch! {
/// Read the line or its signal from a complete, oldest-first bar window.
#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
pub(crate) fn rvi_borrowed(n: usize, signal: bool, bar: impl Fn(usize) -> [f64; 4]) -> f64 {
    use volas_numeric::exact::Csum;

    let line = |row| {
        let differences = |index| {
            let [open, high, low, close] = bar(index);
            [close - open, high - low]
        };
        let terms = |i| [
            resume::swma4_at(|j| differences(j)[0], i),
            resume::swma4_at(|j| differences(j)[1], i),
        ];
        let span = row + 1 - n..=row;
        let sums = Csum::of_rows(span.clone().map(terms));
        // Match the rolling SMA legs, including windows whose exact sums
        // need more words than a Csum or whose sums overflow before division.
        let means = std::array::from_fn(|leg| {
            volas_numeric::algebra::mean(&sums[leg], n as f64, || span.clone().map(|i| (1.0, terms(i)[leg])))
        });
        rvi_project_ratio(means, || rvi_wide_parts_with(&bar, n, row))
    };
    let row = n + 2 + 3 * usize::from(signal);
    if !signal { return line(row); }
    let rows = resume::swma4_rows(line, row);
    let value = resume::swma4_at(|i| rows[row - i], row);
    if value.is_finite() { value } else { rvi_signal_wide_with(rows, n, row, bar) }
}
}

/// RVI signal line = `swma4(RVI)`. Source: Fidelity / MetaTrader — Relative Vigor Index.
#[cfg(test)]
pub fn relative_vigor_signal(
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    n: usize,
    origin: usize,
) -> Vec<f64> {
    relative_vigor_signal_pass(open, high, low, close, n, origin, &mut ())
}

/// Batch computation with terminal-state publication.
pub fn relative_vigor_signal_pass<S: crate::pass::StateSink>(
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    n: usize,
    origin: usize,
    states: &mut S,
) -> Vec<f64> {
    relative_vigor_signal_pass_with(open, high, low, close, n, origin, false, states)
}

/// Batch pass with its original prices known bounded when `bounded` is true.
#[allow(clippy::too_many_arguments)]
pub fn relative_vigor_signal_pass_with<S: crate::pass::StateSink>(
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    n: usize,
    origin: usize,
    bounded: bool,
    states: &mut S,
) -> Vec<f64> {
    relative_vigor_batch(
        [open, high, low, close],
        n,
        origin,
        Some(bounded),
        true,
        states,
    )
}
