//! Hull Moving Average (TradingView `ta.hma`): `WMA(2·WMA(close, n/2) − WMA(close, n), round(√n))`.


#[cfg(test)]
use super::super::FiniteComposition;
#[cfg(test)]
use crate::missing;
/// The length of [`hma`]'s state.
#[cfg(test)]
pub fn hma_state_len(period: usize) -> usize {
    if period == 1 { return 0; }
    FiniteComposition::hma(period).map_or(0, |composition| composition.state_words())
}

/// Hull Moving Average (TradingView `ta.hma`): `WMA(2·WMA(close, n/2) −
/// WMA(close, n), round(√n))`, with `n/2` floored. Lower lag than a plain WMA.
/// Row 0 is at absolute position `origin`. Lookback `n + round(√n) − 2`.
#[cfg(test)]
pub fn hma(close: &[f64], period: usize, origin: usize) -> Vec<f64> {
    hma_pass(close, period, origin, &mut ())
}

/// Batch computation with terminal-state publication.
#[cfg(test)]
pub fn hma_pass<S: crate::pass::StateSink>(
    close: &[f64],
    period: usize,
    _origin: usize,
    states: &mut S,
) -> Vec<f64> {
    let rows = close.len();
    if period > rows { return states.output(rows, f64::NAN).unwrap_or_default(); }
    if period == 1 {
        let Some(mut values) = states.output(rows, f64::NAN) else { return Vec::new(); };
        for (row, (out, input)) in values.iter_mut().zip(close.chunks_exact(1)).enumerate() {
            *out = missing::term(input, input[0]);
            if S::CAPTURE { states.record_sized(row, rows, 0, |_| {}); }
        }
        return values;
    }
    let Some(composition) = FiniteComposition::hma(period) else {
        return states.output(rows, f64::NAN).unwrap_or_default();
    };
    composition.series(rows, |_, j| close.get(j).copied(), states)
}

/// The result buffer. The running state is fixed-size stack storage.
#[cfg(test)]
#[allow(dead_code)]
pub fn hma_workset(rows: usize, _period: usize, _capture: bool) -> crate::raw::KernelWorkset {
    crate::raw::KernelWorkset::values(rows)
}

/// [`hma`]'s state after the rows of `close` (row 0 at absolute position `origin`).
#[cfg(test)]
pub fn hma_state(close: &[f64], period: usize, _origin: usize) -> Option<Vec<f64>> {
    if period == 1 { return (!close.is_empty()).then(Vec::new); }
    if (period as f64).sqrt().round() as usize > close.len() { return None; }
    FiniteComposition::hma(period)?.capture(close.len(), |_, j| close.get(j).copied())
}

/// One row of [`hma`] at `row`, from `state` into `next`.
#[cfg(test)]
pub fn hma_step(
    close: &[f64],
    period: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if period == 1 && state.is_empty() && next.is_empty() {
        let value = *close.get(row)?;
        return Some(missing::term(&[value], value));
    }
    FiniteComposition::hma(period)?.slice_step(row, |_, j| close.get(j).copied(), state, next)
}

#[cfg(test)]
pub fn hma_state_admits(period: usize, state: &[f64]) -> bool {
    if period == 1 { return state.is_empty(); }
    FiniteComposition::hma(period).is_some_and(|composition| composition.admits(state))
}
