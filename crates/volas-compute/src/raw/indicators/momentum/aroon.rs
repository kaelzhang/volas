//! The Aroon lines: how recently the window saw its extreme.
//!
//! `100·(period − bars since the extreme) / period` over the `period + 1`-bar
//! window, the extreme being its latest highest high (up) or lowest low (down),
//! as TA-Lib's AROON tracker leaves it. On clean prices the extreme's position
//! is found without a branch on any price, so the cost is one flat pass whatever
//! the prices and the period are; short inputs, the narrowest windows and
//! inputs holding a missing bar take the tracker and the missing-window rule.
use volas_core::materialization::AdmittedWorkspace;
use crate::missing;

fn reserve_output(n: usize, workspace: Option<&AdmittedWorkspace>) -> volas_core::Result<Vec<f64>> {
    match workspace {
        Some(workspace) => workspace.alloc_vec(n, 0),
        None => volas_core::reserve_rows(n, "aroon indicator output"),
    }
}

/// Aroon Up with an admitted workspace.
pub(crate) fn aroon_up_in(high: &[f64], low: &[f64], period: usize, workspace: &AdmittedWorkspace) -> volas_core::Result<Vec<f64>> {
    if high.len() != low.len() { return Ok(Vec::new()); }
    aroon_line::<true>(high, period, false, Some(workspace))
}

/// Aroon Down with an admitted workspace.
pub(crate) fn aroon_down_in(high: &[f64], low: &[f64], period: usize, workspace: &AdmittedWorkspace) -> volas_core::Result<Vec<f64>> {
    if high.len() != low.len() { return Ok(Vec::new()); }
    aroon_line::<false>(low, period, false, Some(workspace))
}

/// Aroon Up (TA-Lib AROON, up output): NaN while the `period + 1`-bar window holds a
/// missing high. Lookback `period`.
#[cfg(test)]
pub fn aroon_up(high: &[f64], low: &[f64], period: usize) -> Vec<f64> {
    aroon_up_with(high, low, period, false)
}

/// Aroon over inputs whose missing-value fact is already known.
#[cfg(test)]
pub fn aroon_up_with(high: &[f64], low: &[f64], period: usize, complete: bool) -> Vec<f64> {
    if high.len() != low.len() { return Vec::new(); }
    aroon_line::<true>(high, period, complete, None).expect("aroon test allocation")
}

/// Aroon Down (TA-Lib AROON, down output): NaN while the `period + 1`-bar window holds
/// a missing low. Lookback `period`.
#[cfg(test)]
pub fn aroon_down(high: &[f64], low: &[f64], period: usize) -> Vec<f64> {
    aroon_down_with(high, low, period, false)
}

/// Aroon over inputs whose missing-value fact is already known.
#[cfg(test)]
pub fn aroon_down_with(high: &[f64], low: &[f64], period: usize, complete: bool) -> Vec<f64> {
    if high.len() != low.len() { return Vec::new(); }
    aroon_line::<false>(low, period, complete, None).expect("aroon test allocation")
}

/// Whether `candidate` takes over from `extreme`: the highest for `UP`, the lowest
/// otherwise. A tie takes over, so the extreme is always its latest bar.
#[inline(always)]
fn takes<const UP: bool>(candidate: f64, extreme: f64) -> bool {
    if UP { candidate >= extreme } else { candidate <= extreme }
}

/// Whether `candidate` is strictly beyond `extreme` (a scan running backwards
/// keeps the later bar of a tie this way).
#[inline(always)]
fn beats<const UP: bool>(candidate: f64, extreme: f64) -> bool {
    if UP { candidate > extreme } else { candidate < extreme }
}

/// The extreme of `extreme` and `candidate`.
#[inline(always)]
fn further<const UP: bool>(extreme: f64, candidate: f64) -> f64 {
    if UP { extreme.max(candidate) } else { extreme.min(candidate) }
}

/// Windows shorter than this take the tracker: a block of two or three bars is
/// all bookkeeping.
const NARROW: usize = 3;
// On a short input with a small window the tracker avoids the suffix allocation
// and block setup while bounding even a rescan at every row.
const SHORT_SERIES: usize = 128;
const SHORT_PERIOD: usize = 16;

fn aroon_line<const UP: bool>(
    series: &[f64], period: usize, complete: bool, workspace: Option<&AdmittedWorkspace>,
) -> volas_core::Result<Vec<f64>> {
    let n = series.len();
    let reserved = reserve_output(n, workspace)?;
    if period == 0 || period >= n {
        return Ok(crate::buf::OutBuf::from_reserved(reserved, n, n).finish());
    }
    if period >= NARROW
        && (n > SHORT_SERIES || period > SHORT_PERIOD)
        && (complete || !missing::any_nan(series))
    {
        return aroon_blocks::<UP>(series, period, reserved, workspace);
    }
    let mut out = aroon_tracker::<UP>(series, period, reserved);
    if !complete { missing::blank_windows(&mut out, series, period + 1); }
    Ok(out)
}

/// The line over clean prices. Cut the series into blocks of one window's length:
/// every window is then the end of one block followed by the start of the next,
/// so its extreme is the later of two running extremes — the previous block's
/// from the window's first bar to the block's end, and this block's up to today.
/// Both are selected, never branched on, and each bar is read twice.
fn aroon_blocks<const UP: bool>(
    series: &[f64], period: usize, mut out: Vec<f64>, workspace: Option<&AdmittedWorkspace>,
) -> volas_core::Result<Vec<f64>> {
    let width = period + 1;
    let factor = 100.0 / period as f64;
    let pf = period as f64;
    // What every clean price takes over from: the extreme of no bar at all.
    let never = if UP { f64::NEG_INFINITY } else { f64::INFINITY };
    out.resize(period, f64::NAN);
    let mut blocks = series.chunks(width);
    // `period < n`: the first block is a whole window, the only one inside it.
    let mut previous = blocks.next().unwrap_or_default();
    let (mut at, mut extreme) = (0usize, never);
    for (j, &value) in previous.iter().enumerate() {
        at = if takes::<UP>(value, extreme) { j } else { at };
        extreme = further::<UP>(extreme, value);
    }
    out.push(factor * (pf - (period - at) as f64));
    // `tail[j]`: the extreme of the previous block from its bar `j` to its end, with
    // its row. `tail[width]` is the empty rest of a block: no bar, beaten by any.
    let live = out.capacity() as u128 * size_of::<f64>() as u128;
    let mut tail = match workspace {
        Some(workspace) => workspace.alloc_vec(width + 1, live)?,
        None => volas_core::reserve_rows(width + 1, "aroon block suffix")?,
    };
    tail.resize(width + 1, (never, 0usize));
    let mut base = 0usize;
    for block in blocks {
        let (mut at, mut extreme) = (0usize, never);
        for (j, (slot, &value)) in tail[..width].iter_mut().zip(previous).enumerate().rev() {
            at = if beats::<UP>(value, extreme) { base + j } else { at };
            extreme = further::<UP>(extreme, value);
            *slot = (extreme, at);
        }
        base += width;
        let (mut at, mut extreme) = (0usize, never);
        out.extend(block.iter().zip(&tail[1..]).enumerate().map(|(j, (&value, &(before, before_at)))| {
            let today = base + j;
            at = if takes::<UP>(value, extreme) { today } else { at };
            extreme = further::<UP>(extreme, value);
            // The later of two equal extremes is this block's.
            let row = if takes::<UP>(extreme, before) { at } else { before_at };
            factor * (pf - (today - row) as f64)
        }));
        previous = block;
    }
    Ok(out)
}

/// TA-Lib's tracker, for narrow windows and for prices that hold a missing bar:
/// keep the extreme while it is inside the window, find it again by a rescan
/// once it has left. An incoming bar updates both the value and its position
/// only when it takes over; no independent minimum or maximum is needed.
fn aroon_tracker<const UP: bool>(series: &[f64], period: usize, reserved: Vec<f64>) -> Vec<f64> {
    let factor = 100.0 / period as f64;
    let mut out = crate::buf::OutBuf::from_reserved(reserved, series.len(), period);
    let values = out.writable(period..series.len());
    let (mut at, mut extreme) = aroon_rescan::<UP>(&series[..=period]);
    values[0].write(factor * at as f64);
    for (offset, (slot, &value)) in values[1..].iter_mut().zip(&series[period + 1..]).enumerate() {
        let trailing = offset + 1;
        let today = trailing + period;
        // A value that beats the previous extreme also beats every retained bar.
        if takes::<UP>(value, extreme) {
            (at, extreme) = (today, value);
        } else if at < trailing {
            let (found, value) = aroon_rescan::<UP>(&series[trailing..=today]);
            (at, extreme) = (trailing + found, value);
        }
        slot.write(factor * (at - trailing) as f64);
    }
    out.finish()
}

/// The latest position of the extreme in `window`, and its value: the scan
/// starts from the first bar and lets every later bar that ties or beats it take
/// over.
#[inline(always)]
fn aroon_rescan<const UP: bool>(window: &[f64]) -> (usize, f64) {
    let mut extreme = window[0];
    let mut at = 0usize;
    for (off, &candidate) in window[1..].iter().enumerate() {
        if takes::<UP>(candidate, extreme) {
            (at, extreme) = (off + 1, candidate);
        }
    }
    (at, extreme)
}

/// Aroon Oscillator with an admitted workspace.
pub(crate) fn aroonosc_in(
    high: &[f64], low: &[f64], period: usize, workspace: &AdmittedWorkspace,
) -> volas_core::Result<Vec<f64>> {
    aroonosc_core(high, low, period, false, Some(workspace))
}

/// Aroon Oscillator (TA-Lib AROONOSC): `factor·(hiIdx − loIdx)` — the algebraic identity
/// of `aroonUp − aroonDown` that TA-Lib evaluates directly, so it materialises neither
/// line nor a subtraction pass. NaN while the window holds a missing high or low.
/// Lookback `period`.
#[cfg(test)]
pub fn aroonosc(high: &[f64], low: &[f64], period: usize) -> Vec<f64> {
    aroonosc_with(high, low, period, false)
}

/// Aroon Oscillator with a trusted all-finite fact for both inputs.
#[cfg(test)]
pub fn aroonosc_with(high: &[f64], low: &[f64], period: usize, complete: bool) -> Vec<f64> {
    aroonosc_core(high, low, period, complete, None).expect("aroonosc test allocation")
}

fn aroonosc_core(
    high: &[f64], low: &[f64], period: usize, complete: bool, workspace: Option<&AdmittedWorkspace>,
) -> volas_core::Result<Vec<f64>> {
    // The tracker reads its inputs unchecked: inputs of unequal length line up no row.
    if !crate::missing::same_len(&[high, low]) {
        return Ok(Vec::new());
    }
    let n = high.len();
    let reserved = reserve_output(n, workspace)?;
    if period == 0 || period >= n {
        return Ok(crate::buf::OutBuf::from_reserved(reserved, n, n).finish());
    }
    // The loop invariants mirror `willr`: `today < n`, `trailing <= today`, and
    // rescans stay inside `[trailing, today]`, so the hot tracker can use
    // unchecked slice access.
    // Single-write: NaN warm-up `[0, period)`, valid region written once via the
    // output pointer below (no prefill memset); `out.finish()` proves it was filled.
    let mut out = crate::buf::OutBuf::from_reserved(reserved, n, period);
    let factor = 100.0 / period as f64;
    let mut highest = crate::raw::kernels::SlidingExtrema::new();
    let mut lowest = crate::raw::kernels::SlidingExtrema::new();
    let mut today = period;
    let mut trailing = 0usize;
    while today < n {
        let (lowest_idx, _) = lowest.update::<false, false>(low, trailing, today).unwrap();
        let (highest_idx, _) = highest
            .update::<true, false>(high, trailing, today)
            .unwrap();
        // SAFETY: `today < n`, the buffer's length.
        unsafe {
            out.set(
                today,
                factor * (highest_idx as isize - lowest_idx as isize) as f64,
            )
        };
        trailing += 1;
        today += 1;
    }
    let mut out = out.finish();
    if !complete {
        missing::blank_windows(&mut out, high, period + 1);
        missing::blank_windows(&mut out, low, period + 1);
    }
    Ok(out)
}
