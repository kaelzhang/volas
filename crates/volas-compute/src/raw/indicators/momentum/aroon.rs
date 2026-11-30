//! The Aroon lines: how recently the window saw its extreme.
//!
//! `100·(period − bars since the extreme) / period` over the `period + 1`-bar
//! window, the extreme being its latest highest high (up) or lowest low (down),
//! as TA-Lib's AROON tracker leaves it. On clean prices the extreme's position
//! is found without a branch on any price, so the cost is one flat pass whatever
//! the prices and the period are; the narrowest windows and inputs holding a
//! missing bar take the tracker itself, and the missing-window rule.
use crate::missing;

/// Aroon Up (TA-Lib AROON, up output): NaN while the `period + 1`-bar window holds a
/// missing high. Lookback `period`.
pub fn aroon_up(high: &[f64], low: &[f64], period: usize) -> Vec<f64> {
    aroon_up_with(high, low, period, false)
}

/// Aroon over inputs whose missing-value fact is already known.
pub fn aroon_up_with(high: &[f64], _low: &[f64], period: usize, complete: bool) -> Vec<f64> {
    aroon_line::<true>(high, period, complete)
}

/// Aroon Down (TA-Lib AROON, down output): NaN while the `period + 1`-bar window holds
/// a missing low. Lookback `period`.
pub fn aroon_down(high: &[f64], low: &[f64], period: usize) -> Vec<f64> {
    aroon_down_with(high, low, period, false)
}

/// Aroon over inputs whose missing-value fact is already known.
pub fn aroon_down_with(_high: &[f64], low: &[f64], period: usize, complete: bool) -> Vec<f64> {
    aroon_line::<false>(low, period, complete)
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

fn aroon_line<const UP: bool>(series: &[f64], period: usize, complete: bool) -> Vec<f64> {
    let n = series.len();
    if period == 0 || period >= n {
        return vec![f64::NAN; n];
    }
    if period >= NARROW && (complete || !missing::any_missing(series)) {
        return aroon_blocks::<UP>(series, period);
    }
    let mut out = aroon_tracker::<UP>(series, period);
    if !complete { missing::blank_windows(&mut out, series, period + 1); }
    out
}

/// The line over clean prices. Cut the series into blocks of one window's length:
/// every window is then the end of one block followed by the start of the next,
/// so its extreme is the later of two running extremes — the previous block's
/// from the window's first bar to the block's end, and this block's up to today.
/// Both are selected, never branched on, and each bar is read twice.
fn aroon_blocks<const UP: bool>(series: &[f64], period: usize) -> Vec<f64> {
    let width = period + 1;
    let factor = 100.0 / period as f64;
    let pf = period as f64;
    // What every clean price takes over from: the extreme of no bar at all.
    let never = if UP { f64::NEG_INFINITY } else { f64::INFINITY };
    let mut out = Vec::with_capacity(series.len());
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
    let mut tail = vec![(never, 0usize); width + 1];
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
    out
}

/// TA-Lib's tracker, for narrow windows and for prices that hold a missing bar:
/// keep the extreme while it is inside the window, find it again by a rescan
/// once it has left. Both steps select on the prices; the one branch left is the
/// extreme leaving the window.
fn aroon_tracker<const UP: bool>(series: &[f64], period: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(series.len());
    out.resize(period, f64::NAN);
    let factor = 100.0 / period as f64;
    let pf = period as f64;
    let (mut at, mut extreme) = aroon_rescan::<UP>(&series[..=period]);
    out.push(factor * (pf - (period - at) as f64));
    out.extend((period + 1..series.len()).map(|today| {
        let trailing = today - period;
        if at < trailing {
            let (found, value) = aroon_rescan::<UP>(&series[trailing..=today]);
            at = trailing + found;
            extreme = value;
        } else {
            // The extreme is a bar inside the window here, never the NaN a rescan
            // returns for a missing first bar: that one has just left the window.
            let value = series[today];
            at = if takes::<UP>(value, extreme) { today } else { at };
            extreme = further::<UP>(extreme, value);
        }
        factor * (pf - (today - at) as f64)
    }));
    out
}

/// The latest position of the extreme in `window`, and its value: the scan
/// starts from the first bar and lets every later bar that ties or beats it take
/// over.
#[inline(always)]
fn aroon_rescan<const UP: bool>(window: &[f64]) -> (usize, f64) {
    let mut extreme = window[0];
    // A missing first bar is never beaten: every comparison with it is false.
    if extreme.is_nan() {
        return (0, extreme);
    }
    let mut at = 0usize;
    for (off, &candidate) in window[1..].iter().enumerate() {
        at = if takes::<UP>(candidate, extreme) { off + 1 } else { at };
        extreme = further::<UP>(extreme, candidate);
    }
    (at, extreme)
}
