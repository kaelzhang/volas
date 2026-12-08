//! The Aroon lines: how recently the window saw its extreme.
//!
//! `100·(period − bars since the extreme) / period` over the `period + 1`-bar
//! window, the extreme being its latest highest high (up) or lowest low (down),
//! as TA-Lib's AROON tracker leaves it. On clean prices the extreme's position
//! is found without a branch on any price, so the cost is one flat pass whatever
//! the prices and the period are; short inputs, the narrowest windows and
//! inputs holding a missing bar take the tracker and the missing-window rule.
use crate::missing;

/// Aroon Up (TA-Lib AROON, up output): NaN while the `period + 1`-bar window holds a
/// missing high. Lookback `period`.
pub fn aroon_up(high: &[f64], low: &[f64], period: usize) -> Vec<f64> {
    aroon_up_with(high, low, period, false)
}

/// Aroon over inputs whose missing-value fact is already known.
pub fn aroon_up_with(high: &[f64], low: &[f64], period: usize, complete: bool) -> Vec<f64> {
    if high.len() != low.len() { return Vec::new(); }
    aroon_line::<true>(high, period, complete)
}

/// Aroon Down (TA-Lib AROON, down output): NaN while the `period + 1`-bar window holds
/// a missing low. Lookback `period`.
pub fn aroon_down(high: &[f64], low: &[f64], period: usize) -> Vec<f64> {
    aroon_down_with(high, low, period, false)
}

/// Aroon over inputs whose missing-value fact is already known.
pub fn aroon_down_with(high: &[f64], low: &[f64], period: usize, complete: bool) -> Vec<f64> {
    if high.len() != low.len() { return Vec::new(); }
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
// On a short input with a small window the tracker avoids the suffix allocation
// and block setup while bounding even a rescan at every row.
const SHORT_SERIES: usize = 128;
const SHORT_PERIOD: usize = 16;

fn aroon_line<const UP: bool>(series: &[f64], period: usize, complete: bool) -> Vec<f64> {
    let n = series.len();
    if period == 0 || period >= n {
        return vec![f64::NAN; n];
    }
    if period >= NARROW
        && (n > SHORT_SERIES || period > SHORT_PERIOD)
        && (complete || !missing::any_missing(series))
    {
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
/// once it has left. An incoming bar updates both the value and its position
/// only when it takes over; no independent minimum or maximum is needed.
fn aroon_tracker<const UP: bool>(series: &[f64], period: usize) -> Vec<f64> {
    let factor = 100.0 / period as f64;
    crate::buf::build_f64(series.len(), |out| {
        let (warmup, values) = out.split_at_mut(period);
        for slot in warmup {
            slot.write(f64::NAN);
        }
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
    })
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

/// Aroon Oscillator (TA-Lib AROONOSC): `factor·(hiIdx − loIdx)` — the algebraic identity
/// of `aroonUp − aroonDown` that TA-Lib evaluates directly, so it materialises neither
/// line nor a subtraction pass. NaN while the window holds a missing high or low.
/// Lookback `period`.
pub fn aroonosc(high: &[f64], low: &[f64], period: usize) -> Vec<f64> {
    aroonosc_with(high, low, period, false)
}

/// Aroon Oscillator with a trusted all-finite fact for both inputs.
pub fn aroonosc_with(high: &[f64], low: &[f64], period: usize, complete: bool) -> Vec<f64> {
    // The tracker reads its inputs unchecked: inputs of unequal length line up no row.
    if !crate::missing::same_len(&[high, low]) {
        return Vec::new();
    }
    let n = high.len();
    if period == 0 || period >= n {
        return vec![f64::NAN; n];
    }
    // The loop invariants mirror `willr`: `today < n`, `trailing <= today`, and
    // rescans stay inside `[trailing, today]`, so the hot tracker can use
    // unchecked slice access.
    // Single-write: NaN warm-up `[0, period)`, valid region written once via the
    // output pointer below (no prefill memset); `out.finish()` proves it was filled.
    let mut out = crate::buf::OutBuf::warmup(n, period);
    let factor = 100.0 / period as f64;
    let high_ptr = high.as_ptr();
    let low_ptr = low.as_ptr();
    let out_ptr = out.ptr();
    // Seed the first `[0, period]` window exactly as TA-Lib's first rescan does.
    // After that the hot loop only needs the expiry check, not a sentinel state.
    let mut highest_idx = 0usize;
    let mut lowest_idx = 0usize;
    let mut highest = unsafe { *high_ptr };
    let mut lowest = unsafe { *low_ptr };
    let mut idx = 1usize;
    while idx <= period {
        let low_value = unsafe { *low_ptr.add(idx) };
        if low_value <= lowest {
            lowest_idx = idx;
            lowest = low_value;
        }
        let high_value = unsafe { *high_ptr.add(idx) };
        if high_value >= highest {
            highest_idx = idx;
            highest = high_value;
        }
        idx += 1;
    }
    unsafe {
        *out_ptr.add(period) = factor * (highest_idx as isize - lowest_idx as isize) as f64;
    }
    let mut today = period + 1;
    let mut trailing = 1usize;
    let mut out_write = unsafe { out_ptr.add(today) };
    while today < n {
        let low_today = unsafe { *low_ptr.add(today) };
        if lowest_idx < trailing {
            lowest_idx = trailing;
            lowest = unsafe { *low_ptr.add(trailing) };
            // Manual index loops keep the rare rescan path close to TA-Lib's C loop
            // and avoid iterator setup cost on this short-window kernel.
            let mut idx = trailing + 1;
            while idx <= today {
                let value = unsafe { *low_ptr.add(idx) };
                if value <= lowest {
                    lowest_idx = idx;
                    lowest = value;
                }
                idx += 1;
            }
        } else if low_today <= lowest {
            lowest_idx = today;
            lowest = low_today;
        }

        let high_today = unsafe { *high_ptr.add(today) };
        if highest_idx < trailing {
            highest_idx = trailing;
            highest = unsafe { *high_ptr.add(trailing) };
            let mut idx = trailing + 1;
            while idx <= today {
                let value = unsafe { *high_ptr.add(idx) };
                if value >= highest {
                    highest_idx = idx;
                    highest = value;
                }
                idx += 1;
            }
        } else if high_today >= highest {
            highest_idx = today;
            highest = high_today;
        }
        unsafe {
            *out_write = factor * (highest_idx as isize - lowest_idx as isize) as f64;
            out_write = out_write.add(1);
        }
        trailing += 1;
        today += 1;
    }
    let mut out = out.finish();
    if !complete {
        missing::blank_windows(&mut out, high, period + 1);
        missing::blank_windows(&mut out, low, period + 1);
    }
    out
}
