//! Capture and resume the same Wilder sums used by the value kernels. Each
//! state starts with the sums and their common power-of-two scale. DX and ADX
//! also carry their latest output. ADXR carries the trailing ADX window.

use super::*;
use crate::pass::KernelCaptureLayout;

const DM_WORDS: usize = ScaledState::<1>::WORDS;
const DM_TR_WORDS: usize = ScaledState::<3>::WORDS;
const DX_WORDS: usize = DM_TR_WORDS + 1;

/// ADX fallback allocates a prefix output before the terminal kernel is framed.
pub fn adx_fallback_layout(head_rows: usize) -> KernelCaptureLayout {
    let output_bytes = (head_rows as u128).saturating_mul(std::mem::size_of::<f64>() as u128);
    KernelCaptureLayout {
        kernel_words: DX_WORDS,
        retained_bytes: output_bytes,
        peak_bytes: output_bytes,
    }
}

macro_rules! dm_resume {
    ($capture:ident, $capture_with:ident, $resume:ident, $one:ident, $line:literal) => {
        /// Capture the running DM sum after the last row.
        pub fn $capture(high: &[f64], low: &[f64], period: usize) -> Option<Vec<f64>> {
            $capture_with(high, low, period, false)
        }

        /// Capture the running DM sum with a known price bound.
        pub fn $capture_with(high: &[f64], low: &[f64], period: usize, bounded: bool) -> Option<Vec<f64>> {
            dm_fold::<$line>([high, low], period, bounded, |_, _| {}).map(|s| s.state_with(&[]))
        }

        /// Extend the directional movement line from its captured state.
        pub fn $resume(
            high: &[f64], low: &[f64], period: usize,
            from: usize, state: &[f64], out: &mut Vec<f64>,
        ) -> Option<Vec<f64>> {
            if period == 0 || from == 0 || from > high.len() || high.len() != low.len() || state.len() != DM_WORDS {
                return None;
            }
            let mut sum = dm_decode::<false>(state)?;
            out.reserve(high.len().saturating_sub(from));
            with_wilder_step!(period, |step| {
                for i in from..high.len() {
                    dm_step::<$line>(&mut sum, [high, low], i, period, false, step);
                    out.push(sum.value());
                }
            });
            Some(sum.state_with(&[]))
        }

        /// Advance one row, returning the movement and writing the next state.
        pub fn $one(
            high: &[f64], low: &[f64], period: usize, row: usize, state: &[f64], next: &mut [f64],
        ) -> Option<f64> {
            if period == 0 || row == 0 || row >= high.len() || high.len() != low.len() || state.len() != DM_WORDS || next.len() != DM_WORDS {
                return None;
            }
            let mut sum = dm_decode::<false>(state)?;
            dm_step::<$line>(&mut sum, [high, low], row, period, false, |s, term| {
                smoothing::wilder_sum(s, period as f64, term)
            });
            sum.write_state(next);
            Some(sum.value())
        }
    };
}

dm_resume!(plus_dm_final_state, plus_dm_final_state_with, plus_dm_resume, plus_dm_resume_one, 0);
dm_resume!(minus_dm_final_state, minus_dm_final_state_with, minus_dm_resume, minus_dm_resume_one, 1);

macro_rules! di_resume {
    ($capture:ident, $capture_with:ident, $resume:ident, $one:ident, $line:literal) => {
        /// Capture the directional and true-range sums after the last row.
        pub fn $capture(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Option<Vec<f64>> {
            $capture_with(high, low, close, period, false)
        }

        /// Capture the directional and true-range sums with a known price bound.
        pub fn $capture_with(high: &[f64], low: &[f64], close: &[f64], period: usize, bounded: bool) -> Option<Vec<f64>> {
            dm_tr_fold(high, low, close, period, bounded, |_, _| {}).map(|s| s.state_with(&[]))
        }

        /// Extend the directional index from its captured sums.
        pub fn $resume(
            high: &[f64], low: &[f64], close: &[f64], period: usize,
            from: usize, state: &[f64], out: &mut Vec<f64>,
        ) -> Option<Vec<f64>> {
            if period == 0 || from == 0 || from > high.len() || !crate::raw::indicators::same_len(&[high, low, close]) || state.len() != DM_TR_WORDS {
                return None;
            }
            let mut sums = di_decode::<false>(state)?;
            out.reserve(high.len().saturating_sub(from));
            with_wilder_step!(period, |step| {
                for i in from..high.len() {
                    dm_tr_step(&mut sums, [high, low, close], i, period, false, step);
                    out.push(di_read::<$line>(sums, period, high[i]));
                }
            });
            Some(sums.state_with(&[]))
        }

        /// Advance a directional index by one row.
        pub fn $one(
            high: &[f64], low: &[f64], close: &[f64], period: usize,
            row: usize, state: &[f64], next: &mut [f64],
        ) -> Option<f64> {
            if period == 0 || row == 0 || row >= high.len() || state.len() != DM_TR_WORDS || next.len() != DM_TR_WORDS {
                return None;
            }
            let sums = resume_sums([high, low, close], period, row, state)?;
            sums.write_state(next);
            Some(di_read::<$line>(sums, period, high[row]))
        }
    };
}

di_resume!(plus_di_final_state, plus_di_final_state_with, plus_di_resume, plus_di_resume_one, 0);
di_resume!(minus_di_final_state, minus_di_final_state_with, minus_di_resume, minus_di_resume_one, 1);

#[inline(always)]
fn resume_sums(bars: [&[f64]; 3], period: usize, row: usize, state: &[f64]) -> Option<ScaledState<3>> {
    if !crate::raw::indicators::same_len(&bars) { return None; }
    let mut sums = directional_sums::<3, false>(state)?;
    dm_tr_step(&mut sums, bars, row, period, false, |s, term| smoothing::wilder_sum(s, period as f64, term));
    Some(sums)
}

/// Capture the Wilder sums and the latest DX. A guarded bar repeats that DX.
pub fn dx_final_state(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Option<Vec<f64>> {
    dx_final_state_with(high, low, close, period, false)
}

/// Capture the dx state with a known price bound.
pub fn dx_final_state_with(high: &[f64], low: &[f64], close: &[f64], period: usize, bounded: bool) -> Option<Vec<f64>> {
    let mut prev = 0.0;
    let sums = dm_tr_fold(high, low, close, period, bounded, |i, sums| {
        prev = dx_out(prev, sums, high[i]);
    })?;
    Some(sums.state_with(&[prev]))
}

/// Capture the Wilder sums and the latest ADX once its seed exists.
pub fn adx_final_state(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Option<Vec<f64>> {
    adx_final_state_with(high, low, close, period, false)
}

/// Capture the adx state with a known price bound.
pub fn adx_final_state_with(high: &[f64], low: &[f64], close: &[f64], period: usize, bounded: bool) -> Option<Vec<f64>> {
    if !crate::raw::indicators::same_len(&[high, low, close]) { return None; }
    let mut last = None;
    adx_fold(high, low, close, period, bounded, |_, sums, adx| last = Some((sums, adx)));
    last.map(|(sums, adx)| sums.state_with(&[adx]))
}

macro_rules! dx_resume {
    ($resume:ident, $one:ident, |$period:ident| $read:expr) => {
        /// Extend the index from the Wilder sums and the latest output.
        pub fn $resume(
            high: &[f64], low: &[f64], close: &[f64], $period: usize,
            from: usize, state: &[f64], out: &mut Vec<f64>,
        ) -> Option<Vec<f64>> {
            if $period == 0 || from == 0 || from > high.len() || !crate::raw::indicators::same_len(&[high, low, close]) {
                return None;
            }
            let (mut sums, mut prev) = dx_decode::<false>(state)?;
            let read = $read;
            out.reserve(high.len().saturating_sub(from));
            with_wilder_step!($period, |step| {
                for i in from..high.len() {
                    dm_tr_step(&mut sums, [high, low, close], i, $period, false, step);
                    prev = read(prev, sums, high[i]);
                    out.push(prev);
                }
            });
            Some(sums.state_with(&[prev]))
        }

        /// Advance one row from the Wilder sums and the latest output.
        #[inline(never)]
        pub fn $one(
            high: &[f64], low: &[f64], close: &[f64], $period: usize,
            row: usize, state: &[f64], next: &mut [f64],
        ) -> Option<f64> {
            if $period == 0 || row == 0 || row >= high.len() || next.len() != state.len() {
                return None;
            }
            let (_, prev) = dx_decode::<false>(state)?;
            let sums = resume_sums([high, low, close], $period, row, state)?;
            let value = ($read)(prev, sums, high[row]);
            sums.write_state_with(&[value], next);
            Some(value)
        }
    };
}

dx_resume!(dx_resume, dx_resume_one, |period| dx_out);
dx_resume!(adx_resume, adx_resume_one, |period| {
    let avg = smoothing::Wilder::new(period);
    move |prev, sums, level| adx_next(prev, avg, dx_read(sums, level))
});

/// Capture the Wilder sums and the last `period` ADX values, oldest first.
pub fn adxr_final_state(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Option<Vec<f64>> {
    adxr_final_state_with(high, low, close, period, false)
}

/// Capture the adxr state with a known price bound.
pub fn adxr_final_state_with(high: &[f64], low: &[f64], close: &[f64], period: usize, bounded: bool) -> Option<Vec<f64>> {
    if !crate::raw::indicators::same_len(&[high, low, close]) { return None; }
    let n = high.len();
    if period == 0 || period.saturating_mul(3).saturating_sub(2) >= n {
        return None;
    }
    let mut state = vec![0.0; DM_TR_WORDS + period];
    let mut last = ScaledState::plain([0.0; 3]);
    adx_fold(high, low, close, period, bounded, |i, sums, adx| {
        last = sums;
        if let Some(slot) = (i + period).checked_sub(n) {
            state[DM_TR_WORDS + slot] = adx;
        }
    });
    last.write_state(&mut state[..DM_TR_WORDS]);
    Some(state)
}

/// Extend ADXR with the trailing ADX window and the Wilder sums.
pub fn adxr_resume(
    high: &[f64], low: &[f64], close: &[f64], period: usize,
    from: usize, state: &[f64], out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    if !crate::raw::indicators::same_len(&[high, low, close]) || from == 0 || from > high.len() {
        return None;
    }
    let (mut sums, win) = adxr_decode::<false>(period, state)?;
    let mut win = std::collections::VecDeque::from(win.to_vec());
    #[cfg(test)]
    volas_numeric::exact::work::count_work(win.len());
    let average = smoothing::Wilder::new(period);
    let mut adx = win[period - 1];
    out.reserve(high.len().saturating_sub(from));
    with_wilder_step!(period, |step| {
        for i in from..high.len() {
            dm_tr_step(&mut sums, [high, low, close], i, period, false, step);
            adx = adx_next(adx, average, dx_read(sums, high[i]));
            #[cfg(test)]
            volas_numeric::exact::work::count_work(1);
            win.pop_front();
            win.push_back(adx);
            out.push((adx + win[0]) / 2.0);
        }
    });
    Some(sums.state_with(win.make_contiguous()))
}

/// Extend ADXR by one row, with the same Wilder recurrence as the batch path.
pub fn adxr_resume_one(
    high: &[f64], low: &[f64], close: &[f64], period: usize,
    row: usize, state: &[f64], next: &mut [f64],
) -> Option<f64> {
    if row == 0 || row >= high.len() || next.len() != state.len() {
        return None;
    }
    let (_, win) = adxr_decode::<false>(period, state)?;
    let sums = resume_sums([high, low, close], period, row, state)?;
    let adx = adx_next(win[period - 1], smoothing::Wilder::new(period), dx_read(sums, high[row]));
    sums.write_state(&mut next[..DM_TR_WORDS]);
    next[DM_TR_WORDS..DM_TR_WORDS + period - 1].copy_from_slice(&win[1..]);
    next[DM_TR_WORDS + period - 1] = adx;
    Some((adx + next[DM_TR_WORDS]) / 2.0)
}

fn directional_sums<const N: usize, const COMPLETE: bool>(state: &[f64]) -> Option<ScaledState<N>> {
    ScaledState::from_nonneg_state_in::<COMPLETE>(state)
        .filter(|s| s.scale().is_decay() || s.scale() == ScalePower::LOWERED)
}

fn dm_decode<const COMPLETE: bool>(state: &[f64]) -> Option<ScaledState<1>> {
    (state.len() == DM_WORDS).then(|| directional_sums::<1, COMPLETE>(state))?
}
fn di_decode<const COMPLETE: bool>(state: &[f64]) -> Option<ScaledState<3>> {
    (state.len() == DM_TR_WORDS).then(|| directional_sums::<3, COMPLETE>(state))?
}
fn dx_decode<const COMPLETE: bool>(state: &[f64]) -> Option<(ScaledState<3>, f64)> {
    if state.len() != DX_WORDS { return None; }
    let sums = directional_sums::<3, COMPLETE>(state)?;
    let prev = state[DM_TR_WORDS];
    ((0.0..=100.0).contains(&prev) || (!COMPLETE && prev.is_nan())).then_some((sums, prev))
}
fn adxr_decode<const COMPLETE: bool>(period: usize, state: &[f64]) -> Option<(ScaledState<3>, &[f64])> {
    if adxr_state_len(period) != Some(state.len()) { return None; }
    let sums = directional_sums::<3, COMPLETE>(state)?;
    let win = &state[DM_TR_WORDS..];
    win.iter().all(|w| (0.0..=100.0).contains(w) || (!COMPLETE && w.is_nan())).then_some((sums, win))
}

#[doc(hidden)]
pub fn dm_state_admits(state: &[f64]) -> bool { dm_decode::<true>(state).is_some() }
#[doc(hidden)]
pub fn di_state_admits(state: &[f64]) -> bool { di_decode::<true>(state).is_some() }
#[doc(hidden)]
pub fn dx_state_admits(state: &[f64]) -> bool { dx_decode::<true>(state).is_some() }
#[doc(hidden)]
pub fn adxr_state_len(period: usize) -> Option<usize> {
    (period > 0).then(|| DM_TR_WORDS.checked_add(period))?
}
#[doc(hidden)]
pub fn adxr_state_admits(period: usize, state: &[f64]) -> bool {
    adxr_decode::<true>(period, state).is_some()
}
