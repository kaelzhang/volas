//! Three-bar candlestick patterns.

use super::{
    Averages, CandleMem, Price, Setting,
    candle_average_at, candle_average_series, candle_gap_down, candle_gap_up, color, each_bar,
    each_bar_avg_n, lowershadow, realbody, realbody_gap_down, realbody_gap_up, uppershadow,
    BODY_DOJI, BODY_LONG, BODY_SHORT, EQUAL, FAR, NEAR, SHADOW_LONG, SHADOW_SHORT,
    SHADOW_VERY_SHORT,
};

/// Morning Star (TA-Lib CDLMORNINGSTAR): a long black body, a short star gapping down,
/// then a white body closing well into the 1st — bullish reversal `100`. Lookback 12.
#[allow(clippy::too_many_arguments)]
pub(super) fn cdl_morningstar_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], penetration: f64, _origin: usize, reserved: Vec<f64>, _mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    Ok(star::<true, P>(o, h, l, c, penetration, BODY_SHORT, reserved))
}

/// Evening Star (TA-Lib CDLEVENINGSTAR): the bearish mirror of the morning star — long
/// white, short star gapping up, then black closing well into the 1st — `-100`. Lookback 12.
#[allow(clippy::too_many_arguments)]
pub(super) fn cdl_eveningstar_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], penetration: f64, _origin: usize, reserved: Vec<f64>, _mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    Ok(star::<false, P>(o, h, l, c, penetration, BODY_SHORT, reserved))
}

#[inline]
fn star<const MORNING: bool, P: Price>(
    o: &[P], h: &[P], l: &[P], c: &[P], penetration: f64, middle: Setting, reserved: Vec<f64>,
) -> Vec<f64> {
    let lb = middle.avg_period.max(BODY_LONG.avg_period).max(BODY_SHORT.avg_period) + 2;
    let direction = if MORNING { 1.0 } else { -1.0 };
    each_bar(lb, o, h, l, c, reserved, |i| {
        let older = i - 2;
        let prior = i - 1;
        if color(o, c, older) != -direction || color(o, c, i) != direction {
            return 0.0;
        }
        let gap = if MORNING { realbody_gap_down(o, c, prior, older) } else { realbody_gap_up(o, c, prior, older) };
        if !gap {
            return 0.0;
        }
        let body = realbody(o, c, older);
        let depth = body * penetration;
        let crosses = if MORNING { c[i] > c[older] + depth } else { c[i] < c[older] - depth };
        if crosses
            && body > candle_average_at(BODY_LONG, o, h, l, c, older)
            && realbody(o, c, prior) <= candle_average_at(middle, o, h, l, c, prior)
            && realbody(o, c, i) > candle_average_at(BODY_SHORT, o, h, l, c, i)
        {
            direction * 100.0
        } else {
            0.0
        }
    })
}

/// Three Inside Up/Down (TA-Lib CDL3INSIDE): a harami (long body, engulfed short body)
/// confirmed by a 3rd candle closing out of the 1st. `-color(1st)·100`. Lookback 12.
pub(super) fn cdl_3inside_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], _origin: usize, reserved: Vec<f64>, _mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    let lb = BODY_SHORT.avg_period.max(BODY_LONG.avg_period) + 2;
    Ok(each_bar(lb, o, h, l, c, reserved, |i| {
        let engulfed = o[i - 1].max(c[i - 1]) < o[i - 2].max(c[i - 2])
            && o[i - 1].min(c[i - 1]) > o[i - 2].min(c[i - 2]);
        let direction = color(o, c, i - 2);
        let confirmed = if direction > 0.0 {
            color(o, c, i) < 0.0 && c[i] < o[i - 2]
        } else {
            color(o, c, i) > 0.0 && c[i] > o[i - 2]
        };
        if engulfed
            && confirmed
            && realbody(o, c, i - 2) > candle_average_at(BODY_LONG, o, h, l, c, i - 2)
            && realbody(o, c, i - 1) <= candle_average_at(BODY_SHORT, o, h, l, c, i - 1)
        {
            -direction * 100.0
        } else {
            0.0
        }
    }))
}

/// Three Outside Up/Down (TA-Lib CDL3OUTSIDE): an engulfing confirmed by a 3rd candle
/// continuing the move. `color(2nd)·100`. Lookback 3.
pub(super) fn cdl_3outside_raw<P: Price>(o: &[P], _h: &[P], _l: &[P], c: &[P], _origin: usize, reserved: Vec<f64>, _mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    let n = c.len();
    let mut out = crate::buf::OutBuf::from_reserved(reserved, n, 3);
    if n > 3 {
        let opens = o[1..n - 1].array_windows();
        let closes = c[1..].array_windows();
        for (row, (&[old_open, mid_open], &[old_close, mid_close, close])) in opens.zip(closes).enumerate() {
            let signal = if mid_close > old_open && mid_open < old_close
                && mid_close >= mid_open && old_close < old_open && close > mid_close
            {
                100.0
            } else if mid_open > old_close && mid_close < old_open
                && mid_close < mid_open && old_close >= old_open && close < mid_close
            {
                -100.0
            } else {
                0.0
            };
            // SAFETY: `closes` yields the windows starting at rows `1..n - 2`, so `row + 3 < n`.
            unsafe { out.set(row + 3, signal) };
        }
    }
    // SAFETY: every slot in `warm..n` was written in the loop above.
    Ok(unsafe { out.finish() })
}

/// Three White Soldiers (TA-Lib CDL3WHITESOLDIERS): three rising white candles, each
/// opening within the prior body, with tiny upper shadows and bodies not collapsing —
/// bullish `100`. Lookback 12.
pub(super) fn cdl_3whitesoldiers_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], _origin: usize, reserved: Vec<f64>, _mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    let lb = SHADOW_VERY_SHORT
        .avg_period
        .max(BODY_SHORT.avg_period)
        .max(NEAR.avg_period)
        .max(FAR.avg_period)
        + 2;
    Ok(each_bar(lb, o, h, l, c, reserved, |i| {
        let older = i - 2;
        let previous = i - 1;
        let rising = c[i] > c[previous] && c[previous] > c[older]
            && o[i] > o[previous] && o[previous] > o[older];
        if !(rising && c[older] >= o[older] && c[previous] >= o[previous] && c[i] >= o[i]) {
            return 0.0;
        }
        let average = |setting, bar| candle_average_at(setting, o, h, l, c, bar);
        let short_upper = |bar| uppershadow(o, h, c, bar) < average(SHADOW_VERY_SHORT, bar);
        let body = |bar| realbody(o, c, bar);
        if short_upper(older) && short_upper(previous) && short_upper(i)
            && o[previous] <= c[older] + average(NEAR, older)
            && o[i] <= c[previous] + average(NEAR, previous)
            && body(previous) > body(older) - average(FAR, older)
            && body(i) > body(previous) - average(FAR, previous)
            && body(i) > average(BODY_SHORT, i)
        {
            100.0
        } else {
            0.0
        }
    }))
}

/// Three Black Crows (TA-Lib CDL3BLACKCROWS): after a white candle, three falling black
/// candles each opening within the prior body with tiny lower shadows — bearish `-100`.
/// Lookback 13.
pub(super) fn cdl_3blackcrows_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], origin: usize, reserved: Vec<f64>, mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    let lb = SHADOW_VERY_SHORT.avg_period + 3;
    let shadow_very_short = candle_average_series(SHADOW_VERY_SHORT, o, h, l, c, origin, mem)?;
    Ok(each_bar(lb, o, h, l, c, reserved, |i| {
        let short_lower =
            |k: usize| lowershadow(o, l, c, k) < shadow_very_short[k];
        if color(o, c, i - 3) > 0.0
            && color(o, c, i - 2) < 0.0
            && short_lower(i - 2)
            && color(o, c, i - 1) < 0.0
            && short_lower(i - 1)
            && color(o, c, i) < 0.0
            && short_lower(i)
            && o[i - 1] < o[i - 2]
            && o[i - 1] > c[i - 2]
            && o[i] < o[i - 1]
            && o[i] > c[i - 1]
            && h[i - 3] > c[i - 2]
            && c[i - 2] > c[i - 1]
            && c[i - 1] > c[i]
        {
            -100.0
        } else {
            0.0
        }
    }))
}

/// Morning Doji Star (TA-Lib CDLMORNINGDOJISTAR): a morning star whose middle candle is a
/// doji — bullish `100`. Lookback 12.
#[allow(clippy::too_many_arguments)]
pub(super) fn cdl_morningdojistar_raw<P: Price>(
    o: &[P],
    h: &[P],
    l: &[P],
    c: &[P],
    penetration: f64,
    _origin: usize, reserved: Vec<f64>, _mem: &mut CandleMem<'_, '_, '_>,
) -> volas_core::Result<Vec<f64>> {
    Ok(star::<true, P>(o, h, l, c, penetration, BODY_DOJI, reserved))
}

/// Evening Doji Star (TA-Lib CDLEVENINGDOJISTAR): the bearish mirror — `-100`. Lookback 12.
#[allow(clippy::too_many_arguments)]
pub(super) fn cdl_eveningdojistar_raw<P: Price>(
    o: &[P],
    h: &[P],
    l: &[P],
    c: &[P],
    penetration: f64,
    _origin: usize, reserved: Vec<f64>, _mem: &mut CandleMem<'_, '_, '_>,
) -> volas_core::Result<Vec<f64>> {
    Ok(star::<false, P>(o, h, l, c, penetration, BODY_DOJI, reserved))
}

/// Abandoned Baby (TA-Lib CDLABANDONEDBABY): a long body, an isolated doji (gapped on
/// both sides), then a body closing well into the 1st — reversal `color(i)·100`. Lookback 12.
#[allow(clippy::too_many_arguments)]
pub(super) fn cdl_abandonedbaby_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], penetration: f64, origin: usize, reserved: Vec<f64>, mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    let lb = BODY_DOJI
        .avg_period
        .max(BODY_LONG.avg_period)
        .max(BODY_SHORT.avg_period)
        + 2;
    each_bar_avg_n::<3, 3, P>(
        [BODY_LONG, BODY_DOJI, BODY_SHORT],
        lb,
        o,
        h,
        l,
        c, origin, reserved, mem,
        |i, hist| {
            let long_doji_body = realbody(o, c, i - 2) > hist[2][0] // BODY_LONG at i-2
            && realbody(o, c, i - 1) <= hist[1][1] // BODY_DOJI at i-1
            && realbody(o, c, i) > hist[0][2]; // BODY_SHORT at i
            let bottom = color(o, c, i - 2) > 0.0
                && color(o, c, i) < 0.0
                && c[i] < c[i - 2] - realbody(o, c, i - 2) * penetration
                && candle_gap_up(h, l, i - 1, i - 2)
                && candle_gap_down(h, l, i, i - 1);
            let top = color(o, c, i - 2) < 0.0
                && color(o, c, i) > 0.0
                && c[i] > c[i - 2] + realbody(o, c, i - 2) * penetration
                && candle_gap_down(h, l, i - 1, i - 2)
                && candle_gap_up(h, l, i, i - 1);
            if long_doji_body && (bottom || top) {
                color(o, c, i) * 100.0
            } else {
                0.0
            }
        },
    )
}

/// Two Crows (TA-Lib CDL2CROWS): a long white, a black gapping up, then a black opening
/// inside the 2nd and closing inside the 1st — bearish `-100`. Lookback 12.
pub(super) fn cdl_2crows_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], origin: usize, reserved: Vec<f64>, mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    let lb = BODY_LONG.avg_period + 2;
    let body_long = candle_average_series(BODY_LONG, o, h, l, c, origin, mem)?; // read at i-2
    Ok(each_bar(lb, o, h, l, c, reserved, |i| {
        let first_white = c[i - 2] >= o[i - 2];
        let second_black = c[i - 1] < o[i - 1];
        let third_black = c[i] < o[i];
        if first_white
            && second_black
            && third_black
            && realbody(o, c, i - 2) > body_long[i - 2]
            && realbody_gap_up(o, c, i - 1, i - 2)
            && o[i] < o[i - 1]
            && o[i] > c[i - 1]
            && c[i] > o[i - 2]
            && c[i] < c[i - 2]
        {
            -100.0
        } else {
            0.0
        }
    }))
}

/// Upside Gap Two Crows (TA-Lib CDLUPSIDEGAP2CROWS): a long white, a short black gapping
/// up, then a black engulfing the 2nd but still closing above the 1st — bearish `-100`.
/// Lookback 12.
pub(super) fn cdl_upsidegap2crows_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], origin: usize, reserved: Vec<f64>, mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    let lb = BODY_SHORT.avg_period.max(BODY_LONG.avg_period) + 2;
    let settings = [BODY_LONG, BODY_SHORT];
    let averages = super::Averages::new(settings, o, h, l, c, origin, mem)?;
    let view = averages.views(settings);
    Ok(each_bar(lb, o, h, l, c, reserved, |i| {
        if color(o, c, i - 2) > 0.0
            && color(o, c, i - 1) < 0.0
            && realbody_gap_up(o, c, i - 1, i - 2)
            && color(o, c, i) < 0.0
            && o[i] > o[i - 1]
            && c[i] < c[i - 1]
            && c[i] > c[i - 2]
            && realbody(o, c, i - 2) > view.get(0, i - 2)
            && realbody(o, c, i - 1) <= view.get(1, i - 1)
        {
            -100.0
        } else {
            0.0
        }
    }))
}

/// Advance Block (TA-Lib CDLADVANCEBLOCK): three rising whites whose advance weakens
/// (shrinking bodies / lengthening upper shadows) — bearish `-100`. Lookback 12.
pub(super) fn cdl_advanceblock_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], origin: usize, reserved: Vec<f64>, mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    let lb = SHADOW_LONG
        .avg_period
        .max(SHADOW_SHORT.avg_period)
        .max(BODY_LONG.avg_period)
        .max(NEAR.avg_period)
        .max(FAR.avg_period)
        + 2;
    each_bar_avg_n::<5, 3, P>(
        [FAR, NEAR, SHADOW_SHORT, SHADOW_LONG, BODY_LONG],
        lb,
        o,
        h,
        l,
        c, origin, reserved, mem,
        |i, hist| {
            let (rb, rb1, rb2) = (
                realbody(o, c, i),
                realbody(o, c, i - 1),
                realbody(o, c, i - 2),
            );
            let weakening = (rb1 < rb2 - hist[2][0] // FAR at i-2
            && rb < rb1 + hist[1][1]) // NEAR at i-1
            || (rb < rb1 - hist[1][0]) // FAR at i-1
            || (rb < rb1
                && rb1 < rb2
                && (uppershadow(o, h, c, i) > hist[0][2] // SHADOW_SHORT at i
                    || uppershadow(o, h, c, i - 1) > hist[1][2])) // SHADOW_SHORT at i-1
            || (rb < rb1 && uppershadow(o, h, c, i) > hist[0][3]); // SHADOW_LONG at i
            if color(o, c, i - 2) > 0.0
            && color(o, c, i - 1) > 0.0
            && color(o, c, i) > 0.0
            && c[i] > c[i - 1]
            && c[i - 1] > c[i - 2]
            && o[i - 1] > o[i - 2]
            && o[i - 1] <= c[i - 2] + hist[2][1] // NEAR at i-2
            && o[i] > o[i - 1]
            && o[i] <= c[i - 1] + hist[1][1] // NEAR at i-1
            && rb2 > hist[2][4] // BODY_LONG at i-2
            && uppershadow(o, h, c, i - 2) < hist[2][2] // SHADOW_SHORT at i-2
            && weakening
            {
                -100.0
            } else {
                0.0
            }
        },
    )
}

/// Stalled Pattern (TA-Lib CDLSTALLEDPATTERN): two long rising whites then a small white
/// riding on the 2nd's shoulder — bearish `-100`. Lookback 12.
pub(super) fn cdl_stalledpattern_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], origin: usize, reserved: Vec<f64>, mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    let lb = BODY_LONG
        .avg_period
        .max(BODY_SHORT.avg_period)
        .max(SHADOW_VERY_SHORT.avg_period)
        .max(NEAR.avg_period)
        + 2;
    // Branch-heavy and strongly gated: the averages are computed lazily, only on the
    // bars that pass the cheap colour / close gates.
    let body_long = candle_average_series(BODY_LONG, o, h, l, c, origin, mem)?;
    let body_short = candle_average_series(BODY_SHORT, o, h, l, c, origin, mem)?;
    let near = candle_average_series(NEAR, o, h, l, c, origin, mem)?;
    let shadow_very_short = candle_average_series(SHADOW_VERY_SHORT, o, h, l, c, origin, mem)?;
    Ok(each_bar(lb, o, h, l, c, reserved, |i| {
        if color(o, c, i - 2) > 0.0
            && color(o, c, i - 1) > 0.0
            && color(o, c, i) > 0.0
            && c[i] > c[i - 1]
            && c[i - 1] > c[i - 2]
            && realbody(o, c, i - 2) > body_long[i - 2]
            && realbody(o, c, i - 1) > body_long[i - 1]
            && uppershadow(o, h, c, i - 1) < shadow_very_short[i - 1]
            && o[i - 1] > o[i - 2]
            && o[i - 1] <= c[i - 2] + near[i - 2]
            && realbody(o, c, i) < body_short[i]
            && o[i] >= c[i - 1] - realbody(o, c, i) - near[i - 1]
        {
            -100.0
        } else {
            0.0
        }
    }))
}

/// Identical Three Crows (TA-Lib CDLIDENTICAL3CROWS): three declining black candles with
/// tiny lower shadows, each opening ≈ the prior close — bearish `-100`. Lookback 12.
pub(super) fn cdl_identical3crows_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], origin: usize, reserved: Vec<f64>, mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    let lb = SHADOW_VERY_SHORT.avg_period.max(EQUAL.avg_period) + 2;
    let settings = [SHADOW_VERY_SHORT, EQUAL];
    let averages = super::Averages::new(settings, o, h, l, c, origin, mem)?;
    let average = averages.views(settings);
    Ok(each_bar(lb, o, h, l, c, reserved, |i| {
        let older = i - 2;
        let previous = i - 1;
        let falling = c[older] > c[previous] && c[previous] > c[i];
        let black = |bar| color(o, c, bar) < 0.0;
        if !(falling && black(older) && black(previous) && black(i)) {
            return 0.0;
        }
        let near_previous_close = |bar: usize, next: usize| {
            let equal = average.get(1, bar);
            o[next] <= c[bar] + equal && o[next] >= c[bar] - equal
        };
        let short_lower = |bar: usize| lowershadow(o, l, c, bar) < average.get(0, bar);
        if near_previous_close(older, previous) && near_previous_close(previous, i)
            && short_lower(older) && short_lower(previous) && short_lower(i)
        {
            return -100.0;
        }
        0.0
    }))
}

/// Stick Sandwich (TA-Lib CDLSTICKSANDWICH): black, white (its low above the 1st close),
/// black with the same close as the 1st — bullish `100`. Lookback 7.
pub(super) fn cdl_sticksandwich_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], _origin: usize, reserved: Vec<f64>, _mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    Ok(each_bar(EQUAL.avg_period + 2, o, h, l, c, reserved, |i| {
        let older = i - 2;
        let middle = i - 1;
        if color(o, c, older) < 0.0
            && color(o, c, middle) > 0.0
            && color(o, c, i) < 0.0
            && l[middle] > c[older]
        {
            let equal = candle_average_at(EQUAL, o, h, l, c, older);
            if c[i] <= c[older] + equal && c[i] >= c[older] - equal {
                return 100.0;
            }
        }
        0.0
    }))
}

/// Tristar (TA-Lib CDLTRISTAR): three doji, the middle one gapping; `-100` if it gaps up
/// (3rd not higher), `+100` if it gaps down (3rd not lower), else 0. Lookback 12. (All
/// three doji bodies are tested against the threshold computed at `i-2`.)
pub(super) fn cdl_tristar_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], origin: usize, reserved: Vec<f64>, mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    let lb = BODY_DOJI.avg_period + 2;
    let n = c.len();
    let mut out = crate::buf::OutBuf::from_reserved(reserved, n, lb);
    if n > lb {
        // TA-Lib uses the BodyDoji average at bar i-2 for all three candles.
        let averages = Averages::new([BODY_DOJI], o, h, l, c, origin, mem)?;
        let doji_at = averages.views([BODY_DOJI]);
        let first = lb - 2;
        let opens = o[first..n].array_windows();
        let closes = c[first..].array_windows();
        for (i, (&[o0, o1, o2], &[c0, c1, c2])) in opens.zip(closes).enumerate() {
            let doji = doji_at.get(0, first + i);
            let signal = if (c0 - o0).abs() <= doji && (c1 - o1).abs() <= doji && (c2 - o2).abs() <= doji {
                if o1.min(c1) > o0.max(c0) && o2.max(c2) < o1.max(c1) {
                    -100.0
                } else if o1.max(c1) < o0.min(c0) && o2.min(c2) > o1.min(c1) {
                    100.0
                } else {
                    0.0
                }
            } else {
                0.0
            };
            // SAFETY: `opens` yields `n - lb` windows, so `lb + i < n`.
            unsafe { out.set(lb + i, signal) };
        }
    }
    // SAFETY: every slot in `warm..n` was written in the loop above.
    Ok(unsafe { out.finish() })
}

/// Unique Three River Bottom (TA-Lib CDLUNIQUE3RIVER): a long black, a black harami with
/// a new low, then a small white opening above the 2nd low — bullish `100`. Lookback 12.
pub(super) fn cdl_unique3river_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], origin: usize, reserved: Vec<f64>, mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    let lb = BODY_SHORT.avg_period.max(BODY_LONG.avg_period) + 2;
    let settings = [BODY_LONG, BODY_SHORT];
    let averages = super::Averages::new(settings, o, h, l, c, origin, mem)?;
    let view = averages.views(settings);
    Ok(each_bar(lb, o, h, l, c, reserved, |i| {
        if color(o, c, i - 2) < 0.0
            && color(o, c, i - 1) < 0.0
            && c[i - 1] > c[i - 2]
            && o[i - 1] <= o[i - 2]
            && l[i - 1] < l[i - 2]
            && color(o, c, i) > 0.0
            && o[i] > l[i - 1]
            && realbody(o, c, i - 2) > view.get(0, i - 2)
            && realbody(o, c, i) < view.get(1, i)
        {
            100.0
        } else {
            0.0
        }
    }))
}

/// Gapping Side-by-Side White Lines (TA-Lib CDLGAPSIDESIDEWHITE): two same-size white
/// candles with the same open, gapping the same way off the 1st. `+100` for an up-gap,
/// `-100` for a down-gap. Lookback 7.
pub(super) fn cdl_gapsidesidewhite_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], origin: usize, reserved: Vec<f64>, mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    let lb = NEAR.avg_period.max(EQUAL.avg_period) + 2;
    each_bar_avg_n::<2, 3, P>([NEAR, EQUAL], lb, o, h, l, c, origin, reserved, mem, |i, hist| {
        let up = realbody_gap_up(o, c, i - 1, i - 2) && realbody_gap_up(o, c, i, i - 2);
        let down = realbody_gap_down(o, c, i - 1, i - 2) && realbody_gap_down(o, c, i, i - 2);
        let near = hist[1][0]; // NEAR at i-1
        let eq = hist[1][1]; // EQUAL at i-1
        if (up || down)
            && color(o, c, i - 1) > 0.0
            && color(o, c, i) > 0.0
            && realbody(o, c, i) >= realbody(o, c, i - 1) - near
            && realbody(o, c, i) <= realbody(o, c, i - 1) + near
            && o[i] >= o[i - 1] - eq
            && o[i] <= o[i - 1] + eq
        {
            if up {
                100.0
            } else {
                -100.0
            }
        } else {
            0.0
        }
    })
}

/// Tasuki Gap (TA-Lib CDLTASUKIGAP): a gap, a candle, then an opposite candle opening
/// within and closing back into the gap with a similar body. `color(1st of pair)·100`.
/// Lookback 7.
pub(super) fn cdl_tasukigap_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], origin: usize, reserved: Vec<f64>, mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    let lb = NEAR.avg_period + 2;
    // Tasuki Gap only reads NEAR at i-1, and only once the gap / colour geometry passes.
    let near = candle_average_series(NEAR, o, h, l, c, origin, mem)?;
    Ok(each_bar(lb, o, h, l, c, reserved, |i| {
        let c1 = if c[i - 1] >= o[i - 1] { 1.0 } else { -1.0 };
        let c0 = if c[i] >= o[i] { 1.0 } else { -1.0 };
        let up = c1 > 0.0
            && c0 < 0.0
            && realbody_gap_up(o, c, i - 1, i - 2)
            && o[i] < c[i - 1]
            && o[i] > o[i - 1]
            && c[i] < o[i - 1]
            && c[i] > c[i - 2].max(o[i - 2]);
        let down = c1 < 0.0
            && c0 > 0.0
            && realbody_gap_down(o, c, i - 1, i - 2)
            && o[i] < o[i - 1]
            && o[i] > c[i - 1]
            && c[i] > o[i - 1]
            && c[i] < c[i - 2].min(o[i - 2]);
        if (up || down) && (realbody(o, c, i - 1) - realbody(o, c, i)).abs() < near[i - 1] {
            c1 * 100.0
        } else {
            0.0
        }
    }))
}

/// Three Stars in the South (TA-Lib CDL3STARSINSOUTH): a long black with a long lower
/// shadow, a smaller black holding above the prior low, then a small black marubozu
/// inside the 2nd's range — bullish reversal `100`. Lookback 12.
pub(super) fn cdl_3starsinsouth_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], origin: usize, reserved: Vec<f64>, mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    let lb = SHADOW_VERY_SHORT
        .avg_period
        .max(SHADOW_LONG.avg_period)
        .max(BODY_LONG.avg_period)
        .max(BODY_SHORT.avg_period)
        + 2;
    let body_long = candle_average_series(BODY_LONG, o, h, l, c, origin, mem)?;
    let body_short = candle_average_series(BODY_SHORT, o, h, l, c, origin, mem)?;
    let shadow_long = candle_average_series(SHADOW_LONG, o, h, l, c, origin, mem)?;
    let shadow_very_short = candle_average_series(SHADOW_VERY_SHORT, o, h, l, c, origin, mem)?;
    Ok(each_bar(lb, o, h, l, c, reserved, |i| {
        if color(o, c, i - 2) < 0.0
            && color(o, c, i - 1) < 0.0
            && color(o, c, i) < 0.0
            && realbody(o, c, i - 2) > body_long[i - 2]
            && lowershadow(o, l, c, i - 2) > shadow_long[i - 2]
            && realbody(o, c, i - 1) < realbody(o, c, i - 2)
            && o[i - 1] > c[i - 2]
            && o[i - 1] <= h[i - 2]
            && l[i - 1] < c[i - 2]
            && l[i - 1] >= l[i - 2]
            && lowershadow(o, l, c, i - 1) > shadow_very_short[i - 1]
            && realbody(o, c, i) < body_short[i]
            && lowershadow(o, l, c, i) < shadow_very_short[i]
            && uppershadow(o, h, c, i) < shadow_very_short[i]
            && l[i] > l[i - 1]
            && h[i] < h[i - 1]
        {
            100.0
        } else {
            0.0
        }
    }))
}
