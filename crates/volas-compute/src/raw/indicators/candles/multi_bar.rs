//! Four- and five-bar candlestick patterns.

use super::{
    CandleMem, Price,
    candle_average_at, candle_average_series, color, each_bar, each_bar_avg_n, lowershadow, realbody,
    realbody_gap_down, realbody_gap_up, uppershadow, BODY_LONG, BODY_SHORT, NEAR,
    SHADOW_VERY_SHORT,
};

/// Three-Line Strike (TA-Lib CDL3LINESTRIKE): three same-colour candles in a row, each
/// opening near the prior body, then a 4th opposite candle that engulfs the move.
/// `color(3rd)·100`. Lookback 8 (4-bar window + Near).
pub(super) fn cdl_3linestrike_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], _origin: usize, reserved: Vec<f64>, _mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    let lb = NEAR.avg_period + 3;
    Ok(each_bar(lb, o, h, l, c, reserved, |i| {
        let c3_white = c[i - 3] >= o[i - 3];
        let c2_white = c[i - 2] >= o[i - 2];
        let c1_white = c[i - 1] >= o[i - 1];
        let c0_white = c[i] >= o[i];
        let same_run = c3_white == c2_white && c2_white == c1_white && c0_white != c1_white;
        if same_run
            && ((c1_white
                && c[i - 1] > c[i - 2]
                && c[i - 2] > c[i - 3]
                && o[i] > c[i - 1]
                && c[i] < o[i - 3])
                || (!c1_white
                    && c[i - 1] < c[i - 2]
                    && c[i - 2] < c[i - 3]
                    && o[i] < c[i - 1]
                    && c[i] > o[i - 3]))
        {
            let a3 = candle_average_at(NEAR, o, h, l, c, i - 3);
            let body3_lo = o[i - 3].min(c[i - 3]);
            let body3_hi = o[i - 3].max(c[i - 3]);
            let body2_lo = o[i - 2].min(c[i - 2]);
            let body2_hi = o[i - 2].max(c[i - 2]);
            if o[i - 2] >= body3_lo - a3 && o[i - 2] <= body3_hi + a3
            {
                let a2 = candle_average_at(NEAR, o, h, l, c, i - 2);
                if o[i - 1] >= body2_lo - a2 && o[i - 1] <= body2_hi + a2 {
                    return if c1_white { 100.0 } else { -100.0 };
                }
            }
        }
        0.0
    }))
}

/// Breakaway (TA-Lib CDLBREAKAWAY): a long body, a gap, two more in the same direction,
/// then a 5th opposite candle closing back into the gap. `color(i)·100`. Lookback 14.
pub(super) fn cdl_breakaway_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], origin: usize, reserved: Vec<f64>, mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    let lb = BODY_LONG.avg_period + 4;
    let body_long = candle_average_series(BODY_LONG, o, h, l, c, origin, mem)?; // read at i-4
    Ok(each_bar(lb, o, h, l, c, reserved, |i| {
        let first_white = c[i - 4] >= o[i - 4];
        let same_direction = (c[i - 3] >= o[i - 3]) == first_white
            && (c[i - 1] >= o[i - 1]) == first_white
            && (c[i] >= o[i]) != first_white;
        if same_direction && realbody(o, c, i - 4) > body_long[i - 4] {
            if !first_white
                && realbody_gap_down(o, c, i - 3, i - 4)
                && h[i - 2] < h[i - 3]
                && l[i - 2] < l[i - 3]
                && h[i - 1] < h[i - 2]
                && l[i - 1] < l[i - 2]
                && c[i] > o[i - 3]
                && c[i] < c[i - 4]
            {
                100.0
            } else if first_white
                && realbody_gap_up(o, c, i - 3, i - 4)
                && h[i - 2] > h[i - 3]
                && l[i - 2] > l[i - 3]
                && h[i - 1] > h[i - 2]
                && l[i - 1] > l[i - 2]
                && c[i] < o[i - 3]
                && c[i] > c[i - 4]
            {
                -100.0
            } else {
                0.0
            }
        } else {
            0.0
        }
    }))
}

/// Ladder Bottom (TA-Lib CDLLADDERBOTTOM): three falling black candles, a 4th black with
/// an upper shadow, then a white candle closing above the 4th's high — bullish `100`.
/// Lookback 14.
pub(super) fn cdl_ladderbottom_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], origin: usize, reserved: Vec<f64>, mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    let lb = SHADOW_VERY_SHORT.avg_period + 4;
    let shadow_very_short = candle_average_series(SHADOW_VERY_SHORT, o, h, l, c, origin, mem)?;
    Ok(each_bar(lb, o, h, l, c, reserved, |i| {
        if color(o, c, i - 4) < 0.0
            && color(o, c, i - 3) < 0.0
            && color(o, c, i - 2) < 0.0
            && o[i - 4] > o[i - 3]
            && o[i - 3] > o[i - 2]
            && c[i - 4] > c[i - 3]
            && c[i - 3] > c[i - 2]
            && color(o, c, i - 1) < 0.0
            && uppershadow(o, h, c, i - 1) > shadow_very_short[i - 1]
            && color(o, c, i) > 0.0
            && o[i] > o[i - 1]
            && c[i] > h[i - 1]
        {
            100.0
        } else {
            0.0
        }
    }))
}

/// Concealing Baby Swallow (TA-Lib CDLCONCEALBABYSWALL): two black marubozu, a 3rd black
/// gapping down with an upper shadow into the 2nd body, then a 4th black engulfing the
/// 3rd including its shadows — bullish `100`. Lookback 13.
pub(super) fn cdl_concealbabyswall_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], origin: usize, reserved: Vec<f64>, mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    let lb = SHADOW_VERY_SHORT.avg_period + 3;
    each_bar_avg_n::<1, 4, P>([SHADOW_VERY_SHORT], lb, o, h, l, c, origin, reserved, mem, |i, hist| {
        // SHADOW_VERY_SHORT average at bar `i-lag`.
        let marubozu = |bar: usize, lag: usize| {
            uppershadow(o, h, c, bar) < hist[lag][0] && lowershadow(o, l, c, bar) < hist[lag][0]
        };
        if color(o, c, i - 3) < 0.0
            && color(o, c, i - 2) < 0.0
            && color(o, c, i - 1) < 0.0
            && color(o, c, i) < 0.0
            && marubozu(i - 3, 3)
            && marubozu(i - 2, 2)
            && realbody_gap_down(o, c, i - 1, i - 2)
            && uppershadow(o, h, c, i - 1) > hist[1][0] // SHADOW_VERY_SHORT at i-1
            && h[i - 1] > c[i - 2]
            && h[i] > h[i - 1]
            && l[i] < l[i - 1]
        {
            100.0
        } else {
            0.0
        }
    })
}

/// Mat Hold (TA-Lib CDLMATHOLD): a long white, three small holding candles (penetrating
/// the 1st body by less than `penetration`, default 0.5), then a white breakout closing
/// above the reaction highs — bullish continuation `100`. Lookback 14.
#[allow(clippy::too_many_arguments)]
pub(super) fn cdl_mathold_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], penetration: f64, origin: usize, reserved: Vec<f64>, mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    let lb = BODY_SHORT.avg_period.max(BODY_LONG.avg_period) + 4;
    each_bar_avg_n::<2, 5, P>([BODY_LONG, BODY_SHORT], lb, o, h, l, c, origin, reserved, mem, |i, hist| {
        let floor = c[i - 4] - realbody(o, c, i - 4) * penetration;
        if realbody(o, c, i - 4) > hist[4][0] // BODY_LONG at i-4
            && realbody(o, c, i - 3) < hist[3][1] // BODY_SHORT at i-3
            && realbody(o, c, i - 2) < hist[2][1] // BODY_SHORT at i-2
            && realbody(o, c, i - 1) < hist[1][1] // BODY_SHORT at i-1
            && color(o, c, i - 4) > 0.0
            && color(o, c, i - 3) < 0.0
            && color(o, c, i) > 0.0
            && realbody_gap_up(o, c, i - 3, i - 4)
            && o[i - 2].min(c[i - 2]) < c[i - 4]
            && o[i - 1].min(c[i - 1]) < c[i - 4]
            && o[i - 2].min(c[i - 2]) > floor
            && o[i - 1].min(c[i - 1]) > floor
            && o[i - 2].max(c[i - 2]) < o[i - 3]
            && o[i - 1].max(c[i - 1]) < o[i - 2].max(c[i - 2])
            && o[i] > c[i - 1]
            && c[i] > h[i - 3].max(h[i - 2]).max(h[i - 1])
        {
            100.0
        } else {
            0.0
        }
    })
}

/// Rising/Falling Three Methods (TA-Lib CDLRISEFALL3METHODS): a long body, three small
/// counter-trend bodies holding within its range, then a long body resuming the trend.
/// `color(1st)·100`. Lookback 14. (The `*color` multiplier handles both directions.)
pub(super) fn cdl_risefall3methods_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], _origin: usize, reserved: Vec<f64>, _mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    let lb = BODY_SHORT.avg_period.max(BODY_LONG.avg_period) + 4;
    Ok(each_bar(lb, o, h, l, c, reserved, |i| {
        let dir = color(o, c, i - 4);
        let within = |k: usize| o[k].min(c[k]) < h[i - 4] && o[k].max(c[k]) > l[i - 4];
        let average = |setting, bar| candle_average_at(setting, o, h, l, c, bar);
        if color(o, c, i) == dir
            && color(o, c, i - 3) == -dir
            && color(o, c, i - 2) == -dir
            && color(o, c, i - 1) == -dir
            && within(i - 3)
            && within(i - 2)
            && within(i - 1)
            && c[i - 2] * dir < c[i - 3] * dir
            && c[i - 1] * dir < c[i - 2] * dir
            && o[i] * dir > c[i - 1] * dir
            && c[i] * dir > c[i - 4] * dir
            && realbody(o, c, i - 4) > average(BODY_LONG, i - 4)
            && (i - 3..i).all(|j| realbody(o, c, j) < average(BODY_SHORT, j))
            && realbody(o, c, i) > average(BODY_LONG, i)
        {
            100.0 * dir
        } else {
            0.0
        }
    }))
}

/// Upside/Downside Gap Three Methods (TA-Lib CDLXSIDEGAP3METHODS): two same-colour bodies
/// with a gap, then an opposite candle filling the gap (opening in the 2nd body, closing
/// in the 1st). `color(1st)·100`. Lookback 2.
pub(super) fn cdl_xsidegap3methods_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], _origin: usize, reserved: Vec<f64>, _mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    Ok(each_bar(2, o, h, l, c, reserved, |i| {
        let up = color(o, c, i - 2) > 0.0 && realbody_gap_up(o, c, i - 1, i - 2);
        let down = color(o, c, i - 2) < 0.0 && realbody_gap_down(o, c, i - 1, i - 2);
        if color(o, c, i - 2) == color(o, c, i - 1)
            && color(o, c, i - 1) == -color(o, c, i)
            && o[i] < o[i - 1].max(c[i - 1])
            && o[i] > o[i - 1].min(c[i - 1])
            && c[i] < o[i - 2].max(c[i - 2])
            && c[i] > o[i - 2].min(c[i - 2])
            && (up || down)
        {
            color(o, c, i - 2) * 100.0
        } else {
            0.0
        }
    }))
}

/// Hikkake (TA-Lib CDLHIKKAKE): an inside bar then a breakout (`±100`), optionally
/// confirmed within the next 3 bars by a close beyond the inside bar's extreme (`±200`).
/// Stateful (carries the pending setup across bars). Lookback 5.
pub(super) fn cdl_hikkake_raw<P: Price>(_o: &[P], h: &[P], l: &[P], c: &[P], _origin: usize, reserved: Vec<f64>, _mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    let n = c.len();
    let mut out = crate::buf::OutBuf::from_reserved(reserved, n, 5);
    if n <= 5 {
        // SAFETY: `n <= 5`, so every slot is initialized by warm-up.
        return Ok(unsafe { out.finish() });
    }
    let (mut prev_high, mut prev_low) = (h[1], l[1]);
    let mut inside = prev_high < h[0] && prev_low > l[0];
    // Carry the inside bar's confirming price until the setup expires.
    let (mut expires, mut confirmation, mut threshold) = (0, 0.0, P::NAN);
    let bars = h[2..n].iter().zip(&l[2..n]).zip(&c[2..]);
    for (i, ((&high, &low), &close)) in (2..).zip(bars) {
        let signal = if inside && high < prev_high && low < prev_low {
            (expires, confirmation, threshold) = (i + 3, 200.0, prev_high);
            100.0
        } else if inside && high > prev_high && low > prev_low {
            (expires, confirmation, threshold) = (i + 3, -200.0, prev_low);
            -100.0
        } else if i <= expires && if confirmation > 0.0 { close > threshold } else { close < threshold } {
            expires = 0;
            confirmation
        } else {
            0.0
        };
        inside = high < prev_high && low > prev_low;
        (prev_high, prev_low) = (high, low);
        if i >= 5 {
            // SAFETY: `i` numbers the rows of `h[2..n]`, so `i < n`, the buffer's length.
            unsafe { out.set(i, signal) };
        }
    }
    // SAFETY: every slot in `5..n` was written in the loop above.
    Ok(unsafe { out.finish() })
}

/// Modified Hikkake (TA-Lib CDLHIKKAKEMOD): a stricter hikkake — two nested inside bars
/// with the middle bar closing near its extreme — then the breakout (`±100`) and optional
/// 3-bar confirmation (`±200`). Stateful. Lookback 10.
pub(super) fn cdl_hikkakemod_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], origin: usize, reserved: Vec<f64>, mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    let n = c.len();
    let start = NEAR.avg_period.max(1) + 5;
    if n <= start {
        // SAFETY: `warm == n`, so every slot is initialized.
        return Ok(unsafe { crate::buf::OutBuf::from_reserved(reserved, n, n).finish() });
    }
    let near = candle_average_series(NEAR, o, h, l, c, origin, mem)?; // read at i-2
    let setup = |i: usize| -> Option<f64> {
        let near = near[i - 2];
        if h[i - 2] < h[i - 3]
            && l[i - 2] > l[i - 3]
            && h[i - 1] < h[i - 2]
            && l[i - 1] > l[i - 2]
            && ((h[i] < h[i - 1] && l[i] < l[i - 1] && c[i - 2] <= l[i - 2] + near)
                || (h[i] > h[i - 1] && l[i] > l[i - 1] && c[i - 2] >= h[i - 2] - near))
        {
            Some(if h[i] < h[i - 1] { 100.0 } else { -100.0 })
        } else {
            None
        }
    };
    let confirm = |i: usize, idx: usize, res: f64| {
        idx != 0
            && i <= idx + 3
            && ((res > 0.0 && c[i] > h[idx - 1]) || (res < 0.0 && c[i] < l[idx - 1]))
    };
    // The stateful setup / confirmation runs from three bars before the first output.
    let (mut idx, mut res) = (0usize, 0.0_f64);
    let mut step = |i: usize| -> f64 {
        if let Some(r) = setup(i) {
            res = r;
            idx = i;
            r
        } else if confirm(i, idx, res) {
            idx = 0;
            res + res.signum() * 100.0
        } else {
            0.0
        }
    };
    for i in (start - 3)..start {
        step(i);
    }
    Ok(each_bar(start, o, h, l, c, reserved, step))
}

#[cfg(test)]
mod tests {

    /// The hikkake initial scan (`for i in 2..6`) only reaches its `i >= 5` output
    /// branches for a setup or confirmation landing exactly on bar 5 — which the long
    /// fuzz series (whose hikkakes occur later, in the continuation loop) never does.
    /// Both six-bar cases are derived directly from the setup/confirm geometry; full
    /// correctness vs TA-Lib is covered by the Python parity suite.
    #[test]
    fn hikkake_can_publish_a_setup_or_confirmation_on_the_first_output_bar() {
        use crate::raw::indicators::test_support::{budget, col, prop_options, values};
        let o = [10.0; 6];
        let c = [10.0; 6];
        // Setup detected at bar 5: inside bar at 3-4, then a bullish breakout at 5.
        let h_a = [20.0, 20.0, 20.0, 18.0, 16.0, 15.0];
        let l_a = [5.0, 5.0, 5.0, 8.0, 10.0, 7.0];
        let out_a = values(crate::indicators::cdl_hikkake(&col(&o), &col(&h_a), &col(&l_a), &col(&c), 0, prop_options(), &mut budget()).unwrap());
        assert_eq!(out_a[5], 100.0);
        // Setup at bar 3, then confirmed at bar 5 -> ±200 and the index resets.
        let c_b = [10.0, 10.0, 10.0, 10.0, 10.0, 20.0];
        let h_b = [20.0, 20.0, 18.0, 16.0, 17.0, 21.0];
        let l_b = [5.0, 5.0, 8.0, 6.0, 9.0, 19.0];
        let out_b = values(crate::indicators::cdl_hikkake(&col(&o), &col(&h_b), &col(&l_b), &col(&c_b), 0, prop_options(), &mut budget()).unwrap());
        assert_eq!(out_b[5], 200.0);
    }
}
