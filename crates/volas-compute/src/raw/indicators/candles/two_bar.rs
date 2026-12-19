//! Two-bar candlestick patterns.

use super::{
    Averages, CandleMem, Price,
    candle_average_at, candle_average_series, candle_gap_down, candle_gap_up, color, each_bar, each_bar_avg2,
    lowershadow, realbody, realbody_gap_down, realbody_gap_up, uppershadow, BODY_DOJI, BODY_LONG,
    BODY_SHORT, EQUAL, SHADOW_VERY_SHORT,
};

// Two-bar patterns reference candle averages at the current and prior bar; `each_bar_avg2`
// hands both (`cur[k]` = average at `i`, `prev[k]` = at `i-1`).

/// Engulfing (TA-Lib CDLENGULFING): the 2nd real body engulfs the 1st of the opposite
/// colour. `color(i)·100` for a strict engulf, `color(i)·80` when a boundary just
/// touches, else 0. Lookback 2.
pub(super) fn cdl_engulfing_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], _origin: usize, reserved: Vec<f64>, _mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    Ok(each_bar(2, o, h, l, c, reserved, |i| {
        let previous = i - 1;
        let (open, close) = (o[i], c[i]);
        let (previous_open, previous_close) = (o[previous], c[previous]);
        let white = close >= open;
        if white == (previous_close >= previous_open) {
            return 0.0;
        }
        let (low, high, prior_low, prior_high) = if white {
            (open, close, previous_close, previous_open)
        } else {
            (close, open, previous_open, previous_close)
        };
        let strict_low = low < prior_low;
        let strict_high = high > prior_high;
        let strength = if strict_low && strict_high {
            100.0
        } else if (strict_low && high == prior_high) || (strict_high && low == prior_low) {
            80.0
        } else {
            return 0.0;
        };
        if white { strength } else { -strength }
    }))
}

/// Harami reversal signal: signed `100` when strictly contained, signed `80`
/// when a boundary touches, and positive zero when there is no containment.
/// Apply direction only to a signal, as TA-Lib does with integer output codes.
#[inline]
fn harami_signal<P: Price>(o: &[P], c: &[P], i: usize) -> f64 {
    let (hi, lo) = (o[i].max(c[i]), o[i].min(c[i]));
    let (prev_hi, prev_lo) = (o[i - 1].max(c[i - 1]), o[i - 1].min(c[i - 1]));
    if hi < prev_hi && lo > prev_lo {
        -color(o, c, i - 1) * 100.0
    } else if hi <= prev_hi && lo >= prev_lo {
        -color(o, c, i - 1) * 80.0
    } else {
        0.0
    }
}

/// Harami (TA-Lib CDLHARAMI): a long body followed by a short body contained within it.
/// `-color(prev)·{100 strict | 80 touching}` (reversal against the 1st bar's colour) or
/// 0. Lookback 11.
pub(super) fn cdl_harami_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], origin: usize, reserved: Vec<f64>, mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    let lb = BODY_SHORT.avg_period.max(BODY_LONG.avg_period) + 1;
    each_bar_avg2([BODY_LONG, BODY_SHORT], lb, o, h, l, c, origin, reserved, mem, |i, cur, prev| {
        if realbody(o, c, i - 1) > prev[0] && realbody(o, c, i) <= cur[1] {
            harami_signal(o, c, i)
        } else {
            0.0
        }
    })
}

/// Harami Cross (TA-Lib CDLHARAMICROSS): a harami whose 2nd body is a doji. Lookback 11.
pub(super) fn cdl_haramicross_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], origin: usize, reserved: Vec<f64>, mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    let lb = BODY_DOJI.avg_period.max(BODY_LONG.avg_period) + 1;
    each_bar_avg2([BODY_LONG, BODY_DOJI], lb, o, h, l, c, origin, reserved, mem, |i, cur, prev| {
        if realbody(o, c, i - 1) > prev[0] && realbody(o, c, i) <= cur[1] {
            harami_signal(o, c, i)
        } else {
            0.0
        }
    })
}

/// Piercing (TA-Lib CDLPIERCING): a long black candle then a long white candle that
/// opens below the prior low and closes back above the prior body's midpoint — bullish
/// `100`. Lookback 11.
pub(super) fn cdl_piercing_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], origin: usize, reserved: Vec<f64>, mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    let lb = BODY_LONG.avg_period + 1;
    let body_long = candle_average_series(BODY_LONG, o, h, l, c, origin, mem)?; // read at i-1 and i
    Ok(each_bar(lb, o, h, l, c, reserved, |i| {
        let prev_body = realbody(o, c, i - 1);
        if c[i - 1] < o[i - 1]
            && prev_body > body_long[i - 1]
            && c[i] >= o[i]
            && realbody(o, c, i) > body_long[i]
            && o[i] < l[i - 1]
            && c[i] < o[i - 1]
            && c[i] > c[i - 1] + prev_body * 0.5
        {
            100.0
        } else {
            0.0
        }
    }))
}

/// Dark Cloud Cover (TA-Lib CDLDARKCLOUDCOVER): a long white candle then a black candle
/// that opens above the prior high and closes into the prior body by at least
/// `penetration` (default 0.5) — bearish `-100`. Lookback 11.
#[allow(clippy::too_many_arguments)]
pub(super) fn cdl_darkcloudcover_raw<P: Price>(
    o: &[P],
    h: &[P],
    l: &[P],
    c: &[P],
    penetration: f64,
    origin: usize, reserved: Vec<f64>, mem: &mut CandleMem<'_, '_, '_>,
) -> volas_core::Result<Vec<f64>> {
    let lb = BODY_LONG.avg_period + 1;
    let body_long = candle_average_series(BODY_LONG, o, h, l, c, origin, mem)?; // read at i-1
    Ok(each_bar(lb, o, h, l, c, reserved, |i| {
        let prev_body = realbody(o, c, i - 1);
        if c[i - 1] >= o[i - 1]
            && prev_body > body_long[i - 1]
            && c[i] < o[i]
            && o[i] > h[i - 1]
            && c[i] > o[i - 1]
            && c[i] < c[i - 1] - prev_body * penetration
        {
            -100.0
        } else {
            0.0
        }
    }))
}

/// Doji Star (TA-Lib CDLDOJISTAR): a long body then a doji gapping in the body's
/// direction. `-color(prev)·100` (potential reversal) or 0. Lookback 11.
pub(super) fn cdl_dojistar_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], origin: usize, reserved: Vec<f64>, mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    let lb = BODY_DOJI.avg_period.max(BODY_LONG.avg_period) + 1;
    let long = candle_average_series(BODY_LONG, o, h, l, c, origin, mem)?;
    Ok(each_bar(lb, o, h, l, c, reserved, |i| {
        let prior = i - 1;
        let direction = color(o, c, prior);
        let star = if direction > 0.0 {
            realbody_gap_up(o, c, i, prior)
        } else {
            realbody_gap_down(o, c, i, prior)
        };
        if star
            && realbody(o, c, prior) > long[prior]
            && realbody(o, c, i) <= candle_average_at(BODY_DOJI, o, h, l, c, i)
        {
            -direction * 100.0
        } else {
            0.0
        }
    }))
}

/// Homing Pigeon (TA-Lib CDLHOMINGPIGEON): two black candles, the 2nd short body inside
/// the 1st long body — bullish `100`. Lookback 11.
pub(super) fn cdl_homingpigeon_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], _origin: usize, reserved: Vec<f64>, _mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    let lb = BODY_SHORT.avg_period.max(BODY_LONG.avg_period) + 1;
    Ok(each_bar(lb, o, h, l, c, reserved, |i| {
        let prior = i - 1;
        if c[prior] < c[i]
            && c[i] < o[i]
            && o[i] < o[prior]
            && realbody(o, c, prior) > candle_average_at(BODY_LONG, o, h, l, c, prior)
            && realbody(o, c, i) <= candle_average_at(BODY_SHORT, o, h, l, c, i)
        {
            100.0
        } else {
            0.0
        }
    }))
}

/// Matching Low (TA-Lib CDLMATCHINGLOW): two black candles with equal closes — bullish
/// `100`. Lookback 6 (Equal average).
pub(super) fn cdl_matchinglow_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], origin: usize, reserved: Vec<f64>, mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    let lb = EQUAL.avg_period + 1;
    each_bar_avg2([EQUAL], lb, o, h, l, c, origin, reserved, mem, |i, _cur, prev| {
        let eq = prev[0];
        if color(o, c, i - 1) < 0.0
            && color(o, c, i) < 0.0
            && c[i] <= c[i - 1] + eq
            && c[i] >= c[i - 1] - eq
        {
            100.0
        } else {
            0.0
        }
    })
}

/// In-Neck (TA-Lib CDLINNECK): a long black candle then a white candle closing just into
/// the prior body (≈ prior close) — bearish continuation `-100`. Lookback 11.
pub(super) fn cdl_inneck_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], origin: usize, reserved: Vec<f64>, mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    let lb = EQUAL.avg_period.max(BODY_LONG.avg_period) + 1;
    // In-Neck reads both BodyLong and Equal at i-1 only.
    let body_long = candle_average_series(BODY_LONG, o, h, l, c, origin, mem)?;
    let equal = candle_average_series(EQUAL, o, h, l, c, origin, mem)?;
    Ok(each_bar(lb, o, h, l, c, reserved, |i| {
        if c[i - 1] < o[i - 1]
            && realbody(o, c, i - 1) > body_long[i - 1]
            && c[i] >= o[i]
            && o[i] < l[i - 1]
            && c[i] <= c[i - 1] + equal[i - 1]
            && c[i] >= c[i - 1]
        {
            -100.0
        } else {
            0.0
        }
    }))
}

/// On-Neck (TA-Lib CDLONNECK): a long black candle then a white candle closing ≈ the
/// prior low — bearish continuation `-100`. Lookback 11.
pub(super) fn cdl_onneck_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], _origin: usize, reserved: Vec<f64>, _mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    let lb = EQUAL.avg_period.max(BODY_LONG.avg_period) + 1;
    Ok(each_bar(lb, o, h, l, c, reserved, |i| {
        let prior = i - 1;
        if c[prior] < o[prior] && c[i] >= o[i] && o[i] < l[prior]
            && realbody(o, c, prior) > candle_average_at(BODY_LONG, o, h, l, c, prior)
        {
            let eq = candle_average_at(EQUAL, o, h, l, c, prior);
            if c[i] <= l[prior] + eq && c[i] >= l[prior] - eq {
                return -100.0;
            }
        }
        0.0
    }))
}

/// Thrusting (TA-Lib CDLTHRUSTING): a long black candle then a white candle closing into
/// the prior body but below its midpoint — bearish continuation `-100`. Lookback 11.
pub(super) fn cdl_thrusting_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], _origin: usize, reserved: Vec<f64>, _mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    let lb = EQUAL.avg_period.max(BODY_LONG.avg_period) + 1;
    Ok(each_bar(lb, o, h, l, c, reserved, |i| {
        let previous = i - 1;
        if color(o, c, previous) < 0.0 && color(o, c, i) > 0.0 && o[i] < l[previous] {
            let body = realbody(o, c, previous);
            if c[i] <= c[previous] + body * 0.5
                && body > candle_average_at(BODY_LONG, o, h, l, c, previous)
                && c[i] > c[previous] + candle_average_at(EQUAL, o, h, l, c, previous)
            {
                return -100.0;
            }
        }
        0.0
    }))
}

/// Kicking (TA-Lib CDLKICKING): two opposite-colour marubozu separated by a gap in the
/// 2nd's direction. `color(i)·100`. Lookback 11.
pub(super) fn cdl_kicking_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], _origin: usize, reserved: Vec<f64>, _mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    Ok(kicking::<false, P>(o, h, l, c, reserved))
}

/// Kicking-by-Length (TA-Lib CDLKICKINGBYLENGTH): a kicking whose signal takes the colour
/// of the *longer* marubozu. `color(longer)·100`. Lookback 11.
pub(super) fn cdl_kickingbylength_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], _origin: usize, reserved: Vec<f64>, _mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    Ok(kicking::<true, P>(o, h, l, c, reserved))
}

fn kicking<const BY_LENGTH: bool, P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], reserved: Vec<f64>) -> Vec<f64> {
    let lb = SHADOW_VERY_SHORT.avg_period.max(BODY_LONG.avg_period) + 1;
    let marubozu = |i| {
        realbody(o, c, i) > candle_average_at(BODY_LONG, o, h, l, c, i) && {
            let short = candle_average_at(SHADOW_VERY_SHORT, o, h, l, c, i);
            uppershadow(o, h, c, i) < short && lowershadow(o, l, c, i) < short
        }
    };
    each_bar(lb, o, h, l, c, reserved, |i| {
        let direction = color(o, c, i);
        let prior = i - 1;
        if direction == color(o, c, prior) {
            return 0.0;
        }
        let gap = if direction > 0.0 { candle_gap_up(h, l, i, prior) } else { candle_gap_down(h, l, i, prior) };
        if gap && marubozu(prior) && marubozu(i) {
            if BY_LENGTH {
                let longer = if realbody(o, c, i) > realbody(o, c, i - 1) {
                    i
                } else {
                    prior
                };
                color(o, c, longer) * 100.0
            } else {
                direction * 100.0
            }
        } else {
            0.0
        }
    })
}

/// Separating Lines (TA-Lib CDLSEPARATINGLINES): opposite-colour candles sharing an open,
/// the 2nd a belt-hold long body — continuation `color(i)·100`. Lookback 11.
pub(super) fn cdl_separatinglines_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], origin: usize, reserved: Vec<f64>, mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    let lb = SHADOW_VERY_SHORT
        .avg_period
        .max(BODY_LONG.avg_period)
        .max(EQUAL.avg_period)
        + 1;
    each_bar_avg2(
        [BODY_LONG, SHADOW_VERY_SHORT, EQUAL],
        lb,
        o,
        h,
        l,
        c, origin,
        reserved, mem, |i, cur, prev| {
            let eq = prev[2];
            let vs = cur[1];
            let belt_hold = (color(o, c, i) > 0.0 && lowershadow(o, l, c, i) < vs)
                || (color(o, c, i) < 0.0 && uppershadow(o, h, c, i) < vs);
            if color(o, c, i - 1) == -color(o, c, i)
                && o[i] <= o[i - 1] + eq
                && o[i] >= o[i - 1] - eq
                && realbody(o, c, i) > cur[0]
                && belt_hold
            {
                color(o, c, i) * 100.0
            } else {
                0.0
            }
        },
    )
}

/// Counterattack (TA-Lib CDLCOUNTERATTACK): two long opposite-colour candles with equal
/// closes. `color(i)·100`. Lookback 11.
pub(super) fn cdl_counterattack_raw<P: Price>(o: &[P], h: &[P], l: &[P], c: &[P], origin: usize, reserved: Vec<f64>, mem: &mut CandleMem<'_, '_, '_>) -> volas_core::Result<Vec<f64>> {
    let lb = EQUAL.avg_period.max(BODY_LONG.avg_period) + 1;
    let averages = Averages::new([BODY_LONG], o, h, l, c, origin, mem)?;
    let long = averages.views([BODY_LONG]);
    Ok(each_bar(lb, o, h, l, c, reserved, |i| {
        let prior = i - 1;
        let direction = color(o, c, i);
        if direction != color(o, c, prior)
            && realbody(o, c, prior) > long.get(0, prior)
            && realbody(o, c, i) > long.get(0, i)
        {
            let eq = candle_average_at(EQUAL, o, h, l, c, prior);
            if c[i] <= c[prior] + eq && c[i] >= c[prior] - eq {
                return direction * 100.0;
            }
        }
        0.0
    }))
}
