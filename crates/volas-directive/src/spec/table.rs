//! The command table: one [`CommandSpec`] per output line — a command and its canonical
//! sub-command — naming its parameters in order (the [`Arg`] constructor used for a slot
//! documents that parameter's domain), its operand slots, and its structural facts: the
//! history class, the lookback used to size retained history,
//! a row-position output, a resume reading past the lookback, and the resume it has.

use std::borrow::Cow;

use volas_compute::indicators::{CandleColumnPattern, candle_column_pattern};
use volas_compute::metadata as ind;
use volas_time::TimeFrame;

use super::*;

/// Bound argument `i` as a period / count, in reach arithmetic.
fn n(a: &[ArgValue], i: usize) -> Rows {
    Rows(a[i].as_usize())
}

/// `x - 1`, floored at 0 (the window-minus-one warm-up).
fn m1(x: Rows) -> Rows {
    x - 1
}

/// The lookback of the generic average at the `(period, matype)` slots `(p, m)`.
fn gml(a: &[ArgValue], p: usize, m: usize) -> Rows {
    Rows(ind::generic_ma_lookback(a[p].as_usize(), a[m].as_usize()))
}

fn ma_input_reach(a: &[ArgValue], p: usize, m: usize) -> Rows {
    Rows(ind::MaStage::new(a[p].as_usize(), a[m].as_usize()).map_or(0, |stage| stage.reach()))
}

/// `ma` at a recursive MA type runs as that average's own command (`TA_MA`'s dispatch:
/// EMA, DEMA, TEMA, KAMA, MAMA at its fixed 0.5 / 0.05 limits, T3 at its fixed 0.7
/// volume factor), so it resumes from that command's state.
fn ma_runs_as(a: &[ArgValue]) -> Option<(&'static str, Vec<ArgValue>)> {
    let p = ArgValue::Usize(a[0].as_usize());
    Some(match ind::generic_ma_type(a[0].as_usize(), a[1].as_usize()) {
        1 => ("ema", vec![p]),
        3 => ("dema", vec![p]),
        4 => ("tema", vec![p]),
        6 => ("kama", vec![p]),
        7 => ("mama", vec![ArgValue::F64(0.5), ArgValue::F64(0.05)]),
        8 => ("t3", vec![p, ArgValue::F64(0.7)]),
        _ => return None,
    })
}

// Dispatch and enumerate the same canonical output declarations.
macro_rules! command_outputs {
    ($owner:ident, $name:ident, $sub:ident) => {
        $owner! { ($name, $sub);

        // ma: period, matype.
        ("ma", &[None]) => { CommandSpec::line(const { &[p_req(), matype()] }, &["close"]).packed_ma()
            .averages(&[(0, 1)])
            .step()

            .runs_as(ma_runs_as)
            .lookback(|a| gml(a, 0, 1)) }
        ("ema" | "smma", &[None]) => { CommandSpec::line(const { &[p_req()] }, &["close"]).recursive().resume_rows(0).step().lookback(|a| m1(n(a, 0))) }
        // apo / ppo: fast period, slow period, matype — the later of the two averages.
        ("apo" | "ppo", &[None]) => {
            let spec = CommandSpec::line(const { &[p(12), p(26), matype()] }, &["close"])
                .averages(&[(0, 2), (1, 2)])
                .rows()
                .resume_inputs(|a| ma_input_reach(a, 0, 2).max(ma_input_reach(a, 1, 2)))
                .lookback(|a| gml(a, 0, 2).max(gml(a, 1, 2)));
            if $name == "apo" { spec.projected_difference() } else { spec }
        }
        // macdext: fast, fastmatype, slow, slowmatype[, signal, signalmatype]. Matypes
        // default to SMA (0), unlike macd's fixed EMA.
        ("macdext", &[None]) => { CommandSpec::line(const { &[p(12), matype(), p(26), matype()] }, &["close"])
            .averages(&[(0, 1), (2, 3)])
            .rows()
            .projected_difference()
            .resume_inputs(|a| ma_input_reach(a, 0, 1).max(ma_input_reach(a, 2, 3)))
            .lookback(|a| gml(a, 0, 1).max(gml(a, 2, 3))) }
        ("macdext", &[Some("signal"), Some("histogram")]) => {
            CommandSpec::line(const { &[p(12), matype(), p(26), matype(), p(9), matype()] }, &["close"])
                .averages(&[(0, 1), (2, 3), (4, 5)])
                .rows()
                .projected_difference()
                .lookback(|a| gml(a, 0, 1).max(gml(a, 2, 3)) + gml(a, 4, 5))
        }
        ("wma" | "trima", &[None]) => { CommandSpec::line(const { &[p_req()] }, &["close"]).packed_window().accumulating().step().lookback(|a| m1(n(a, 0))) }
        ("dema", &[None]) => { CommandSpec::line(const { &[p_req()] }, &["close"]).recursive().resume_rows(0).step().lookback(|a| 2 * m1(n(a, 0))) }
        ("tema", &[None]) => { CommandSpec::line(const { &[p_req()] }, &["close"]).recursive().resume_rows(0).step().lookback(|a| 3 * m1(n(a, 0))) }
        // TradingView moving averages.
        ("vwma", &[None]) => { CommandSpec::line(const { &[p_req()] }, &["close", "volume"]).accumulating().step().lookback(|a| m1(n(a, 0))) }
        // alma: period, offset (Gaussian peak position, [0,1]), sigma (>0, width).
        ("alma", &[None]) => { CommandSpec::line(const { &[p_req(), frange(0.85, 0.0, 1.0), fgt(6.0, 0.0)] }, &["close"]).packed_window()
            .lookback(|a| m1(n(a, 0))) }
        // hma = wma(…, round(√n)) over a series valid from n-1: n + round(√n) - 2.
        ("hma", &[None]) => { CommandSpec::line(const { &[p_req()] }, &["close"]).accumulating().step().lookback(|a| {
            let p = n(a, 0);
            m1(p) + m1(Rows((p.0 as f64).sqrt().round() as usize))
        }) }
        ("swma", &[None]) => { CommandSpec::line(&[], &["close"]).packed_window().fixed_lookback(3) }
        // t3: period, vfactor (volume factor, TA-Lib domain [0, 1]).
        ("t3", &[None]) => { CommandSpec::line(const { &[p_req(), frange(0.7, 0.0, 1.0)] }, &["close"])
            .recursive().resume_rows(0)
            .step()
            .lookback(|a| 6 * m1(n(a, 0))) }
        ("kama", &[None]) => { CommandSpec::line(const { &[p_req()] }, &["close"]).recursive().step().reads_past_lookback()
            .lookback(|a| Rows(ind::generic_ma_lookback(n(a, 0).0, 6))) }
        // mavp: min_period, max_period (each period value is clamped into this range),
        // matype; real defaults to close, periods is the required second series. min <=
        // max is cross-checked when binding. It warms up over the maximum period's MA.
        ("mavp", &[None]) => { CommandSpec::line(const { &[prange_req(), prange_req(), matype()] }, &["close", ""])
            .averages(&[(1, 2)])
            .rows()
            .resume_inputs(|a| {
                if ind::is_recursive_generic_ma(n(a, 1).0, n(a, 2).0) {
                    Rows(0) // the recursive stages share a complete-input tail of their own
                } else {
                    gml(a, 1, 2) + 1
                }
            })
            .lookback(|a| gml(a, 1, 2)) }
        // sar: acceleration factor, maximum factor — both non-negative (a negative
        // factor walks the stop away from price, producing garbage).
        ("sar", &[None]) => { CommandSpec::line(const { &[fmin(0.02, 0.0), fmin(0.2, 0.0)] }, &["high", "low"])
            .recursive()
            .step()
            .reads_past_lookback()
            .fixed_lookback(1) }
        // sarext: start (signed — negative means start short), offset_on_reverse
        // (>= 0), then long (init/step/max) + short (init/step/max), all >= 0.
        ("sarext", &[None]) => { CommandSpec::line(
            const { &[
                mult(0.0),
                fmin(0.0, 0.0),
                fmin(0.02, 0.0),
                fmin(0.02, 0.0),
                fmin(0.2, 0.0),
                fmin(0.02, 0.0),
                fmin(0.02, 0.0),
                fmin(0.2, 0.0),
            ] },
            &["high", "low"],
        )
        .recursive()
        .step()
        .reads_past_lookback()
        .fixed_lookback(1) }
        // macd: fast period, slow period[, signal period].
        ("macd", &[None]) => { CommandSpec::line(const { &[p(12), p(26)] }, &["close"]).recursive().resume_rows(0).step().lookback(|a| m1(n(a, 0).max(n(a, 1)))) }
        ("macd", &[Some("signal"), Some("histogram")]) => { CommandSpec::line(const { &[p(12), p(26), p(9)] }, &["close"])
            .recursive().resume_rows(0)
            .step()
            .lookback(|a| n(a, 0).max(n(a, 1)) + n(a, 2) - 2) }
        // macdfix: fast/slow fixed at 12/26; the line takes no args, the signal/histogram
        // take only the signal period.
        ("macdfix", &[None]) => { CommandSpec::line(&[], &["close"]).recursive().resume_rows(0).step().fixed_lookback(25) }
        ("macdfix", &[Some("signal"), Some("histogram")]) => {
            CommandSpec::line(const { &[p(9)] }, &["close"]).recursive().resume_rows(0).step().lookback(|a| 24 + n(a, 0))
        }
        // boll: period[, deviation multiplier (sign-free, TA-Lib nbdev)].
        ("boll", &[None]) => { CommandSpec::line(const { &[p(20)] }, &["close"]).accumulating().step().lookback(|a| m1(n(a, 0))) }
        ("boll", &[Some("upper"), Some("lower")]) => {
            CommandSpec::line(const { &[p2(20), mult(2.0)] }, &["close"]).accumulating().step().lookback(|a| m1(n(a, 0)))
        }
        ("bbw", &[None]) => { CommandSpec::line(const { &[p2(20)] }, &["close"]).accumulating().step().lookback(|a| m1(n(a, 0))) }
        ("accbands", &[None]) => { CommandSpec::line(const { &[p(20)] }, &["close"]).accumulating().step().lookback(|a| m1(n(a, 0))) }
        ("accbands", &[Some("upper"), Some("lower")]) => {
            CommandSpec::line(const { &[p(20)] }, &["high", "low"]).accumulating().step().lookback(|a| m1(n(a, 0)))
        }
        ("rsv", &[None]) => { CommandSpec::line(const { &[p_req()] }, &["high", "low", "close"]).packed_window().lookback(|a| m1(n(a, 0))) }
        // kdj: rsv period, K smoothing[, D smoothing], seed (a %K/%D percentage, so its
        // domain is [0, 100]).
        ("kdj", &[Some("k")]) => {
            CommandSpec::line(const { &[p(9), p(3), frange(50.0, 0.0, 100.0)] }, &["high", "low", "close"])
                .recursive()
                .resume_inputs(|a| m1(n(a, 0)).max(Rows(1)))
                .rows()
                .lookback(|a| n(a, 0) * 3)
        }
        ("kdj", &[Some("d"), Some("j")]) => {
            CommandSpec::line(const { &[p(9), p(3), p(3), frange(50.0, 0.0, 100.0)] }, &["high", "low", "close"])
                .recursive()
                .resume_inputs(|a| m1(n(a, 0)).max(Rows(1)))
                .rows()
                .lookback(|a| n(a, 0) * 3)
        }
        // rsi: required period — 14 is Wilder's original, but 2 / 9 / 21 / 25 are all
        // common, so there is no single dominant default.
        ("rsi", &[None]) => { CommandSpec::line(const { &[p_req()] }, &["close"]).recursive().step().lookback(|a| n(a, 0)) }
        // bbi = the mean of four SMAs: first value where the longest SMA's is.
        ("bbi", &[None]) => { CommandSpec::line(const { &[p(3), p(6), p(12), p(24)] }, &["close"])
            .accumulating()
            .step()
            .lookback(|a| m1(n(a, 0).max(n(a, 1)).max(n(a, 2)).max(n(a, 3)))) }
        ("tr", &[None]) => { CommandSpec::line(&[], &["high", "low", "close"]).packed_window().step().fixed_lookback(1) }
        ("atr", &[None]) => { CommandSpec::line(const { &[p_req()] }, &["high", "low", "close"]).recursive().step().resume_inputs(|_| Rows(0)).lookback(|a| n(a, 0)) }
        ("llv", &[None]) => { CommandSpec::line(const { &[p_req()] }, &["low"]).packed_window().step().lookback(|a| m1(n(a, 0))) }
        ("hhv", &[None]) => { CommandSpec::line(const { &[p_req()] }, &["high"]).packed_window().step().lookback(|a| m1(n(a, 0))) }
        // donchian: required period — 20 (Turtle) is common, but so are 10 / 55, so no
        // single dominant default.
        ("donchian", &[None]) => { CommandSpec::line(const { &[p_req()] }, &["high", "low"]).packed_window().lookback(|a| m1(n(a, 0))) }
        ("donchian", &[Some("upper")]) => { CommandSpec::line(const { &[p_req()] }, &["high"]).packed_window().step().lookback(|a| m1(n(a, 0))) }
        ("donchian", &[Some("lower")]) => { CommandSpec::line(const { &[p_req()] }, &["low"]).packed_window().step().lookback(|a| m1(n(a, 0))) }
        // hv: window (stddev of log returns — needs >= 2), bar time frame, trading days
        // per year (>= 1: 0/negative puts 0/NaN under sqrt), and minutes of trading per
        // day (1440: a 24 h market). The annualization is `exec::hv_annualization`.
        ("hv", &[None]) => { CommandSpec::line(
            const {
                &[
                    p2_req(),
                    time_frame(TimeFrame::Day1),
                    i64min(HV_TRADING_DAYS, 1),
                    session_minutes(HV_SESSION_MINUTES),
                ]
            },
            &["close"],
        )
        .accumulating()
        .step()
        .lookback(|a| n(a, 0)) }
        // increase: run length (>= 1), direction (+1 rising / -1 falling); k steps, each
        // reading a value and its predecessor.
        ("increase", &[None]) => { CommandSpec::line(const { &[p(1), one_of(1, &[-1, 1])] }, &["close"]).native_boolean().counted().step().lookback(|a| n(a, 0)) }
        // Group A non-TA-Lib indicators.
        // psy averages `n` rising flags, each reading a close and the one before it
        ("psy", &[None]) => { CommandSpec::line(const { &[p(12)] }, &["close"]).packed_window().lookback(|a| n(a, 0)) }
        // pvt / nvi / pvi are cumulative (lookback 0), carrying a running line.
        ("pvt" | "nvi" | "pvi", &[None]) => { CommandSpec::line(&[], &["close", "volume"]).recursive().step() }
        // dpo reads the SMA (n−1) and the close n/2+1 bars back: the later of the two.
        ("dpo", &[None]) => { CommandSpec::line(const { &[p_req()] }, &["close"])
            .accumulating()
            .step()
            .lookback(|a| m1(n(a, 0)).max(n(a, 0) / 2 + 1)) }
        ("cmf", &[None]) => { CommandSpec::line(const { &[p(20)] }, &["high", "low", "close", "volume"])
            .accumulating()
            .step()

            .lookback(|a| m1(n(a, 0))) }
        // chop's TR sum needs one prior close, so it warms up one bar past the window.
        ("chop", &[None]) => { CommandSpec::line(const { &[p2_req()] }, &["high", "low", "close"]).packed_window().lookback(|a| n(a, 0)) }
        // kst's slowest term is SMA15 over ROC30: 30 + 15 - 1.
        ("kst", &[None]) => { CommandSpec::line(&[], &["close"]).accumulating().step().fixed_lookback(44) }
        ("emv", &[None]) => { CommandSpec::line(const { &[p_req()] }, &["high", "low", "volume"]).accumulating().step().lookback(|a| n(a, 0)) }
        // mass_index: EMA9 of EMA9 warms up at 2*(9-1)=16, then the n-sum adds n-1.
        ("mass_index", &[None]) => { CommandSpec::line(const { &[p(25)] }, &["high", "low"]).recursive().resume_inputs(|a| n(a, 0)).step().lookback(|a| 15 + n(a, 0)) }
        ("efi", &[None]) => { CommandSpec::line(const { &[p(13)] }, &["close", "volume"]).recursive().step().lookback(|a| n(a, 0)) }
        ("tsi", &[None]) => { CommandSpec::line(const { &[p(25), p(13)] }, &["close"]).recursive().step().lookback(|a| n(a, 0) + n(a, 1) - 1) }
        // crsi averages RSI(close) (rsi_len), RSI(streak) (streak_len; the streak starts
        // at bar 0) and the percent rank of ROC1 over rank_len prior values (rank_len+1).
        ("crsi", &[None]) => { CommandSpec::line(const { &[p(3), p(2), p(100)] }, &["close"])
            .recursive().step().reads_past_lookback()
            .lookback(|a| n(a, 0).max(n(a, 1)).max(n(a, 2) + 1)) }
        // Group E formula-equivalent wrappers (China-market names): bias ≡ ppo:1,N,0 (the
        // slow SMA_N gates it); dma's DDD line = SMA(fast) − SMA(slow), positional as 通达信
        // (≡ apo:fast,slow,0 for fast ≤ slow), with AMA = the M-period SMA of that line.
        ("bias", &[None]) => { CommandSpec::line(const { &[p(6)] }, &["close"]).accumulating().step().lookback(|a| m1(n(a, 0))) }
        ("dma", &[None]) => { CommandSpec::line(const { &[p(10), p(50)] }, &["close"])
            .accumulating()
            .step()
            .projected_difference()
            .lookback(|a| m1(n(a, 0).max(n(a, 1)))) }
        ("dma", &[Some("ama")]) => { CommandSpec::line(const { &[p(10), p(50), p(10)] }, &["close"])
            .accumulating()
            .step()
            .projected_difference()
            .lookback(|a| m1(n(a, 0).max(n(a, 1))) + m1(n(a, 2))) }
        // Group B convention-sensitive indicators. +VM/−VM/TR each need
        // one prior bar, so the n-sum warms up at bar n.
        ("vortex", &[Some("plus"), Some("minus")]) => { CommandSpec::line(const { &[p(14)] }, &["high", "low", "close"]).packed_window().lookback(|a| n(a, 0)) }
        // brar AR (H−O, O−L) has no prior-bar term (n−1); BR (vs prior close) has one (n).
        ("brar", &[Some("ar")]) => { CommandSpec::line(const { &[p(26)] }, &["open", "high", "low"]).packed_window().lookback(|a| m1(n(a, 0))) }
        ("brar", &[Some("br")]) => { CommandSpec::line(const { &[p(26)] }, &["high", "low", "close"]).packed_window().lookback(|a| n(a, 0)) }
        // up/down/flat volume is classified vs the prior close, so the n-sum warms up at n.
        ("vr", &[None]) => { CommandSpec::line(const { &[p(26)] }, &["close", "volume"]).accumulating().step().lookback(|a| n(a, 0)) }
        // coppock: wma_period, roc_long, roc_short — the longer ROC plus the WMA warm-up.
        ("coppock", &[None]) => { CommandSpec::line(const { &[p(10), p(14), p(11)] }, &["close"])
            .accumulating()
            .step()

            .lookback(|a| n(a, 1).max(n(a, 2)) + m1(n(a, 0))) }
        // relative_vigor: swma4 (3) + SMAₙ (n−1) = n+2; the signal adds another swma4 (3).
        ("relative_vigor", &[None]) => { CommandSpec::line(const { &[p(10)] }, &["open", "high", "low", "close"])
            .accumulating()
            .step()
            .lookback(|a| n(a, 0) + 2) }
        ("relative_vigor", &[Some("signal")]) => { CommandSpec::line(const { &[p(10)] }, &["open", "high", "low", "close"])
            .accumulating()
            .step()
            .lookback(|a| n(a, 0) + 5) }
        // dkx's DKX line is a fixed 20-period weighted MA (no args, 19); the MADKX signal
        // adds SMA_m (m−1).
        ("dkx", &[None]) => { CommandSpec::line(&[], &["open", "high", "low", "close"]).accumulating().step().fixed_lookback(19) }
        ("dkx", &[Some("ma")]) => { CommandSpec::line(const { &[p(10)] }, &["open", "high", "low", "close"])
            .accumulating()
            .step()
            .lookback(|a| 18 + n(a, 0)) }
        ("wvad", &[None]) => { CommandSpec::line(const { &[p(24)] }, &["open", "high", "low", "close", "volume"])
            .accumulating()
            .step()
            .lookback(|a| m1(n(a, 0))) }
        // cdp: five intraday levels from the prior bar (no window parameter).
        ("cdp", &[None, Some("ah"), Some("nh"), Some("nl"), Some("al")]) => { CommandSpec::line(&[], &["high", "low", "close"]).packed_window().fixed_lookback(1) }
        // mike: six support/resistance lines — all required sub-commands, no primary line;
        // TYP±range is gated by the n-day HH/LL; strongr/strongs depend only on high and low.
        ("mike", &[Some("weakr"), Some("midr"), Some("weaks"), Some("mids")]) => {
            CommandSpec::line(const { &[p_req()] }, &["high", "low", "close"]).packed_window().lookback(|a| m1(n(a, 0)))
        }
        ("mike", &[Some("strongr"), Some("strongs")]) => {
            CommandSpec::line(const { &[p_req()] }, &["high", "low", "close"]).packed_window().read_slots(0..2).lookback(|a| m1(n(a, 0)))
        }
        // keltner: middle = EMA(close) (ema_period only); bands add atr_period + multiplier
        // and also wait for the ATR.
        ("keltner", &[None]) => { CommandSpec::line(const { &[p(20)] }, &["close"]).recursive().step().lookback(|a| m1(n(a, 0))) }
        ("keltner", &[Some("upper"), Some("lower")]) => {
            CommandSpec::line(const { &[p(20), p(10), mult(2.0)] }, &["high", "low", "close"])
                .recursive()
                .step()
            .resume_inputs(|_| Rows(0))
                .lookback(|a| m1(n(a, 0)).max(n(a, 1)))
        }
        // stoch_momentum: k (HH/LL), d (double-EMA smoothing), signal (EMA of SMI): HH/LL
        // (k−1) + the double EMA_d (2·(d−1)); the signal adds EMA_signal.
        ("stoch_momentum", &[None]) => { CommandSpec::line(const { &[p(10), p(3), p(3)] }, &["high", "low", "close"])
            .recursive().rows().reads_past_lookback()
            .resume_inputs(|a| m1(n(a, 0)))
            .lookback(|a| m1(n(a, 0)) + 2 * m1(n(a, 1))) }
        ("stoch_momentum", &[Some("signal")]) => { CommandSpec::line(const { &[p(10), p(3), p(3)] }, &["high", "low", "close"])
            .recursive().rows().reads_past_lookback()
            .resume_inputs(|a| m1(n(a, 0)))
            .lookback(|a| m1(n(a, 0)) + 2 * m1(n(a, 1)) + m1(n(a, 2))) }
        // ttm_squeeze: period, Bollinger σ-multiplier, Keltner range-multiplier. The
        // momentum's linreg over the n-bar delta (itself gated at n−1) warms up at
        // 2·(n−1); the squeeze flag waits for SMAₙ(TR) (n).
        ("ttm_squeeze", &[None]) => { CommandSpec::line(const { &[p2(20), mult(2.0), mult(1.5)] }, &["high", "low", "close"])
            .accumulating().bounded_batch()
            .lookback(|a| 2 * m1(n(a, 0))) }
        ("ttm_squeeze", &[Some("on")]) => { CommandSpec::line(const { &[p2(20), mult(2.0), mult(1.5)] }, &["high", "low", "close"])
            .accumulating().bounded_batch()
            .lookback(|a| n(a, 0)) }
        // pivot_points: PP plus the R1/R2/R3 / S1/S2/S3 levels, all from the prior bar.
        ("pivot_points", &[None, Some("r1"), Some("r2"), Some("r3"), Some("s1"), Some("s2"), Some("s3")]) => {
            CommandSpec::line(&[], &["high", "low", "close"]).packed_window().fixed_lookback(1)
        }
        // ichimoku: tenkan / kijun / senkou_b periods (the displacement is the kijun
        // period): midpoint lines warm up at period−1; the leading spans add the kijun
        // displacement; the lagging span (chikou = close) has none.
        ("ichimoku", &[Some("tenkan")]) => { CommandSpec::line(ICHIMOKU, &["high", "low", "close"]).packed_window().read_slots(0..2).lookback(|a| m1(n(a, 0))) }
        ("ichimoku", &[Some("kijun")]) => { CommandSpec::line(ICHIMOKU, &["high", "low", "close"]).packed_window().read_slots(0..2).lookback(|a| m1(n(a, 1))) }
        // senkou_a averages tenkan and kijun: the longer of the two, displaced.
        ("ichimoku", &[Some("senkou_a")]) => {
            CommandSpec::line(ICHIMOKU, &["high", "low", "close"]).packed_window().read_slots(0..2).lookback(|a| m1(n(a, 0).max(n(a, 1))) + n(a, 1))
        }
        ("ichimoku", &[Some("senkou_b")]) => {
            CommandSpec::line(ICHIMOKU, &["high", "low", "close"]).packed_window().read_slots(0..2).lookback(|a| m1(n(a, 2)) + n(a, 1))
        }
        ("ichimoku", &[Some("chikou")]) => { CommandSpec::line(ICHIMOKU, &["high", "low", "close"]).packed_window().read_slots(2..3) }
        // wad: cumulative, no parameters. asi: Wilder's limit-move scaling `t` — the
        // formula divides by it, so it must be strictly positive. Both cumulative
        // (lookback 0), carrying a running line.
        ("wad", &[None]) => { CommandSpec::line(&[], &["high", "low", "close"]).recursive().step() }
        ("asi", &[None]) => { CommandSpec::line(const { &[fgt(3.0, 0.0)] }, &["open", "high", "low", "close"]).recursive().step() }
        // supertrend: ATR period + band multiplier (shared by the line and direction);
        // it seeds with its ATR.
        ("supertrend", &[None, Some("direction")]) => { CommandSpec::line(const { &[p(10), mult(3.0)] }, &["high", "low", "close"])
            .recursive()
            .step()
            .resume_inputs(|_| Rows(0))
            .lookback(|a| n(a, 0)) }
        ("style", &[Some("bullish"), Some("bearish")]) => { CommandSpec::line(&[], &["open", "close"]).native_boolean().packed_window() }
        // repeat: consecutive-True run length (>= 1; 0 underflowed the kernel) of its
        // required condition operand.
        ("repeat", &[None]) => { CommandSpec::line(const { &[p(1)] }, &[""]).native_boolean().position_clock().lookback(|a| m1(n(a, 0))) }
        // change: % change over a window spanning `period` bars — `period` 2 compares with
        // the previous bar; 1 compares a bar with itself (identically 0), 0 underflowed
        // the kernel, so the domain is >= 2.
        ("change", &[None]) => { CommandSpec::line(const { &[p2(2)] }, &["close"]).packed_window().step().lookback(|a| m1(n(a, 0))) }
        ("mom" | "roc" | "rocp" | "rocr" | "rocr100", &[None]) => {
            CommandSpec::line(const { &[p_req()] }, &["close"]).packed_window().step().lookback(|a| n(a, 0))
        }
        ("midpoint", &[None]) => { CommandSpec::line(const { &[p_req()] }, &["close"]).packed_window().lookback(|a| m1(n(a, 0))) }
        ("midprice", &[None]) => { CommandSpec::line(const { &[p_req()] }, &["high", "low"]).packed_window().lookback(|a| m1(n(a, 0))) }
        ("willr", &[None]) => { CommandSpec::line(const { &[p_req()] }, &["high", "low", "close"]).packed_window().step().lookback(|a| m1(n(a, 0))) }
        ("cmo", &[None]) => { CommandSpec::line(const { &[p_req()] }, &["close"]).recursive().step().lookback(|a| n(a, 0)) }
        // cci: window >= 2 — at 1 the numerator (TP - SMA(TP,1)) is identically zero, a
        // constant no-signal column.
        ("cci", &[None]) => { CommandSpec::line(const { &[p2_req()] }, &["high", "low", "close"]).accumulating().step().lookback(|a| m1(n(a, 0))) }
        ("imi", &[None]) => { CommandSpec::line(const { &[p_req()] }, &["open", "close"]).accumulating().step().lookback(|a| m1(n(a, 0))) }
        ("trix", &[None]) => { CommandSpec::line(const { &[p_req()] }, &["close"]).recursive().resume_rows(0).step().lookback(|a| 3 * m1(n(a, 0)) + 1) }
        ("mfi", &[None]) => { CommandSpec::line(const { &[p_req()] }, &["high", "low", "close", "volume"])
            .accumulating()
            .step()
            .lookback(|a| n(a, 0)) }
        ("ultosc", &[None]) => { CommandSpec::line(const { &[p(7), p(14), p(28)] }, &["high", "low", "close"])
            .accumulating()
            .step()
            .lookback(|a| n(a, 0).max(n(a, 1)).max(n(a, 2))) }
        // stoch: fastk_period, slowk_period, slowk_matype, slowd_period, slowd_matype — %K
        // (fastk-1) then the matype-MA smoothing stage(s); each line reads its own stages.
        ("stoch", &[Some("k")]) => { CommandSpec::line(STOCH, &["high", "low", "close"])
            .averages(&[(1, 2)])
            .rows()
            .resume_inputs(|a| m1(n(a, 0)) + ma_input_reach(a, 1, 2))
            .lookback(|a| m1(n(a, 0)) + gml(a, 1, 2)) }
        ("stoch", &[Some("d")]) => { CommandSpec::line(STOCH, &["high", "low", "close"])
            .averages(&[(1, 2), (3, 4)])
            .rows()
            .resume_inputs(|a| m1(n(a, 0)) + ma_input_reach(a, 1, 2))
            .lookback(|a| m1(n(a, 0)) + gml(a, 1, 2) + gml(a, 3, 4)) }
        // stochf: fastk_period, fastd_period, fastd_matype. %K is a pure window (its D
        // smoothing is not its input); %D averages it.
        ("stochf", &[Some("k")]) => { CommandSpec::line(STOCHF, &["high", "low", "close"]).packed_window().lookback(|a| m1(n(a, 0))) }
        ("stochf", &[Some("d")]) => { CommandSpec::line(STOCHF, &["high", "low", "close"]).packed_window()
            .averages(&[(1, 2)])
            .rows()
            .resume_inputs(|a| m1(n(a, 0)) + ma_input_reach(a, 1, 2))
            .lookback(|a| m1(n(a, 0)) + gml(a, 1, 2)) }
        // stochrsi: rsi_period, fastk_period, fastd_period, fastd_matype — the RSI lookback
        // plus the %K window, then the d-line MA. Every MA type resumes.
        ("stochrsi", &[Some("k")]) => { CommandSpec::line(STOCHRSI, &["close"])
            .recursive()
            .resume_rows(1)
            .rows()
            .lookback(|a| n(a, 0) + m1(n(a, 1))) }
        ("stochrsi", &[Some("d")]) => { CommandSpec::line(STOCHRSI, &["close"])
            .recursive()
            .resume_inputs(|a| {
                let d = ind::MaStage::new(n(a, 2).0, n(a, 3).0).expect("bound %D average");
                (m1(n(a, 1)) + Rows(d.reach())).max(Rows(1))
            })
            .rows()
            .lookback(|a| n(a, 0) + m1(n(a, 1)) + gml(a, 2, 3)) }
        // ±DM seed at bar `period - 1`, but never bar 0 (period 1 seeds at bar 1).
        ("plus_dm" | "minus_dm", &[None]) => { CommandSpec::line(const { &[p_req()] }, &["high", "low"])
            .recursive()
            .step()
            .lookback(|a| Rows(ind::wilder_seed_bar(a[0].as_usize()).unwrap_or(0))) }
        ("plus_di" | "minus_di" | "dx", &[None]) => {
            CommandSpec::line(const { &[p_req()] }, &["high", "low", "close"]).recursive().step().lookback(|a| n(a, 0))
        }
        ("adx", &[None]) => { CommandSpec::line(const { &[p_req()] }, &["high", "low", "close"])
            .recursive().resume_rows(1).step().lookback(|a| 2 * n(a, 0) - 1) }
        ("adxr", &[None]) => { CommandSpec::line(const { &[p_req()] }, &["high", "low", "close"]).recursive().step().lookback(|a| 3 * n(a, 0) - 2) }
        // aroon / aroonosc: window >= 2 — at 1 the lines are identically 100 (the extreme
        // is always "this bar"), a constant no-signal column.
        ("aroon", &[Some("up"), Some("down")]) => { CommandSpec::line(const { &[p2_req()] }, &["high", "low"]).packed_window().lookback(|a| n(a, 0)) }
        ("aroonosc", &[None]) => { CommandSpec::line(const { &[p2_req()] }, &["high", "low"]).packed_window().lookback(|a| n(a, 0)) }
        ("sum", &[None]) => { CommandSpec::line(const { &[p_req()] }, &["close"]).accumulating().step().lookback(|a| m1(n(a, 0))) }
        // The index family emits absolute positions, from an incremental extreme tracker.
        ("maxindex" | "minindex", &[None]) => { CommandSpec::line(const { &[p_req()] }, &["close"])
            .position()
            .reads_past_lookback()
            .step()
            .lookback(|a| m1(n(a, 0))) }
        ("minmaxindex", &[Some("min"), Some("max")]) => { CommandSpec::line(const { &[p_req()] }, &["close"])
            .position()
            .reads_past_lookback()
            .step()
            .lookback(|a| m1(n(a, 0))) }
        ("minmax", &[Some("min"), Some("max")]) => { CommandSpec::line(const { &[p_req()] }, &["close"]).packed_window()
            .lookback(|a| m1(n(a, 0))).step() }
        ("natr", &[None]) => { CommandSpec::line(const { &[p_req()] }, &["high", "low", "close"]).recursive().step().resume_inputs(|_| Rows(0)).lookback(|a| n(a, 0)) }
        ("bop", &[None]) => { CommandSpec::line(&[], &["open", "high", "low", "close"]).step() }
        // Linear-regression family: window >= 2 (a regression slope requires at least two points).
        ("linearreg" | "linearreg_slope" | "linearreg_intercept" | "linearreg_angle" | "tsf", &[None]) => { CommandSpec::line(const { &[min_req(volas_compute::LINEAR_REGRESSION_MIN_PERIOD)] }, &["close"]).accumulating().step().lookback(|a| m1(n(a, 0))) }
        // correl / beta: correlation / regression over >= 2 samples (the single-sample
        // variance is zero, so the statistic is 0/0). The first series defaults to close;
        // the second is required.
        ("correl", &[None]) => { CommandSpec::line(const { &[p2_req()] }, &["close", ""]).accumulating().step().lookback(|a| m1(n(a, 0))) }
        ("beta", &[None]) => { CommandSpec::line(const { &[p2_req()] }, &["close", ""]).accumulating().step().lookback(|a| n(a, 0)) }
        // var / stddev: window >= 2 — the (population) variance of one sample is
        // identically zero, a constant no-signal column. (TA-Lib allows var:1; volas
        // rejects it because no output can be computed.) stddev's second arg is the
        // sign-free deviation multiplier.
        ("var", &[None]) => { CommandSpec::line(const { &[p2_req()] }, &["close"]).accumulating().step().lookback(|a| m1(n(a, 0))) }
        ("stddev", &[None]) => { CommandSpec::line(const { &[p2_req(), mult(1.0)] }, &["close"])
            .accumulating()
            .step()
            .lookback(|a| m1(n(a, 0))) }
        // Rolling statistics promoted to directives (single kernel source with the
        // rolling API; observation clock by default, positional when window_basis="rows").
        ("median" | "rank" | "sem", &[None]) => { CommandSpec::line(const { &[p2_req()] }, &["close"]).rows().resume_rows(0).lookback(|a| m1(n(a, 0))) }
        // quantile: window, then the quantile level in [0, 1].
        ("quantile", &[None]) => { CommandSpec::line(const { &[p2_req(), frange(0.5, 0.0, 1.0)] }, &["close"]).rows().resume_rows(0).lookback(|a| m1(n(a, 0))) }
        // skew / kurt are undefined below 3 / 4 samples (no all-NA columns).
        ("skew", &[None]) => { CommandSpec::line(
            const { &[Arg { default: ArgDefault::Required, bound: ArgBound::IntMin(3) }] },
            &["close"],
        )
        .rows()
        .resume_rows(0)
        .lookback(|a| m1(n(a, 0))) }
        ("kurt", &[None]) => { CommandSpec::line(
            const { &[Arg { default: ArgDefault::Required, bound: ArgBound::IntMin(4) }] },
            &["close"],
        )
        .rows()
        .resume_rows(0)
        .lookback(|a| m1(n(a, 0))) }
        // TradingView oscillators / dispersion. cog / rci / dev / mode follow the
        // windowed-stat family (period required, >= 2). iii is pointwise (no arg).
        ("cog", &[None]) => { CommandSpec::line(const { &[p2_req()] }, &["close"]).accumulating().step().lookback(|a| m1(n(a, 0))) }
        ("rci", &[None]) => { CommandSpec::line(const { &[p2_req()] }, &["close"]).packed_window().rows().resume_rows(0).lookback(|a| m1(n(a, 0))) }
        ("dev" | "mode", &[None]) => { CommandSpec::line(const { &[p2_req()] }, &["close"]).rows().resume_rows(0).lookback(|a| m1(n(a, 0))) }
        ("iii", &[None]) => { CommandSpec::line(&[], &["high", "low", "close", "volume"]) }
        // kcw = 2·mult·ATR/EMA, mirroring the keltner band parameters: the EMA warms up at
        // ema_period−1, the ATR at atr_period; it continues their pair of states.
        ("kcw", &[None]) => { CommandSpec::line(const { &[p(20), p(10), mult(2.0)] }, &["high", "low", "close"])
            .recursive()
            .step()
            .resume_inputs(|_| Rows(0))
            .lookback(|a| m1(n(a, 0)).max(n(a, 1))) }
        // fractal pivots: leftbars, rightbars (both required, >= 1) — a pivot is confirmed
        // `rightbars` after a point needing `leftbars` of history.
        ("pivothigh", &[None]) => { CommandSpec::line(const { &[p_req(), p_req()] }, &["high"]).packed_window().lookback(|a| n(a, 0) + n(a, 1)) }
        ("pivotlow", &[None]) => { CommandSpec::line(const { &[p_req(), p_req()] }, &["low"]).packed_window().lookback(|a| n(a, 0) + n(a, 1)) }
        ("obv", &[None]) => { CommandSpec::line(&[], &["close", "volume"]).recursive().step() }
        ("ad", &[None]) => { CommandSpec::line(&[], &["high", "low", "close", "volume"]).recursive().resume_rows(0).step() }
        // adosc: fast EMA period, slow EMA period.
        ("adosc", &[None]) => { CommandSpec::line(const { &[p(3), p(10)] }, &["high", "low", "close", "volume"])
            .recursive()
            .resume_inputs(|a| m1(n(a, 0).max(n(a, 1))))
            .rows()
            .lookback(|a| m1(n(a, 0).max(n(a, 1)))) }
        ("avgprice", &[None]) => { CommandSpec::line(&[], &["open", "high", "low", "close"]).step() }
        ("medprice", &[None]) => { CommandSpec::line(&[], &["high", "low"]).step() }
        ("typprice" | "wclprice", &[None]) => { CommandSpec::line(&[], &["high", "low", "close"]).step() }
        // Hilbert-transform cycle suite: a single price series, no numeric args (MAMA
        // takes fast/slow limits); fixed warm-up — DCPERIOD / PHASOR / MAMA 32, the
        // phase-dependent DCPHASE / SINE / TRENDLINE / TRENDMODE 63.
        ("ht_dcperiod", &[None]) => { CommandSpec::line(&[], &["close"]).recursive().resume_rows(32).step().fixed_lookback(32) }
        ("ht_phasor", &[None, Some("quadrature")]) => {
            CommandSpec::line(&[], &["close"]).recursive().resume_rows(32).rows().fixed_lookback(32)
        }
        ("ht_dcphase" | "ht_trendline" | "ht_trendmode", &[None]) => {
            CommandSpec::line(&[], &["close"]).recursive().resume_rows(63).rows().fixed_lookback(63)
        }
        ("ht_sine", &[None, Some("leadsine")]) => {
            CommandSpec::line(&[], &["close"]).recursive().resume_rows(63).rows().fixed_lookback(63)
        }
        // mama: fast limit, slow limit — TA-Lib's domain [0.01, 0.99]; outside it the
        // adaptive alpha degenerates and the output is all-NaN.
        ("mama", &[None, Some("fama")]) => { CommandSpec::line(const { &[frange(0.5, 0.01, 0.99), frange(0.05, 0.01, 0.99)] }, &["close"])
            .recursive()
            .resume_rows(32)
            .step()
            .fixed_lookback(32) }
        }
    };
}

macro_rules! resolve_specs {
    (($name:ident, $sub:ident); $(($($key:literal)|+, $outputs:expr) => $spec:block)*) => {{
        match $name {
            $($($key)|+ if $outputs.contains(&$sub) => Some($spec),)*
            "style" => $sub.and_then(candle_spec),
            _ => None,
        }
    }};
}

macro_rules! output_groups {
    (($name:ident, $sub:ident); $(($($key:literal)|+, $outputs:expr) => $spec:block)*) => {
        &[$((&[$($key),+] as &[&str], $outputs as &[Option<&str>])),*]
    };
}

macro_rules! raw_command_names {
    (($name:ident, $sub:ident); $(($($key:literal)|+, $outputs:expr) => $spec:block)*) => {
        &[$($($key),+),*]
    };
}

const RAW_COMMANDS: &[&str] = command_outputs!(raw_command_names, name, sub);

const fn str_eq(a: &str, b: &str) -> bool {
    let a = a.as_bytes();
    let b = b.as_bytes();
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

const fn count_unique_commands() -> usize {
    let mut count = 0;
    let mut i = 0;
    while i < RAW_COMMANDS.len() {
        let mut dup = false;
        let mut j = 0;
        while j < i {
            if str_eq(RAW_COMMANDS[j], RAW_COMMANDS[i]) {
                dup = true;
                break;
            }
            j += 1;
        }
        if !dup {
            count += 1;
        }
        i += 1;
    }
    count
}

const UNIQUE_COMMANDS_LEN: usize = count_unique_commands();

const UNIQUE_COMMANDS: [&str; UNIQUE_COMMANDS_LEN] = {
    let mut out = [""; UNIQUE_COMMANDS_LEN];
    let mut pos = 0;
    let mut i = 0;
    while i < RAW_COMMANDS.len() {
        let mut dup = false;
        let mut j = 0;
        while j < i {
            if str_eq(RAW_COMMANDS[j], RAW_COMMANDS[i]) {
                dup = true;
                break;
            }
            j += 1;
        }
        if !dup {
            out[pos] = RAW_COMMANDS[i];
            pos += 1;
        }
        i += 1;
    }
    out
};

/// Every command name (the indicator vocabulary), derived directly from
/// [`command_outputs!`] so the command set can never drift from the spec table.
pub const COMMANDS: &[&str] = &UNIQUE_COMMANDS;

/// Look up a canonical output. Binding uses this same dispatch to reject unknown outputs.
pub fn command_spec(name: &str, sub: Option<&str>) -> Option<CommandSpec> {
    command_outputs!(resolve_specs, name, sub)
}

/// Enumerable canonical outputs, including Compute's candle pattern registry.
pub fn canonical_outputs() -> impl Iterator<Item = (&'static str, Option<&'static str>)> {
    const GROUPS: &[(&[&str], &[Option<&str>])] = command_outputs!(output_groups, name, sub);
    GROUPS.iter().flat_map(|(names, outputs)| {
        names.iter().flat_map(move |&name| outputs.iter().map(move |&sub| (name, sub)))
    }).chain(volas_compute::metadata::CANDLE_PATTERNS.iter().map(|&sub| ("style", Some(sub))))
}

// Candlestick patterns (style.<pattern> / cdl.<pattern>) — validated against the
// compute layer's pattern registry, so new patterns need no change here; each
// warms up over its candle-settings average period. Patterns taking a
// `penetration` ratio accept one optional Float arg (default 0.5, non-negative —
// TA-Lib's domain).
fn candle_spec(pat: &str) -> Option<CommandSpec> {
    let (pattern, lookback) = candle_column_pattern(pat)?;
    let args = match pattern {
        CandleColumnPattern::Penetration { default, .. } => vec![fmin(default, 0.0)],
        CandleColumnPattern::Plain(_) => vec![],
    };
    Some(CommandSpec::owned(Cow::Owned(args), &["open", "high", "low", "close"])
        .fixed_lookback(lookback).packed_window())
}

/// ichimoku's tenkan / kijun / senkou_b periods.
const ICHIMOKU: &[Arg] = &[p(9), p(26), p(52)];
/// stoch: fastk_period, slowk_period, slowk_matype, slowd_period, slowd_matype.
const STOCH: &[Arg] = &[p(5), p(3), matype(), p(3), matype()];
/// stochf: fastk_period, fastd_period, fastd_matype.
const STOCHF: &[Arg] = &[p(5), p(3), matype()];
/// stochrsi: rsi_period, fastk_period, fastd_period, fastd_matype.
const STOCHRSI: &[Arg] = &[p(14), p(5), p(3), matype()];
