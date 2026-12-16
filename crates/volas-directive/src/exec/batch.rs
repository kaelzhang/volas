use super::{arg_f64, arg_usize, bound, ma_complete, special, typed_values, Bound, Command, Column, Frame, Operands, Result, VolasError};

/// Resolve a bound command's operands and execute its column kernel.
pub(super) fn dispatch(df: Frame<'_>, cmd: &Command<Bound>) -> Result<Column> {
    if cmd.args.spec.emits_position() {
        df.check_computed_positions()?;
    }
    execute_inputs(&Operands::new(df, &cmd.series), &bound(cmd))
}

/// Dispatch the column kernels with the same bound operands and request
/// options used by a derived input.
fn execute_typed(operands: &Operands<'_>, cmd: &crate::exec_resume::BoundCommand<'_>) -> Option<Result<Column>> {
    use volas_compute::indicators as column_indicators;

    let origin = operands.origin();
    let options = operands.frame().options();
    let args = cmd.args;
    let period = || arg_usize(args, 0);
    let mut owned = 0u128;
    macro_rules! compute {
        ($function:path, [$($input:ident = $slot:literal => $default:literal),+] $(, $argument:expr)*) => {
            (|| {
                $(let $input = operands.column_in($slot, $default, owned)?;
                if let std::borrow::Cow::Owned(column) = &$input {
                    owned = owned.saturating_add(column.allocated_bytes());
                })+
                let mut budget = operands.frame().with_resident(owned).sub_budget(operands.len())?;
                $function($(&$input,)+ $($argument,)* options, &mut budget)
            })()
        };
    }
    Some(match (cmd.name, cmd.sub) {
        ("ma", _) => operands.column(0, "close").and_then(|data| {
            let owned = if let std::borrow::Cow::Owned(data) = &data { data.allocated_bytes() } else { 0 };
            ma_complete(operands.frame().with_resident(owned), &data, period(), arg_usize(args, 1), origin)
        }),
        ("mavp", _) => crate::exec_resume::mavp_values(operands, args),
        ("midpoint", _) => compute!(column_indicators::midpoint, [close = 0 => "close"], period(), origin),
        ("midprice", _) | ("donchian", None) => compute!(column_indicators::midprice, [high = 0 => "high", low = 1 => "low"], period(), origin),
        ("aroon", Some("up")) => compute!(column_indicators::aroon_up, [high = 0 => "high", low = 1 => "low"], period(), origin),
        ("aroon", Some("down")) => compute!(column_indicators::aroon_down, [high = 0 => "high", low = 1 => "low"], period(), origin),
        ("aroonosc", _) => compute!(column_indicators::aroonosc, [high = 0 => "high", low = 1 => "low"], period(), origin),
        ("alma", _) => compute!(column_indicators::alma, [close = 0 => "close"], period(), arg_f64(args, 1), arg_f64(args, 2), origin),
        ("swma", _) => compute!(column_indicators::swma, [close = 0 => "close"], origin),
        ("vortex", sub) => compute!(column_indicators::vortex, [high = 0 => "high", low = 1 => "low", close = 2 => "close"], period(), sub == Some("plus"), origin),
        ("brar", Some("ar")) => compute!(column_indicators::brar_ar, [open = 0 => "open", high = 1 => "high", low = 2 => "low"], period(), origin),
        ("brar", Some("br")) => compute!(column_indicators::brar_br, [high = 0 => "high", low = 1 => "low", close = 2 => "close"], period(), origin),
        ("cdp", sub) => {
            let line = match sub {
                Some("ah") => column_indicators::CdpLine::Ah,
                Some("nh") => column_indicators::CdpLine::Nh,
                Some("nl") => column_indicators::CdpLine::Nl,
                Some("al") => column_indicators::CdpLine::Al,
                _ => column_indicators::CdpLine::Cdp,
            };
            compute!(column_indicators::cdp_from, [high = 0 => "high", low = 1 => "low", close = 2 => "close"], line, origin)
        }
        ("mike", sub) => {
            let line = match sub {
                Some("midr") => column_indicators::MikeLine::MidR,
                Some("strongr") => column_indicators::MikeLine::StrongR,
                Some("weaks") => column_indicators::MikeLine::WeakS,
                Some("mids") => column_indicators::MikeLine::MidS,
                Some("strongs") => column_indicators::MikeLine::StrongS,
                _ => column_indicators::MikeLine::WeakR,
            };
            compute!(column_indicators::mike, [high = 0 => "high", low = 1 => "low", close = 2 => "close"], period(), line, origin)
        }
        ("ttm_squeeze", Some("on")) => compute!(column_indicators::ttm_squeeze_on,
            [high = 0 => "high", low = 1 => "low", close = 2 => "close"], period(), arg_f64(args, 1), arg_f64(args, 2), origin),
        ("ttm_squeeze", _) => compute!(column_indicators::ttm_squeeze_momentum,
            [high = 0 => "high", low = 1 => "low", close = 2 => "close"], period(), origin),
        ("pivot_points", sub) => {
            let line = match sub {
                Some("r1") => column_indicators::PivotLine::R1,
                Some("s1") => column_indicators::PivotLine::S1,
                Some("r2") => column_indicators::PivotLine::R2,
                Some("s2") => column_indicators::PivotLine::S2,
                Some("r3") => column_indicators::PivotLine::R3,
                Some("s3") => column_indicators::PivotLine::S3,
                _ => column_indicators::PivotLine::Pp,
            };
            compute!(column_indicators::pivot_points_from, [high = 0 => "high", low = 1 => "low", close = 2 => "close"], line, origin)
        }
        ("ichimoku", sub) => {
            let line = match sub {
                Some("kijun") => column_indicators::IchimokuLine::Kijun,
                Some("senkou_a") => column_indicators::IchimokuLine::SenkouA,
                Some("senkou_b") => column_indicators::IchimokuLine::SenkouB,
                Some("chikou") => column_indicators::IchimokuLine::Chikou,
                _ => column_indicators::IchimokuLine::Tenkan,
            };
            compute!(column_indicators::ichimoku, [high = 0 => "high", low = 1 => "low", close = 2 => "close"],
                period(), arg_usize(args, 1), arg_usize(args, 2), line, origin)
        }
        ("pivothigh", _) => compute!(column_indicators::pivot, [high = 0 => "high"], period(), arg_usize(args, 1), true, origin),
        ("pivotlow", _) => compute!(column_indicators::pivot, [low = 0 => "low"], period(), arg_usize(args, 1), false, origin),
        ("psy", _) => compute!(column_indicators::psy, [close = 0 => "close"], period(), origin),
        ("chop", _) => compute!(column_indicators::chop, [high = 0 => "high", low = 1 => "low", close = 2 => "close"], period(), origin),
        ("rci", _) => compute!(column_indicators::rci, [close = 0 => "close"], period(), origin),
        ("iii", _) => compute!(column_indicators::iii, [high = 0 => "high", low = 1 => "low", close = 2 => "close", volume = 3 => "volume"], origin),
        ("increase", _) => compute!(column_indicators::increase_from, [close = 0 => "close"], period(), args[1].as_i64() as i32, origin),
        _ => return typed_values(operands, cmd).transpose(),
    })
}

/// Execute one bound command against inputs already resolved by the continuation owner.
pub(crate) fn execute_inputs(ops: &Operands, cmd: &crate::exec_resume::BoundCommand) -> Result<Column> {
    special::validate_clocks(cmd, ops.frame().options())?;
    if let Some(request) = special::window_request(cmd.name, cmd.args, ops.frame().options()) {
        return special::window(ops, request);
    }
    match (cmd.name, cmd.sub) {
        ("style", Some("bullish" | "bearish")) => special::style(ops, cmd.sub == Some("bullish")),
        ("style", Some(pattern)) => special::candle(ops, pattern, cmd.args),
        ("repeat", _) => special::repeat(ops, arg_usize(cmd.args, 0)),
        _ => execute_typed(ops, cmd).unwrap_or_else(|| {
            Err(VolasError::Directive(format!("'{}' requires a nullable column kernel", cmd.name)))
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::bind::bind_command_node;
    use crate::parse;

    fn stock() -> DataFrame {
        DataFrame::new(
            vec!["open".into(), "high".into(), "low".into(), "close".into()],
            vec![
                Column::f64(vec![5.0, 6.0, 7.0, 8.0, 9.0]),
                Column::f64(vec![6.0, 7.0, 8.0, 9.0, 10.0]),
                Column::f64(vec![4.0, 5.0, 6.0, 7.0, 8.0]),
                Column::f64(vec![5.0, 6.0, 7.0, 8.0, 9.0]),
            ],
            None,
        )
        .unwrap()
    }

    fn run(df: &DataFrame, d: &str) -> Vec<f64> {
        execute(df, &parse(d).unwrap(), Default::default()).unwrap().to_f64_vec().unwrap()
    }

    #[test]
    fn ma_directive() {
        let r = run(&stock(), "ma:2");
        assert!(r[0].is_nan());
        assert!((r[1] - 5.5).abs() < 1e-9);
        assert!((r[4] - 8.5).abs() < 1e-9);
    }

    #[test]
    fn ma_on_open() {
        let r = run(&stock(), "ma:2@open");
        assert!((r[1] - 5.5).abs() < 1e-9);
    }

    #[test]
    fn operator_bool() {
        let c = execute(&stock(), &parse("close > 7").unwrap(), Default::default()).unwrap();
        assert_eq!(c.as_bool().unwrap(), &[false, false, false, true, true]);
    }

    #[test]
    fn column_passthrough() {
        let r = run(&stock(), "close");
        assert_eq!(r, vec![5.0, 6.0, 7.0, 8.0, 9.0]);
    }

    /// An `n`-row OHLCV frame (close 1..=n; high/low/open offset; volume scaled).
    fn ohlcv_n(n: usize) -> DataFrame {
        let close: Vec<f64> = (1..=n).map(|i| i as f64).collect();
        let high: Vec<f64> = close.iter().map(|c| c + 1.0).collect();
        let low: Vec<f64> = close.iter().map(|c| c - 1.0).collect();
        let open: Vec<f64> = close.iter().map(|c| c - 0.5).collect();
        let volume: Vec<f64> = close.iter().map(|c| c * 100.0).collect();
        DataFrame::new(
            vec![
                "open".into(),
                "high".into(),
                "low".into(),
                "close".into(),
                "volume".into(),
            ],
            vec![
                Column::f64(open),
                Column::f64(high),
                Column::f64(low),
                Column::f64(close),
                Column::f64(volume),
            ],
            None,
        )
        .unwrap()
    }

    /// A 30-row OHLCV frame so every indicator produces a full-length result.
    fn ohlcv() -> DataFrame {
        ohlcv_n(30)
    }

    #[test]
    fn candle_comparison_keeps_the_float_result_and_literal_live() {
        let df = ohlcv_n(23);
        let text = "cdl.doji != 0";
        let parsed = parse(text).unwrap();
        let node = crate::bind_frame_resolved(&parsed, &|name| {
            df.has_column(name).then(|| name.to_string())
        }).unwrap();
        let values = execute(&df, &node, Default::default()).unwrap();
        let candle = execute(&df, &parse("cdl.doji").unwrap(), Default::default()).unwrap();
        for (row, value) in candle.as_f64().unwrap().iter().copied().enumerate() {
            assert_eq!(values.is_valid(row), candle.is_valid(row));
            if candle.is_valid(row) {
                assert_eq!(values.as_bool().unwrap()[row], value != 0.0);
            }
        }
    }

    /// A period far larger than the frame is a LEGAL configuration (pure
    /// warm-up: a valid-length all-NaN column) and must trip every indicator's
    /// `period == 0 || period > n` warm-up guard line rather than panic. (A
    /// period of 0 is no longer reachable here — the exec boundary rejects it,
    /// so the over-length form is what exercises the shared guard line;
    /// the kernels' own `== 0` defense is covered by the direct calls below.)
    #[test]
    fn degenerate_periods_hit_compute_guards() {
        let df = ohlcv();
        let n = 30;
        let over = [
            "ma:99999",
            "ema:99999",
            "smma:99999",
            "wma:99999",
            "dema:99999",
            "tema:99999",
            "trima:99999",
            "t3:99999",
            "kama:99999",
            "mom:99999",
            "roc:99999",
            "rocp:99999",
            "rocr:99999",
            "rocr100:99999",
            "willr:99999",
            "cci:99999",
            "cmo:99999",
            "mfi:99999",
            "trix:99999",
            "midpoint:99999",
            "midprice:99999",
            "atr:99999",
            "natr:99999",
            "rsi:99999",
            "plus_dm:99999",
            "minus_dm:99999",
            "plus_di:99999",
            "minus_di:99999",
            "dx:99999",
            "adx:99999",
            "adxr:99999",
            "aroon.up:99999",
            "aroonosc:99999",
            "sum:99999",
            "maxindex:99999",
            "minindex:99999",
            "minmax.min:99999",
            "minmaxindex.min:99999",
            "linearreg:99999",
            "linearreg_slope:99999",
            "linearreg_intercept:99999",
            "linearreg_angle:99999",
            "tsf:99999",
            "var:99999",
            "stddev:99999",
            "llv:99999",
            "hhv:99999",
            "boll:99999",
            "bbw:99999",
            "accbands:99999",
            "correl:99999@close,close",
            "beta:99999@close,close",
            "change:99999",
            "repeat:99999@(close>10)",
        ];
        for d in over {
            let col = execute(&df, &parse(d).unwrap(), Default::default())
                .unwrap_or_else(|e| panic!("directive {d:?} failed: {e:?}"));
            assert_eq!(col.len(), n, "directive {d:?} returned wrong length");
        }
        // The kernels' own `period == 0` defense stays (a direct Rust caller can
        // still pass 0); the kernels whose zero-guard sits on its own line —
        // unreachable from the validated directive boundary — are exercised
        // directly: the underflow-prone tools, the ADX/ADXR pair, and the
        // EMA-cascade warm-up (via DEMA / TEMA / T3).
        let mut budget = volas_core::MemoryBudget::with_cap(None);
        let opts = volas_compute::IndicatorOptions::default();
        let assert_guarded = |res: Result<Column>| match res {
            Ok(col) => assert!((0..col.len()).all(|i| !col.is_valid(i))),
            Err(VolasError::Value(_)) => {}
            Err(other) => panic!("unexpected error on period 0: {other:?}"),
        };
        assert_guarded(volas_compute::indicators::change(&Column::f64(vec![1.0, 2.0]), 0, opts, &mut budget));
        assert_guarded(volas_compute::indicators::repeat(
            &Column::bool_from_options(vec![Some(true), Some(true)]),
            0,
            &mut budget,
        ));
        assert_guarded(volas_compute::indicators::increase(
            &Column::f64(vec![1.0, 2.0]),
            0,
            1,
            opts,
            &mut budget,
        ));
        let (h, l, c) = (Column::f64(vec![2.0; 5]), Column::f64(vec![1.0; 5]), Column::f64(vec![1.5; 5]));
        for result in [
            volas_compute::indicators::adx(&h, &l, &c, 0, opts, &mut budget),
            volas_compute::indicators::adxr(&h, &l, &c, 0, opts, &mut budget),
            volas_compute::indicators::dema(&c, 0, opts, &mut budget),
            volas_compute::indicators::tema(&c, 0, opts, &mut budget),
            volas_compute::indicators::t3(&c, 0, 0.7, opts, &mut budget),
        ] {
            assert_guarded(result);
        }
    }

    /// Every command family rejects an out-of-domain argument at the exec
    /// boundary: a zero window, a sub-2 second-moment window, an
    /// out-of-range matype / seed / limit, a negative SAR factor, a zero ASI
    /// divisor, a non-±1 direction, a NaN multiplier, inverted mavp limits.
    #[test]
    fn argument_bounds_reject_invalid_configurations() {
        let df = ohlcv();
        // `parse` now binds + validates, so an invalid directive is rejected there;
        // chain through execute to also catch the runtime-only failures (series, columns).
        let is_err = |d: &str| {
            parse(d).and_then(|n| execute(&df, &n, Default::default())).is_err()
        };
        // zero periods: a valid-shaped all-NaN column is not a legal config.
        for d in [
            "ma:0", "ema:0", "atr:0", "rsi:0", "sum:0", "mom:0", "mfi:0",
            "boll:0", "kdj.k:0", "stoch.k:0,3,0,3,0", "ultosc:0,14,28",
            "repeat:0@(close>10)",
        ] {
            assert!(is_err(d), "{d} must be rejected");
        }
        // second-moment / dispersion windows need >= 2 samples.
        for d in [
            "var:1", "stddev:1",
            "correl:1@close,close", "beta:1@close,close", "cci:1",
            "aroon.up:1", "aroonosc:1", "change:1", "hv:1",
            "linearreg:1", "linearreg_slope:1", "linearreg_intercept:1", "linearreg_angle:1", "tsf:1",
        ] {
            assert!(is_err(d), "{d} must be rejected");
        }
        // selector / domain arguments.
        assert!(is_err("ma:5,9"), "matype past 8");
        assert!(is_err("stoch.k:5,3,9,3,0"), "stoch matype past 8");
        assert!(is_err("kdj.k:9,3,150"), "KDJ seed outside [0, 100]");
        assert!(is_err("t3:5,1.5"), "T3 vfactor outside [0, 1]");
        assert!(is_err("mama:1.5,0.05"), "MAMA fast limit outside [0.01, 0.99]");
        assert!(is_err("mama:0,0"), "MAMA limits outside [0.01, 0.99]");
        assert!(is_err("sar:-0.1,0.2"), "negative SAR acceleration");
        assert!(is_err("sarext:0,-1"), "negative SAR reverse offset");
        assert!(is_err("asi:0"), "ASI divides by its limit-move argument");
        assert!(is_err("increase:3,0"), "direction must be +1 / -1");
        assert!(is_err("hv:10,1d,0"), "hv trading days must be >= 1");
        assert!(is_err("hv:10,0m"), "a zero time-frame span");
        assert!(is_err("hv:10,30s"), "not a TimeFrame label");
        assert!(is_err("hv:10,1\u{e9}"), "a multibyte last character");
        assert!(is_err("hv:10,15m,252,0"), "a zero-minute session");
        assert!(is_err("hv:10,15m,252,1441"), "a session longer than a day");
        assert!(is_err("boll.upper:20,nan"), "NaN multiplier poisons the band");
        assert!(is_err("mavp:30,2@close,close"), "inverted mavp period limits");
        assert!(is_err("mavp:0,30@close,close"), "mavp min period below 1");
        // the legal edges of the same domains still execute.
        for d in [
            "ma:1", "atr:1", "rsi:1", "t3:5,0", "t3:5,1", "kdj.k:9,3,0",
            "kdj.k:9,3,100", "mama:0.01,0.01", "mama:0.99,0.99", "sar:0,0",
            "increase:3,-1", "boll.upper:20,-2", "var:2", "linearreg:2",
            "change:2", "aroon.up:2",
        ] {
            let col = execute(&df, &parse(d).unwrap(), Default::default())
                .unwrap_or_else(|e| panic!("directive {d:?} failed: {e:?}"));
            assert_eq!(col.len(), 30, "directive {d:?}");
        }
    }

    /// An empty frame must trip the `n == 0` guards (volume / SAR / price transforms).
    #[test]
    fn empty_frame_hits_compute_guards() {
        let df = ohlcv_n(0);
        for d in [
            "obv",
            "ad",
            "adosc:3,10",
            "sar",
            "sarext",
            "ma:5",
            "tr",
            "avgprice",
            "ht_dcperiod",
            "mama",
        ] {
            let col = execute(&df, &parse(d).unwrap(), Default::default()).unwrap();
            assert_eq!(col.len(), 0, "directive {d:?}");
        }
    }

    /// A frame shorter than the candlestick lookbacks must trip their short-series
    /// guards (multi-bar `n < 6`, the candle-settings `avg_period > n`, etc.).
    #[test]
    fn short_frame_hits_candle_guards() {
        let df = ohlcv_n(4);
        for d in [
            "style.doji",
            "style.engulfing",
            "style.morningstar",
            "style.hikkake",
            "style.hikkakemod",
            "style.concealbabyswall",
            "style.3whitesoldiers",
            "style.risefall3methods",
            "style.breakaway",
            "style.mathold",
        ] {
            let col = execute(&df, &parse(d).unwrap(), Default::default()).unwrap();
            assert_eq!(col.len(), 4, "directive {d:?}");
        }
    }

    #[test]
    fn required_series_and_unknown_matype_errors() {
        let df = ohlcv();
        let is_err = |d: &str| {
            parse(d).and_then(|n| execute(&df, &n, Default::default())).is_err()
        };
        // correl needs a second series operand; absent or empty -> error at execute
        // (`Operands::f64_required`'s None and empty-Name arms).
        assert!(is_err("correl:30"));
        assert!(is_err("correl:30@close,"));
        // a matype past 8 is rejected when binding (IntRange bound); ma_typed itself is
        // infallible — every caller's matype is validated.
        assert!(is_err("ma:5,9"));
    }

    #[test]
    fn every_command_arm_executes() {
        let df = ohlcv();
        for d in [
            "ma:5",
            "ema:5",
            "smma:5",
            "macd",
            "macd:12,26",
            "macd.signal",
            "macd.signal:12,26,9",
            "macd.histogram",
            "macdfix",
            "macdfix.signal:9",
            "macdfix.histogram",
            "boll",
            "boll:20",
            "boll.upper",
            "boll.upper:20,2",
            "boll.lower",
            "boll.lower:20,2",
            "bbw:20",
            "rsv:9",
            "kdj.k:9,3",
            "kdj.d:9,3,3",
            "kdj.j:9,3,3",
            "rsi:14",
            "bbi:3,6,12,24",
            "tr",
            "atr:14",
            "llv:5",
            "hhv:5",
            "donchian:20",
            "donchian.upper:20",
            "donchian.lower:20",
            "increase:1",
            "increase:3,-1@close",
            "style.bullish",
            "style.bearish",
            "repeat:2@(style.bullish)",
            "repeat:1@(close>10)",
            "repeat:2@close", // non-bool series -> coerced
            "change:2",
            // Hilbert-transform suite (lookback exceeds this 30-row frame, so the
            // results are all-NaN — this only exercises the dispatch + wiring).
            "ht_dcperiod",
            "ht_dcphase",
            "ht_phasor",
            "ht_phasor.quadrature",
            "ht_sine",
            "ht_sine.leadsine",
            "ht_trendline",
            "ht_trendmode",
            "mama",
            "mama:0.5,0.05",
            "mama.fama",
            "ma:10,7", // matype 7 = MAMA line
        ] {
            let col = execute(&df, &parse(d).unwrap(), Default::default())
                .unwrap_or_else(|e| panic!("directive {d:?} failed: {e:?}"));
            assert_eq!(col.len(), 30, "directive {d:?} returned wrong length");
        }
    }

    #[test]
    fn hv_covers_every_time_frame_unit() {
        let df = ohlcv();
        for d in [
            "hv:10",
            "hv:10,1d,252",
            "hv:10,15m",
            "hv:10,1h",
            "hv:10,1s,252,390",
            "hv:10,3d",
            "hv:10,1W",
            "hv:10,1M",
            "hv:10,1Y",
        ] {
            assert_eq!(execute(&df, &parse(d).unwrap(), Default::default()).unwrap().len(), 30);
        }
    }

    /// Bars per year by the time frame's unit: sub-day bars scale by the session,
    /// day bars by the trading days, and weeks / months / years are fixed counts.
    #[test]
    fn hv_annualization_follows_the_time_frame_unit() {
        let bars_per_year = |d: &str| {
            let args: Vec<Option<String>> =
                d["hv:".len()..].split(',').map(|t| Some(t.to_string())).collect();
            hv_annualization(&bind_command_node("hv", None, &args, &[]).unwrap().args).powi(2)
        };
        let close = |d: &str, want: f64| {
            let got = bars_per_year(d);
            assert!((got - want).abs() <= want * 1e-14, "{d}: {got} vs {want}");
        };
        close("hv:10", 252.0);
        close("hv:10,1d,365", 365.0);
        close("hv:10,3d", 84.0);
        close("hv:10,1w", 52.0);
        close("hv:10,1M", 12.0);
        close("hv:10,1y", 1.0);
        close("hv:10,15m,252,390", 252.0 * 26.0);
        close("hv:10,4h,252,390", 252.0 * 1.625);
        close("hv:10,1s,252,240", 252.0 * 240.0 * 60.0);
        close("hv:10,15m,365", 365.0 * 96.0);
        close("hv:10,4h,252,240", 252.0); // a bar as long as the session: one per day
    }

    #[test]
    fn command_and_argument_validation_errors() {
        let df = ohlcv();
        // `parse` now binds + validates, so an invalid directive is rejected there;
        // chain through execute to also catch the runtime-only failures (series, columns).
        let is_err = |d: &str| {
            parse(d).and_then(|n| execute(&df, &n, Default::default())).is_err()
        };
        assert!(is_err("ema:5,6"), "too many args"); // ema takes one period (ma now takes matype too)
        assert!(is_err("frobnicate:5"), "unknown command");
        assert!(
            is_err("MACD.bogus"),
            "case-insensitive name, still bad sub"
        );
        assert!(is_err("kdj:9"), "missing required sub-command");
        assert!(is_err("macd.bogus"), "unknown sub-command");
        assert!(is_err("ma:abc"), "non-integer arg");
        assert!(is_err("style.cartoon"), "invalid style sub-command");
        assert!(is_err("hv:10,5x"), "invalid time-frame unit");
        assert!(is_err("hv:10,xm"), "invalid time-frame number");
    }

    #[test]
    fn operators_crosses_and_unary() {
        let df = ohlcv();
        let len = |d: &str| {
            execute(&df, &parse(d).unwrap(), Default::default()).unwrap().len()
        };
        // comparisons
        for d in [
            "close > 10",
            "close < 10",
            "close >= 10",
            "close <= 10",
            "close == 10",
            "close != 10",
        ] {
            assert_eq!(len(d), 30, "{d}");
        }
        // crosses (// up, \\ down, >< either)
        for d in ["ma:5 // ma:10", "ma:5 \\\\ ma:10", "ma:5 >< ma:10"] {
            assert_eq!(len(d), 30, "{d}");
        }
        // arithmetic
        for d in ["close + 1", "close - 1", "close * 2", "close / 2"] {
            assert_eq!(len(d), 30, "{d}");
        }
        // logical (& | ^), with a non-bool right operand to coerce
        for d in [
            "(close>10) & (close<20)",
            "(close>10) | (close<5)",
            "(close>10) ^ (close<20)",
            "(close>10) & close",
        ] {
            assert_eq!(len(d), 30, "{d}");
        }
        // unary not / negate
        assert_eq!(len("~(close>10)"), 30);
        assert_eq!(len("-close"), 30);
    }

    #[test]
    fn empty_name_is_an_error() {
        let df = stock();
        let ws = MemoryBudget::host_default().workspace("test");
        assert!(evaluate_node(Frame::new(&df, &ws), &Node::Name(String::new())).is_err());
    }

    /// `initial_state` / `resume` decline (return `None`, so the engine keeps the
    /// full-recompute fallback) on malformed states, a `*_resume` that returns `None`
    /// (from below its warm-up), and a directive
    /// with no resume kernel at all (the `_ => None` catch-all).
    #[test]
    fn state_carry_none_propagation() {
        let df = ohlcv_n(80);
        let live = crate::live::LiveFrame::new(df.clone()).unwrap();
        let p = |d: &str| parse(d).unwrap();

        // Every StochRSI MA type now carries a state.
        assert!(crate::exec_resume::initial_state(&df, &p("stochrsi.d:14,14,3,1"), usize::MAX, Default::default()).unwrap().is_some());

        let decline = |text: &str, words: Vec<f64>, first: usize| {
            let node = p(text);
            let options = IndicatorOptions::default();
            let key = checkpoint_key(&node, |name| df.column(name).ok().map(Column::dtype)).unwrap();
            // At the beginning of history there can be no incoming checkpoint.
            let binding = live.checkpoint_binding(key, options, 0, first.max(1)).unwrap();
            let point = crate::live::Checkpoint::with_state_in(binding, volas_compute::StateWords::from_vec_in(words, &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
            assert!({
                let budget = &mut volas_core::MemoryBudget::host_default();
                let workspace = budget.workspace("directive resume");
                let frame = crate::operands::Frame::new(&df, &workspace).with_options(options);
                crate::exec_resume::resume::execute_resume_in(frame, &node, &point, first..df.height(), 0, budget)
            }.unwrap().is_none(), "{text}");
        };
        decline("sar", vec![1.0, 0.02, 8.0, 6.0, 9.0, 7.0], 1);
        decline("sarext", vec![1.0, 0.02, 0.02, 8.0, 6.0, 9.0, 7.0], 1);
        decline("plus_di:14", vec![0.0, 0.0], 0);
        decline("minus_di:14", vec![0.0, 0.0], 0);
        decline("mama", vec![0.0; 10], 20);
        decline("maxindex:30", vec![3.0, 100.0], 5);
        decline("minindex:30", vec![3.0, 100.0], 5);
        decline("kdj.j", vec![50.0, 50.0], 2);
        decline("stochrsi.d:14,14,3,1", vec![0.0; 20], 40);
        decline("stochrsi.k:14,14,3", vec![0.0; 3], 40);
        decline("llv:5", vec![0.0], 3);

        for directive in ["stochrsi.k:14,14,3", "llv:5", "rsi:14", "apo"] {
            let node = p(directive);
            let key = checkpoint_key(&node, |name| df.column(name).ok().map(Column::dtype)).unwrap();
            let options = IndicatorOptions::default();
            let binding = live.checkpoint_binding(key, options, 0, 5).unwrap();
            let malformed = crate::live::Checkpoint::with_state_in(binding, volas_compute::StateWords::from_vec_in(vec![1.0], &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
            assert!({
                let budget = &mut volas_core::MemoryBudget::host_default();
                let workspace = budget.workspace("directive resume");
                let frame = crate::operands::Frame::new(&df, &workspace).with_options(options);
                crate::exec_resume::resume::execute_resume_in(frame, &node, &malformed, 5..6, 0, budget)
            }.unwrap().is_none());
        }
    }
}
