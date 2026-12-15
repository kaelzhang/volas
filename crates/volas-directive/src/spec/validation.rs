use std::borrow::Cow;

/// Canonicalize a sub-command alias (e.g. `macd.dif` -> main, `boll.u` ->
/// `upper`). Returns the canonical sub, or `None` for the main command.
pub fn canon_sub<'a>(name: &str, sub: Option<&'a str>) -> Option<Cow<'a, str>> {
    let sub = sub.map(ascii_lowercase);
    match (name, sub.as_deref()) {
        ("macd" | "macdext" | "macdfix", None | Some("dif")) => None,
        ("macd" | "macdext" | "macdfix", Some("s" | "signal" | "dea")) => Some("signal".into()),
        ("macd" | "macdext" | "macdfix", Some("h" | "histogram" | "macd")) => {
            Some("histogram".into())
        }
        ("aroon", Some("u" | "up")) => Some("up".into()),
        ("aroon", Some("d" | "down")) => Some("down".into()),
        ("stoch", Some("k" | "slowk")) => Some("k".into()),
        ("stoch", Some("d" | "slowd")) => Some("d".into()),
        ("stochf", Some("k" | "fastk")) => Some("k".into()),
        ("stochf", Some("d" | "fastd")) => Some("d".into()),
        ("stochrsi", Some("k" | "fastk")) => Some("k".into()),
        ("stochrsi", Some("d" | "fastd")) => Some("d".into()),
        ("boll" | "donchian", None | Some("middle" | "m")) => None,
        ("boll" | "donchian", Some("u" | "upper")) => Some("upper".into()),
        ("boll" | "donchian", Some("l" | "lower")) => Some("lower".into()),
        ("accbands", None | Some("middle" | "m")) => None,
        ("accbands", Some("u" | "upper")) => Some("upper".into()),
        ("accbands", Some("l" | "lower")) => Some("lower".into()),
        // Hilbert multi-output lines: primary line is the main command.
        ("ht_phasor", None | Some("i" | "inphase")) => None,
        ("ht_phasor", Some("q" | "quad" | "quadrature")) => Some("quadrature".into()),
        ("ht_sine", None | Some("sine")) => None,
        ("ht_sine", Some("lead" | "leadsine")) => Some("leadsine".into()),
        ("mama", None | Some("mama")) => None,
        ("mama", Some("fama")) => Some("fama".into()),
        // DMA (China 平行线差): the DDD difference line is the main command; AMA is its signal.
        ("dma", None | Some("ddd")) => None,
        ("dma", Some("ama")) => Some("ama".into()),
        // Vortex has no primary line — both outputs are required sub-commands.
        ("vortex", Some("p" | "plus")) => Some("plus".into()),
        ("vortex", Some("m" | "minus")) => Some("minus".into()),
        // Keltner: middle line (main) plus upper / lower bands.
        ("keltner", None | Some("middle" | "m")) => None,
        ("keltner", Some("u" | "upper")) => Some("upper".into()),
        ("keltner", Some("l" | "lower")) => Some("lower".into()),
        // Pivot Points: the pivot itself is the main line; the R/S levels are sub-commands.
        ("pivot_points", None | Some("p" | "pp")) => None,
        // Ichimoku: five required lines, no primary — accept the English aliases too.
        ("ichimoku", Some("tenkan" | "conversion")) => Some("tenkan".into()),
        ("ichimoku", Some("kijun" | "base")) => Some("kijun".into()),
        ("ichimoku", Some("senkou_a" | "span_a")) => Some("senkou_a".into()),
        ("ichimoku", Some("senkou_b" | "span_b")) => Some("senkou_b".into()),
        ("ichimoku", Some("chikou" | "lagging")) => Some("chikou".into()),
        // Supertrend: the trailing line is the main output; `.direction` gives the +1/−1 trend.
        ("supertrend", None | Some("line")) => None,
        ("supertrend", Some("direction" | "trend" | "d")) => Some("direction".into()),
        _ => sub,
    }
}

/// Every command name (the indicator vocabulary), as an enumerable list — the
/// single source `is_command` checks against and `scripts/count_indicators.py`
/// derives the documented indicator count from, so README / INDICATORS.md never
/// drift from the actual command set.
pub const COMMANDS: &[&str] = &[
    "ma", "ema", "smma", "apo", "ppo", "macdext", "macdfix", "wma", "dema", "tema",
    "trima", "t3", "kama", "mavp", "sar", "sarext", "accbands", "macd", "boll", "bbw",
    "rsv", "kdj", "rsi", "bbi", "psy", "pvt", "nvi", "pvi", "dpo", "cmf",
    "chop", "kst", "emv", "mass_index", "efi", "tsi", "crsi", "bias", "dma", "vortex",
    "brar", "vr", "coppock", "relative_vigor", "dkx", "wvad", "cdp", "mike", "keltner",
    "stoch_momentum", "ttm_squeeze", "pivot_points", "ichimoku", "wad", "asi", "supertrend",
    "tr", "atr", "llv", "hhv", "donchian", "hv", "increase", "style", "repeat", "change",
    "mom", "roc", "rocp", "rocr", "rocr100", "willr", "cmo", "cci", "trix", "imi", "mfi",
    "ultosc", "stoch", "stochf", "stochrsi", "plus_dm", "minus_dm", "plus_di", "minus_di",
    "dx", "adx", "adxr", "aroon", "aroonosc", "sum", "maxindex", "minindex", "minmax",
    "minmaxindex", "natr", "bop", "midpoint", "midprice", "linearreg", "linearreg_slope",
    "linearreg_intercept", "linearreg_angle", "tsf", "var", "stddev", "correl", "beta",
    "median", "quantile", "rank", "skew", "kurt", "sem",
    "vwma", "alma", "hma", "swma", "cog", "dev", "rci", "iii", "kcw", "mode",
    "pivothigh", "pivotlow",
    "obv", "ad", "adosc", "avgprice", "medprice", "typprice", "wclprice", "ht_dcperiod",
    "ht_dcphase", "ht_phasor", "ht_sine", "ht_trendline", "ht_trendmode", "mama",
];

/// Whether `name` is a known command (regardless of sub-command).
pub fn is_command(name: &str) -> bool {
    COMMANDS.contains(&name)
}

/// Canonicalize a command name: case-insensitive, with `cdl` aliased to the
/// `style` candlestick namespace. Borrows for the common already-lowercase case
/// (every built-in name), so binding an ordinary command costs no allocation.
pub fn normalize(name: &str) -> Cow<'_, str> {
    if name.eq_ignore_ascii_case("cdl") {
        Cow::Borrowed("style")
    } else {
        ascii_lowercase(name)
    }
}

fn ascii_lowercase(token: &str) -> Cow<'_, str> {
    if token.bytes().any(|b| b.is_ascii_uppercase()) {
        Cow::Owned(token.to_ascii_lowercase())
    } else {
        Cow::Borrowed(token)
    }
}

#[cfg(test)]
#[path = "../../tests/support/spec_inventory.rs"]
mod spec_inventory;

#[cfg(test)]
mod tests {
    use super::{super::*, spec_inventory};

    fn spec_line(name: &str, sub: Option<&str>, spec: CommandSpec) -> (String, Option<String>, CommandSpec) {
        (name.to_owned(), sub.map(str::to_owned), spec)
    }

    fn every_line() -> Vec<(String, Option<String>, CommandSpec)> {
        spec_inventory::accepted(COMMANDS, |name, sub| {
            command_spec(name, sub).map(|spec| spec_line(name, sub, spec))
        })
    }

    #[test]
    fn spec_matrix_discovers_a_newly_accepted_line() {
        const EXTRA_OUTPUT: &str = "new_output";
        let lines = spec_inventory::discover(canonical_outputs().chain([("ema", Some(EXTRA_OUTPUT))]), COMMANDS, |name, sub| {
            match (name, sub) {
                ("ema", Some(EXTRA_OUTPUT)) => command_spec("ema", None),
                _ => command_spec(name, sub),
            }.map(|spec| spec_line(name, sub, spec))
        });
        assert!(lines.iter().any(|(name, sub, _)| name == "ema" && sub.as_deref() == Some("new_output")));
    }

    /// The bound default arguments of a line (a required argument at its bound's
    /// minimum).
    fn defaults(spec: &CommandSpec) -> Vec<ArgValue> {
        spec.args
            .iter()
            .map(|a| {
                a.default.value().unwrap_or_else(|| match a.bound {
                    ArgBound::IntMin(m) | ArgBound::IntRange(m, _) => ArgValue::Usize(m.max(2)),
                    _ => unreachable!("every required argument is an integer"), // LCOV_EXCL_LINE
                })
            })
            .collect()
    }

    /// A recursive line never emits a row position: the missing-row rule maps its
    /// outputs back by row, which a position-valued output would not survive. And every
    /// line's facts hold together: a position output, a resume that reads past the
    /// lookback, a resume of the class it declares.
    #[test]
    fn the_line_facts_hold_together() {
        let lines = every_line();
        assert!(lines.len() > 150, "{}", lines.len());
        let mut recursive = 0;
        for (name, sub, spec) in &lines {
            let args = defaults(spec);
            let history = spec.history(&args);
            recursive += usize::from(history == History::Recursive);
            assert!(!(history == History::Recursive && spec.emits_position()), "{name}.{sub:?}");
            if spec.accumulates() || spec.emits_position() {
                assert!(spec.reads_past(), "{name}.{sub:?}");
            }
            // a line that steps is recursive or carries a running state, or a formula of
            // its own row (the stateless price transforms and the momentum family)
            let _ = spec.lookback_of(&args);
            if spec.resume(&args) == Resume::Rows {
                assert!(history == History::Recursive || spec.accumulates() || spec.emits_position() || (history == History::Window && spec.resume_reach(&args) == 0), "{name}.{sub:?}");
            }
        }
        assert!(recursive >= 47, "{recursive}");
    }

    /// The history class is the bound sub-line's: `stochf.k` is a pure window whatever
    /// its unused D-line type, `stoch.k` reads only its %K smoothing, and a generic
    /// average decides by its own (period, type).
    #[test]
    fn the_history_class_is_the_lines() {
        let u = ArgValue::Usize;
        let k = command_spec("stochf", Some("k")).unwrap();
        assert_eq!(k.history(&[u(5), u(3), u(1)]), History::Window);
        let d = command_spec("stochf", Some("d")).unwrap();
        assert_eq!(d.history(&[u(5), u(3), u(1)]), History::Recursive);
        assert_eq!(d.history(&[u(5), u(3), u(0)]), History::Accumulating);
        let sk = command_spec("stoch", Some("k")).unwrap();
        assert_eq!(sk.history(&[u(5), u(3), u(0), u(3), u(1)]), History::Accumulating);
        let sd = command_spec("stoch", Some("d")).unwrap();
        assert_eq!(sd.history(&[u(5), u(3), u(0), u(3), u(1)]), History::Recursive);
        let ma = command_spec("ma", None).unwrap();
        assert_eq!(ma.history(&[u(5), u(1)]), History::Recursive);
        assert_eq!(ma.history(&[u(1), u(1)]), History::Accumulating); // period 1: the identity
        assert_eq!(ma.resume(&[u(5), u(7)]), Resume::Step); // MAMA can step once seeded
        assert_eq!(ma.resume(&[u(5), u(1)]), Resume::Step); // EMA steps
        assert_eq!(ma.runs_as_command(&[u(5), u(0)]), None);
        let apo = command_spec("apo", None).unwrap();
        assert_eq!(apo.resume(&[u(2), u(3), u(1)]), Resume::Rows);
        let srd = command_spec("stochrsi", Some("d")).unwrap();
        assert_eq!(srd.resume(&[u(14), u(5), u(3), u(0)]), Resume::Rows);
        assert_eq!(srd.resume(&[u(14), u(5), u(3), u(2)]), Resume::Rows);
    }

    #[test]
    fn the_spec_reports_the_bound_composite_row_kernel() {
        for (name, sub, args, expected) in [
            ("apo", None, &[2, 6, 0][..], Resume::Step),
            ("apo", None, &[1, 1, 1][..], Resume::Step),
            ("apo", None, &[2, 6, 1][..], Resume::Rows),
            ("ppo", None, &[2, 6, 0][..], Resume::Rows),
            ("macdext", None, &[2, 0, 6, 5][..], Resume::Step),
            ("macdext", Some("signal"), &[2, 0, 6, 5, 3, 1][..], Resume::Rows),
            ("macdext", Some("histogram"), &[2, 0, 6, 5, 3, 2][..], Resume::Step),
            ("dma", Some("ama"), &[2, 6, 3][..], Resume::Step),
        ] {
            let spec = command_spec(name, sub).unwrap();
            let args: Vec<_> = args.iter().copied().map(ArgValue::Usize).collect();
            assert_eq!(spec.resume(&args), expected, "{name}.{sub:?} {args:?}");
        }
    }

    /// A bare name is usable when every argument and every input has a default.
    #[test]
    fn bare_usability() {
        assert!(command_spec("obv", None).unwrap().usable_bare());
        assert!(command_spec("boll", None).unwrap().usable_bare());
        assert!(!command_spec("ema", None).unwrap().usable_bare()); // required period
        assert!(!command_spec("repeat", None).unwrap().usable_bare()); // required operand
        assert!(!command_spec("correl", None).unwrap().usable_bare());
    }

    /// Each argument constructor pairs its default with its kind's bound. (The table
    /// evaluates them at compile time; this checks the pairing itself.)
    #[test]
    fn argument_constructors_pair_default_and_bound() {
        use ArgBound as B;
        use ArgDefault as D;
        let arg = |default, bound| Arg { default, bound };
        assert_eq!(p(3), arg(D::Int(3), B::IntMin(1)));
        assert_eq!(p_req(), arg(D::Required, B::IntMin(1)));
        assert_eq!(p2(4), arg(D::Int(4), B::IntMin(2)));
        assert_eq!(p2_req(), arg(D::Required, B::IntMin(2)));
        assert_eq!(matype(), arg(D::Int(0), B::IntRange(0, 8)));
        assert_eq!(prange_req(), arg(D::Required, B::IntRange(1, 100_000)));
        assert_eq!(mult(2.0), arg(D::Float(2.0), B::Finite));
        assert_eq!(fmin(0.5, 0.0), arg(D::Float(0.5), B::FloatMin(0.0)));
        assert_eq!(fgt(3.0, 0.0), arg(D::Float(3.0), B::FloatGt(0.0)));
        assert_eq!(frange(0.7, 0.0, 1.0), arg(D::Float(0.7), B::FloatRange(0.0, 1.0)));
        assert_eq!(i64min(252, 1), arg(D::I64(252), B::I64Min(1)));
        assert_eq!(one_of(1, &[-1, 1]), arg(D::I64(1), B::OneOfI64(&[-1, 1])));
        assert_eq!(time_frame(TimeFrame::Day1), arg(D::TimeFrame(TimeFrame::Day1), B::TimeFrame));
        assert_eq!(session_minutes(1440), arg(D::Int(1440), B::IntRange(1, 1440)));
    }

    #[test]
    fn arg_default_value_per_kind() {
        assert_eq!(ArgDefault::Required.value(), None);
        assert_eq!(ArgDefault::Int(12).value(), Some(ArgValue::Usize(12)));
        assert_eq!(ArgDefault::Float(2.5).value(), Some(ArgValue::F64(2.5)));
        assert_eq!(ArgDefault::I64(-1).value(), Some(ArgValue::I64(-1)));
        assert_eq!(
            ArgDefault::TimeFrame(TimeFrame::Min15).value(),
            Some(ArgValue::TimeFrame(TimeFrame::Min15))
        );
    }

    #[test]
    fn arg_bound_bind_per_kind() {
        // Each kind parses once into its typed value, rejecting out-of-domain tokens.
        // IntMin: the period rule (>= 1) and the second-moment rule (>= 2).
        assert_eq!(ArgBound::IntMin(1).bind("1"), Ok(ArgValue::Usize(1)));
        assert!(ArgBound::IntMin(1).bind("0").is_err());
        assert!(ArgBound::IntMin(1).bind("-3").is_err()); // not a usize
        assert!(ArgBound::IntMin(1).bind("abc").is_err());
        assert!(ArgBound::IntMin(2).bind("2").is_ok());
        assert!(ArgBound::IntMin(2).bind("1").is_err());
        // IntRange: matype selector / mavp period ceiling.
        assert_eq!(ArgBound::IntRange(0, 8).bind("0"), Ok(ArgValue::Usize(0)));
        assert!(ArgBound::IntRange(0, 8).bind("8").is_ok());
        assert!(ArgBound::IntRange(0, 8).bind("9").is_err());
        // OneOfI64: increase's ±1 direction.
        assert_eq!(ArgBound::OneOfI64(&[-1, 1]).bind("-1"), Ok(ArgValue::I64(-1)));
        assert!(ArgBound::OneOfI64(&[-1, 1]).bind("0").is_err());
        assert!(ArgBound::OneOfI64(&[-1, 1]).bind("x").is_err());
        // I64Min: hv trading days.
        assert_eq!(ArgBound::I64Min(1).bind("252"), Ok(ArgValue::I64(252)));
        assert!(ArgBound::I64Min(1).bind("0").is_err());
        // Finite: multipliers take any sign but never NaN / inf.
        assert_eq!(ArgBound::Finite.bind("-2.5"), Ok(ArgValue::F64(-2.5)));
        assert!(ArgBound::Finite.bind("nan").is_err());
        assert!(ArgBound::Finite.bind("inf").is_err());
        // FloatMin / FloatGt: SAR acceleration (>= 0) vs ASI divisor (> 0).
        assert_eq!(ArgBound::FloatMin(0.0).bind("0"), Ok(ArgValue::F64(0.0)));
        assert!(ArgBound::FloatMin(0.0).bind("-0.1").is_err());
        assert!(ArgBound::FloatGt(0.0).bind("0.5").is_ok());
        assert!(ArgBound::FloatGt(0.0).bind("0").is_err());
        // FloatRange: T3 vfactor / KDJ seed / MAMA limits.
        assert_eq!(ArgBound::FloatRange(0.0, 1.0).bind("0.7"), Ok(ArgValue::F64(0.7)));
        assert!(ArgBound::FloatRange(0.0, 1.0).bind("1.5").is_err());
        assert!(ArgBound::FloatRange(0.0, 100.0).bind("150").is_err());
        // TimeFrame: the TimeFrame labels only (no rounding of seconds, no panic on a
        // multibyte character).
        assert_eq!(ArgBound::TimeFrame.bind("1d"), Ok(ArgValue::TimeFrame(TimeFrame::Day1)));
        assert_eq!(ArgBound::TimeFrame.bind("1W"), Ok(ArgValue::TimeFrame(TimeFrame::Week1)));
        for bad in ["30s", "10m", "0m", "5x", "xm", "1\u{e9}", ""] {
            assert!(ArgBound::TimeFrame.bind(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn every_directive_minimum_domain_executes_and_matches_compute() {
        use volas_core::{Column, DataFrame, NanPolicy};
        use volas_compute::IndicatorOptions;
        let n = 80usize;
        let mk = |f: fn(usize) -> f64| Column::f64((0..n).map(f).collect());
        let df = DataFrame::new(
            vec!["open".into(), "high".into(), "low".into(), "close".into(), "volume".into(), "flag".into()],
            vec![
                mk(|i| 100.0 + (i as f64) * 0.3),
                mk(|i| 102.0 + (i as f64) * 0.35 + ((i % 5) as f64)),
                mk(|i| 98.0 + (i as f64) * 0.25 - ((i % 3) as f64)),
                mk(|i| 100.5 + (i as f64) * 0.3 + ((i % 7) as f64) * 0.2),
                mk(|i| 1000.0 + (i as f64) * 10.0),
                Column::bool((0..n).map(|i| i % 2 == 0).collect()),
            ],
            None,
        ).unwrap();
        let min_gt1_allowed: &[(&str, Option<&str>, usize)] = &[
            ("aroon", Some("up"), 2), ("aroon", Some("down"), 2), ("aroonosc", None, 2),
            ("bbw", None, 2), ("beta", None, 2), ("boll", Some("upper"), 2), ("boll", Some("lower"), 2),
            ("cci", None, 2), ("change", None, 2), ("chop", None, 2), ("cog", None, 2),
            ("correl", None, 2), ("dev", None, 2), ("hv", None, 2), ("kurt", None, 4),
            ("linearreg", None, 2), ("linearreg_angle", None, 2), ("linearreg_intercept", None, 2),
            ("linearreg_slope", None, 2),
            ("median", None, 2), ("mode", None, 2), ("quantile", None, 2), ("rank", None, 2),
            ("rci", None, 2), ("sem", None, 2), ("skew", None, 3), ("stddev", None, 2),
            ("tsf", None, 2), ("ttm_squeeze", None, 2), ("ttm_squeeze", Some("on"), 2), ("var", None, 2),
        ];
        for (name, sub, spec) in every_line() {
            if let Some(Arg { bound: ArgBound::IntMin(min), .. }) = spec.args.first() {
                if *min >= 2 {
                    assert!(
                        min_gt1_allowed.contains(&(name.as_str(), sub.as_deref(), *min)),
                        "unexpected IntMin({min}) on {name}.{sub:?}; verify against compute owner"
                    );
                }
            }
            let args: Vec<String> = spec.args.iter().map(|a| match a.bound {
                ArgBound::IntMin(m) | ArgBound::IntRange(m, _) => m.to_string(),
                ArgBound::I64Min(m) => m.to_string(),
                ArgBound::OneOfI64(xs) => xs[0].to_string(),
                ArgBound::Finite => "1.0".into(),
                ArgBound::FloatMin(lo) | ArgBound::FloatRange(lo, _) => format!("{lo}"),
                ArgBound::FloatGt(lo) => format!("{}", lo + 0.5),
                ArgBound::TimeFrame => "1m".into(),
            }).collect();
            let head = match &sub {
                Some(s) => format!("{name}.{s}"),
                None => name.clone(),
            };
            let series = if name == "repeat" {
                "@flag"
            } else if spec.series.iter().any(|s| s.is_empty()) {
                "@close,close"
            } else {
                ""
            };
            let expr = if args.is_empty() {
                format!("{head}{series}")
            } else {
                format!("{head}:{}{series}", args.join(","))
            };
            let ast = crate::parse(&expr).unwrap_or_else(|e| panic!("min domain parse failed for {expr}: {e}"));
            let out = crate::execute(&df, &ast, IndicatorOptions::default())
                .unwrap_or_else(|e| panic!("min domain execute failed for {expr}: {e}"));
            assert_eq!(out.len(), n, "{expr}");
        }
        // All 8 statistic window directives follow the caller's nan_policy.
        let omit = IndicatorOptions { nan_policy: NanPolicy::Omit, ..Default::default() };
        for (name, args, expect) in [
            ("median", vec![ArgValue::Usize(3)], NanPolicy::Omit),
            ("quantile", vec![ArgValue::Usize(3), ArgValue::F64(0.5)], NanPolicy::Omit),
            ("rank", vec![ArgValue::Usize(3)], NanPolicy::Omit),
            ("skew", vec![ArgValue::Usize(3)], NanPolicy::Omit),
            ("kurt", vec![ArgValue::Usize(4)], NanPolicy::Omit),
            ("sem", vec![ArgValue::Usize(3)], NanPolicy::Omit),
            ("dev", vec![ArgValue::Usize(3)], NanPolicy::Omit),
            ("mode", vec![ArgValue::Usize(3)], NanPolicy::Omit),
        ] {
            let req = crate::exec::special::window_request(name, &args, omit).unwrap();
            assert_eq!(req.effective_nan_policy(), expect, "{name}");
        }
    }
}
