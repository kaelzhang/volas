use crate::session_fixtures as session;

use volas_core::{Column, DataFrame};
use volas_directive::{
    exec::{execute},
    live::{Checkpoint, LiveFrame},
    parse,
};
use session::capture;

fn ohlcv(n: usize) -> DataFrame {
    let close: Vec<f64> = (0..n)
        .map(|i| 50.0 + i as f64 * 0.3 + (i as f64 * 0.21).sin() * 2.0)
        .collect();
    let open: Vec<f64> = close.iter().map(|v| v - 0.3).collect();
    let high: Vec<f64> = close.iter().map(|v| v + 1.2).collect();
    let low: Vec<f64> = close.iter().map(|v| v - 1.4).collect();
    let volume: Vec<f64> = (0..n).map(|i| 1000.0 + i as f64 * 10.0).collect();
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

fn assert_f64_same(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        let close = (a - e).abs() <= 1e-10 + 1e-12 * e.abs();
        assert!(
            close || a.to_bits() == e.to_bits() || (a.is_nan() && e.is_nan()),
            "index {i}: {a:?} != {e:?}"
        );
    }
}

fn resume_matches_full(df: &DataFrame, directive: &str, from: usize) {
    let node = parse(directive).unwrap();
    let head = df.slice_data(0, from).unwrap();
    execute(&head, &node, Default::default()).unwrap();
    let state = capture(df, &node, from, Default::default()).unwrap()
        .unwrap_or_else(|| panic!("no initial state for {directive}"));
    let (tail, _) = {
        let budget = &mut volas_core::MemoryBudget::host_default();
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(df, &workspace).with_options(Default::default());
        crate::exec_resume::resume::execute_resume_in(frame, &node, &state, from..df.height(), 0, budget)
    }.unwrap()
        .unwrap_or_else(|| panic!("no resume for {directive}"));
    let full = execute(df, &node, Default::default()).unwrap().to_f64_vec().unwrap();
    assert_f64_same(&tail.to_f64_vec().unwrap(), &full[from..]);
}

/// One step of `directive` at `row` from its state over the rows before.
fn step(df: &DataFrame, directive: &str, row: usize) -> Option<f64> {
    let node = parse(directive).unwrap();
    let point = capture(df, &node, row, Default::default()).unwrap()?;
    {
        let budget = &mut volas_core::MemoryBudget::host_default();
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(df, &workspace).with_options(Default::default());
        crate::exec_resume::resume::execute_resume_in(frame, &node, &point, row..row + 1, 0, budget)
    }
        .unwrap().map(|(column, _)| column.to_f64_vec().unwrap()[0])
}

/// A formula of its own row (the price transforms, TR, the momentum family) steps one
/// row with an empty state, exactly as the full kernel computes it.
#[test]
fn a_row_formula_steps_like_its_kernel() {
    let df = ohlcv(20);
    for directive in [
        "avgprice", "medprice", "typprice", "wclprice", "bop", "tr", "mom:3", "roc:3", "rocp:3", "rocr:3",
        "rocr100:3", "mom:30",
    ] {
        let full = execute(&df, &parse(directive).unwrap(), Default::default()).unwrap().to_f64_vec().unwrap();
        for row in [1, 5, 19] {
            let Some(value) = step(&df, directive, row) else {
                assert!(row < volas_directive::lookback::lookback(&parse(directive).unwrap()));
                continue;
            };
            assert_f64_same(&[value], &[full[row]]);
        }
    }
    // a row past the end declines; TR has no prior bar at row 0
    let node = parse("avgprice").unwrap();
    let point = capture(&df, &node, df.height(), Default::default()).unwrap().unwrap();
    assert!(matches!({
        let budget = &mut volas_core::MemoryBudget::host_default();
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(&df, &workspace).with_options(Default::default());
        crate::exec_resume::resume::execute_resume_in(frame, &node, &point, 20..21, 0, budget)
    },
        Err(volas_core::VolasError::Shape(_))));
    assert!(step(&df, "tr", 0).is_none());
    let zero_prior = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![0.0, 1.0, 2.0])], None).unwrap();
    assert_eq!(step(&zero_prior, "roc:2", 2).unwrap(), 0.0);
}

#[test]
fn a_row_formula_resumes_its_tail_like_its_kernel() {
    let df = ohlcv(12);
    for directive in [
        "avgprice", "medprice", "typprice", "wclprice", "bop", "tr", "mom:3", "roc:3", "rocp:3", "rocr:3", "rocr100:3",
    ] {
        let node = parse(directive).unwrap();
        let from = volas_directive::lookback::lookback(&node).max(1);
        let seed = capture(&df, &node, from, Default::default()).unwrap().unwrap();
        let (tail, state) = {
            let budget = &mut volas_core::MemoryBudget::host_default();
            let workspace = budget.workspace("directive resume");
            let frame = crate::operands::Frame::new(&df, &workspace).with_options(Default::default());
            crate::exec_resume::resume::execute_resume_in(frame, &node, &seed, from..df.height(), 0, budget)
        }.unwrap()
            .unwrap_or_else(|| panic!("tail resume failed for {directive}"));
        assert_eq!(state, capture(&df, &node, df.height(), Default::default()).unwrap().unwrap());
        assert_f64_same(&tail.to_f64_vec().unwrap(), &execute(&df, &node, Default::default()).unwrap().to_f64_vec().unwrap()[from..]);
    }
}

#[test]
fn a_step_reads_an_integer_column_as_f64() {
    let df = DataFrame::new(vec!["close".into()], vec![Column::i64(vec![10, 11, 13, 12])], None).unwrap();
    assert_eq!(step(&df, "mom:2", 3).unwrap(), 1.0);
}

#[test]
fn node_resume_dispatch_covers_stateless_and_recursive_indicators() {
    let df = ohlcv(180);
    for directive in [
        "avgprice",
        "medprice",
        "typprice",
        "wclprice",
        "bop",
        "tr",
        "mom:5",
        "roc:5",
        "rocp:5",
        "rocr:5",
        "rocr100:5",
        "ema:12",
        "smma:12",
        "dema:12",
        "tema:12",
        "t3:12",
        "trix:12",
        "kama:10",
        "macd",
        "macd.signal",
        "macd.histogram",
        "macdfix",
        "macdfix.signal",
        "macdfix.histogram",
        "rsi:14",
        "cmo:14",
        "atr:14",
        "natr:14",
        "plus_dm:14",
        "minus_dm:14",
        "plus_di:14",
        "minus_di:14",
        "dx:14",
        "adx:14",
        "adxr:14",
        "ht_dcperiod",
        "ht_phasor",
        "ht_phasor.quadrature",
        "ht_dcphase",
        "ht_sine",
        "ht_sine.leadsine",
        "ht_trendline",
        "ht_trendmode",
        "mama",
        "mama.fama",
        "stochrsi.k",
        "stochrsi.d",
        "kdj.k",
        "kdj.d",
        "kdj.j",
        // Group A cumulative / EMA-recursion family.
        "pvt",
        "nvi",
        "pvi",
        "efi:13",
        "tsi:25,13",
        "mass_index:25",
        // the cumulative volume lines, the Keltner middle and bands, SAR, Supertrend
        "obv",
        "ad",
        "wad",
        "keltner",
        "keltner.upper",
        "supertrend",
        "sar",
        "sarext",
    ] {
        resume_matches_full(&df, directive, 120);
    }
}

#[test]
fn execute_dispatch_covers_specialized_indicator_defaults() {
    let df = ohlcv(120);
    for directive in [
        "macdext",
        "macdext.signal",
        "macdext.histogram",
        "stoch.d",
        "stochf.d",
        "stochrsi.d",
    ] {
        let out = execute(&df, &parse(directive).unwrap(), Default::default())
            .unwrap_or_else(|e| panic!("execute failed for {directive}: {e:?}"));
        assert_eq!(out.len(), df.height(), "{directive}");
    }

    for directive in [
        "macdext:12,99",
        "macdext:12,0,26,99",
        "macdext.signal:12,0,26,0,9,99",
    ] {
        // An out-of-range matype is rejected when binding (at parse), so chain
        // parse -> execute to assert the directive is refused somewhere.
        assert!(
            parse(directive).and_then(|n| execute(&df, &n, Default::default())).is_err(),
            "{directive}"
        );
    }
}

#[test]
fn execute_dispatch_covers_specialized_default_fallbacks() {
    let mut df = ohlcv(120);
    df.set_column("high", {
        let mut high = df.column("high").unwrap().to_f64_vec().unwrap();
        high[4] = f64::NAN;
        Column::f64(high)
    })
    .unwrap();
    for directive in ["stoch.d", "stochf.d"] {
        let out = execute(&df, &parse(directive).unwrap(), Default::default())
            .unwrap_or_else(|e| panic!("execute failed for {directive}: {e:?}"));
        assert_eq!(out.len(), df.height(), "{directive}");
    }

    let mut df = ohlcv(120);
    df.set_column("close", {
        let mut close = df.column("close").unwrap().to_f64_vec().unwrap();
        close[20] = f64::NAN;
        Column::f64(close)
    })
    .unwrap();
    let out = execute(&df, &parse("stochrsi.d").unwrap(), Default::default()).unwrap();
    assert_eq!(out.len(), df.height());
}

#[test]
fn unclassified_raw_indicators_match_full_history_execution_bit_for_bit() {
    use volas_compute::indicators as ind;

    let df = ohlcv(80);
    let input = |name| df.column(name).unwrap();
    let (high, low, close) = (input("high"), input("low"), input("close"));
    let options = volas_compute::IndicatorOptions::default();
    let mut budget = volas_core::MemoryBudget::host_default();
    for (text, raw) in [
        ("chop:5", ind::chop(high, low, close, 5, 0, options, &mut budget).unwrap().to_f64_vec().unwrap()),
        ("vortex.plus:5", ind::vortex(high, low, close, 5, true, 0, options, &mut budget).unwrap().to_f64_vec().unwrap()),
        ("vortex.minus:5", ind::vortex(high, low, close, 5, false, 0, options, &mut budget).unwrap().to_f64_vec().unwrap()),
        ("stochrsi.d:2,2,2", ind::stochrsi_d_sma(close, 2, 2, 2, 0, options, &mut budget).unwrap().to_f64_vec().unwrap()),
    ] {
        let full = execute(&df, &parse(text).unwrap(), Default::default()).unwrap().to_f64_vec().unwrap();
        assert_eq!(raw.len(), full.len(), "{text}");
        assert!(full.iter().any(|value| value.is_finite()), "{text}");
        for (row, (&raw, &full)) in raw.iter().zip(&full).enumerate() {
            assert!(raw.to_bits() == full.to_bits() || (raw.is_nan() && full.is_nan()),
                "{text} row {row}: {raw:?} != {full:?}");
        }
    }
}

/// `ma` at a recursive MA type runs as that average's own command, so it continues
/// from that command's state — by the `Vec` resume and by the single-row step — exactly
/// as a full recompute; and `kcw` continues the Keltner band's EMA + ATR pair. Both
/// over a series with a missing row too.
#[test]
fn recursive_moving_averages_and_kcw_continue_from_a_state() {
    let mut df = ohlcv(160);
    for gap in [false, true] {
        if gap {
            let mut close = df.column("close").unwrap().to_f64_vec().unwrap();
            close[120] = f64::NAN;
            df.set_column("close", Column::f64(close)).unwrap();
        }
        for directive in ["ma:5,1", "ma:5,3", "ma:5,4", "ma:5,6", "ma:5,7", "ma:5,8", "kcw", "kcw:7,4,1.5"] {
            let node = parse(directive).unwrap();
            let full = execute(&df, &node, Default::default()).unwrap().to_f64_vec().unwrap();
            let exact = |a: f64, b: f64| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
            for from in [100, 121, 159] {
                let state = capture(&df, &node, from, Default::default()).unwrap().unwrap();
                let (tail, _) = {
                    let budget = &mut volas_core::MemoryBudget::host_default();
                    let workspace = budget.workspace("directive resume");
                    let frame = crate::operands::Frame::new(&df, &workspace).with_options(Default::default());
                    crate::exec_resume::resume::execute_resume_in(frame, &node, &state, from..df.height(), 0, budget)
                }.unwrap().unwrap();
                let tail = tail.to_f64_vec().unwrap();
                assert!(tail.iter().zip(&full[from..]).all(|(&a, &b)| exact(a, b)), "{directive} from {from}");
                let (one, _) = {
                    let budget = &mut volas_core::MemoryBudget::host_default();
                    let workspace = budget.workspace("directive resume");
                    let frame = crate::operands::Frame::new(&df, &workspace).with_options(Default::default());
                    crate::exec_resume::resume::execute_resume_in(frame, &node, &state, from..from + 1, 0, budget)
                }.unwrap().unwrap();
                let v = one.get_f64(0);
                assert!(exact(v, full[from]), "{directive} step at {from}: {v} vs {}", full[from]);
            }
        }
    }
    // a period of 1 is the identity for every type: no recursion, the SMA's own state
    let node = parse("ma:1,1").unwrap();
    let head = df.slice_data(0, 50).unwrap();
    assert!(capture(&head, &node, head.height(), Default::default()).unwrap().is_some());
}

#[test]
fn resume_decline_paths_cover_question_mark_branches() {
    let df = ohlcv(80);
    let live = LiveFrame::new(df.clone()).unwrap();
    let p = |directive: &str| parse(directive).unwrap();
    let tr = capture(&df, &p("tr"), 1, Default::default()).unwrap().unwrap();
    let mom = capture(&df, &p("mom:30"), 30, Default::default()).unwrap().unwrap();

    assert!({
        let budget = &mut volas_core::MemoryBudget::host_default();
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(&df, &workspace).with_options(Default::default());
        crate::exec_resume::resume::execute_resume_in(frame, &p("tr"), &tr, 1..df.height(), 0, budget)
    }.unwrap().is_some());
    assert!({
        let budget = &mut volas_core::MemoryBudget::host_default();
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(&df, &workspace).with_options(Default::default());
        crate::exec_resume::resume::execute_resume_in(frame, &p("mom:30"), &mom, 30..df.height(), 0, budget)
    }.unwrap().is_some());

    for directive in [
        "kama:30",
        "rsi:14",
        "cmo:14",
        "atr:14",
        "natr:14",
        "plus_dm:14",
        "minus_dm:14",
        "dx:14",
        "adx:14",
        "adxr:14",
        "ht_phasor",
        "ht_sine",
        // keltner bands compose the EMA + ATR resumes; the ATR resume declines at from 0.
        "keltner.upper:20,10,2",
        // supertrend's resume composes the ATR resume, which declines at from 0.
        "supertrend:10,3",
    ] {
        let node = p(directive);
        let key = volas_directive::exec::checkpoint_key(&node, |name| df.column(name).ok().map(Column::dtype)).unwrap();
        let binding = live.checkpoint_binding(key, Default::default(), 0, 1).unwrap();
        let point = Checkpoint::with_state_in(binding, volas_compute::StateWords::from_vec_in(vec![0.0; 8], &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
        assert!(
            {
                let budget = &mut volas_core::MemoryBudget::host_default();
                let workspace = budget.workspace("directive resume");
                let frame = crate::operands::Frame::new(&df, &workspace).with_options(Default::default());
                crate::exec_resume::resume::execute_resume_in(frame, &node, &point, 0..df.height(), 0, budget)
            }.unwrap().is_none(),
            "{directive}"
        );
    }
}

#[test]
fn a_huge_window_does_not_allocate_its_declared_size_before_warmup() {
    let df = ohlcv(20);
    for text in ["ma:999999999999", "close-ma:999999999999+obv"] {
        let node = parse(text).unwrap();
        let point = session::capture(&df, &node, df.height(), Default::default()).unwrap().unwrap();
        let state = point.state.as_deref().unwrap();
        assert!(state.len() < 256, "{text}: {} words for {} rows", state.len(), df.height());
    }
    let seed = capture(&df, &parse("ema:999999999999").unwrap(), df.height(), Default::default()).unwrap().unwrap();
    assert!(seed.state.as_deref().unwrap().len() < 100);
    let node = parse("llv:999999999999@(ema:3)").unwrap();
    let chain = capture(&df, &node, df.height(), Default::default()).unwrap().unwrap();
    assert!(chain.state.as_deref().unwrap().len() < 512);

    let extended = ohlcv(21);
    let options = volas_compute::IndicatorOptions::default();
    let point = session::capture(&extended, &node, 20, options).unwrap().unwrap();
    let (tail, next) = {
        let budget = &mut volas_core::MemoryBudget::host_default();
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(&extended, &workspace).with_options(options);
        crate::exec_resume::resume::execute_resume_in(frame, &node, &point, 20..21, 0, budget)
    }.unwrap().unwrap();
    let expected = volas_directive::exec::execute(&extended, &node, options).unwrap().slice(20, 21).unwrap();
    assert!(tail.equals(&expected));
    assert_eq!(next.at, 20);
}
