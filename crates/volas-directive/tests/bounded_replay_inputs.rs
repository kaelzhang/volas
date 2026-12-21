//! Exact replay of generated ranges and partial-input window outputs.

use volas_compute::{Clock, IndicatorOptions};
use volas_core::{Column, DataFrame, MemoryBudget, NanPolicy, Scalar, Validity};
use volas_directive::{LiveFrame, bind_live_frame, execute, parse};

fn observations() -> IndicatorOptions {
    IndicatorOptions { window_clock: Clock::Observations, nan_policy: NanPolicy::Omit, ..Default::default() }
}

fn column(values: impl IntoIterator<Item = Option<f64>>) -> Column {
    let values: Vec<_> = values.into_iter().collect();
    let validity = Validity::from_valid_iter(values.len(), values.iter().map(Option::is_some)).unwrap();
    Column::f64_with(values.into_iter().map(|value| value.unwrap_or_default()).collect(), validity).unwrap()
}

fn assert_value(actual: &Column, row: usize, expected: Option<f64>) {
    assert_eq!(actual.is_valid(row), expected.is_some(), "validity at row {row}");
    if let Some(expected) = expected {
        assert_eq!(actual.get_f64(row).to_bits(), expected.to_bits(), "bits at row {row}");
    }
}

fn assert_tail(actual: &Column, whole: &Column, start: usize) {
    assert_eq!(actual.dtype(), whole.dtype());
    assert_eq!(actual.len(), whole.len() - start);
    for row in 0..actual.len() {
        let expected = whole.numeric_scalar_at(start + row).unwrap();
        match expected {
            Scalar::NA(_) => assert!(!actual.is_valid(row), "row {}", start + row),
            Scalar::F64(value) => assert_value(actual, row, Some(value)),
            _ => panic!("expected a float comparison"),
        }
    }
}

fn squeeze_bars(bars: &[(f64, f64)]) -> DataFrame {
    DataFrame::new(
        vec!["high".into(), "low".into(), "close".into()],
        vec![
            Column::f64(bars.iter().map(|bar| bar.0).collect()),
            Column::f64(bars.iter().map(|bar| bar.1).collect()),
            Column::f64(vec![2.0; bars.len()]),
        ],
        None,
    ).unwrap()
}

#[test]
fn squeeze_omits_generated_nan_without_losing_the_previous_range() {
    const NAME: &str = "ttm_squeeze.on:2,1,1";
    let budget_handle = volas_core::BudgetLedgerHandle::tracked();
    let mut budget = budget_handle.open_budget();
    let node = parse(NAME).unwrap();
    for options in [
        observations(),
        IndicatorOptions { window_clock: Clock::Positions, ..observations() },
        IndicatorOptions { nan_policy: NanPolicy::Propagate, ..observations() },
    ] {
        let bars = squeeze_bars(&[(3.0, 1.0), (3.0, 1.0), (3.0, 1.0), (3.0, 1.0),
            (f64::INFINITY, f64::INFINITY), (4.0, 0.0)]);
        let mut live = LiveFrame::bounded(bars.slice_rows_in_budget(0, 4, volas_core::SliceMode::ReadOnly, &mut budget).unwrap(), 3, &[NAME], options, &mut budget).unwrap();
        live.append_rows(&bars.slice_rows_in_budget(4, 6, volas_core::SliceMode::ReadOnly, &mut budget).unwrap(), &mut budget).unwrap();
        live.refresh_cached(None, &mut budget).unwrap();
        let name = live.frame().names().iter().find(|n| live.is_computed(n)).unwrap().clone();
        let actual = live.frame().column(&name).unwrap();
        let full = execute(&bars, &node, options).unwrap();
        assert_tail(actual, &full, live.origin());
        if options.nan_policy == NanPolicy::Propagate {
            for row in [4, 5] {
                assert!(actual.is_valid(row));
                assert!(actual.get_f64(row).is_nan());
            }
        } else {
            let expected = if options.window_clock == Clock::Positions { None } else { Some(1.0) };
            for (row, want) in [None, None, Some(1.0), Some(1.0), None, expected].into_iter().enumerate() {
                assert_value(actual, row, want);
            }
        }
        drop(live);
        drop(bars);
        assert_eq!(budget_handle.committed(), 0);
    }
}

#[test]
fn squeeze_keeps_both_observation_clocks_across_repeated_head_cuts() {
    let mut bars = vec![(3.0, 1.0); 4];
    for _ in 0..4 {
        bars.extend([(f64::INFINITY, f64::INFINITY); 18]);
        bars.push((4.0, 0.0));
    }
    let data = squeeze_bars(&bars);
    for (name, expected) in [
        ("midpoint:2+ttm_squeeze.on:2,1,1", 3.0),
        ("ttm_squeeze.on:2,1,1+midpoint:2", 3.0),
        ("median:2@(ttm_squeeze.on:2,1,1)", 1.0),
    ] {
        let budget_handle = volas_core::BudgetLedgerHandle::tracked();
    let mut budget = budget_handle.open_budget();
        let mut live = LiveFrame::bounded(data.slice_rows_in_budget(0, 4, volas_core::SliceMode::ReadOnly, &mut budget).unwrap(), 2, &[name], observations(), &mut budget).unwrap();
        let cache = live.frame().names().iter().find(|n| live.is_computed(n)).unwrap().clone();
        let mut cycle_committed = Vec::new();
        let mut cycle_continuation = Vec::new();
        for (row, &(high, _)) in bars.iter().enumerate().skip(4) {
            live.append_rows(&data.slice_rows_in_budget(row, row + 1, volas_core::SliceMode::ReadOnly, &mut budget).unwrap(), &mut budget).unwrap();
            live.refresh_cached(None, &mut budget).unwrap();
            let got = live.frame().column(&cache).unwrap();
            // Constant close makes Bollinger width zero. Each participating
            // range is positive and the intervening infinite bars are omitted.
            assert_value(got, got.len() - 1, high.is_finite().then_some(expected));
            if (row - 4) % 19 == 18 {
                cycle_committed.push(budget_handle.committed());
                let mut enc_budget = MemoryBudget::tracked();
                cycle_continuation.push(live.encode_continuation(&mut enc_budget).unwrap().as_bytes().len());
            }
        }
        assert!(live.origin() > 0);
        // Repeated 18-row gap runs must not become retained storage:
        // committed budget and continuation size stay bounded across cycles.
        assert_eq!(cycle_committed.len(), 4);
        assert!(
            cycle_committed[3] <= cycle_committed[0],
            "{name}: committed budget grew across gap runs: {cycle_committed:?}",
        );
        assert!(
            cycle_continuation[3] <= cycle_continuation[0] + 64,
            "{name}: continuation size grew across gap runs: {cycle_continuation:?}",
        );
        assert_tail(
            live.frame().column(&cache).unwrap(),
            &execute(&data, &parse(name).unwrap(), observations()).unwrap(),
            live.origin(),
        );
    }
}

#[derive(Clone, Copy)]
enum Line { Tenkan, Kijun, SenkouA, SenkouB, StrongR, StrongS }

impl Line {
    fn value(self, highs: &[f64], lows: &[f64]) -> Option<f64> {
        let extrema = |end: usize, period: usize| {
            let start = end.checked_sub(period)?;
            let high = highs[start..end].iter().copied().reduce(f64::max)?;
            let low = lows[start..end].iter().copied().reduce(f64::min)?;
            Some((high, low))
        };
        let midpoint = |end, period| extrema(end, period).map(|(high, low)| (high + low) / 2.0);
        let end = highs.len();
        match self {
            Self::Tenkan => midpoint(end, 3),
            Self::Kijun => midpoint(end, 5),
            Self::SenkouA => {
                let end = end.checked_sub(5)?;
                Some((midpoint(end, 3)? + midpoint(end, 5)?) / 2.0)
            }
            Self::SenkouB => midpoint(end.checked_sub(5)?, 8),
            Self::StrongR => extrema(end, 4).map(|(high, low)| 2.0 * high - low),
            Self::StrongS => extrema(end, 4).map(|(high, low)| 2.0 * low - high),
        }
    }
}

#[test]
fn packed_multi_output_windows_keep_their_declared_dispatch_arity() {
    let accepted = |row| row % 9 < 3;
    let high = |row| 102.0 + row as f64;
    let low = |row| 98.0 + row as f64;
    let data = DataFrame::new(
        vec!["high".into(), "low".into(), "close".into()],
        vec![
            column((0..60).map(|row| accepted(row).then(|| high(row)))),
            column((0..60).map(|row| accepted(row).then(|| low(row)))),
            column((0..60).map(|row| accepted(row).then_some(100.0 + row as f64))),
        ],
        None,
    ).unwrap();
    for (command, line) in [
        ("ichimoku.tenkan:3,5,8", Line::Tenkan), ("ichimoku.kijun:3,5,8", Line::Kijun),
        ("ichimoku.senkou_a:3,5,8", Line::SenkouA), ("ichimoku.senkou_b:3,5,8", Line::SenkouB),
        ("mike.strongr:4", Line::StrongR), ("mike.strongs:4", Line::StrongS),
    ] {
        for (name, nested) in [
            (format!("hhv:3+{command}"), false),
            (format!("{command}@(hhv:2@high),low,close"), true),
        ] {
            let mut budget = MemoryBudget::tracked();
            let mut parent = LiveFrame::new(data.slice_rows_in_budget(0, 48, volas_core::SliceMode::ReadOnly, &mut budget).unwrap()).unwrap();
            let node = bind_live_frame(&parent, &parse(&name).unwrap()).unwrap();
            parent.install_computed(&name, node.clone(), observations(), &mut budget).unwrap();
            let mut live = parent.slice_rows(47, 48, &mut budget).unwrap();
            live.append_rows(&data.slice_rows_in_budget(48, 60, volas_core::SliceMode::ReadOnly, &mut budget).unwrap(), &mut budget).unwrap();
            live.refresh_cached(None, &mut budget).unwrap();
            let actual = live.frame().column(&name).unwrap();
            let whole = execute(&data, &node, observations()).unwrap();
            assert_tail(actual, &whole, 47);
            let mut highs = Vec::new();
            let mut lows = Vec::new();
            let mut bars = 0;
            for row in 0..60 {
                let expected = if accepted(row) {
                    bars += 1;
                    // On the increasing input, the nested two-observation high
                    // equals the current high once its first window has warmed.
                    if !nested || bars >= 2 {
                        highs.push(high(row));
                        lows.push(low(row));
                    }
                    line.value(&highs, &lows).and_then(|value| {
                        if nested { Some(value) } else { (bars >= 3).then_some(high(row) + value) }
                    })
                } else {
                    None
                };
                assert_value(&whole, row, expected);
                if row >= 47 {
                    assert_value(actual, row - 47, expected);
                }
            }
        }
    }
}

#[test]
fn bounded_execution_preserves_native_booleans_and_float_precision_errors() {
    use volas_core::{DType, VolasError};
    use volas_directive::{BoundedLookback, BoundedOptions};
    use volas_directive::live::{BoundRejectionKind, ServiceError};

    let n = 1_i64 << 53;
    let mut open = vec![0; 48];
    let mut close = vec![0; 48];
    open[45..].copy_from_slice(&[n, n + 1, n]);
    close[45..].copy_from_slice(&[n + 1, n, 0]);
    let source = DataFrame::new(
        vec!["open".into(), "high".into(), "low".into(), "close".into()],
        vec![Column::i64(open), Column::f64(vec![(n + 2) as f64; 48]),
             Column::i64(vec![0; 48]), Column::i64(close)],
        None,
    ).unwrap();
    let opts = observations();
    let bounds = BoundedOptions::new(3, BoundedLookback::Count(20), opts).unwrap();
    let mut budget = MemoryBudget::tracked();
    let mut live = LiveFrame::bounded_with(source, bounds, &mut budget).unwrap();
    assert!(live.origin() > 0);
    for (name, expected) in [
        ("style.bullish", [true, false, false]),
        ("style.bearish", [false, true, true]),
        ("repeat:1@close", [true, true, false]),
        ("repeat:1@(style.bullish)", [true, false, false]),
    ] {
        live.with_series(name, Some(opts), &mut budget, |e| e, |series, _| {
            let col = series.data();
            assert_eq!(col.dtype(), DType::Bool, "{name}");
            assert_eq!(col.as_bool().unwrap(), expected, "{name}");
            assert!((0..3).all(|row| col.is_valid(row)), "{name}");
            Ok(())
        }).unwrap();
    }
    for name in ["style.doji", "minmax.min:2", "repeat:1@(minmax.min:2)",
        "mike.strongr:3", "ichimoku.tenkan:3,5,8"] {
        let result = live.evaluate_visible_in_budget(name, None, opts, &mut budget);
        let Err(ServiceError::Core(VolasError::PrecisionLoss(message))) = result else {
            panic!("{name}: {result:?}");
        };
        let row = if name == "style.doji" { 46 } else { 45 };
        assert!(message.ends_with(&format!("row {row}")), "{name}: {message}");
    }
    let err = live.with_series("increase:1", Some(opts), &mut budget, |e| e, |_, _| Ok(())).unwrap_err();
    assert!(matches!(err, ServiceError::Bound(rejection) if rejection.kind == BoundRejectionKind::Counted));
}

#[test]
fn bounded_admission_checks_indicator_dtypes_before_integer_rows() {
    use volas_core::VolasError;
    use volas_directive::{BoundedLookback, BoundedOptions};
    use volas_directive::live::ServiceError;

    let opts = observations();
    let mut budget = MemoryBudget::tracked();
    for close in [(1_i64 << 53) + 1, 8] {
        let source = DataFrame::new(
            vec!["high".into(), "low".into(), "close".into()],
            vec![Column::str(vec!["text".into(); 48]), Column::i64(vec![close; 48]),
                 Column::i64(vec![close; 48])],
            None,
        ).unwrap();
        let bounds = BoundedOptions::new(3, BoundedLookback::Count(4), opts).unwrap();
        let live = LiveFrame::bounded_with(source.clone(), bounds, &mut budget).unwrap();
        for name in ["rsv:2", "medprice"] {
            let Err(ServiceError::Core(VolasError::DType(batch))) = execute(&source, &parse(name).unwrap(), opts) else {
                panic!("{name} must reject its text input");
            };
            let result = live.evaluate_visible_in_budget(name, None, opts, &mut budget);
            assert!(matches!(result, Err(ServiceError::Core(VolasError::DType(ref bounded))) if *bounded == batch),
                "{name} with close={close}: {result:?}");
        }
    }
}

#[test]
fn retained_lookback_stays_funded_during_nested_suffix_proof() {
    use volas_core::VolasError;
    use volas_directive::live::ServiceError;

    let rows = 8192;
    let head = rows - 1024 - 3;
    let valid = Validity::from_valid_iter(rows, (0..rows).map(|row| row != head)).unwrap();
    let source = DataFrame::new(
        vec!["open".into(), "close".into()],
        vec![Column::f64(vec![11.0; rows]), Column::f64_with(vec![3.0; rows], valid).unwrap()],
        None,
    ).unwrap();
    let opts = observations();
    let mut budget = MemoryBudget::tracked();
    let mut live = LiveFrame::bounded(source, 3, &["llv:1025@open"], opts, &mut budget).unwrap();
    assert_eq!(live.origin(), head);
    let expression = "llv:1025@(close+0)";
    let tight_handle = volas_core::BudgetLedgerHandle::with_cap(35_000);
    let mut tight = tight_handle.open_budget();
    let err = live.with_series(expression, Some(opts), &mut tight, |e| e, |_, _| Ok(())).unwrap_err();
    assert!(matches!(err, ServiceError::Core(VolasError::Memory(_))), "{err:?}");
    assert_eq!(tight_handle.committed(), 0);
    let ample_handle = volas_core::BudgetLedgerHandle::with_cap(300_000);
    let mut ample = ample_handle.open_budget();
    let (col, _) = live.with_series(expression, Some(opts), &mut ample, |e| e, |series, _| Ok(series.data().clone())).unwrap();
    assert_eq!(col.len(), 3);
    for row in 0..3 {
        assert_value(&col, row, Some(3.0));
    }
    drop(col);
    drop(live);
    assert_eq!(ample_handle.committed(), 0);
}

#[test]
fn periodic_anchors_and_replay_keep_boolean_chain_stages() {
    use volas_core::DType;
    let name = "(ema:2>0)&(increase:1)";
    let source = DataFrame::new(
        vec!["close".into()],
        vec![Column::i64((0..1040).map(|row| 1 + (row % 2) as i64).collect())],
        None,
    ).unwrap();
    let opts = observations();
    let mut budget = MemoryBudget::tracked();
    let mut live = LiveFrame::new(source.slice_rows_in_budget(0, 1030, volas_core::SliceMode::ReadOnly, &mut budget).unwrap()).unwrap();
    let node = bind_live_frame(&live, &parse(name).unwrap()).unwrap();
    live.install_computed(name, node, opts, &mut budget).unwrap();
    let mut tail = live.slice_rows(1024, 1030, &mut budget).unwrap();
    tail.append_rows(&source.slice_rows_in_budget(1030, 1040, volas_core::SliceMode::ReadOnly, &mut budget).unwrap(), &mut budget).unwrap();
    tail.refresh_cached(Some(name), &mut budget).unwrap();
    let got = tail.frame().column(name).unwrap();
    assert_eq!(tail.origin(), 1024);
    assert_eq!((got.dtype(), got.len()), (DType::Bool, 16));
    for row in 0..got.len() {
        assert!(got.is_valid(row), "row {row}");
        assert_eq!(got.as_bool().unwrap()[row], row % 2 == 1, "row {row}");
    }
}
