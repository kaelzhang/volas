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
    let bars = squeeze_bars(&[(3.0, 1.0), (3.0, 1.0), (3.0, 1.0), (3.0, 1.0),
        (f64::INFINITY, f64::INFINITY), (4.0, 0.0)]);
    let mut budget = MemoryBudget::host_default();
    let node = parse(NAME).unwrap();
    for options in [
        observations(),
        IndicatorOptions { window_clock: Clock::Positions, ..observations() },
        IndicatorOptions { nan_policy: NanPolicy::Propagate, ..observations() },
    ] {
        let mut live = LiveFrame::bounded(bars.slice_data(0, 4).unwrap(), 3, &[NAME], options, &mut budget).unwrap();
        live.append_rows(&bars.slice_data(4, 6).unwrap(), &mut budget).unwrap();
        live.refresh_cached(None, &mut budget).unwrap();
        let name = live.computed_columns().remove(0).0;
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
        assert_eq!(budget.committed(), 0);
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
        let mut budget = MemoryBudget::host_default();
        let mut live = LiveFrame::bounded(data.slice_data(0, 4).unwrap(), 2, &[name], observations(), &mut budget).unwrap();
        let cache = live.computed_columns().remove(0).0;
        for (row, &(high, _)) in bars.iter().enumerate().skip(4) {
            live.append_rows(&data.slice_data(row, row + 1).unwrap(), &mut budget).unwrap();
            live.refresh_cached(None, &mut budget).unwrap();
            let got = live.frame().column(&cache).unwrap();
            // Constant close makes Bollinger width zero. Each participating
            // range is positive and the intervening infinite bars are omitted.
            assert_value(got, got.len() - 1, high.is_finite().then_some(expected));
        }
        assert!(live.origin() > 0);
        let point = live.computed_checkpoint(&cache).expect("retained replay frontier");
        assert!(point.observation_positions().is_some());
        assert!(point.raw_rows < 18, "a gap run must not become retained storage");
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
            let mut budget = MemoryBudget::host_default();
            let mut parent = LiveFrame::new(data.slice_data(0, 48).unwrap()).unwrap();
            let node = bind_live_frame(&parent, &parse(&name).unwrap()).unwrap();
            parent.install_computed(&name, node.clone(), observations(), &mut budget).unwrap();
            let mut live = parent.slice_rows(47, 48, &mut budget).unwrap();
            let point = live.computed_checkpoint(&name).expect("packed branch or nested frontier");
            assert!(point.observation_positions().is_some());
            assert!(!point.stage_history().is_empty());
            live.append_rows(&data.slice_data(48, 60).unwrap(), &mut budget).unwrap();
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
