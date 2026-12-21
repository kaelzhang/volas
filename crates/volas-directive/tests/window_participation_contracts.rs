use volas_compute::{Clock, IndicatorOptions};
use volas_core::{Column, DataFrame, MemoryBudget, NanPolicy, Scalar, Validity, VolasError};
use volas_directive::{bind_live_frame, execute, parse, LiveFrame, ServiceError};

fn assert_column_bits_equal(actual: &Column, expected: &Column, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    assert_eq!(actual.dtype(), expected.dtype(), "{label}: dtype");
    for row in 0..actual.len() {
        assert_eq!(actual.is_valid(row), expected.is_valid(row), "{label}: validity at {row}");
        if actual.is_valid(row) {
            match actual.dtype() {
                volas_core::DType::Bool => {
                    assert_eq!(actual.as_bool().unwrap()[row], expected.as_bool().unwrap()[row], "{label}: row {row}");
                }
                _ => {
                    assert_eq!(actual.get_f64(row).to_bits(), expected.get_f64(row).to_bits(), "{label}: row {row}");
                }
            }
        }
    }
}

fn bind(frame: &LiveFrame, text: &str) -> volas_directive::types::Ast {
    bind_live_frame(frame, &parse(text).unwrap()).unwrap()
}

#[test]
fn retention_over_na_and_nan_gaps_slice_and_bounded_lazy_matches_batch() {
    let mut budget = MemoryBudget::tracked();
    let n = 60;
    let opt_col = |vals: &[Option<f64>]| -> Column {
        let data: Vec<f64> = vals.iter().map(|v| v.unwrap_or(0.0)).collect();
        let mask = Validity::from_valid_iter(vals.len(), vals.iter().map(Option::is_some)).unwrap();
        Column::f64_with(data, mask).unwrap()
    };
    let make_ohlcv = |gap: usize, use_nan: bool| -> DataFrame {
        let mut o = Vec::with_capacity(n);
        let mut h = Vec::with_capacity(n);
        let mut l = Vec::with_capacity(n);
        let mut c = Vec::with_capacity(n);
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            let in_gap = (i % (gap + 3)) >= 3;
            let base = 100.0 + (i as f64) * 0.5 + ((i % 5) as f64);
            if in_gap {
                if use_nan {
                    o.push(Some(f64::NAN));
                    h.push(Some(f64::NAN));
                    l.push(Some(f64::NAN));
                    c.push(Some(f64::NAN));
                    v.push(Some(3.0));
                } else {
                    o.push(None);
                    h.push(None);
                    l.push(None);
                    c.push(None);
                    v.push(Some(3.0));
                }
            } else {
                o.push(Some(base));
                h.push(Some(base + 2.0));
                l.push(Some(base - 2.0));
                c.push(Some(base + 0.5));
                v.push(Some(if i % 2 == 0 { 2.0 } else { 4.0 }));
            }
        }
        DataFrame::new(
            vec!["open".into(), "high".into(), "low".into(), "close".into(), "volume".into()],
            vec![opt_col(&o), opt_col(&h), opt_col(&l), opt_col(&c), opt_col(&v)],
            None,
        ).unwrap()
    };

    let obs_opts = IndicatorOptions { window_clock: Clock::Observations, nan_policy: NanPolicy::Omit, ..IndicatorOptions::default() };
    let obs_exprs = [
        "alma:5", "aroon.up:4", "aroon.down:4", "aroonosc:4",
        "brar.ar:5", "brar.br:5", "chop:5", "donchian:4",
        "ichimoku.kijun:3,5,8", "ichimoku.senkou_a:3,5,8", "ichimoku.senkou_b:3,5,8",
        "midpoint:4", "midprice:4", "mike.strongr:4", "mike.weakr:4",
        "minmax.max:4", "minmax.min:4", "pivothigh:2,2", "pivotlow:2,2",
        "psy:5", "rsv:5", "stochf.k:4,3,0", "style.doji", "style.morningstar",
        "swma", "ttm_squeeze:5", "ttm_squeeze.on:5", "vortex.plus:4", "vortex.minus:4",
    ];
    for gap in [2, 6] {
        let df = make_ohlcv(gap, false);
        for expr in obs_exprs {
            let parsed = parse(expr).unwrap();
            let oracle = execute(&df, &parsed, obs_opts).unwrap();
            // Slice + append + refresh
            let mut parent = LiveFrame::new(df.slice_rows_in_budget(0, 48, volas_core::SliceMode::ReadOnly, &mut budget).unwrap()).unwrap();
            let ast = bind(&parent, expr);
            parent.install_computed(expr, ast, obs_opts, &mut budget).unwrap();
            let mut sliced = parent.slice_rows(45, 48, &mut budget).unwrap();
            sliced.append_rows(&df.slice_rows_in_budget(48, n, volas_core::SliceMode::ReadOnly, &mut budget).unwrap(), &mut budget).unwrap();
            sliced.refresh_cached(None, &mut budget).unwrap();
            assert_column_bits_equal(sliced.frame().column(expr).unwrap(), &oracle.slice_in_budget(45, n, &mut budget).unwrap(), &format!("slice {expr} gap={gap}"));
            // Bounded lazy multi-append
            let mut bounded = LiveFrame::bounded(df.slice_rows_in_budget(0, 12, volas_core::SliceMode::ReadOnly, &mut budget).unwrap(), 4, &[expr], obs_opts, &mut budget).unwrap();
            for chunk in (12..n).step_by(4) {
                bounded.append_rows(&df.slice_rows_in_budget(chunk, (chunk + 4).min(n), volas_core::SliceMode::ReadOnly, &mut budget).unwrap(), &mut budget).unwrap();
            }
            bounded.refresh_cached(None, &mut budget).unwrap();
            let vis = bounded.visible_view().resolve_visible_row(volas_directive::live::VisRow(0)).map_or(0, |p| p.0);
            let (o, h) = (bounded.origin(), bounded.height());
            let col_name = bounded.frame().names().last().unwrap().as_str();
            assert_column_bits_equal(
                &bounded.frame().column(col_name).unwrap().slice_in_budget(vis, h, &mut budget).unwrap(),
                &oracle.slice_in_budget(o + vis, o + h, &mut budget).unwrap(),
                &format!("bounded lazy {expr} gap={gap}"),
            );
        }
    }

    // NaN gaps under NanPolicy::Omit for cdp, pivot_points, tr.
    let nan_df = make_ohlcv(4, true);
    for expr in ["cdp", "cdp.ah", "pivot_points", "pivot_points.r2", "tr"] {
        let oracle = execute(&nan_df, &parse(expr).unwrap(), obs_opts).unwrap();
        let mut bounded = LiveFrame::bounded(nan_df.slice_rows_in_budget(0, 10, volas_core::SliceMode::ReadOnly, &mut budget).unwrap(), 4, &[expr], obs_opts, &mut budget).unwrap();
        for chunk in (10..n).step_by(5) {
            bounded.append_rows(&nan_df.slice_rows_in_budget(chunk, (chunk + 5).min(n), volas_core::SliceMode::ReadOnly, &mut budget).unwrap(), &mut budget).unwrap();
        }
        bounded.refresh_cached(None, &mut budget).unwrap();
        let vis = bounded.visible_view().resolve_visible_row(volas_directive::live::VisRow(0)).map_or(0, |p| p.0);
        let (o, h) = (bounded.origin(), bounded.height());
        assert_column_bits_equal(
            &bounded.frame().column(expr).unwrap().slice_in_budget(vis, h, &mut budget).unwrap(),
            &oracle.slice_in_budget(o + vis, o + h, &mut budget).unwrap(),
            &format!("bounded lazy NaN {expr}"),
        );
    }

    // mavp under Clock::Positions with NA gaps.
    let pos_opts = IndicatorOptions { window_clock: Clock::Positions, ..IndicatorOptions::default() };
    let gap_df = make_ohlcv(3, false);
    let expr = "mavp:2,6,0@close,volume";
    let oracle = execute(&gap_df, &parse(expr).unwrap(), pos_opts).unwrap();
    let mut bounded = LiveFrame::bounded(gap_df.slice_rows_in_budget(0, 10, volas_core::SliceMode::ReadOnly, &mut budget).unwrap(), 4, &[expr], pos_opts, &mut budget).unwrap();
    for chunk in (10..n).step_by(5) {
        bounded.append_rows(&gap_df.slice_rows_in_budget(chunk, (chunk + 5).min(n), volas_core::SliceMode::ReadOnly, &mut budget).unwrap(), &mut budget).unwrap();
    }
    bounded.refresh_cached(None, &mut budget).unwrap();
    let vis = bounded.visible_view().resolve_visible_row(volas_directive::live::VisRow(0)).map_or(0, |p| p.0);
    let (o, h) = (bounded.origin(), bounded.height());
    let col_name = bounded.frame().names().last().unwrap().as_str();
    assert_column_bits_equal(
        &bounded.frame().column(col_name).unwrap().slice_in_budget(vis, h, &mut budget).unwrap(),
        &oracle.slice_in_budget(o + vis, o + h, &mut budget).unwrap(),
        "bounded lazy mavp Positions",
    );
}

const NAN: f64 = f64::from_bits(0x7ff8_0000_0000_0042);

fn frame(values: &[Option<f64>]) -> DataFrame {
    let valid = Validity::from_valid_iter(values.len(), values.iter().map(Option::is_some)).unwrap();
    let values = values.iter().map(|value| value.unwrap_or(NAN)).collect();
    DataFrame::new(vec!["close".into()], vec![Column::f64_with(values, valid).unwrap()], None).unwrap()
}


fn eval(frame: &DataFrame, text: &str) -> Column {
    execute(frame, &parse(text).unwrap(), IndicatorOptions::default()).unwrap()
}


fn bools(column: &Column) -> Vec<Option<bool>> {
    (0..column.len()).map(|row| match column.numeric_scalar_at(row).unwrap() {
        Scalar::Bool(value) => Some(value),
        Scalar::NA(volas_core::DType::Bool) => None,
        value => panic!("expected a nullable Boolean, got {value:?}"),
    }).collect()
}


fn float_bits(column: &Column) -> Vec<Option<u64>> {
    (0..column.len()).map(|row| match column.numeric_scalar_at(row).unwrap() {
        Scalar::F64(value) => Some(value.to_bits()),
        Scalar::NA(volas_core::DType::F64) => None,
        value => panic!("expected a nullable Float64, got {value:?}"),
    }).collect()
}

#[test]
fn six_comparisons_distinguish_nan_from_na() {
    let data = frame(&[Some(1.0), Some(NAN), None]);
    for (op, expected) in [
        ("<", [Some(false), Some(false), None]),
        ("<=", [Some(true), Some(false), None]),
        ("==", [Some(true), Some(false), None]),
        ("!=", [Some(false), Some(true), None]),
        (">=", [Some(true), Some(false), None]),
        (">", [Some(false), Some(false), None]),
    ] {
        assert_eq!(bools(&eval(&data, &format!("close {op} close"))), expected, "{op}");
    }
}

#[test]
fn increase_uses_exact_integers_and_nullable_kleene_runs() {
    let large = 1i64 << 53;
    let data = DataFrame::new(vec!["close".into()], vec![Column::i64_from_options([
        Some(large), Some(large + 1), Some(large), None, Some(20), Some(21), Some(22),
    ])], None).unwrap();
    // Default observation clock skips NA rows for pairing and emits NA on NA rows.
    assert_eq!(bools(&eval(&data, "increase:1")), [
        None, Some(true), Some(false), None, Some(false), Some(true), Some(true),
    ]);
    assert_eq!(bools(&eval(&data, "increase:2")), [
        None, None, Some(false), None, Some(false), Some(false), Some(true),
    ]);
    // Positional clock keeps positional pairing and Kleene AND across NA rows.
    let rows_clock = IndicatorOptions { window_clock: volas_compute::Clock::Positions, ..Default::default() };
    assert_eq!(bools(&execute(&data, &parse("increase:1").unwrap(), rows_clock).unwrap()), [
        None, Some(true), Some(false), None, None, Some(true), Some(true),
    ]);
    assert_eq!(bools(&execute(&data, &parse("increase:2").unwrap(), rows_clock).unwrap()), [
        None, None, Some(false), Some(false), None, None, Some(true),
    ]);
    let floats = frame(&[Some(1.0), Some(NAN), Some(2.0), Some(1.0)]);
    assert_eq!(bools(&eval(&floats, "increase:1,-1")), [None, Some(false), Some(false), Some(true)]);
    let omit = IndicatorOptions { nan_policy: NanPolicy::Omit, ..Default::default() };
    assert_eq!(bools(&execute(&floats, &parse("increase:1,-1").unwrap(), omit).unwrap()), [
        None, None, Some(false), Some(true),
    ]);
    let raise = IndicatorOptions { nan_policy: NanPolicy::Raise, ..Default::default() };
    assert!(matches!(
        execute(&floats, &parse("increase:1,-1").unwrap(), raise),
        Err(ServiceError::Core(VolasError::Value(_)))
    ));
}

#[test]
fn increase_follows_window_basis_rows_vs_observations() {
    let data = frame(&[Some(1.0), Some(2.0), None, Some(3.0), Some(4.0)]);
    let obs = IndicatorOptions { window_clock: volas_compute::Clock::Observations, ..Default::default() };
    let rows = IndicatorOptions { window_clock: volas_compute::Clock::Positions, ..Default::default() };
    assert_eq!(bools(&execute(&data, &parse("increase:2").unwrap(), obs).unwrap()), [
        None, None, None, Some(true), Some(true),
    ]);
    assert_eq!(bools(&execute(&data, &parse("increase:2").unwrap(), rows).unwrap()), [
        None, None, None, None, None,
    ]);
    // Verify live refresh respects window_basis for increase as well.
    for (options, expected) in [
        (obs, [None, None, None, Some(true), Some(true)]),
        (rows, [None, None, None, None, None]),
    ] {
        let mut b = MemoryBudget::tracked();
        let mut live = LiveFrame::new(data.slice_rows_in_budget(0, 3, volas_core::SliceMode::ReadOnly, &mut b).unwrap()).unwrap();
        live.install_computed("increase:2", bind(&live, "increase:2"), options, &mut b).unwrap();
        for row in 3..data.height() {
            live.append_rows(&data.slice_rows_in_budget(row, row + 1, volas_core::SliceMode::ReadOnly, &mut b).unwrap(), &mut b).unwrap();
            live.refresh_cached(None, &mut b).unwrap();
        }
        assert_eq!(bools(live.frame().column("increase:2").unwrap()), expected, "{options:?}");
    }
}

#[test]
fn statistical_windows_follow_window_clock_for_direct_and_derived_inputs() {
    let data = frame(&[Some(1.0), None, Some(5.0), Some(9.0)]);
    let expected_obs = [None, None, Some(3.0f64.to_bits()), Some(7.0f64.to_bits())];
    let expected_pos = [None, None, None, Some(7.0f64.to_bits())];
    let pos = IndicatorOptions { window_clock: volas_compute::Clock::Positions, ..IndicatorOptions::default() };
    for text in ["median:2", "median:2@(close + 0.)"] {
        let node = parse(text).unwrap();
        let obs_col = eval(&data, text);
        assert_eq!(float_bits(&obs_col), expected_obs, "{text} default observations");
        let pos_col = execute(&data, &node, pos).unwrap();
        assert_eq!(float_bits(&pos_col), expected_pos, "{text} positions");
    }
}

#[test]
fn repeat_emits_na_until_warm_and_requires_consecutive_true_values() {
    let df = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(vec![11.0, 12.0, 9.0, 15.0, 16.0])],
        None,
    )
    .expect("frame");
    let ast = parse("repeat:2@(close>10)").expect("parse repeat");
    let out = execute(&df, &ast, Default::default()).expect("execute repeat");
    let values = out.as_bool().expect("bool output");
    let expected = [None, Some(true), Some(false), Some(false), Some(true)];
    assert_eq!(out.len(), expected.len());
    for (row, exp) in expected.iter().enumerate() {
        assert_eq!(out.is_valid(row).then_some(values[row]), *exp, "row {row}");
    }
}
