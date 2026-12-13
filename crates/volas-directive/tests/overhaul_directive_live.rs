//! Regression tests for live directive execution, bounded window retention,
//! directive namespace validation, error formatting, and scalar truth semantics.

use volas_core::{Column, DataFrame, MemoryBudget, VolasError};
use volas_compute::IndicatorOptions;
use volas_directive::live::namespace::{self, ColumnRole};
use volas_directive::live::{LiveFrame, StateBuffer, WindowState};
use volas_directive::{execute, parse, refresh_frame};

fn sample_df(values: Vec<f64>) -> DataFrame {
    DataFrame::new(vec!["close".into()], vec![Column::f64(values)], None).expect("sample frame")
}

#[test]
fn live_frame_install_and_refresh_without_downcast() {
    let df = sample_df(vec![10.0, 12.0, 14.0, 16.0, 18.0]);
    let mut live = LiveFrame::new(df).expect("live frame");
    let ast = parse("ema:3").expect("parse ema");
    let mut budget = MemoryBudget::host_default();
    live.install_computed("ema:3", (*ast).clone(), IndicatorOptions::default(), &mut budget)
        .expect("install computed");
    assert!(live.has_computed());
    assert!(live.is_computed("ema:3"));
    assert!(live.computed_directive("ema:3").is_some());

    let projected = refresh_frame(&live);
    assert!(projected.has_column("close"));
    assert!(!projected.has_column("ema:3"));

    let (published, res) =
        live.refresh_cached_reporting(Some("ema:3"), &mut volas_core::MemoryBudget::host_default());
    res.expect("refresh cached");
    assert!(!published);
}

#[test]
fn window_state_logical_range_admit_origin_and_compaction() {
    let ws = WindowState::new(3, 2).expect("window state");
    assert_eq!(ws.window(), 3);
    assert_eq!(ws.lookback(), 2);
    assert_eq!(ws.capacity(), 5);
    assert_eq!(ws.logical_range(2), (0, 2));
    assert_eq!(ws.logical_range(5), (2, 3));

    assert!(WindowState::new(0, 2).is_err());
    let restored = WindowState::restored(3, 2, vec!["ema:2".into()]).expect("restored");
    assert_eq!(restored.declared(), &["ema:2".to_string()]);

    let limit = volas_core::numeric::F64_EXACT_INT as usize;
    assert_eq!(WindowState::admit_origin(limit - 2, 2, true).expect("fits"), limit);
    assert!(matches!(
        WindowState::admit_origin(limit, 1, true),
        Err(VolasError::Overflow(_))
    ));
    assert!(WindowState::admit_origin(limit, 1, false).is_ok());

    let df = sample_df((0..12).map(f64::from).collect());
    let mut live = LiveFrame::with_window(df, ws).expect("windowed live frame");
    let mut budget = MemoryBudget::host_default();
    live.compact_tail(&mut budget).expect("compact tail");
    assert_eq!(live.frame().height(), 5);
    assert_eq!(live.origin(), 7);
}

#[test]
fn namespace_detects_alias_and_duplicate_conflicts() {
    assert_eq!(namespace::data_identity("close"), "close");
    assert!(namespace::validate_data_names(["open", "high", "low", "close"]).is_ok());
    assert!(namespace::validate_data_names(["close", "close"]).is_err());
    assert!(namespace::validate_column_names([
        ("atr:14", ColumnRole::Data),
        ("ATR:014", ColumnRole::Computed),
    ])
    .is_err());
}

#[test]
fn missing_column_delegates_to_column_not_found_escaping() {
    let df = sample_df(vec![1.0, 2.0, 3.0]);
    let ast = volas_directive::bind_command(
        "ma",
        None,
        &[Some("2".into())],
        &[volas_directive::types::Node::Data("missing_col".into())],
    )
    .expect("bind");
    let err = execute(&df, &ast, IndicatorOptions::default()).unwrap_err();
    let expected = VolasError::ColumnNotFound("missing_col".into()).to_string();
    assert!(
        matches!(err, VolasError::Directive(ref msg) if msg == &expected),
        "expected Directive({expected:?}), got {err:?}"
    );
}

#[test]
fn value_truth_matches_scalar_truth_on_zero_and_nan() {
    let valid = volas_core::Validity::from_valid_iter(5, [true, true, true, true, false]).unwrap();
    let df = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64_with(vec![0.0, -0.0, 1.5, f64::NAN, 0.0], valid).unwrap()],
        None,
    )
    .expect("frame");
    let ast = parse("~x").expect("parse");
    let out = execute(&df, &ast, IndicatorOptions::default()).expect("execute");
    let bools = out.as_bool().expect("bool output");
    assert_eq!(out.is_valid(0).then_some(bools[0]), Some(true));
    assert_eq!(out.is_valid(1).then_some(bools[1]), Some(true));
    assert_eq!(out.is_valid(2).then_some(bools[2]), Some(false));
    assert_eq!(out.is_valid(3).then_some(bools[3]), Some(false));
    assert_eq!(out.is_valid(4).then_some(bools[4]), None);
}

#[test]
fn state_buffer_word_pair_snapshot_and_previous() {
    let [last, prev] = StateBuffer::word_pair([Some(vec![10.0, 20.0]), Some(vec![5.0, 15.0])], 0)
        .expect("word pair");
    let last = last.expect("last");
    let prev = prev.expect("previous");
    let mut budget = MemoryBudget::host_default();
    assert_eq!(&*last.snapshot(0, &mut budget).expect("last snap"), &[10.0, 20.0]);
    assert_eq!(&*prev.snapshot(0, &mut budget).expect("prev snap"), &[5.0, 15.0]);
    assert_eq!(last.previous().expect("projected").words(), Some([5.0, 15.0].as_slice()));
}

#[test]
fn execute_resume_seven_arg_contract() {
    let df = sample_df((1..=10).map(f64::from).collect());
    let ast = parse("ema:3").expect("parse");
    let options = IndicatorOptions::default();
    let cp = volas_directive::exec::capture(&df, &ast, 5, options)
        .expect("capture")
        .expect("checkpoint");
    let mut budget = MemoryBudget::host_default();
    let (tail, next) = volas_directive::exec::execute_resume(
        &df,
        &ast,
        &cp,
        5..10,
        0,
        options,
        &mut budget,
    )
    .expect("resume")
    .expect("resumed");
    assert_eq!(tail.len(), 5);
    assert_eq!(next.at, 9);
}


#[test]
fn live_frame_append_cell_write_drop_and_compact_preserve_invariants() {
    let base = DataFrame::new(
        vec!["close".into(), "volume".into()],
        vec![
            Column::f64(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            Column::f64(vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0]),
        ],
        None,
    )
    .expect("base frame");
    let mut live = LiveFrame::new(base).expect("live frame");
    live.set_window(WindowState::new(2, 2).expect("window"));

    let ast = (*parse("ema:3").expect("parse")).clone();
    let mut budget = MemoryBudget::host_default();
    live.install_computed("ema:3", ast, IndicatorOptions::default(), &mut budget)
        .expect("install");
    live.declare_window_column("ema:3".into());
    assert!(live.is_computed("ema:3"));
    assert_eq!(live.data_frame().expect("data").width(), 2);

    // Appending rows marks computed columns stale and preserves data-only slices.
    let extra = DataFrame::new(
        vec!["close".into(), "volume".into()],
        vec![Column::f64(vec![7.0, 8.0]), Column::f64(vec![70.0, 80.0])],
        None,
    )
    .expect("extra");
    live.append_rows(&extra, &mut volas_core::MemoryBudget::host_default()).expect("append_rows");
    assert_eq!(live.frame().height(), 8);
    assert!(live.has_stale_computed());

    // Compaction drops the head down to capacity while advancing origin.
    live.compact_tail(&mut budget).expect("compact_tail");
    assert_eq!(live.frame().height(), 4);
    assert_eq!(live.origin(), 4);

    // Dropping an input column automatically drops dependent computed columns.
    let dropped = live.drop_columns(&["close".into()]).expect("drop_columns");
    assert!(!dropped.frame().has_column("close"));
    assert!(!dropped.is_computed("ema:3"));
}
