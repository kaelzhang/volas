//! Boundary contract tests for `LiveFrame`: edits, selections, `with_series` options,
//! `attach_forming_bar`, `FrameEdit::Localize`, and NA vs NaN preservation.

use volas_compute::IndicatorOptions;
use volas_core::budget::MemoryBudget;
use volas_core::{Column, DataFrame, Index, IndexKind, Tz, Validity};
use volas_directive::{bind_live_frame, parse, FrameEdit, LiveFrame, RowSelection, ServiceError};
use volas_time::{AggSpec, TimeFrame};

#[test]
fn with_series_inherits_cached_options_when_none_and_enforces_explicit_options() {
    let mut budget = MemoryBudget::tracked();
    let df = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(vec![1.0, 2.0, 3.0, 4.0])],
        None,
    )
    .unwrap();
    let mut live = LiveFrame::new_in_budget(df, &mut budget).unwrap();
    let non_default = IndicatorOptions {
        nan_policy: volas_core::NanPolicy::Raise,
        ..IndicatorOptions::default()
    };
    let ast = bind_live_frame(&live, &parse("ma:2").unwrap()).unwrap();
    live.install_computed("ma:2", ast, non_default, &mut budget).unwrap();

    // `None` inherits the cached column's non-default options.
    let (val, _) = live
        .with_series("ma:2", None, &mut budget, |e| e.to_string(), |s, _| {
            Ok(s.data().get_f64(3))
        })
        .unwrap();
    assert_eq!(val.to_bits(), 3.5_f64.to_bits());

    // Conflicting explicit options are rejected.
    let err = live
        .with_series(
            "ma:2",
            Some(IndicatorOptions::default()),
            &mut budget,
            |e| e,
            |_, _| Ok(()),
        )
        .unwrap_err();
    assert!(matches!(err, ServiceError::Directive(volas_directive::DirectiveError::Directive(_))));
}

#[test]
fn frame_edit_localize_and_attach_forming_bar_preserve_schema_and_continue() {
    let mut budget = MemoryBudget::tracked();
    let idx = Index::new(
        None,
        IndexKind::Datetime(vec![0, 60_000_000_000].into(), Tz::Naive),
    )
    .unwrap();
    let df = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![10.0, 20.0])], Some(idx))
        .unwrap();
    let live = LiveFrame::new_in_budget(df, &mut budget).unwrap();
    let mut localized = live
        .edit(FrameEdit::Localize(Some(Tz::Utc)), &mut budget)
        .unwrap();
    assert_eq!(localized.frame().index().tz(), Tz::Utc);
    localized
        .attach_forming_bar(TimeFrame::Min1, AggSpec::ohlcv(), &mut budget)
        .unwrap();
    assert!(localized.forming_bar().is_some());

    let selected = localized
        .select_rows(RowSelection::Contiguous(0..2), &mut budget)
        .unwrap();
    assert_eq!(selected.height(), 2);
}

#[test]
fn live_frame_preserves_na_versus_nan_across_refresh() {
    let mut budget = MemoryBudget::tracked();
    let valid = Validity::from_valid_iter(3, [true, false, true]).unwrap();
    let df = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64_with(vec![1.0, 0.0, f64::NAN], valid).unwrap()],
        None,
    )
    .unwrap();
    let mut live = LiveFrame::new_in_budget(df, &mut budget).unwrap();
    let ast = bind_live_frame(&live, &parse("ema:2").unwrap()).unwrap();
    live.install_computed("ema:2", ast, IndicatorOptions::default(), &mut budget)
        .unwrap();
    let col = live.frame().column("ema:2").unwrap();
    assert!(col.is_valid(2));
    assert!(col.get_f64(2).is_nan());
}
