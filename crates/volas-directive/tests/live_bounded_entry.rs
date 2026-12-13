use volas_compute::IndicatorOptions;
use volas_core::{Column, DataFrame, MemoryBudget, VolasError};
use volas_directive::live::{ANCHOR_CHUNK_POINTS, ANCHOR_SPACING};
use volas_directive::{bind_live_frame, parse, LiveFrame};

fn close_frame(values: &[f64]) -> DataFrame {
    DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(values.to_vec())],
        None,
    )
    .unwrap()
}

fn f64_slice(df: &DataFrame, name: &str, start: usize, len: usize) -> Vec<f64> {
    let col = df.column(name).unwrap();
    (start..start + len).map(|i| col.get_f64(i)).collect()
}

#[test]
fn bounded_window_keeps_visible_rows_and_exact_refreshed_ma_values() {
    let mut budget = MemoryBudget::host_default();
    let initial = close_frame(&[10.0, 20.0, 30.0, 40.0]);
    let mut live = LiveFrame::bounded(
        initial,
        4,
        &["ma:3@close"],
        IndicatorOptions::default(),
        &mut budget,
    )
    .unwrap();

    assert_eq!(live.logical_range(), (0, 4));
    assert!(live.is_computed("ma:3"));
    assert!(!live.has_stale_computed());

    // Append rows well beyond the drop bound (capacity = 4 + 2 = 6, drop_bound = 12).
    let extra = close_frame(&[
        50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0, 130.0, 140.0,
    ]);
    live.append_rows(&extra, &mut budget).unwrap();
    assert!(live.has_stale_computed());

    live.compact_tail(&mut budget).unwrap();
    assert!(
        live.origin() > 0,
        "head compaction must advance origin once physical height reaches drop bound"
    );
    assert!(
        live.height() < 14,
        "physical height must stay bounded after compaction, got {}",
        live.height()
    );

    live.refresh_cached(None, &mut budget).unwrap();
    assert!(!live.has_stale_computed());
    assert!(live.is_warmed());

    let (start, len) = live.logical_range();
    assert_eq!(len, 4);
    assert_eq!(
        f64_slice(live.frame(), "close", start, len),
        vec![110.0, 120.0, 130.0, 140.0]
    );
    assert_eq!(
        f64_slice(live.frame(), "ma:3", start, len),
        vec![100.0, 110.0, 120.0, 130.0]
    );
}

#[test]
fn bounded_compacts_initial_frame_past_drop_bound() {
    let mut budget = MemoryBudget::host_default();
    let values: Vec<f64> = (1..=14).map(|i| i as f64 * 10.0).collect();
    let live = LiveFrame::bounded(
        close_frame(&values),
        4,
        &["ma:3@close"],
        IndicatorOptions::default(),
        &mut budget,
    )
    .unwrap();

    assert!(live.origin() > 0);
    assert!(live.height() < 14);
    let (start, len) = live.logical_range();
    assert_eq!(len, 4);
    assert_eq!(
        f64_slice(live.frame(), "close", start, len),
        vec![110.0, 120.0, 130.0, 140.0]
    );
    assert_eq!(
        f64_slice(live.frame(), "ma:3", start, len),
        vec![100.0, 110.0, 120.0, 130.0]
    );
}

#[test]
fn bounded_rejects_directive_matching_data_column_with_python_message() {
    let df = DataFrame::new(
        vec!["close".into(), "1".into()],
        vec![
            Column::f64(vec![10.0, 20.0, 30.0, 40.0]),
            Column::f64(vec![1.0, 2.0, 3.0, 4.0]),
        ],
        None,
    )
    .unwrap();
    let mut budget = MemoryBudget::host_default();
    let err = LiveFrame::bounded(
        df,
        4,
        &["1.0"],
        IndicatorOptions::default(),
        &mut budget,
    )
    .err()
    .expect("declaring directive whose canonical name equals a data column must error");
    assert!(
        matches!(err, VolasError::Value(ref msg) if msg == "cannot declare '1.0': its column name '1' is a data column of this DataFrame. Rename the data column — df.rename(columns={'1': '1_data'}) — or declare another directive."),
        "unexpected error: {err:?}"
    );
}

#[test]
fn bounded_rejects_directive_sharing_identity_with_data_column() {
    let df = DataFrame::new(
        vec!["close".into(), "1.0".into()],
        vec![
            Column::f64(vec![10.0, 20.0, 30.0, 40.0]),
            Column::f64(vec![1.0, 2.0, 3.0, 4.0]),
        ],
        None,
    )
    .unwrap();
    let mut budget = MemoryBudget::host_default();
    let err = LiveFrame::bounded(
        df,
        4,
        &["1"],
        IndicatorOptions::default(),
        &mut budget,
    )
    .err()
    .expect("declaring directive sharing identity with a data column must error");
    assert!(
        matches!(err, VolasError::Value(ref msg) if msg == "cannot declare '1': its column name '1' shares directive identity with data column '1.0' of this DataFrame. Rename the data column — df.rename(columns={'1.0': '1.0_data'}) — or declare another directive."),
        "unexpected error: {err:?}"
    );
}

#[test]
fn bounded_rejects_window_zero_and_empty_declarations() {
    let mut budget = MemoryBudget::host_default();
    let err = LiveFrame::bounded(
        close_frame(&[10.0, 20.0, 30.0]),
        0,
        &["ma:3@close"],
        IndicatorOptions::default(),
        &mut budget,
    )
    .err()
    .expect("window 0 must error");
    assert!(
        matches!(err, VolasError::Value(ref msg) if msg == "window must be a positive integer"),
        "unexpected error: {err:?}"
    );

    let empty_err = LiveFrame::bounded(
        close_frame(&[10.0, 20.0, 30.0]),
        4,
        &[],
        IndicatorOptions::default(),
        &mut budget,
    )
    .err()
    .expect("empty declared list must error");
    assert!(
        matches!(
            empty_err,
            VolasError::Value(ref msg)
                if msg == "max_lookback=[] declares no directive — pass the directives the frame computes, or an int (max_lookback=0 for none)"
        ),
        "unexpected error: {empty_err:?}"
    );
}

#[test]
fn append_rows_under_tiny_budget_errors_and_leaves_frame_unchanged() {
    let mut live = LiveFrame::new(close_frame(&[10.0, 20.0, 30.0])).unwrap();
    let mut tiny = MemoryBudget::with_cap(Some(1));
    let err = live
        .append_rows(&close_frame(&[40.0, 50.0]), &mut tiny)
        .unwrap_err();
    assert!(
        matches!(err, VolasError::Memory(_)),
        "expected Memory error, got {err:?}"
    );
    assert_eq!(tiny.committed(), 0);
    assert_eq!(live.height(), 3);
    assert_eq!(f64_slice(live.frame(), "close", 0, 3), vec![10.0, 20.0, 30.0]);
}

#[test]
fn append_folded_under_tiny_budget_errors_and_leaves_frame_unchanged() {
    let mut live = LiveFrame::new(close_frame(&[10.0, 20.0, 30.0])).unwrap();
    let mut tiny = MemoryBudget::with_cap(Some(1));
    let err = live
        .append_folded(&close_frame(&[35.0, 40.0]), true, &mut tiny)
        .unwrap_err();
    assert!(
        matches!(err, VolasError::Memory(_)),
        "expected Memory error, got {err:?}"
    );
    assert_eq!(tiny.committed(), 0);
    assert_eq!(live.height(), 3);
    assert_eq!(f64_slice(live.frame(), "close", 0, 3), vec![10.0, 20.0, 30.0]);
}

#[test]
fn slice_rows_under_tiny_budget_errors_and_leaves_frame_unchanged() {
    let live = LiveFrame::new(close_frame(&[10.0, 20.0, 30.0, 40.0])).unwrap();
    let mut tiny = MemoryBudget::with_cap(Some(1));
    let err = live.slice_rows(1, 3, &mut tiny).err().expect("slice_rows must error under 1-byte cap");
    assert!(
        matches!(err, VolasError::Memory(_)),
        "expected Memory error, got {err:?}"
    );
    assert_eq!(tiny.committed(), 0);
    assert_eq!(live.height(), 4);
    assert_eq!(
        f64_slice(live.frame(), "close", 0, 4),
        vec![10.0, 20.0, 30.0, 40.0]
    );
}

#[test]
fn try_clone_under_tiny_budget_errors_and_leaves_frame_unchanged() {
    let rows = ANCHOR_SPACING * (ANCHOR_CHUNK_POINTS + 2);
    let values: Vec<f64> = (1..=rows).map(|i| i as f64).collect();
    let mut live = LiveFrame::new(close_frame(&values)).unwrap();
    let parsed = parse("ema:3@close").unwrap();
    let ast = bind_live_frame(&live, &parsed).unwrap();
    live.install_computed(
        "ema:3",
        ast,
        IndicatorOptions::default(),
        &mut MemoryBudget::host_default(),
    )
    .unwrap();

    let expected_ema = f64_slice(live.frame(), "ema:3", 0, rows);
    let mut tiny = MemoryBudget::with_cap(Some(1));
    let err = live
        .try_clone(&mut tiny)
        .err()
        .expect("try_clone with cached anchors must error under 1-byte cap");
    assert!(
        matches!(err, VolasError::Memory(_)),
        "expected Memory error, got {err:?}"
    );
    assert_eq!(tiny.committed(), 0);
    assert_eq!(live.height(), rows);
    assert_eq!(f64_slice(live.frame(), "close", 0, rows), values);
    assert_eq!(f64_slice(live.frame(), "ema:3", 0, rows), expected_ema);
}
