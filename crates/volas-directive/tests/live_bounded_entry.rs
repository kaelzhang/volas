mod support;

use volas_compute::IndicatorOptions;
use volas_core::budget::MemoryBudget;
use volas_core::{Column, DataFrame, VolasError};
use volas_directive::{bind_live_frame, parse, BoundedLookback, BoundedOptions, LiveFrame, ServiceError};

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
    let mut budget = MemoryBudget::tracked();
    let initial = close_frame(&[10.0, 20.0, 30.0, 40.0]);
    let mut live = LiveFrame::bounded(
        initial,
        4,
        &["ma:3@close"],
        IndicatorOptions::default(),
        &mut budget,
    )
    .unwrap();

    assert_eq!(
        (
            live.visible_view().resolve_visible_row(volas_directive::live::VisRow(0)).map_or(0, |p| p.0),
            live.visible_view().height(),
        ),
        (0, 4)
    );
    assert!(live.is_computed("ma:3"));
    assert!(!live.has_stale_computed());

    // Append rows well beyond the drop bound (capacity = 4 + 2 = 6, drop_bound = 12).
    // Bounded append_rows automatically observes warmup and compacts once past drop bound.
    let extra = close_frame(&[
        50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0, 130.0, 140.0,
    ]);
    live.append_rows(&extra, &mut budget).unwrap();
    assert!(live.has_stale_computed());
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

    let view = live.visible_view();
    let len = view.height();
    let start = view.resolve_visible_row(volas_directive::live::VisRow(0)).map_or(0, |p| p.0);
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
    let mut budget = MemoryBudget::tracked();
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
    let view = live.visible_view();
    let len = view.height();
    let start = view.resolve_visible_row(volas_directive::live::VisRow(0)).map_or(0, |p| p.0);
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
fn bounded_rejects_directive_matching_data_column_with_language_neutral_message() {
    let df = DataFrame::new(
        vec!["close".into(), "1".into()],
        vec![
            Column::f64(vec![10.0, 20.0, 30.0, 40.0]),
            Column::f64(vec![1.0, 2.0, 3.0, 4.0]),
        ],
        None,
    )
    .unwrap();
    let mut budget = MemoryBudget::tracked();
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
        matches!(err, VolasError::Value(ref msg) if msg == "cannot declare '1.0': its column name '1' is a data column of this frame. Rename the data column or declare another directive."),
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
    let mut budget = MemoryBudget::tracked();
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
        matches!(err, VolasError::Value(ref msg) if msg == "cannot declare '1': its column name '1' shares directive identity with data column '1.0' of this frame. Rename the data column or declare another directive."),
        "unexpected error: {err:?}"
    );
}

#[test]
fn bounded_rejects_window_zero_and_empty_declarations() {
    let mut budget = MemoryBudget::tracked();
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
                if msg == "window lookback directives must not be empty"
        ),
        "unexpected error: {empty_err:?}"
    );
}

#[test]
fn append_rows_under_tiny_budget_errors_and_leaves_frame_unchanged() {
    let mut live = LiveFrame::new(close_frame(&[10.0, 20.0, 30.0])).unwrap();
    let mut tiny = support::ar7_capped_budget_with_quantum(1, 1);
    let err = live
        .append_rows(&close_frame(&[40.0, 50.0]), &mut tiny)
        .unwrap_err();
    assert!(
        matches!(err, ServiceError::Core(VolasError::Memory(_))),
        "expected Memory error, got {err:?}"
    );
    assert_eq!(tiny.report().reserved_bytes, 0);
    assert!(tiny.report().refusal_count >= 1);
    assert_eq!(live.height(), 3);
    assert_eq!(f64_slice(live.frame(), "close", 0, 3), vec![10.0, 20.0, 30.0]);
}

#[test]
fn append_folded_under_tiny_budget_errors_and_leaves_frame_unchanged() {
    let mut live = LiveFrame::new(close_frame(&[10.0, 20.0, 30.0])).unwrap();
    let mut tiny = support::ar7_capped_budget_with_quantum(1, 1);
    let err = live
        .append_folded(&close_frame(&[35.0, 40.0]), true, &mut tiny)
        .unwrap_err();
    assert!(
        matches!(err, ServiceError::Core(VolasError::Memory(_))),
        "expected Memory error, got {err:?}"
    );
    assert_eq!(tiny.report().reserved_bytes, 0);
    assert!(tiny.report().refusal_count >= 1);
    assert_eq!(live.height(), 3);
    assert_eq!(f64_slice(live.frame(), "close", 0, 3), vec![10.0, 20.0, 30.0]);
}

#[test]
fn slice_rows_under_tiny_budget_errors_and_leaves_frame_unchanged() {
    let live = LiveFrame::new(close_frame(&[10.0, 20.0, 30.0, 40.0])).unwrap();
    let mut tiny = support::ar7_capped_budget_with_quantum(1, 1);
    let err = live.slice_rows(1, 3, &mut tiny).err().expect("slice_rows must error under 1-byte cap");
    assert!(
        matches!(err, ServiceError::Core(VolasError::Memory(_))),
        "expected Memory error, got {err:?}"
    );
    assert_eq!(tiny.report().reserved_bytes, 0);
    assert!(tiny.report().refusal_count >= 1);
    assert_eq!(live.height(), 4);
    assert_eq!(
        f64_slice(live.frame(), "close", 0, 4),
        vec![10.0, 20.0, 30.0, 40.0]
    );
}

#[test]
fn try_clone_under_tiny_budget_errors_and_leaves_frame_unchanged() {
    let rows = 256 * 10;
    let values: Vec<f64> = (1..=rows).map(|i| i as f64).collect();
    let mut live = LiveFrame::new(close_frame(&values)).unwrap();
    let parsed = parse("ema:3@close").unwrap();
    let ast = bind_live_frame(&live, &parsed).unwrap();
    live.install_computed(
        "ema:3",
        ast,
        IndicatorOptions::default(),
        &mut MemoryBudget::tracked(),
    )
    .unwrap();

    let expected_ema = f64_slice(live.frame(), "ema:3", 0, rows);
    let mut tiny = support::ar7_capped_budget_with_quantum(1, 1);
    let err = live
        .try_clone(&mut tiny)
        .err()
        .expect("try_clone with cached anchors must error under 1-byte cap");
    assert!(
        matches!(err, VolasError::Memory(_)),
        "expected Memory error, got {err:?}"
    );
    assert_eq!(tiny.report().reserved_bytes, 0);
    assert!(tiny.report().refusal_count >= 1);
    assert_eq!(live.height(), rows);
    assert_eq!(f64_slice(live.frame(), "close", 0, rows), values);
    assert_eq!(f64_slice(live.frame(), "ema:3", 0, rows), expected_ema);
}

#[test]
fn bounded_options_classify_empty_declarations_after_the_window_check() {
    use volas_directive::live::{BoundedError, BoundedLookback, BoundedOptions};

    assert!(matches!(
        BoundedOptions::new(4, BoundedLookback::Directives(Vec::new()), Default::default()),
        Err(BoundedError::EmptyDirectives)
    ));
    assert!(matches!(
        BoundedOptions::new(0, BoundedLookback::Directives(Vec::new()), Default::default()),
        Err(BoundedError::Core(VolasError::Value(message))) if message == "window must be a positive integer"
    ));
}

#[test]
fn evaluated_output_remains_funded_until_presentation_returns() {
    let mut budget = support::ar7_capped_budget_with_quantum(1 << 20, 1);
    let mut live = LiveFrame::new(close_frame(&[2.0, 4.0, 8.0, 16.0])).unwrap();
    let before = budget.report().reserved_bytes;
    let map_err = |e: ServiceError| match e {
        ServiceError::Core(e) => e,
        other => VolasError::Value(other.to_string()),
    };
    let budget_ref = budget.clone();
    let result = live.with_series(
        "close+1", Some(Default::default()), &mut budget,
        map_err,
        |series, scope| {
            let column = series.data();
            assert_eq!(column.as_f64().unwrap(), &[3.0, 5.0, 9.0, 17.0]);
            let report = budget_ref.report();
            assert!(report.reserved_bytes >= before + 4 * 8);
            let rem = report.limit_bytes - u128::from(report.reserved_bytes);
            scope.try_reserve(rem + 1, "result presentation").map(|_| ())
        },
    );
    assert!(matches!(result, Err(VolasError::Memory(_))));
    assert_eq!(budget.report().reserved_bytes, before);
    assert!(budget.report().refusal_count >= 1);
    assert_eq!(live.frame().column("close").unwrap().as_f64().unwrap(), &[2.0, 4.0, 8.0, 16.0]);
    let (len, _) = live.with_series(
        "close+1", Some(Default::default()), &mut budget,
        map_err,
        |series, _| {
            let column = series.data();
            assert_eq!(column.as_f64().unwrap(), &[3.0, 5.0, 9.0, 17.0]);
            Ok(column.len())
        },
    ).unwrap();
    assert_eq!(len, 4);
    drop(live);
    assert_eq!(budget.report().reserved_bytes, before);
}

#[test]
fn hidden_history_cast_refusal_preserves_the_memory_diagnostic_and_rows() {
    let mut budget = MemoryBudget::tracked();
    let mut live = LiveFrame::bounded_with(
        close_frame(&vec![1.0; 130]),
        BoundedOptions::new(2, BoundedLookback::Count(128), Default::default()).unwrap(),
        &mut budget,
    )
    .unwrap();
    let original = live.frame().column("close").unwrap().storage_identity();
    assert_eq!(
        (
            live.visible_view().resolve_visible_row(volas_directive::live::VisRow(0)).map_or(0, |p| p.0),
            live.visible_view().height(),
        ),
        (128, 2)
    );
    let mut tiny = support::ar7_capped_budget_with_quantum(1, 1);
    let result = live.assign_column("close", Column::f32(vec![2.0, 3.0]), &mut tiny);
    assert!(matches!(&result, Err(ServiceError::Core(VolasError::Memory(_)))), "{result:?}");
    assert_eq!(live.frame().column("close").unwrap().storage_identity(), original);
    assert_eq!(tiny.report().reserved_bytes, 0);
    assert!(tiny.report().refusal_count >= 1);
    live.assign_column("close", Column::f32(vec![2.0, 3.0]), &mut budget).unwrap();
    assert_eq!(live.frame().column("close").unwrap().get_f64(128), 2.0);
    assert_eq!(live.frame().column("close").unwrap().get_f64(129), 3.0);
}

#[test]
fn slice_rows_on_fresh_budget_charges_only_output_slice() {
    let mut setup = MemoryBudget::tracked();
    let values: Vec<f64> = (0..6000).map(|i| i as f64).collect();
    let labels: Vec<i64> = (0..6000_i64).map(|i| 5 + 7 * i + (i % 3)).collect();
    let index = volas_core::Index::new(
        None,
        volas_core::IndexKind::Int64(volas_core::Buffer::from_vec(labels)),
    )
    .unwrap();
    let df = DataFrame::new(vec!["x".into()], vec![Column::f64(values)], Some(index)).unwrap();
    let live = LiveFrame::bounded_with(
        df,
        BoundedOptions::new(5968, BoundedLookback::Count(32), Default::default()).unwrap(),
        &mut setup,
    )
    .unwrap();
    // Fresh 131_072-byte cap can fit the 5968-row output slice (~95_598 B) but NOT
    // source (97_200 B) + output slice (95_598 B) = 192_798 B.
    let mut slice_budget = support::ar7_capped_budget_with_quantum(131_072, 1);
    let sliced = live
        .select_rows(volas_directive::RowSelection::Contiguous(0..5968), &mut slice_budget)
        .expect("slicing visible rows on a fresh budget must charge only the new slice");
    assert_eq!(sliced.height(), 5968);
    assert!(slice_budget.report().reserved_bytes < 131_072);
    drop(sliced);
    // Serving leases release foreign admissions immediately on drop even while `live` lives.
    assert_eq!(slice_budget.report().reserved_bytes, 0);
    drop(live);
    assert_eq!(slice_budget.report().reserved_bytes, 0);
}

#[test]
fn try_clone_serving_leases_refund_foreign_ledger_while_source_lives() {
    let values: Vec<f64> = (1..=64).map(|i| i as f64).collect();
    let mut live = LiveFrame::new(close_frame(&values)).unwrap();
    let ast = bind_live_frame(&live, &parse("ema:5@close").unwrap()).unwrap();
    live.install_computed(
        "ema:5",
        ast,
        IndicatorOptions::default(),
        &mut support::ar7_tracked_budget(),
    )
    .unwrap();

    for _ in 0..8 {
        let mut foreign = support::ar7_tracked_budget();
        let cloned = live.try_clone(&mut foreign).unwrap();
        assert!(foreign.report().reserved_bytes > 0);
        drop(cloned);
        support::assert_ar7_reclaimed(&foreign, 1);
    }
    assert_eq!(live.height(), 64);
}

#[test]
fn bounded_with_enforces_caller_budget_on_input_frame() {
    let df = close_frame(&[1.0, 2.0, 3.0, 4.0, 5.0]);
    let options = BoundedOptions::new(3, BoundedLookback::Count(2), Default::default()).unwrap();
    let mut tiny = support::ar7_capped_budget_with_quantum(1, 1);
    let err = LiveFrame::bounded_with(df, options, &mut tiny)
        .err()
        .expect("bounded_with must admit input frame onto caller budget");
    assert!(matches!(err, volas_directive::live::BoundedError::Core(VolasError::Memory(_))), "{err:?}");
    assert_eq!(tiny.report().reserved_bytes, 0);
    assert!(tiny.report().refusal_count >= 1);
}

#[test]
fn with_series_existing_column_releases_leases_while_source_lives() {
    let mut budget = support::ar7_tracked_budget();
    let mut live = LiveFrame::new(close_frame(&[2.0, 4.0, 8.0, 16.0])).unwrap();
    let map_err = |e: ServiceError| match e {
        ServiceError::Core(e) => e,
        other => VolasError::Value(other.to_string()),
    };
    let budget_ref = budget.clone();
    let (len, changed) = live
        .with_series("close", None, &mut budget, map_err, |series, _| {
            assert!(budget_ref.report().reserved_bytes > 0);
            assert_eq!(series.data().as_f64().unwrap(), &[2.0, 4.0, 8.0, 16.0]);
            Ok(series.len())
        })
        .unwrap();
    assert_eq!(len, 4);
    assert!(!changed);
    // Reading an existing column must not permanently pin `live` onto the caller budget.
    support::assert_ar7_reclaimed(&budget, 1);
    assert_eq!(live.height(), 4);
}

#[test]
fn assign_column_leases_shared_storage_and_refunds_on_drop_while_clones_live() {
    let source_df = close_frame(&[2.0, 4.0, 8.0, 16.0]);
    let retained_source = source_df.clone();
    let retained_extra = Column::f64(vec![1.0, 2.0, 3.0, 4.0]);
    let retained_replace = Column::f64(vec![10.0, 20.0, 30.0, 40.0]);
    let mut live = LiveFrame::new(source_df).unwrap();

    let mut budget = support::ar7_tracked_budget();
    live.assign_column("extra", retained_extra.clone(), &mut budget)
        .unwrap();
    live.assign_column("close", retained_replace.clone(), &mut budget)
        .unwrap();
    assert!(budget.report().reserved_bytes > 0);

    drop(live);
    // All leases must release even while external clones of every input buffer stay live.
    support::assert_ar7_reclaimed(&budget, 1);
    assert_eq!(retained_source.height(), 4);
    assert_eq!(retained_extra.len(), 4);
    assert_eq!(retained_replace.len(), 4);
}

#[test]
fn stale_refresh_presentation_failure_releases_leases_while_source_lives() {
    let mut setup = support::ar7_tracked_budget();
    let mut live = LiveFrame::new(close_frame(&[2.0, 4.0, 8.0, 16.0])).unwrap();
    let ast = bind_live_frame(&live, &parse("ema:2@close").unwrap()).unwrap();
    live.install_computed("ema:2", ast, IndicatorOptions::default(), &mut setup)
        .unwrap();
    live.append_rows(&close_frame(&[32.0, 64.0]), &mut setup)
        .unwrap();

    let mut budget = support::ar7_tracked_budget();
    let budget_ref = budget.clone();
    let map_err = |e: ServiceError| match e {
        ServiceError::Core(e) => e,
        other => VolasError::Value(other.to_string()),
    };
    let err = live
        .with_series("ema:2", None, &mut budget, map_err, |series, _| {
            assert_eq!(series.len(), 6);
            assert!(budget_ref.report().reserved_bytes > 0);
            Err::<(), _>(VolasError::Value("refuse presentation".into()))
        })
        .unwrap_err();
    assert!(matches!(err, VolasError::Value(_)));
    support::assert_ar7_reclaimed(&budget, 1);
    assert!(live.has_stale_computed());
}

#[test]
fn live_frame_clone_publish_mutate_merge_leases_without_premature_release() {
    use volas_core::{Index, IndexKind};
    // Give `source_df` a named Range index so `budget_b` retains a genuinely surviving
    // shared owner (`IndexName`) even after `append_rows` COW-reallocates `close`.
    let named_idx = Index::new(Some("row_id".into()), IndexKind::Range { start: 0, len: 32 }).unwrap();
    let source_df = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64((1..=32).map(|i| i as f64).collect())],
        Some(named_idx),
    )
    .unwrap();
    let retained_source = source_df.clone();

    // Ledger B owns initial LiveFrame serving leases on source_df.
    let mut budget_b = support::ar7_tracked_budget();
    let mut live = LiveFrame::new_in_budget(source_df, &mut budget_b).unwrap();
    assert!(budget_b.report().reserved_bytes > 0, "new_in_budget must lease source storage");

    // 1. try_clone onto foreign Ledger C keeps Ledger B > 0 and debits Ledger C > 0.
    let mut budget_c = support::ar7_tracked_budget();
    let cloned = live.try_clone(&mut budget_c).unwrap();
    assert!(budget_b.report().reserved_bytes > 0);
    assert!(budget_c.report().reserved_bytes > 0);

    // 2. publish (install_computed + append + refresh_cached via FrameTransaction) on Ledger D
    //    must merge leases rather than overwriting Ledger B's leases.
    let mut budget_d = support::ar7_tracked_budget();
    let ast = bind_live_frame(&live, &parse("ema:5@close").unwrap()).unwrap();
    live.install_computed("ema:5", ast, IndicatorOptions::default(), &mut budget_d)
        .unwrap();
    assert!(budget_b.report().reserved_bytes > 0, "install_computed must preserve prior serving leases");
    assert!(budget_d.report().reserved_bytes > 0);

    let extra_rows = close_frame(&[33.0, 34.0]);
    live.append_rows(&extra_rows, &mut budget_d).unwrap();
    assert!(budget_b.report().reserved_bytes > 0, "append_rows must preserve prior serving leases");
    live.refresh_cached(Some("ema:5"), &mut budget_d).unwrap();
    assert!(budget_b.report().reserved_bytes > 0, "refresh_cached publish must preserve prior serving leases");
    assert!(budget_d.report().reserved_bytes > 0);

    // 3. mutate (assign_column replacing two columns on Ledger E & F) must merge column leases.
    let col_a = Column::f64((1..=34).map(|i| (i * 2) as f64).collect());
    let col_b = Column::f64((1..=34).map(|i| (i * 3) as f64).collect());
    let mut budget_e = support::ar7_tracked_budget();
    let mut budget_f = support::ar7_tracked_budget();
    live.assign_column("extra_a", col_a.clone(), &mut budget_e).unwrap();
    live.assign_column("extra_b", col_b.clone(), &mut budget_f).unwrap();
    assert!(budget_b.report().reserved_bytes > 0);
    assert!(budget_d.report().reserved_bytes > 0);
    assert!(budget_e.report().reserved_bytes > 0, "second assign_column must not drop first column lease");
    assert!(budget_f.report().reserved_bytes > 0);

    // 4. Dropping cloned releases Ledger C while live retains B, D, E, F.
    drop(cloned);
    support::assert_ar7_reclaimed(&budget_c, 1);
    assert!(budget_b.report().reserved_bytes > 0);
    assert!(budget_d.report().reserved_bytes > 0);
    assert!(budget_e.report().reserved_bytes > 0);
    assert!(budget_f.report().reserved_bytes > 0);

    // 5. Dropping live releases all foreign leases even while external source clones stay alive.
    drop(live);
    support::assert_ar7_reclaimed(&budget_b, 1);
    support::assert_ar7_reclaimed(&budget_d, 1);
    support::assert_ar7_reclaimed(&budget_e, 1);
    support::assert_ar7_reclaimed(&budget_f, 1);
    assert_eq!(retained_source.height(), 32);
    assert_eq!(col_a.len(), 34);
    assert_eq!(col_b.len(), 34);
}

#[test]
fn into_bounded_in_budget_admits_declared_directives_without_reservation_param() {
    let df = close_frame(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let options = BoundedOptions::from_directives(3, &["ma:3"], IndicatorOptions::default()).unwrap();
    let mut budget = support::ar7_tracked_budget();
    let live = LiveFrame::new_in_budget(df, &mut budget)
        .unwrap()
        .into_bounded_in_budget(options, &mut budget)
        .unwrap();
    assert!(live.is_windowed());
    assert!(live.is_computed("ma:3"));
    assert!(budget.report().reserved_bytes > 0);
    drop(live);
    support::assert_ar7_reclaimed(&budget, 1);
}
