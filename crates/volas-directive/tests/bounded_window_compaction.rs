//! Bounded-window compaction, schema identity, budget rollback, and
//! language-neutral error wording tests for `volas-directive::live`.

use volas_compute::IndicatorOptions;
use volas_core::{Column, DataFrame, MemoryBudget, Validity, VolasError};
use volas_directive::live::{ServiceError, WindowState};
use volas_directive::{bind_live_frame, execute, parse, LiveFrame};

fn close_df(values: &[f64]) -> DataFrame {
    DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(values.to_vec())],
        None,
    )
    .unwrap()
}

fn col_opt_f64(col: &Column) -> Vec<Option<f64>> {
    (0..col.len())
        .map(|i| col.is_valid(i).then(|| col.get_f64(i)))
        .collect()
}

fn slice_after_last_row(live: &LiveFrame, following: f64, budget: &mut MemoryBudget) -> LiveFrame {
    let end = live.height();
    let mut continued = live.try_clone(budget).unwrap();
    continued.append_rows(&close_df(&[following]), budget).unwrap();
    // Make the second slice cross a retained lead even when the source is dense.
    let tail = continued.slice_rows(end - 2, end + 1, budget).unwrap();
    tail.slice_rows(2, 3, budget).unwrap()
}

#[test]
fn bounded_live_frame_ten_thousand_appends_and_refreshes_track_resident_bytes() {
    let mut budget = MemoryBudget::with_cap(Some(1024 * 1024));
    let seed: Vec<f64> = (1..=30).map(|i| i as f64).collect();
    let mut live = LiveFrame::bounded(
        close_df(&seed),
        50,
        &["ma:20"],
        IndicatorOptions::default(),
        &mut budget,
    )
    .unwrap();
    assert_eq!(budget.committed(), live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());

    let mut max_committed = budget.committed();
    let mut saw_refund = false;
    for step in 1..=10_000_usize {
        let before = budget.committed();
        let row = close_df(&[(30 + step) as f64]);
        live.append_rows(&row, &mut budget).unwrap();
        assert_eq!(budget.committed(), live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
        if budget.committed() < before {
            saw_refund = true;
        }
        live.refresh_cached(None, &mut budget).unwrap();
        assert_eq!(budget.committed(), live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
        max_committed = max_committed.max(budget.committed());
    }
    assert!(saw_refund, "bounded compaction must refund dropped rows");
    assert!(
        max_committed <= 64 * 1024,
        "10_000 bounded appends+refreshes must stay bounded under 64 KiB, peaked at {max_committed}"
    );

    let committed_before_err = budget.committed();
    let bad_row = DataFrame::new(vec!["other".into()], vec![Column::f64(vec![1.0])], None).unwrap();
    assert!(live.append_rows(&bad_row, &mut budget).is_err());
    assert_eq!(budget.committed(), committed_before_err);
    drop(live);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn append_rows_fast_path_tracks_cached_columns_bitmap_index_and_widening_with_zero_shortfall() {
    let options = IndicatorOptions::default();
    let mut budget = MemoryBudget::with_cap(Some(4 * 1024 * 1024));
    let base_idx = volas_core::Index::integer_range(None, 0, 2, 64).unwrap();
    let base = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64((1..=64).map(|i| i as f64).collect())],
        Some(base_idx),
    )
    .unwrap();
    let mut live = LiveFrame::new(base).unwrap();
    assert!(matches!(live.frame().index().kind(), volas_core::IndexKind::IntRange(_)));
    for expr in ["ema:10", "ma:5", "mom:3", "ma:7", "ema:4"] {
        let ast = bind_live_frame(&live, &parse(expr).unwrap()).unwrap();
        live.install_computed(expr, ast, options, &mut budget).unwrap();
    }
    assert_eq!(budget.committed(), live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());

    // 1. Append 1000 rows with i32 -> f64 widening, NA-bitmap materialization,
    //    IntRange -> Int64 index materialization, and 5 cached columns.
    let mut labels = Vec::with_capacity(1000);
    for i in 0..1000_i64 {
        labels.push(200 + i * 3 + if i == 0 { 1 } else { 0 });
    }
    let incoming_idx = volas_core::Index::from_column(&Column::i64(labels)).unwrap();
    let validity = volas_core::Validity::from_valid_iter(1000, (0..1000).map(|i| i != 10)).unwrap();
    let incoming_col = Column::i32_with((1..=1000).collect(), validity).unwrap();
    let incoming = DataFrame::new(vec!["close".into()], vec![incoming_col], Some(incoming_idx)).unwrap();

    live.append_rows(&incoming, &mut budget).unwrap();
    assert!(matches!(live.frame().index().kind(), volas_core::IndexKind::Int64(_)));
    assert_eq!(
        budget.committed(),
        live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap(),
        "append_rows fast path must have zero reservation shortfall"
    );
    // Independent lower-bound oracle: 6 f64 columns (1 data + 5 cached) * 1064 * 8 + 1064 * 8 index.
    let min_expected_bytes = (6u128 * 1064 * 8) + (1064 * 8);
    assert!(
        budget.committed() >= min_expected_bytes,
        "committed {} must cover at least {} bytes of 6 columns + Int64 index",
        budget.committed(),
        min_expected_bytes
    );
    drop(live);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn append_folded_tight_budget_cow_split_and_cross_budget_rollback() {
    // A sole-owner last-row fold fits at the exact size of its data and labels.
    let n = 100_001_usize;
    let idx = volas_core::Index::new(
        None,
        volas_core::IndexKind::Int64((0..n as i64).collect::<Vec<_>>().into()),
    )
    .unwrap();
    let base = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64((0..n).map(|i| i as f64).collect())],
        Some(idx),
    )
    .unwrap();
    let mut live = LiveFrame::new(base).unwrap();
    let cap = (n * (size_of::<f64>() + size_of::<i64>())) as u64;
    let mut exact_budget = MemoryBudget::with_cap(Some(cap));
    let fold_idx = volas_core::Index::new(
        None,
        volas_core::IndexKind::Int64(vec![(n - 1) as i64].into()),
    )
    .unwrap();
    let fold_row = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(vec![999_999.0])],
        Some(fold_idx),
    )
    .unwrap();
    live.append_folded(&fold_row, true, &mut exact_budget).unwrap();
    assert_eq!(exact_budget.committed(), live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
    assert_eq!(live.frame().column("close").unwrap().get_f64(n - 1), 999_999.0);
    drop(live);
    assert_eq!(exact_budget.committed(), 0);

    // Four columns sharing one buffer still admit each copy when they diverge.
    let shared_col = Column::f64((0..256).map(|i| i as f64).collect());
    let shared_idx = volas_core::Index::new(
        None,
        volas_core::IndexKind::Int64((0..256_i64).collect::<Vec<_>>().into()),
    )
    .unwrap();
    let shared_df = DataFrame::new(
        vec!["a".into(), "b".into(), "c".into(), "d".into()],
        vec![shared_col.clone(), shared_col.clone(), shared_col.clone(), shared_col],
        Some(shared_idx),
    )
    .unwrap();
    let mut cow_budget = MemoryBudget::with_cap(Some(256 * 1024));
    let mut cow_live = LiveFrame::new(shared_df).unwrap();
    cow_live.append_rows(&DataFrame::new(vec!["a".into(), "b".into(), "c".into(), "d".into()], vec![Column::f64(vec![]); 4], None).unwrap(), &mut cow_budget).unwrap();
    let before_split = cow_budget.committed();
    let fold_4_idx = volas_core::Index::new(None, volas_core::IndexKind::Int64(vec![255].into())).unwrap();
    let fold_4 = DataFrame::new(
        vec!["a".into(), "b".into(), "c".into(), "d".into()],
        vec![Column::f64(vec![1.5]), Column::f64(vec![2.5]), Column::f64(vec![3.5]), Column::f64(vec![4.5])],
        Some(fold_4_idx),
    )
    .unwrap();
    cow_live.append_folded(&fold_4, true, &mut cow_budget).unwrap();
    assert_eq!(cow_budget.committed(), cow_live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap(), "4-column CoW split must have 0 shortfall");
    assert!(
        cow_budget.committed() >= before_split + 3 * 256 * 8,
        "4 split f64 columns must charge at least 3 newly split buffers"
    );

    // A refused append on another budget preserves the original reservation.
    let b1_before = cow_budget.committed();
    let mut b2 = MemoryBudget::with_cap(Some(256));
    let big_tail_idx = volas_core::Index::new(
        None,
        volas_core::IndexKind::Int64((255..400_i64).collect::<Vec<_>>().into()),
    )
    .unwrap();
    let big_tail = DataFrame::new(
        vec!["a".into(), "b".into(), "c".into(), "d".into()],
        vec![Column::f64(vec![7.0; 145]); 4],
        Some(big_tail_idx),
    )
    .unwrap();
    let err = cow_live
        .append_folded(&big_tail, true, &mut b2)
        .expect_err("tight B2 must refuse cross-budget append_folded");
    assert!(matches!(err, VolasError::Memory(_)));
    assert_eq!(cow_budget.committed(), b1_before, "cross-budget failure must preserve B1.committed()");
    assert_eq!(b2.committed(), 0, "failed B2 must remain at 0");
    assert_eq!(cow_live.height(), 256);
    assert_eq!(cow_live.frame().column("a").unwrap().get_f64(255), 1.5);
    drop(cow_live);
    assert_eq!(cow_budget.committed(), 0);
}


#[test]
fn median_keeps_the_last_observations_across_a_long_gap() {
    let mut budget = MemoryBudget::host_default();
    let full: Vec<_> = [Some(3.0), Some(1.0), Some(9.0), Some(5.0)]
        .into_iter().chain(std::iter::repeat_n(None, 2_048))
        .chain([Some(11.0), Some(7.0), Some(2.0), Some(8.0)]).collect();
    let frame = |values: &[Option<f64>]| {
        let data: Vec<f64> = values.iter().map(|v| v.unwrap_or_default()).collect();
        let validity = volas_core::Validity::from_valid_iter(values.len(), values.iter().map(Option::is_some)).unwrap();
        DataFrame::new(vec!["close".into()], vec![Column::f64_with(data, validity).unwrap()], None).unwrap()
    };
    let text = "median:4";
    let options = IndicatorOptions::default();
    let mut live = LiveFrame::bounded(frame(&full[..4]), 1, &[text], options, &mut budget).unwrap();
    let expected_batch = execute(&frame(&full), &parse(text).unwrap(), options).unwrap();
    for row in 4..full.len() {
        live.append_rows(&frame(&full[row..row + 1]), &mut budget).unwrap();
        live.refresh_cached(Some(text), &mut budget).unwrap();
        let column = live.frame().column(text).unwrap();
        let at = column.len() - 1;
        let expected: Option<f64> = if row < 2_052 { None } else { [Some(7.0), Some(8.0), Some(6.0), Some(7.5)][row - 2_052] };
        assert_eq!(column.is_valid(at), expected.is_some(), "row {row}");
        assert_eq!(column.is_valid(at), expected_batch.is_valid(row), "row {row}");
        if let Some(expected) = expected {
            assert_eq!(column.get_f64(at).to_bits(), expected.to_bits(), "row {row}");
            assert_eq!(column.get_f64(at).to_bits(), expected_batch.get_f64(row).to_bits(), "row {row}");
        }
        if let Some(point) = live.computed_checkpoint(text) {
            assert!(point.raw_rows <= 4);
            if let Some(positions) = point.observation_positions() {
                assert!(positions.windows(2).all(|pair| pair[0] < pair[1]));
                assert!(positions.iter().all(|&row| row <= point.at));
            }
        }
    }
    assert!(live.origin() > 2_000);
}

#[test]
fn unbounded_and_sliced_recursive_rebind_preserves_proofs_and_siblings() {
    let options = IndicatorOptions::default();
    let mut budget = MemoryBudget::host_default();
    let i64_vals: Vec<i64> = (1..=12).collect();
    let f64_vals: Vec<f64> = i64_vals.iter().map(|&v| v as f64).collect();
    let df_i64 = DataFrame::new(vec!["close".into()], vec![Column::i64(i64_vals)], None).unwrap();
    let mut live = LiveFrame::new(df_i64).unwrap();
    for expr in ["ema:3", "ma:3"] {
        let ast = bind_live_frame(&live, &parse(expr).unwrap()).unwrap();
        live.install_computed(expr, ast, options, &mut budget).unwrap();
    }

    // Also test a slice (meta.since < origin) before modifying the source frame.
    let mut sliced = live.slice_rows(7, 12, &mut budget).unwrap();
    sliced.assign_column_with_tf("close", Column::f64(f64_vals[7..12].to_vec()), None, &mut budget)
        .unwrap();
    sliced.refresh_cached(None, &mut budget).unwrap();
    assert!(!sliced.has_stale_computed(), "single refresh on sliced frame must leave 0 stale columns");
    assert!(sliced.continuation(&mut budget).is_ok(), "sliced continuation() must succeed after rebind");

    // Unbounded frame with both ema:3 and ma:3 after close i64 -> f64.
    live.assign_column_with_tf("close", Column::f64(f64_vals.clone()), None, &mut budget)
        .unwrap();
    live.refresh_cached(None, &mut budget).unwrap();
    assert!(!live.has_stale_computed(), "single refresh_cached(None) must leave 0 stale columns");
    assert!(
        live.shared_stale_computed_columns(None).next().is_none(),
        "sibling columns must not be invalidated by rebind"
    );
    live.continuation(&mut volas_core::MemoryBudget::host_default())
        .expect("continuation() must succeed after rebind (no missing source proof)");

    let oracle_df = close_df(&f64_vals);
    for expr in ["ema:3", "ma:3"] {
        let expected = execute(&oracle_df, &parse(expr).unwrap(), options).unwrap();
        assert_eq!(col_opt_f64(live.frame().column(expr).unwrap()), col_opt_f64(&expected));
        assert_eq!(
            col_opt_f64(sliced.frame().column(expr).unwrap()),
            col_opt_f64(&expected)[7..12].to_vec()
        );
    }
}

#[test]
fn column_assignment_cell_writes_and_drop_columns_are_budget_atomic() {
    let base = DataFrame::new(
        vec!["close".into(), "aux".into()],
        vec![Column::f64((1..=64).map(|i| i as f64).collect()), Column::f64(vec![1.0; 64])],
        None,
    )
    .unwrap();
    let mut live = LiveFrame::new(base).unwrap();
    let mut zero = MemoryBudget::with_cap(Some(0));

    let err = live.assign_column_with_tf("tag", Column::f64(vec![9.0; 64]), None, &mut zero)
        .expect_err("zero cap must refuse column assignment on an untracked frame");
    assert!(matches!(err, VolasError::Memory(_)));
    assert_eq!(zero.committed(), 0);
    assert!(!live.frame().has_column("tag"));

    let err = live
        .apply_cell_writes(
            vec![volas_core::CellWrite { col: 0, rows: vec![0], values: Column::f64(vec![999.0]) }],
            &mut zero,
        )
        .expect_err("zero cap must refuse apply_cell_writes on untracked frame");
    assert!(matches!(err, VolasError::Memory(_)));
    assert_eq!(zero.committed(), 0);
    assert_eq!(live.frame().column("close").unwrap().get_f64(0), 1.0);

    let err = live
        .drop_columns(&["aux"], &mut zero)
        .err()
        .expect("zero cap must refuse drop_columns");
    assert!(matches!(err, VolasError::Memory(_)));
    assert_eq!(zero.committed(), 0);

    let mut budget = MemoryBudget::with_cap(Some(64 * 1024));
    let dropped = live.drop_columns(&["aux"], &mut budget).unwrap();
    assert_eq!(budget.committed(), dropped.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
    assert!(!dropped.frame().has_column("aux"));
    drop(dropped);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn on_demand_windows_refuse_when_required_observations_were_discarded() {
    let values: Vec<f64> = (0..48).map(f64::from).collect();
    let valid = volas_core::Validity::from_valid_iter(48, (0..48).map(|row| row < 4 || row == 47)).unwrap();
    let full = DataFrame::new(
        vec!["close".into(), "signal".into()],
        vec![Column::f64(vec![2.0; 48]), Column::f64_with(values, valid).unwrap()],
        None,
    ).unwrap();
    let name = "median:4@signal";
    let expected = execute(&full, &parse(name).unwrap(), Default::default()).unwrap();
    assert!(expected.is_valid(47));
    assert_eq!(expected.get_f64(47).to_bits(), 2.5_f64.to_bits());
    let mut budget = MemoryBudget::host_default();
    let mut live = LiveFrame::bounded(full, 1, &["ma:4"], Default::default(), &mut budget).unwrap();
    assert!(live.origin() > 4);
    let before = live.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    let credit = budget.committed();
    let is_history_error = |err| matches!(
        err, Err(ServiceError::Core(VolasError::Shape(message))) if message.contains("prior observations"),
    );
    assert!(is_history_error(live.with_evaluated_visible_in(name, None, Default::default(), &mut budget, |column, _| Ok(column), |error| error).map(drop)));
    assert!(is_history_error(live.materialize_refresh_with(name, &mut budget, |_, cached, _| Ok(cached), |error| error).map(drop)));
    assert!(is_history_error(live.project_columns(&[name.to_owned()], None, &mut budget).map(drop)));
    // The last full-history window contains [1, 2, 3, 47], whose median is 2.5.
    // A retained warm-up NA would be an incorrect answer to all three requests.
    assert_eq!(budget.committed(), credit);
    assert_eq!(live.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap(), before);
}

#[test]
fn on_demand_windows_recover_observations_from_the_retained_lead() {
    let mut budget = MemoryBudget::with_cap(Some(128 * 1024));
    let options = IndicatorOptions::default();
    let samples = [1.0, 2.0, 3.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 12.0];
    let restored = |budget: &mut MemoryBudget| {
        use volas_directive::live::{GenerationSpan, LiveContinuation, SourceGeneration, SourceHistory};

        let col = |start: usize, end: usize| {
            let valid = volas_core::Validity::from_valid_iter(
                end - start, (start..end).map(|row| row < 4 || row == 9),
            ).unwrap();
            Column::f64_with(samples[start..end].to_vec(), valid).unwrap()
        };
        let selection = DataFrame::new(vec!["close".into()], vec![col(7, 10)], None).unwrap();
        let mut frame = LiveFrame::new(selection).unwrap().with_continuation(
            LiveContinuation {
                origin: 7,
                stale_by_write: false,
                lead_rows: 7,
                lead: vec![("close".into(), col(0, 7))],
                computed: Vec::new(),
                source_history: SourceHistory {
                    spans: vec![GenerationSpan {
                        rows: 0..10,
                        generation: SourceGeneration::from_words([0, 0, 1]).unwrap(),
                    }],
                },
            },
            |_| unreachable!("the fixture has no cached columns"),
            |_, _| unreachable!("the fixture has no cached state"),
            volas_core::materialization::MemoryReservation::untracked(),
            budget,
        ).unwrap();
        frame.install_window(WindowState::new(1, 4).unwrap(), budget).unwrap();
        assert_eq!(frame.lead_rows(), 7);
        frame
    };
    let mut selected = restored(&mut budget);
    let mut projected = restored(&mut budget);
    let text = "median:4@close";
    let direct = selected.with_evaluated_visible_in(text, None, options, &mut budget, |column, _| Ok(column), |error| error).unwrap();
    // The last four present closes are [2, 3, 10, 12].
    assert_eq!(col_opt_f64(&direct), vec![Some(6.5)]);
    let (slot, changed) = selected.materialize_refresh_with(text, &mut budget, |_, cached, _| Ok(cached), |error| error).unwrap();
    assert!(changed);
    let volas_directive::live::CachedColumn::Frame(name) = slot else { panic!("expected a cached median") };
    let cached = selected.frame().column(&name).unwrap();
    assert_eq!(col_opt_f64(cached), vec![None, None, Some(6.5)]);
    let (output, changed) = projected.project_columns(&[text.to_owned()], None, &mut budget).unwrap();
    assert!(changed);
    assert_eq!(col_opt_f64(&output.columns()[0]), vec![Some(6.5)]);
}

#[test]
fn a_pointwise_operand_keeps_only_participating_median_observations() {
    use volas_core::NanPolicy;

    let data = |close: Vec<f64>, open: Vec<f64>| {
        DataFrame::new(vec!["close".into(), "open".into()],
            vec![Column::f64(close), Column::f64(open)], None).unwrap()
    };
    let text = "median:4@(close - open)";
    let gap = 512;
    for nan_policy in [NanPolicy::Omit, NanPolicy::Propagate] {
        let options = IndicatorOptions { nan_policy, ..Default::default() };
        let mut budget = MemoryBudget::with_cap(Some(128 * 1024));
        let mut live = LiveFrame::bounded(
            data(vec![1.0, 2.0, 3.0, 10.0], vec![0.0; 4]), 1, &[text], options, &mut budget,
        ).unwrap();
        let key = live.frame().names().iter().find(|name| live.is_computed(name)).unwrap().clone();
        for row in 0..=gap {
            let (close, open) = if row == gap { (12.0, 0.0) } else { (f64::INFINITY, f64::INFINITY) };
            live.append_rows(&data(vec![close], vec![open]), &mut budget).unwrap();
            live.refresh_cached(None, &mut budget).unwrap();
            if let Some(point) = live.computed_checkpoint(&key) {
                assert!(point.raw_rows <= 3);
            }
        }
        assert!(live.origin() > gap / 2);
        let values = live.frame().column(&key).unwrap();
        let at = live.height() - 1;
        assert!(values.is_valid(at));
        if nan_policy == NanPolicy::Omit {
            // Effective observations after dropping every inf - inf are [2, 3, 10, 12].
            assert_eq!(values.get_f64(at), 6.5);
        } else {
            assert!(values.get_f64(at).is_nan());
        }
    }
}

#[test]
fn nested_medians_retain_a_fixed_number_of_observations_across_large_gaps() {
    let text = "median:3@(median:3@close)";
    for spacing in [1, 1024] {
        let end = 8 * spacing;
        let values = (0..=end).map(|row| (row / spacing) as f64).collect();
        let validity = volas_core::Validity::from_valid_iter(
            end + 1, (0..=end).map(|row| row % spacing == 0),
        ).unwrap();
        let data = DataFrame::new(
            vec!["close".into()], vec![Column::f64_with(values, validity).unwrap()], None,
        ).unwrap();
        let mut live = LiveFrame::new(data).unwrap();
        let mut budget = MemoryBudget::with_cap(Some(16 * 1024 * 1024));
        let ast = bind_live_frame(&live, &parse(text).unwrap()).unwrap();
        live.install_computed(text, ast, IndicatorOptions::default(), &mut budget).unwrap();
        let cached = live.frame().column(text).unwrap();
        assert!(cached.is_valid(end));
        assert_eq!(cached.get_f64(end), 6.0);
        let continued = slice_after_last_row(&live, 9.0, &mut budget);
        let point = continued.computed_checkpoint(text).unwrap();
        assert_eq!(point.at, end);
        assert_eq!(point.raw_rows, 4);
        if spacing > 1 {
            assert_eq!(point.observation_positions(), Some([5, 6, 7, 8].map(|i| i * spacing).as_slice()));
        }

        live.compact_to(1, &mut budget).unwrap();
        assert_eq!(live.origin(), end);
        live.append_rows(&close_df(&[9.0]), &mut budget).unwrap();
        live.refresh_cached(None, &mut budget).unwrap();
        // The inner medians of the last five observations are 6, 7, and 8.
        assert_eq!(col_opt_f64(live.frame().column(text).unwrap()), vec![Some(6.0), Some(7.0)]);
    }
}

#[test]
fn nested_medians_keep_their_own_observations_when_the_inner_median_emits_nan() {
    let text = "median:3@(median:2@close)";
    let history = [0.0, 2.0, f64::NEG_INFINITY, f64::INFINITY];
    let options = IndicatorOptions { nan_policy: volas_core::NanPolicy::Omit, ..Default::default() };
    let mut budget = MemoryBudget::with_cap(Some(16 * 1024 * 1024));
    let mut live = sparse_checkpoint_frame(&history, text, options, &mut budget);
    let continued = slice_after_last_row(&live, 4.0, &mut budget);
    let point = continued.computed_checkpoint(text).unwrap();
    assert!(point.raw_rows <= 4, "retained {} input rows", point.raw_rows);
    let [outer] = point.stage_history() else { panic!("expected one derived stage") };
    assert_eq!(outer.positions(), &[1024, 2048]);
    assert_eq!(col_opt_f64(outer.input()), vec![Some(1.0), Some(f64::NEG_INFINITY)]);

    live.compact_to(1, &mut budget).unwrap();
    live.append_rows(&close_df(&[4.0, 6.0]), &mut budget).unwrap();
    live.refresh_cached(None, &mut budget).unwrap();
    // The inner median emits [1, -inf, NaN, +inf, 5]. The outer median omits
    // NaN, so its first two full windows are [1, -inf, +inf] and [-inf, +inf, 5].
    assert_eq!(col_opt_f64(live.frame().column(text).unwrap()), vec![None, Some(1.0), Some(5.0)]);
}

#[test]
fn a_nested_absolute_extremum_uses_original_rows_across_checkpoint_gaps() {
    let text = "median:3@(maxindex:2@close)";
    let mut budget = MemoryBudget::with_cap(Some(16 * 1024 * 1024));
    let mut live = sparse_checkpoint_frame(&[1.0, 3.0, 2.0, 5.0], text, Default::default(), &mut budget);
    let continued = slice_after_last_row(&live, 4.0, &mut budget);
    let point = continued.computed_checkpoint(text).unwrap();
    assert!(point.raw_rows <= 4, "retained {} input rows", point.raw_rows);

    live.compact_to(1, &mut budget).unwrap();
    live.append_rows(&close_df(&[4.0, 6.0]), &mut budget).unwrap();
    live.refresh_cached(None, &mut budget).unwrap();
    // The two-close maximum positions are 1024, 1024, 3072, 3072, and 3074.
    assert_eq!(col_opt_f64(live.frame().column(text).unwrap()), vec![Some(1024.0), Some(3072.0), Some(3072.0)]);
}

fn sparse_checkpoint_frame(
    values: &[f64], text: &str, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> LiveFrame {
    let spacing = 1024;
    let len = (values.len() - 1) * spacing + 1;
    let raw = (0..len).map(|row| values[row / spacing]).collect();
    let mask = volas_core::Validity::from_valid_iter(len, (0..len).map(|row| row % spacing == 0)).unwrap();
    let data = DataFrame::new(vec!["close".into()], vec![Column::f64_with(raw, mask).unwrap()], None).unwrap();
    let mut live = LiveFrame::new(data).unwrap();
    let ast = bind_live_frame(&live, &parse(text).unwrap()).unwrap();
    live.install_computed(text, ast, options, budget).unwrap();
    live
}

#[test]
fn a_positional_repeat_keeps_the_missing_row_before_the_checkpoint_boundary() {
    let text = "median:2@(repeat:2@(close > 0))";
    let mut budget = MemoryBudget::with_cap(Some(16 * 1024 * 1024));
    let len = 1026;
    let validity = volas_core::Validity::from_valid_iter(len, (0..len).map(|row| row < 2)).unwrap();
    let data = DataFrame::new(
        vec!["close".into()], vec![Column::f64_with(vec![1.0; len], validity).unwrap()], None,
    ).unwrap();
    let mut live = LiveFrame::new(data).unwrap();
    let ast = bind_live_frame(&live, &parse(text).unwrap()).unwrap();
    live.install_computed(text, ast, Default::default(), &mut budget).unwrap();
    let continued = slice_after_last_row(&live, 1.0, &mut budget);
    let point = continued.computed_checkpoint(text).unwrap();
    assert_eq!(point.observation_positions(), Some([len - 2, len - 1].as_slice()));

    live.compact_to(1, &mut budget).unwrap();
    live.append_rows(&close_df(&[1.0, 1.0]), &mut budget).unwrap();
    live.refresh_cached(None, &mut budget).unwrap();
    // The first new true still has a missing predecessor. The second new
    // true completes Repeat, and Median then has two participating true values.
    assert_eq!(col_opt_f64(live.frame().column(text).unwrap()), vec![None, None, Some(1.0)]);
}

fn growing_prices(start: usize, end: usize, missing: Option<usize>, ohlc: bool) -> DataFrame {
    let column = |offset| {
        let valid = Validity::from_valid_iter(end - start, (start..end).map(|row| Some(row) != missing)).unwrap();
        let values = (start..end).map(|row| row as f64 + 1.0 + offset).collect();
        Column::f64_with(values, valid).unwrap()
    };
    if ohlc {
        DataFrame::new(
            vec!["high".into(), "low".into(), "close".into()],
            vec![column(1.0), column(-1.0), column(0.0)],
            None,
        ).unwrap()
    } else {
        DataFrame::new(vec!["close".into()], vec![column(0.0)], None).unwrap()
    }
}

fn last_exact(frame: &mut LiveFrame, name: &str, budget: &mut MemoryBudget) -> Option<f64> {
    frame.refresh_cached(Some(name), budget).unwrap();
    let col = frame.frame().column(name).unwrap();
    let row = col.len() - 1;
    col.is_valid(row).then(|| col.get_f64(row))
}

#[test]
fn forked_midpoint_windows_survive_construction_append_fold_and_slice() {
    let text = "midpoint:2-midpoint:4";
    let mut budget = MemoryBudget::with_cap(Some(2 << 20));
    let mut initial = LiveFrame::bounded(growing_prices(0, 10, Some(3), false), 1, &[text], Default::default(), &mut budget).unwrap();
    assert!(initial.origin() > 0);
    assert_eq!(last_exact(&mut initial, text, &mut budget), Some(1.0));

    let mut live = LiveFrame::bounded(growing_prices(0, 4, Some(3), false), 1, &[text], Default::default(), &mut budget).unwrap();
    live.append_rows(&growing_prices(4, 10, None, false), &mut budget).unwrap();
    assert!(live.origin() > 0);
    let first_cut = live.origin();
    // A folded batch repeats the last unlabelled row, then appends five rows.
    live.append_folded(&growing_prices(9, 15, None, false), true, &mut budget).unwrap();
    assert!(live.origin() > first_cut);
    assert_eq!(last_exact(&mut live, text, &mut budget), Some(1.0));

    let mut sliced = live.slice_rows(live.height() - 1, live.height(), &mut budget).unwrap();
    sliced.append_rows(&close_df(&[16.0]), &mut budget).unwrap();
    assert_eq!(last_exact(&mut sliced, text, &mut budget), Some(1.0));
}

#[test]
fn forked_medians_keep_branch_specific_gaps_and_clock() {
    let text = "median:3+median:3@open";
    let data = |start: usize, end: usize| {
        let make = |missing_a, missing_b, offset| {
            let valid = Validity::from_valid_iter(
                end - start, (start..end).map(|r| r != missing_a && r != missing_b),
            ).unwrap();
            Column::f64_with((start..end).map(|r| r as f64 + offset).collect(), valid).unwrap()
        };
        DataFrame::new(
            vec!["close".into(), "open".into()],
            vec![make(9, 19, 1.0), make(8, 18, 101.0)],
            None,
        ).unwrap()
    };
    for (clock, expected) in [(volas_compute::Clock::Observations, Some(139.0)), (volas_compute::Clock::Positions, None)] {
        let mut budget = MemoryBudget::with_cap(Some(2 << 20));
        let options = IndicatorOptions { window_clock: clock, ..Default::default() };
        let mut live = LiveFrame::bounded(data(0, 3), 1, &[text], options, &mut budget).unwrap();
        for row in 3..21 {
            live.append_rows(&data(row, row + 1), &mut budget).unwrap();
        }
        assert!(live.origin() >= 8);
        // Close at rows 17, 18, 20 has median 19. Open at 17, 19, 20 has median 120.
        assert_eq!(last_exact(&mut live, text, &mut budget), expected, "{clock:?}");
    }
}

#[test]
fn squeeze_momentum_and_midpoint_keep_independent_windows() {
    let text = "ttm_squeeze:3-midpoint:4";
    let mut budget = MemoryBudget::with_cap(Some(2 << 20));
    let mut live = LiveFrame::bounded(growing_prices(0, 4, None, true), 1, &[text], Default::default(), &mut budget).unwrap();
    for row in 4..12 {
        live.append_rows(&growing_prices(row, row + 1, None, true), &mut budget).unwrap();
    }
    // On this linear OHLC input the Squeeze regression evaluates a constant
    // delta of 1. The midpoint of [9, 10, 11, 12] is 10.5.
    assert_eq!(last_exact(&mut live, text, &mut budget), Some(-9.5));
    let mut sliced = live.slice_rows(live.height() - 1, live.height(), &mut budget).unwrap();
    sliced.append_rows(&growing_prices(12, 13, None, true), &mut budget).unwrap();
    assert_eq!(last_exact(&mut sliced, text, &mut budget), Some(-10.5));
}
