//! Decoder-boundary tests for `LiveFrame::restore` directive-identity uniqueness,
//! bounded window invariants, cached error discriminants, Time subrecord cached-column
//! overrides, and lazy-slice unrestored state across failed refresh.

mod support;
#[path = "support/volasct1.rs"]
mod volasct1;

use volas_core::{Column, DataFrame, Index, IndexKind, MemoryBudget, Tz, VolasError};
use volas_directive::{parse, ContinuationError, LiveFrame, RowSelection, ServiceError};
use volas_time::{AggSpec, FormingBar, TimeFrame};
use volasct1::{insert_forming_bar_override, Volasct1Record, WindowRecord};

fn close_frame(start: i64, values: &[f64]) -> DataFrame {
    let index = Index::new(
        None,
        IndexKind::Range {
            start,
            len: values.len(),
        },
    )
    .expect("range index");
    DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(values.to_vec())],
        Some(index),
    )
    .expect("frame")
}

fn assert_restore_refused_budget_neutral(
    data: &DataFrame,
    record: &[u8],
    budget: &mut MemoryBudget,
    check: impl FnOnce(&ServiceError),
) {
    let handle = budget
        .shared_handle()
        .expect("assert_restore_refused_budget_neutral requires a tracked budget");
    let committed = handle.committed();
    let err = match LiveFrame::restore(data.clone(), record, budget) {
        Ok(_) => panic!("expected LiveFrame::restore to refuse invalid record"),
        Err(err) => err,
    };
    assert_eq!(
        handle.committed(),
        committed,
        "failed LiveFrame::restore must not leak committed budget"
    );
    check(&err);
}

#[test]
fn restore_rejects_cached_and_data_column_identity_collisions() {
    let (_budget_handle, mut budget) = support::tracked_budget();
    let base_df = close_frame(0, &[1.0, 2.0, 3.0]);

    // 1. Cached + data alias collision (both alias-first and cached-first orderings).
    for (cached, alias, identity) in [("ema:2", "EMA:02", "ema:2"), ("1", "1.0", "1")] {
        let mut live = LiveFrame::new_in_budget(base_df.clone(), &mut budget).unwrap();
        live.install_computed(
            cached,
            (*parse(cached).unwrap()).clone(),
            Default::default(),
            &mut budget,
        )
        .unwrap();
        let data = live.frame().try_clone_in_budget(&mut budget).unwrap();
        let base_rec =
            Volasct1Record::decode(live.encode_continuation(&mut budget).unwrap().as_bytes());

        for alias_first in [false, true] {
            let mut names = data.names().to_vec();
            let mut cols = data.columns().to_vec();
            let extra = Column::f64(vec![10.0, 20.0, 30.0]);
            if alias_first {
                names.insert(0, alias.into());
                cols.insert(0, extra);
            } else {
                names.push(alias.into());
                cols.push(extra);
            }
            let colliding_df =
                DataFrame::new(names, cols, Some((**data.index()).clone())).unwrap();
            let mut rec = base_rec.clone();
            rec.rebind_frame(&colliding_df, &[cached], &mut budget);
            rec.computed[0].state = None;
            rec.computed[0].state_before_last = None;
            assert_restore_refused_budget_neutral(&colliding_df, &rec.encode(), &mut budget, |err| {
                let msg = err.to_string();
                assert!(
                    msg.contains(&format!("both own directive identity '{identity}'")),
                    "expected identity collision for {cached}/{alias}, got {msg:?}"
                );
            });
        }
    }

    // 2. Windowed declared cached column colliding with an alias data column.
    let mut wlive = LiveFrame::bounded(
        close_frame(0, &[1.0, 2.0, 3.0, 4.0]),
        2,
        &["ema:2"],
        Default::default(),
        &mut budget,
    )
    .unwrap();
    wlive.refresh_cached(None, &mut budget).unwrap();
    let wdata = wlive.frame().try_clone_in_budget(&mut budget).unwrap();
    let mut wnames = wdata.names().to_vec();
    let mut wcols = wdata.columns().to_vec();
    wnames.push("EMA:02".into());
    wcols.push(Column::f64(vec![10.0, 20.0, 30.0, 40.0]));
    let wcolliding = DataFrame::new(wnames, wcols, Some((**wdata.index()).clone())).unwrap();
    let mut wrec =
        Volasct1Record::decode(wlive.encode_continuation(&mut budget).unwrap().as_bytes());
    wrec.rebind_frame(&wcolliding, &["ema:2"], &mut budget);
    wrec.computed[0].state = None;
    wrec.computed[0].state_before_last = None;
    wrec.computed[0].checkpoint = None;
    assert_restore_refused_budget_neutral(&wcolliding, &wrec.encode(), &mut budget, |err| {
        assert!(
            err.to_string()
                .contains("both own directive identity 'ema:2'"),
            "expected windowed identity collision, got {err:?}"
        );
    });

    // 3. Wide schema (>8 columns, exercising the map-spill path in validate_schema).
    let mut wide_names: Vec<String> = (0..8).map(|i| format!("c{i}")).collect();
    wide_names.push("close".into());
    let wide_cols: Vec<Column> = (0..9).map(|_| Column::f64(vec![1.0, 2.0, 3.0])).collect();
    let wide_df = DataFrame::new(wide_names, wide_cols, None).unwrap();
    let mut wide_live = LiveFrame::new_in_budget(wide_df, &mut budget).unwrap();
    wide_live
        .install_computed("1", (*parse("1").unwrap()).clone(), Default::default(), &mut budget)
        .unwrap();
    let wide_data = wide_live.frame().try_clone_in_budget(&mut budget).unwrap();
    let mut w2_names = wide_data.names().to_vec();
    let mut w2_cols = wide_data.columns().to_vec();
    w2_names.push("1.0".into());
    w2_cols.push(Column::f64(vec![10.0, 20.0, 30.0]));
    let wide_colliding =
        DataFrame::new(w2_names, w2_cols, Some((**wide_data.index()).clone())).unwrap();
    let mut wide_rec =
        Volasct1Record::decode(wide_live.encode_continuation(&mut budget).unwrap().as_bytes());
    wide_rec.rebind_frame(&wide_colliding, &["1"], &mut budget);
    assert_restore_refused_budget_neutral(&wide_colliding, &wide_rec.encode(), &mut budget, |err| {
        assert!(
            err.to_string().contains("both own directive identity '1'"),
            "expected wide-schema identity collision, got {err:?}"
        );
    });
}

#[test]
fn restore_rejects_noncanonical_cached_name_colliding_with_canonical_data_column() {
    let (_budget_handle, mut budget) = support::tracked_budget();
    let base_df = close_frame(0, &[1.0, 2.0, 3.0]);
    let mut mlive = LiveFrame::new_in_budget(base_df, &mut budget).unwrap();
    mlive
        .install_computed(
            "ma:2",
            (*parse("ma:2").unwrap()).clone(),
            Default::default(),
            &mut budget,
        )
        .unwrap();
    let mdata = mlive.frame().try_clone_in_budget(&mut budget).unwrap();
    let mut mnames: Vec<String> = mdata
        .names()
        .iter()
        .map(|n| if n == "ma:2" { "MA:02".into() } else { n.clone() })
        .collect();
    let mut mcols = mdata.columns().to_vec();
    mnames.push("ma:2".into());
    mcols.push(Column::f64(vec![10.0, 20.0, 30.0]));
    let mcolliding = DataFrame::new(mnames, mcols, Some((**mdata.index()).clone())).unwrap();
    let mut mrec =
        Volasct1Record::decode(mlive.encode_continuation(&mut budget).unwrap().as_bytes());
    mrec.computed[0].name = "MA:02".into();
    mrec.computed[0].state = None;
    mrec.computed[0].state_before_last = None;
    mrec.rebind_frame(&mcolliding, &["MA:02"], &mut budget);
    assert_restore_refused_budget_neutral(&mcolliding, &mrec.encode(), &mut budget, |err| {
        assert!(
            err.to_string().contains("both own directive identity 'ma:2'")
                || matches!(err, ServiceError::Continuation(_)),
            "expected collision or non-canonical refusal, got {err:?}"
        );
    });
}

#[test]
fn noncanonical_computed_column_name_without_collision_is_refused() {
    let (_budget_handle, mut budget) = support::tracked_budget();
    let mut live = LiveFrame::new_in_budget(close_frame(0, &[1.0, 2.0, 3.0, 4.0]), &mut budget).unwrap();
    live.install_computed(
        "ema:12",
        (*parse("ema:12").unwrap()).clone(),
        Default::default(),
        &mut budget,
    )
    .unwrap();
    let data = live.frame().try_clone_in_budget(&mut budget).unwrap();
    let names: Vec<String> = data
        .names()
        .iter()
        .map(|n| if n == "ema:12" { "EMA:12".into() } else { n.clone() })
        .collect();
    let renamed_df =
        DataFrame::new(names, data.columns().to_vec(), Some((**data.index()).clone())).unwrap();
    let mut rec = Volasct1Record::decode(live.encode_continuation(&mut budget).unwrap().as_bytes());
    rec.computed[0].name = "EMA:12".into();
    rec.rebind_frame(&renamed_df, &["EMA:12"], &mut budget);

    assert_restore_refused_budget_neutral(&renamed_df, &rec.encode(), &mut budget, |err| {
        assert!(
            matches!(err, ServiceError::Continuation(_)),
            "non-canonical computed column name 'EMA:12' must be refused, got {err:?}"
        );
    });
}

#[test]
fn window_invariants_zero_lookback_undeclared_duplicate_and_drop_bound_are_refused() {
    let (_budget_handle, mut budget) = support::tracked_budget();
    let prices: Vec<f64> = (1..=40).map(f64::from).collect();

    // 1. window == 0 is refused.
    let mut w_live = LiveFrame::bounded(
        close_frame(0, &prices[..6]),
        3,
        &["ema:2"],
        Default::default(),
        &mut budget,
    )
    .unwrap();
    w_live.refresh_cached(None, &mut budget).unwrap();
    let w_data = w_live.frame().try_clone_in_budget(&mut budget).unwrap();
    let w_base =
        Volasct1Record::decode(w_live.encode_continuation(&mut budget).unwrap().as_bytes());

    let mut zero_win = w_base.clone();
    zero_win.coords.window.as_mut().unwrap().window = 0;
    assert_restore_refused_budget_neutral(&w_data, &zero_win.encode(), &mut budget, |err| {
        assert!(matches!(
            err,
            ServiceError::Continuation(ContinuationError::Malformed)
        ));
    });

    // 2. Duplicate entry in window.declared is refused.
    let mut dup_decl = w_base.clone();
    dup_decl.coords.window.as_mut().unwrap().declared = vec!["ema:2".into(), "ema:2".into()];
    assert_restore_refused_budget_neutral(&w_data, &dup_decl.encode(), &mut budget, |err| {
        assert!(
            matches!(err, ServiceError::Continuation(_) | ServiceError::Core(VolasError::Value(_))),
            "duplicate window.declared must be refused, got {err:?}"
        );
    });

    // 3. Undeclared / non-cached column in window.declared is refused.
    let mut undeclared = w_base.clone();
    undeclared.coords.window.as_mut().unwrap().declared = vec!["ma:3".into()];
    assert_restore_refused_budget_neutral(&w_data, &undeclared.encode(), &mut budget, |err| {
        assert!(
            matches!(err, ServiceError::Continuation(_) | ServiceError::Core(VolasError::Value(_))),
            "non-cached column in window.declared must be refused, got {err:?}"
        );
    });

    // 4. Insufficient max_lookback for cached column `ema:5@(ma:20)` is refused.
    let mut nested = LiveFrame::new_in_budget(close_frame(0, &prices), &mut budget).unwrap();
    nested
        .install_computed(
            "ema:5@(ma:20)",
            (*parse("ema:5@(ma:20)").unwrap()).clone(),
            Default::default(),
            &mut budget,
        )
        .unwrap();
    let nested_data = nested.frame().try_clone_in_budget(&mut budget).unwrap();
    let mut nested_rec =
        Volasct1Record::decode(nested.encode_continuation(&mut budget).unwrap().as_bytes());
    nested_rec.coords.window = Some(WindowRecord {
        window: 2,
        lookback: 1,
        declared: vec!["ema:5@(ma:20)".into()],
    });
    assert_restore_refused_budget_neutral(
        &nested_data,
        &nested_rec.encode(),
        &mut budget,
        |err| {
            assert!(
                matches!(err, ServiceError::Continuation(_) | ServiceError::Core(VolasError::Value(_))),
                "insufficient window max_lookback must be refused, got {err:?}"
            );
        },
    );

    // 5. Drop-bound violation: height (40) >= bound (2 * (max(1, 2) + 5) = 14) is refused.
    let mut over_bound = nested_rec;
    over_bound.coords.window = Some(WindowRecord {
        window: 1,
        lookback: 5,
        declared: vec!["ema:5@(ma:20)".into()],
    });
    assert_restore_refused_budget_neutral(&nested_data, &over_bound.encode(), &mut budget, |err| {
        assert!(
            matches!(err, ServiceError::Continuation(_) | ServiceError::Core(VolasError::Value(_))),
            "height >= drop bound must be refused, got {err:?}"
        );
    });
}

#[test]
fn window_missing_history_without_lost_reason_refuses_refresh() {
    let (_budget_handle, mut budget) = support::tracked_budget();
    let init: Vec<f64> = (1..=100).map(f64::from).collect();
    let mut live = LiveFrame::bounded(
        close_frame(0, &init),
        10,
        &["ema:12"],
        Default::default(),
        &mut budget,
    )
    .unwrap();
    let more: Vec<f64> = (101..=200).map(f64::from).collect();
    live.append_rows(&close_frame(100, &more), &mut budget).unwrap();
    let data = live.frame().try_clone_in_budget(&mut budget).unwrap();
    let mut rec = Volasct1Record::decode(live.encode_continuation(&mut budget).unwrap().as_bytes());
    assert!(rec.coords.origin > 0);
    rec.computed[0].checkpoint = None;
    rec.computed[0].state = None;
    rec.computed[0].state_before_last = None;
    rec.computed[0].lost = None;

    let mut restored = LiveFrame::restore(data, &rec.encode(), &mut budget)
        .expect("missing-history window restores as unready");
    let err = restored
        .refresh_cached(Some("ema:12"), &mut budget)
        .expect_err("refresh without history must refuse");
    let msg = err.to_string();
    assert!(
        msg.contains("cannot recompute 'ema:12' exactly"),
        "expected exact-recompute refusal, got {msg:?}"
    );
}

#[test]
fn cached_error_discriminants_roundtrip_and_invalid_tags_are_refused() {
    let (_budget_handle, mut budget) = support::tracked_budget();
    let mut live = LiveFrame::new_in_budget(close_frame(0, &[1.0, 2.0, 3.0]), &mut budget).unwrap();
    live.install_computed(
        "ema:2",
        (*parse("ema:2").unwrap()).clone(),
        Default::default(),
        &mut budget,
    )
    .unwrap();
    let data = live.frame().try_clone_in_budget(&mut budget).unwrap();
    let base = Volasct1Record::decode(live.encode_continuation(&mut budget).unwrap().as_bytes());

    // All 8 supported error-kind tags in VOLASCT1 must round-trip bit-for-bit.
    for tag in 1_u8..=8 {
        let msg = format!("lost-tag-{tag}");
        let mut rec = base.clone();
        rec.computed[0].checkpoint = None;
        rec.computed[0].state = None;
        rec.computed[0].state_before_last = None;
        rec.computed[0].lost = Some((tag, msg.clone()));

        let restored = LiveFrame::restore(data.clone(), &rec.encode(), &mut budget)
            .unwrap_or_else(|e| panic!("tag {tag} must round-trip, got {e:?}"));
        let again =
            Volasct1Record::decode(restored.encode_continuation(&mut budget).unwrap().as_bytes());
        assert_eq!(again.computed[0].lost, Some((tag, msg)));
    }

    // Unknown / retired error-kind tags must be refused as Malformed.
    for bad_tag in [0_u8, 9, 10, 255] {
        let mut rec = base.clone();
        rec.computed[0].checkpoint = None;
        rec.computed[0].state = None;
        rec.computed[0].state_before_last = None;
        rec.computed[0].lost = Some((bad_tag, "nope".into()));
        assert_restore_refused_budget_neutral(&data, &rec.encode(), &mut budget, |err| {
            assert!(
                matches!(err, ServiceError::Continuation(ContinuationError::Malformed)),
                "expected Malformed for unknown error tag {bad_tag}, got {err:?}"
            );
        });
    }
}

#[test]
fn time_subrecord_override_naming_cached_directive_column_is_refused() {
    let (_budget_handle, mut budget) = support::tracked_budget();
    let base_ns: i64 = 1_767_225_600_000_000_000;
    let step_ns: i64 = 5 * 60_000_000_000;
    let idx = Index::new(
        None,
        IndexKind::Datetime(
            vec![base_ns, base_ns + step_ns, base_ns + 2 * step_ns].into(),
            Tz::Naive,
        ),
    )
    .unwrap();
    let df = DataFrame::new(
        vec!["open".into(), "close".into()],
        vec![Column::f64(vec![0.0, 0.0, 0.0]), Column::f64(vec![1.0, 2.0, 3.0])],
        Some(idx),
    )
    .unwrap();
    let tf = TimeFrame::from_label("5m").unwrap();
    let forming = FormingBar::seeded(tf, AggSpec::ohlcv(), &df, &mut budget).unwrap();
    let mut live = LiveFrame::with_forming_bar(df, forming, &mut budget).unwrap();
    live.install_computed(
        "close>open",
        (*parse("close>open").unwrap()).clone(),
        Default::default(),
        &mut budget,
    )
    .unwrap();
    let data = live.frame().try_clone_in_budget(&mut budget).unwrap();
    let mut rec = Volasct1Record::decode(live.encode_continuation(&mut budget).unwrap().as_bytes());
    let forming = rec.forming_bar.as_ref().expect("forming bar subrecord");
    rec.forming_bar = Some(insert_forming_bar_override(forming, "close>open", "sum"));

    assert_restore_refused_budget_neutral(&data, &rec.encode(), &mut budget, |err| {
        assert!(
            err.to_string().contains("close>open"),
            "expected refusal naming cached column 'close>open', got {err:?}"
        );
    });
}

#[test]
fn failed_refresh_keeps_a_lazy_slice_unrestored() {
    let (_budget_handle, mut budget) = support::tracked_budget();
    let name = "mavp:2,3,1@close,p";
    let df = DataFrame::new(
        vec!["close".into(), "p".into()],
        vec![
            Column::i64((1..=8).collect()),
            Column::i64(vec![2; 8]),
        ],
        Some(Index::new(None, IndexKind::Range { start: 0, len: 8 }).unwrap()),
    )
    .unwrap();
    let mut live = LiveFrame::new_in_budget(df, &mut budget).unwrap();
    live.install_computed(name, (*parse(name).unwrap()).clone(), Default::default(), &mut budget)
        .unwrap();

    let mut middle = live
        .select_rows(RowSelection::Contiguous(2..6), &mut budget)
        .unwrap();
    let bad_append = DataFrame::new(
        vec!["close".into(), "p".into()],
        vec![
            Column::i64(vec![7, (1_i64 << 53) + 1]),
            Column::i64(vec![2, 2]),
        ],
        Some(Index::new(None, IndexKind::Range { start: 6, len: 2 }).unwrap()),
    )
    .unwrap();
    middle.append_rows(&bad_append, &mut budget).unwrap();

    // Before failed refresh: lazy slice endpoint `state` must still be None (unrestored).
    let before = middle.encode_continuation(&mut budget).unwrap();
    let before_decoded = Volasct1Record::decode(before.as_bytes());
    assert!(
        before_decoded.computed[0].state.is_none(),
        "lazy slice must remain unrestored (state = None) before refresh"
    );

    let err = middle
        .refresh_cached(None, &mut budget)
        .expect_err("inexact int64 append must fail refresh");
    assert!(
        matches!(err, ServiceError::Core(VolasError::PrecisionLoss(_))),
        "expected PrecisionLoss, got {err:?}"
    );

    // After failed refresh: continuation is byte-for-byte identical and `state` is still None.
    let after = middle.encode_continuation(&mut budget).unwrap();
    assert_eq!(after.as_bytes(), before.as_bytes());
    let after_decoded = Volasct1Record::decode(after.as_bytes());
    assert!(
        after_decoded.computed[0].state.is_none(),
        "lazy slice must remain unrestored (state = None) after failed refresh"
    );
}
