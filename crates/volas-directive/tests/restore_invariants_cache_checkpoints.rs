//! Decoder-boundary tests for `LiveFrame::restore` cached-column, checkpoint,
//! endpoint-state, and lead-column invariants.

mod support;
#[path = "support/volasct1.rs"]
mod volasct1;

use volas_core::{Column, DataFrame, Index, IndexKind, MemoryBudget};
use volas_directive::{parse, ContinuationError, LiveFrame, RowSelection, ServiceError};
use volasct1::{
    append_single_state_bytes, encode_column, flip_single_state_byte, truncate_single_state_bytes,
    CheckpointPayloadRecord, CheckpointRecord, Volasct1Record,
};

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

fn windowed_ema5(budget: &mut MemoryBudget) -> LiveFrame {
    let init: Vec<f64> = (1..=40).map(f64::from).collect();
    let mut live =
        LiveFrame::bounded(close_frame(0, &init), 5, &["ema:5"], Default::default(), budget)
            .unwrap();
    let more: Vec<f64> = (41..=80).map(f64::from).collect();
    live.append_rows(&close_frame(40, &more), budget).unwrap();
    live.refresh_cached(None, budget).unwrap();
    live
}

#[test]
fn cached_column_dtype_disagreeing_with_directive_output_is_refused() {
    let (_budget_handle, mut budget) = support::tracked_budget();
    let prices: Vec<f64> = (1..=10).map(|i| 95.0 + f64::from(i)).collect();
    let mut live = LiveFrame::new_in_budget(close_frame(0, &prices), &mut budget).unwrap();
    live.install_computed(
        "ema:5",
        (*parse("ema:5").unwrap()).clone(),
        Default::default(),
        &mut budget,
    )
    .unwrap();
    live.install_computed(
        "close>100",
        (*parse("close>100").unwrap()).clone(),
        Default::default(),
        &mut budget,
    )
    .unwrap();

    let data = live.frame().try_clone_in_budget(&mut budget).unwrap();
    let enc = live.encode_continuation(&mut budget).unwrap();
    let base = Volasct1Record::decode(enc.as_bytes());

    let cases: [(&str, Column); 3] = [
        ("ema:5", Column::bool(vec![false; 10])),
        ("ema:5", Column::i64(vec![0; 10])),
        ("close>100", Column::f64(vec![0.0; 10])),
    ];
    for (target_name, bad_col) in cases {
        let mut cols = data.columns().to_vec();
        let pos = data.column_pos(target_name).expect("col pos");
        cols[pos] = bad_col;
        let bad_df = DataFrame::new(
            data.names().to_vec(),
            cols,
            Some((**data.index()).clone()),
        )
        .unwrap();
        let mut rec = base.clone();
        // Rebind frame_binding so the decoder reaches semantic cached-column dtype validation.
        rec.rebind_frame(&bad_df, &["ema:5", "close>100"], &mut budget);
        assert_restore_refused_budget_neutral(&bad_df, &rec.encode(), &mut budget, |err| {
            assert!(
                matches!(err, ServiceError::Continuation(_)),
                "expected Continuation refusal for mismatched dtype on {target_name}, got {err:?}"
            );
        });
    }
}

#[test]
fn stale_checkpoint_uses_original_dtype_key_and_refuses_foreign_directive_key() {
    let (_budget_handle, mut budget) = support::tracked_budget();
    let init: Vec<f64> = (0..64).map(f64::from).collect();
    let mut live =
        LiveFrame::bounded(close_frame(0, &init), 5, &["ema:3"], Default::default(), &mut budget)
            .unwrap();
    let more: Vec<f64> = (64..90).map(f64::from).collect();
    live.append_rows(&close_frame(64, &more), &mut budget).unwrap();
    live.refresh_cached(Some("ema:3"), &mut budget).unwrap();

    // Overwrite `close` with int64 7s -> stale_by_write = true, checkpoint still keyed on float64.
    let vis = live.visible_view().height();
    live.assign_column("close", Column::i64(vec![7; vis]), &mut budget)
        .unwrap();
    let data = live.frame().try_clone_in_budget(&mut budget).unwrap();
    let enc = live.encode_continuation(&mut budget).unwrap();
    let base = Volasct1Record::decode(enc.as_bytes());
    assert!(base.coords.stale_by_write);

    // Positive: original stale checkpoint restores and refreshes to exact EMA values.
    let mut restored = LiveFrame::restore(data.clone(), enc.as_bytes(), &mut budget).unwrap();
    restored.refresh_cached(Some("ema:3"), &mut budget).unwrap();
    let view = restored.visible_view();
    let len = view.height();
    let start = view.resolve_visible_row(volas_directive::live::VisRow(0)).map_or(0, |p| p.0);
    let visible = restored
        .frame()
        .column("ema:3")
        .unwrap()
        .as_f64()
        .unwrap();
    assert_eq!(
        &visible[start..start + len],
        &[45.0, 26.0, 16.5, 11.75, 9.375]
    );

    // Negative: foreign directive binding key ("3:ema" -> "3:wma") is refused.
    let mut foreign = base.clone();
    let cp = foreign.computed[0].checkpoint.as_mut().expect("checkpoint");
    assert!(cp.binding.key.contains("3:ema"));
    cp.binding.key = cp.binding.key.replacen("3:ema", "3:wma", 1);
    assert_restore_refused_budget_neutral(&data, &foreign.encode(), &mut budget, |err| {
        assert!(
            matches!(
                err,
                ServiceError::Continuation(ContinuationError::History { column })
                if column == "ema:3"
            ),
            "expected History(ema:3) for foreign checkpoint key, got {err:?}"
        );
    });
}

#[test]
fn state_state_before_last_and_checkpoint_state_are_validated_independently() {
    let (_budget_handle, mut budget) = support::tracked_budget();
    let live = windowed_ema5(&mut budget);
    let data = live.frame().try_clone_in_budget(&mut budget).unwrap();
    let enc = live.encode_continuation(&mut budget).unwrap();
    let base = Volasct1Record::decode(enc.as_bytes());
    assert!(base.computed[0].state.is_some());
    assert!(base.computed[0].state_before_last.is_some());
    assert!(base.computed[0].checkpoint.is_some());

    // 1. Extra word appended to `state`
    let mut bad_state = base.clone();
    let ep = bad_state.computed[0].state.as_mut().unwrap();
    ep.state_bytes = append_single_state_bytes(&ep.state_bytes, &[0u8; 8]);
    assert_restore_refused_budget_neutral(&data, &bad_state.encode(), &mut budget, |err| {
        assert!(matches!(
            err,
            ServiceError::Continuation(ContinuationError::History { column }) if column == "ema:5"
        ));
    });

    // 2. Truncated `state` with `state_before_last = None`
    let mut trunc_state = base.clone();
    let ep = trunc_state.computed[0].state.as_mut().unwrap();
    ep.state_bytes = truncate_single_state_bytes(&ep.state_bytes, 8);
    trunc_state.computed[0].state_before_last = None;
    assert_restore_refused_budget_neutral(&data, &trunc_state.encode(), &mut budget, |err| {
        assert!(matches!(
            err,
            ServiceError::Continuation(ContinuationError::History { column }) if column == "ema:5"
        ));
    });

    // 3. Corrupted `state_before_last` while `state` and `checkpoint` remain valid
    let mut bad_prev = base.clone();
    let prev = bad_prev.computed[0].state_before_last.as_mut().unwrap();
    prev.state_bytes = flip_single_state_byte(&prev.state_bytes, 0, 0xFF);
    assert_restore_refused_budget_neutral(&data, &bad_prev.encode(), &mut budget, |err| {
        assert!(matches!(
            err,
            ServiceError::Continuation(ContinuationError::History { column }) if column == "ema:5"
        ));
    });

    // 4. Corrupted `checkpoint.state` while `state` and `state_before_last` remain valid
    let mut bad_cp = base.clone();
    if let Some(CheckpointRecord {
        payload: CheckpointPayloadRecord::State { state_bytes, .. },
        ..
    }) = bad_cp.computed[0].checkpoint.as_mut()
    {
        *state_bytes = append_single_state_bytes(state_bytes, &[0u8; 8]);
    } else {
        panic!("expected stateful checkpoint");
    }
    assert_restore_refused_budget_neutral(&data, &bad_cp.encode(), &mut budget, |err| {
        assert!(matches!(
            err,
            ServiceError::Continuation(ContinuationError::History { column }) if column == "ema:5"
        ));
    });

    // 5. `state_before_last` present while `state` is None is refused
    let mut orphan_prev = base.clone();
    orphan_prev.computed[0].state = None;
    assert_restore_refused_budget_neutral(&data, &orphan_prev.encode(), &mut budget, |err| {
        assert!(matches!(
            err,
            ServiceError::Continuation(ContinuationError::History { column }) if column == "ema:5"
        ));
    });

    // 6. `kind = state` checkpoint with trailing raw bytes alongside is refused
    let mut state_with_trailing = base.clone();
    if let Some(CheckpointRecord {
        payload: CheckpointPayloadRecord::State { trailing_bytes, .. },
        ..
    }) = state_with_trailing.computed[0].checkpoint.as_mut()
    {
        trailing_bytes.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0]);
    }
    assert_restore_refused_budget_neutral(
        &data,
        &state_with_trailing.encode(),
        &mut budget,
        |err| {
            assert!(matches!(
                err,
                ServiceError::Continuation(ContinuationError::Malformed)
            ));
        },
    );
}

#[test]
fn checkpoint_and_lost_are_mutually_exclusive() {
    let (_budget_handle, mut budget) = support::tracked_budget();
    let live = windowed_ema5(&mut budget);
    let data = live.frame().try_clone_in_budget(&mut budget).unwrap();
    let enc = live.encode_continuation(&mut budget).unwrap();
    let mut rec = Volasct1Record::decode(enc.as_bytes());
    assert!(rec.computed[0].checkpoint.is_some());
    rec.computed[0].lost = Some((6, "boom".into())); // Overflow

    assert_restore_refused_budget_neutral(&data, &rec.encode(), &mut budget, |err| {
        assert!(
            matches!(
                err,
                ServiceError::Continuation(ContinuationError::History { column })
                if column == "ema:5"
            ),
            "expected History(ema:5) when both checkpoint and lost are set, got {err:?}"
        );
    });
}

#[test]
fn raw_checkpoint_column_invariants_duplicate_computed_absent_wrong_dtype_unread_missing_stateless_and_length() {
    let (_budget_handle, mut budget) = support::tracked_budget();
    let df = DataFrame::new(
        vec!["high".into(), "low".into(), "close".into(), "x".into()],
        vec![
            Column::f64(vec![2.0, 3.0, 4.0, 5.0, 6.0, 7.0]),
            Column::f64(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]),
            Column::f64(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            Column::f64(vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0]),
        ],
        None,
    )
    .unwrap();

    let rows3 = encode_column(&Column::f64(vec![1.0, 2.0, 3.0]), &mut budget);
    let rows4 = encode_column(&Column::f64(vec![1.0, 2.0, 3.0, 4.0]), &mut budget);
    let rows1 = encode_column(&Column::f64(vec![1.0]), &mut budget);
    let str3 = encode_column(&Column::str(vec!["1".into(), "2".into(), "3".into()]), &mut budget);

    // Build `ema:3` frame and craft raw checkpoints with covered = (0, 3).
    let mut ema_live = LiveFrame::new_in_budget(df.clone(), &mut budget).unwrap();
    ema_live
        .install_computed(
            "ema:3",
            (*parse("ema:3").unwrap()).clone(),
            Default::default(),
            &mut budget,
        )
        .unwrap();
    let ema_data = ema_live.frame().try_clone_in_budget(&mut budget).unwrap();
    let ema_base =
        Volasct1Record::decode(ema_live.encode_continuation(&mut budget).unwrap().as_bytes());
    let mut ema_binding = ema_base.computed[0].state.as_ref().unwrap().binding.clone();
    ema_binding.covered_start = 0;
    ema_binding.covered_end = 3;
    ema_binding.forming = false;

    // Positive: exact raw checkpoint covering (0, 3) with only `close` (len 3) is accepted.
    let mut valid_raw = ema_base.clone();
    valid_raw.computed[0].checkpoint = Some(CheckpointRecord {
        binding: ema_binding.clone(),
        payload: CheckpointPayloadRecord::Raw(vec![("close".into(), rows3.clone())]),
    });
    assert!(LiveFrame::restore(ema_data.clone(), &valid_raw.encode(), &mut budget).is_ok());

    type RawColumns = Vec<(String, Vec<u8>)>;
    let bad_ema_raws: [(&str, RawColumns); 8] = [
        ("duplicate column", vec![("close".into(), rows3.clone()), ("close".into(), rows3.clone())]),
        ("computed column in raw", vec![("ema:3".into(), rows3.clone())]),
        ("absent column in raw", vec![("absent".into(), rows3.clone())]),
        ("wrong dtype (str) in raw", vec![("close".into(), str3.clone())]),
        ("unread extra column x", vec![("close".into(), rows3.clone()), ("x".into(), rows3.clone())]),
        ("only unread column x", vec![("x".into(), rows3.clone())]),
        ("missing required column (empty raw)", vec![]),
        ("oversized raw (4 rows for 3)", vec![("close".into(), rows4.clone())]),
    ];
    for (label, raw_cols) in bad_ema_raws {
        let mut rec = ema_base.clone();
        rec.computed[0].checkpoint = Some(CheckpointRecord {
            binding: ema_binding.clone(),
            payload: CheckpointPayloadRecord::Raw(raw_cols),
        });
        assert_restore_refused_budget_neutral(&ema_data, &rec.encode(), &mut budget, |err| {
            assert!(
                matches!(err, ServiceError::Continuation(_)),
                "case {label}: expected Continuation refusal, got {err:?}"
            );
        });
    }

    // Short raw checkpoint (1 row for covered = (0, 3)) must be refused.
    let mut short_raw = ema_base.clone();
    short_raw.computed[0].state = None;
    short_raw.computed[0].state_before_last = None;
    short_raw.computed[0].checkpoint = Some(CheckpointRecord {
        binding: ema_binding.clone(),
        payload: CheckpointPayloadRecord::Raw(vec![("close".into(), rows1)]),
    });
    assert_restore_refused_budget_neutral(&ema_data, &short_raw.encode(), &mut budget, |err| {
        assert!(
            matches!(err, ServiceError::Continuation(_)),
            "short raw checkpoint must be refused, got {err:?}"
        );
    });

    // Missing required column `close` for `atr:3` (only `high` and `low` given).
    let mut atr_live = LiveFrame::new_in_budget(df.clone(), &mut budget).unwrap();
    atr_live
        .install_computed(
            "atr:3",
            (*parse("atr:3").unwrap()).clone(),
            Default::default(),
            &mut budget,
        )
        .unwrap();
    let atr_data = atr_live.frame().try_clone_in_budget(&mut budget).unwrap();
    let atr_base =
        Volasct1Record::decode(atr_live.encode_continuation(&mut budget).unwrap().as_bytes());
    let mut atr_binding = atr_base.computed[0].state.as_ref().unwrap().binding.clone();
    atr_binding.covered_start = 0;
    atr_binding.covered_end = 3;
    atr_binding.forming = false;
    let mut atr_missing = atr_base.clone();
    atr_missing.computed[0].checkpoint = Some(CheckpointRecord {
        binding: atr_binding,
        payload: CheckpointPayloadRecord::Raw(vec![
            ("high".into(), rows3.clone()),
            ("low".into(), rows3.clone()),
        ]),
    });
    assert_restore_refused_budget_neutral(&atr_data, &atr_missing.encode(), &mut budget, |err| {
        assert!(
            matches!(err, ServiceError::Continuation(_)),
            "atr:3 missing close in raw checkpoint must be refused, got {err:?}"
        );
    });

    // Raw checkpoint on a stateless directive (`close+1`) must be refused.
    let mut plain_live = LiveFrame::new_in_budget(df, &mut budget).unwrap();
    plain_live
        .install_computed(
            "close+1",
            (*parse("close+1").unwrap()).clone(),
            Default::default(),
            &mut budget,
        )
        .unwrap();
    let plain_data = plain_live.frame().try_clone_in_budget(&mut budget).unwrap();
    let mut plain_rec =
        Volasct1Record::decode(plain_live.encode_continuation(&mut budget).unwrap().as_bytes());
    let mut plain_binding = ema_binding;
    plain_binding.key = plain_rec.computed[0].binding_key.clone();
    plain_binding.options = plain_rec.computed[0].options;
    plain_binding.generations = plain_rec.source_history.clone();
    plain_rec.computed[0].checkpoint = Some(CheckpointRecord {
        binding: plain_binding,
        payload: CheckpointPayloadRecord::Raw(vec![("close".into(), rows3)]),
    });
    assert_restore_refused_budget_neutral(&plain_data, &plain_rec.encode(), &mut budget, |err| {
        assert!(
            matches!(err, ServiceError::Continuation(_)),
            "raw checkpoint on stateless directive must be refused, got {err:?}"
        );
    });
}

#[test]
fn lead_column_invariants_duplicate_unknown_length_dtype_lossless_int64_and_zero_col() {
    let (_budget_handle, mut budget) = support::tracked_budget();
    let df = DataFrame::new(
        vec!["close".into(), "open".into()],
        vec![
            Column::f64(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            Column::f64(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        ],
        None,
    )
    .unwrap();
    let mut live = LiveFrame::new_in_budget(df, &mut budget).unwrap();
    live.install_computed(
        "wma:5",
        (*parse("wma:5").unwrap()).clone(),
        Default::default(),
        &mut budget,
    )
    .unwrap();
    let sliced = live
        .select_rows(RowSelection::Contiguous(4..6), &mut budget)
        .unwrap();
    let data = sliced.frame().try_clone_in_budget(&mut budget).unwrap();
    let base = Volasct1Record::decode(sliced.encode_continuation(&mut budget).unwrap().as_bytes());
    assert_eq!(base.coords.origin, 4);
    assert_eq!(base.coords.lead_rows, 4);
    assert_eq!(base.lead.len(), 2);

    // 1. Positive: zero-column lead with 0 < lead_rows <= origin is accepted on a
    // zero-data-column frame; when data columns exist, an empty lead with lead_rows > 0
    // is refused as malformed (V-14: no phantom f64 charge on empty Lead).
    let zero_df = DataFrame::new(
        vec![],
        vec![],
        Some(Index::new(None, IndexKind::Range { start: 0, len: 6 }).unwrap()),
    )
    .unwrap();
    let mut zero_live = LiveFrame::new_in_budget(zero_df, &mut budget).unwrap();
    zero_live
        .install_computed(
            "wma:5@(1)",
            (*parse("wma:5@(1)").unwrap()).clone(),
            Default::default(),
            &mut budget,
        )
        .unwrap();
    let zero_sliced = zero_live
        .select_rows(RowSelection::Contiguous(4..6), &mut budget)
        .unwrap();
    let zero_data = zero_sliced.frame().try_clone_in_budget(&mut budget).unwrap();
    let mut zero_col_ok = Volasct1Record::decode(
        zero_sliced.encode_continuation(&mut budget).unwrap().as_bytes(),
    );
    zero_col_ok.coords.lead_rows = 3;
    zero_col_ok.lead.clear();
    zero_col_ok.cover_source_history(1, 6);
    zero_col_ok.computed[0].since = 1;
    zero_col_ok.computed[0].state = None;
    zero_col_ok.computed[0].state_before_last = None;
    zero_col_ok.computed[0].checkpoint = None;
    assert!(LiveFrame::restore(zero_data, &zero_col_ok.encode(), &mut budget).is_ok());

    let mut zero_col_with_data = base.clone();
    zero_col_with_data.coords.lead_rows = 3;
    zero_col_with_data.lead.clear();
    zero_col_with_data.cover_source_history(1, 6);
    zero_col_with_data.computed[0].since = 1;
    zero_col_with_data.computed[0].state = None;
    zero_col_with_data.computed[0].state_before_last = None;
    zero_col_with_data.computed[0].checkpoint = None;
    assert_restore_refused_budget_neutral(
        &data,
        &zero_col_with_data.encode(),
        &mut budget,
        |err| {
            assert!(
                matches!(err, ServiceError::Continuation(_)),
                "empty lead with lead_rows > 0 on frame with data columns must be refused, got {err:?}"
            );
        },
    );

    // 2. Positive: lossless int64 lead for float64 `close` column is accepted.
    let mut int_lead = base.clone();
    int_lead.lead[0].1 = encode_column(&Column::i64(vec![1, 2, 3, 4]), &mut budget);
    let restored_int = LiveFrame::restore(data.clone(), &int_lead.encode(), &mut budget)
        .expect("lossless int64 lead for float64 column must be accepted");
    assert!(restored_int.is_computed("wma:5"));

    // 3. Negative: duplicate lead column entry
    let mut dup_lead = base.clone();
    let first = dup_lead.lead[0].clone();
    dup_lead.lead.push(first);
    assert_restore_refused_budget_neutral(&data, &dup_lead.encode(), &mut budget, |err| {
        assert!(matches!(
            err,
            ServiceError::Continuation(ContinuationError::History { column }) if column == "close"
        ));
    });

    // 4. Negative: unknown lead column
    let mut unknown_lead = base.clone();
    unknown_lead.lead[0].0 = "absent".into();
    assert_restore_refused_budget_neutral(&data, &unknown_lead.encode(), &mut budget, |err| {
        assert!(matches!(
            err,
            ServiceError::Continuation(ContinuationError::History { column }) if column == "absent"
        ));
    });

    // 5. Negative: computed column in lead
    let mut comp_lead = base.clone();
    comp_lead.lead[0].0 = "wma:5".into();
    assert_restore_refused_budget_neutral(&data, &comp_lead.encode(), &mut budget, |err| {
        assert!(matches!(
            err,
            ServiceError::Continuation(ContinuationError::History { column }) if column == "wma:5"
        ));
    });

    // 6. Negative: lead_rows > origin
    let mut over_origin = base.clone();
    over_origin.coords.lead_rows = 5;
    over_origin.lead.clear();
    assert_restore_refused_budget_neutral(&data, &over_origin.encode(), &mut budget, |err| {
        assert!(matches!(
            err,
            ServiceError::Continuation(ContinuationError::Malformed)
        ));
    });

    // 7. Negative: lead_rows == 0 with non-empty lead
    let mut zero_rows_nonempty = base.clone();
    zero_rows_nonempty.coords.lead_rows = 0;
    zero_rows_nonempty.cover_source_history(4, 6);
    assert_restore_refused_budget_neutral(
        &data,
        &zero_rows_nonempty.encode(),
        &mut budget,
        |err| {
            assert!(matches!(
                err,
                ServiceError::Continuation(ContinuationError::Malformed)
            ));
        },
    );

    // 8. Negative: lead column length != lead_rows
    let mut len_mismatch = base.clone();
    len_mismatch.coords.lead_rows = 3;
    len_mismatch.cover_source_history(1, 6);
    assert_restore_refused_budget_neutral(&data, &len_mismatch.encode(), &mut budget, |err| {
        assert!(matches!(
            err,
            ServiceError::Continuation(ContinuationError::History { column }) if column == "close"
        ));
    });

    // 9. Negative: lead dtype mismatch (`str` for `float64`)
    let mut str_lead = base.clone();
    str_lead.lead[0].1 = encode_column(
        &Column::str(vec!["a".into(), "b".into(), "c".into(), "d".into()]),
        &mut budget,
    );
    assert_restore_refused_budget_neutral(&data, &str_lead.encode(), &mut budget, |err| {
        assert!(matches!(
            err,
            ServiceError::Continuation(ContinuationError::Binding { column }) if column == "close"
        ));
    });

    // 10. Negative: inexact int64 (2^53 + 1) lead against float64 visible column with no raw checkpoint
    let mut inexact_lead = base.clone();
    inexact_lead.computed[0].checkpoint = None;
    inexact_lead.lead[0].1 = encode_column(&Column::i64(vec![(1_i64 << 53) + 1; 4]), &mut budget);
    assert_restore_refused_budget_neutral(&data, &inexact_lead.encode(), &mut budget, |err| {
        assert!(matches!(
            err,
            ServiceError::Continuation(ContinuationError::Binding { column }) if column == "close"
        ));
        let msg = err.to_string();
        assert_eq!(msg, "live continuation does not match the data for column \"close\"");
        assert!(!msg.contains("precision loss:"));
        assert!(!msg.contains("dtype error:"));
    });
    assert_eq!(data.column("close").unwrap().as_f64().unwrap(), &[5.0, 6.0]);
}

#[test]
fn lead_and_raw_checkpoint_inexact_int64_float_conflict_is_refused() {
    let (_budget_handle, mut budget) = support::tracked_budget();
    let inexact: i64 = (1_i64 << 53) + 1;
    let cases: [(&str, Column, Column); 3] = [
        (
            "int64 lead vs float64 raw",
            Column::i64(vec![inexact; 550]),
            Column::f64(vec![1.0; 550]),
        ),
        (
            "float64 lead vs int64 raw",
            Column::f64(vec![1.0; 550]),
            Column::i64(vec![inexact; 550]),
        ),
        (
            "float32 lead vs int64 raw",
            Column::f32(vec![1.0; 550]),
            Column::i64(vec![inexact; 550]),
        ),
    ];

    for (label, lead_col, raw_col) in cases {
        let base_col = match lead_col.dtype().name() {
            "int64" => Column::i64((0..1180).collect()),
            "float64" => Column::f64((0..1180).map(|i| i as f64).collect()),
            "float32" => Column::f32((0..1180).map(|i| i as f32).collect()),
            _ => unreachable!(),
        };
        let df = DataFrame::new(vec!["close".into()], vec![base_col], None).unwrap();
        let mut live = LiveFrame::new_in_budget(df, &mut budget).unwrap();
        let expr = "ema:3+wma:600+hhv:600@close";
        live.install_computed(expr, (*parse(expr).unwrap()).clone(), Default::default(), &mut budget)
            .unwrap();
        let sliced = live
            .select_rows(RowSelection::Contiguous(550..1180), &mut budget)
            .unwrap();
        let data = sliced.frame().try_clone_in_budget(&mut budget).unwrap();
        let mut rec =
            Volasct1Record::decode(sliced.encode_continuation(&mut budget).unwrap().as_bytes());
        assert_eq!(rec.lead[0].0, "close");
        rec.lead[0].1 = encode_column(&lead_col, &mut budget);

        let mut binding = rec.computed[0]
            .checkpoint
            .as_ref()
            .expect("checkpoint")
            .binding
            .clone();
        binding.covered_start = 0;
        binding.covered_end = 550;
        binding.forming = false;
        rec.computed[0].checkpoint = Some(CheckpointRecord {
            binding,
            payload: CheckpointPayloadRecord::Raw(vec![(
                "close".into(),
                encode_column(&raw_col, &mut budget),
            )]),
        });

        assert_restore_refused_budget_neutral(&data, &rec.encode(), &mut budget, |err| {
            assert!(
                matches!(err, ServiceError::Continuation(_)),
                "case {label}: expected Continuation refusal, got {err:?}"
            );
        });
    }
}

#[test]
fn many_columns_unread_raw_checkpoint_is_refused() {
    let (_budget_handle, mut budget) = support::tracked_budget();
    let d = 80;
    let names: Vec<String> = (0..d).map(|i| format!("c{i}")).collect();
    let cols: Vec<Column> = (0..d).map(|_| Column::f64(vec![1.0, 2.0, 3.0])).collect();
    let df = DataFrame::new(names.clone(), cols, None).unwrap();
    let mut live = LiveFrame::new_in_budget(df, &mut budget).unwrap();
    for k in 2..22 {
        let expr = format!("ema:{k}@c0");
        live.install_computed(
            &expr,
            (*parse(&expr).unwrap()).clone(),
            Default::default(),
            &mut budget,
        )
        .unwrap();
    }
    let data = live.frame().try_clone_in_budget(&mut budget).unwrap();
    let mut rec =
        Volasct1Record::decode(live.encode_continuation(&mut budget).unwrap().as_bytes());
    let zero_col = encode_column(&Column::f64(vec![]), &mut budget);
    let shared_raw: Vec<(String, Vec<u8>)> = names.into_iter().map(|n| (n, zero_col.clone())).collect();
    for entry in &mut rec.computed {
        let mut binding = entry.state.as_ref().unwrap().binding.clone();
        binding.covered_start = 0;
        binding.covered_end = 1;
        binding.forming = false;
        entry.checkpoint = Some(CheckpointRecord {
            binding,
            payload: CheckpointPayloadRecord::Raw(shared_raw.clone()),
        });
    }
    assert_restore_refused_budget_neutral(&data, &rec.encode(), &mut budget, |err| {
        assert!(
            matches!(err, ServiceError::Continuation(_)),
            "expected Continuation refusal for unread 80-col raw checkpoint, got {err:?}"
        );
    });
}
