//! Public boundary contract tests for `volas-python` dependencies and interop invariants:
//! - `DuplicateIndexLabel::detail()` carries no redundant `"value error: "` prefix.
//! - `DuplicateKeep::from_name("none")` is accepted alongside `"first"` / `"last"`.
//! - Arrow text export flows through `volas-arrow` under a `MemoryBudget` and refunds on drop.
//! - DLPack copy allocations via AR7 `MemoryReservation` obey `MemoryBudget` and refund on drop.
//! - `ContinuationIndexKind` and `VisibleView` provide typed boundaries without raw wire tags or offsets.

mod support;

use support::{
    ar7_capped_budget_with_quantum, ar7_tracked_budget, assert_ar7_cap_bounded,
    assert_ar7_reclaimed,
};
use volas_core::budget::{try_alloc_exact_vec, FundedStrBuilder, MemoryBudget};
use volas_core::{
    Buffer, Column, DataFrame, DuplicateKeep, Index, IndexKind, StrBufferBuilder, Validity,
    VolasError,
};
use volas_directive::live::{ContinuationIndexKind, LiveFrame, VisRow};

#[test]
fn duplicate_index_label_detail_has_no_value_error_prefix() {
    let err = VolasError::DuplicateIndexLabel {
        label: "2024-01-01".into(),
        position: 2,
    };
    let detail = err.detail();
    assert!(
        !detail.starts_with("value error:"),
        "DuplicateIndexLabel::detail() must not carry a redundant Display prefix: {detail:?}"
    );
    assert!(detail.contains("2024-01-01"), "unexpected detail: {detail:?}");
}

#[test]
fn duplicate_keep_from_name_accepts_none() {
    assert_eq!(DuplicateKeep::from_name("first").unwrap(), DuplicateKeep::First);
    assert_eq!(DuplicateKeep::from_name("last").unwrap(), DuplicateKeep::Last);
    assert_eq!(DuplicateKeep::from_name("none").unwrap(), DuplicateKeep::None);
    assert!(DuplicateKeep::from_name("invalid").is_err());
}

#[test]
fn arrow_text_export_runs_through_volas_arrow_and_refunds_budget() {
    let mut builder = StrBufferBuilder::try_with_total(3, 9).unwrap();
    builder.push("alpha");
    builder.push("");
    builder.push("beta");
    let validity = Validity::from_valid_iter(3, [true, false, true]).unwrap();
    let col = Column::from_str_buffer(builder.finish(), validity).unwrap();
    let mut budget = ar7_tracked_budget();
    let exported = volas_arrow::column_to_c_data_in(&col, &mut budget).unwrap();
    drop(exported);
    assert_eq!(budget.report().reserved_bytes, 0);
}

#[test]
fn dlpack_copy_sink_obeys_memory_budget_and_refunds_on_drop() {
    let tight = ar7_capped_budget_with_quantum(64, 1);
    {
        let mut res = tight.try_reserve(0, "DLPack copy cells").unwrap();
        let err = try_alloc_exact_vec::<f64>(1024, &mut res, "DLPack copy cells").unwrap_err();
        assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err:?}");
    }
    assert!(tight.report().refusal_count >= 1);
    assert_eq!(tight.report().reserved_bytes, 0);

    let ample = MemoryBudget::tracked_with_quantum(1);
    let buf = {
        let mut res = ample.try_reserve(0, "DLPack copy cells").unwrap();
        let mut vec = try_alloc_exact_vec::<f64>(16, &mut res, "DLPack copy cells").unwrap();
        vec.extend_from_slice(&[1.5; 16]);
        let bytes = (vec.capacity() * std::mem::size_of::<f64>()) as u64;
        let carved = res.carve_retained(bytes, "DLPack copy cells").unwrap();
        Buffer::try_from_vec_with_reservation(vec, carved).unwrap()
    };
    assert!(ample.report().reserved_bytes > 0);
    drop(buf);
    assert_eq!(ample.report().reserved_bytes, 0);
    assert_ar7_reclaimed(&ample, (16 * std::mem::size_of::<f64>()) as u64);
}

#[test]
fn visible_view_and_continuation_index_kind_replace_raw_offsets_and_tags() {
    let df = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(vec![1.0, 2.0, 3.0])],
        Some(Index::new(None, IndexKind::Int64(vec![10, 20, 30].into())).unwrap()),
    )
    .unwrap();
    let live = LiveFrame::new(df).unwrap();
    let view = live.visible_view();
    assert_eq!(view.height(), 3);
    assert_eq!(view.width(), 1);
    assert_eq!(view.resolve_visible_row(VisRow(0)).map(|p| p.0), Some(0));
    assert_eq!(view.resolve_visible_row(VisRow(2)).map(|p| p.0), Some(2));
    assert_eq!(view.resolve_visible_row(VisRow(3)), None);
    assert_eq!(ContinuationIndexKind::Range as u8, 0);
    assert_eq!(ContinuationIndexKind::Int64 as u8, 1);
    assert_eq!(ContinuationIndexKind::Str as u8, 2);
    assert_eq!(ContinuationIndexKind::Datetime as u8, 3);
}

#[test]
fn multi_column_unary_transforms_enforce_shared_memory_budget() {
    use volas_core::{ClipBound, RankMethod, UnaryOp};

    const ROWS: usize = 1024;
    let col = || Column::f64((0..ROWS).map(|i| i as f64).collect());
    let df = DataFrame::new(
        vec!["a".into(), "b".into(), "c".into(), "d".into()],
        vec![col(), col(), col(), col()],
        None,
    )
    .unwrap();

    // Each column is >30% of the cap (cap fits 2 columns, not 4).
    let per_col = (ROWS * std::mem::size_of::<f64>()) as u64;
    let tight_cap = per_col * 2;

    let ops = [
        UnaryOp::Clip {
            lower: Some(ClipBound::Float(10.0)),
            upper: Some(ClipBound::Float(500.0)),
        },
        UnaryOp::Diff { n: 1 },
        UnaryOp::Shift { n: 1 },
        UnaryOp::Rank {
            method: RankMethod::Average,
            ascending: true,
            pct: false,
        },
    ];

    for op in ops {
        let tight = ar7_capped_budget_with_quantum(tight_cap, 1);
        let res = df.map_columns_funded(&tight, |_, col, b| col.unary_funded(op, b));
        let err = match res {
            Err(e) | Ok(Err(e)) => e,
            Ok(Ok(_)) => panic!("expected Memory refusal for {op:?} under tight cap {tight_cap}"),
        };
        assert!(
            matches!(err, VolasError::Memory(_)),
            "expected VolasError::Memory for {op:?}, got {err:?}"
        );
        assert!(tight.report().refusal_count >= 1);
        assert_eq!(tight.report().reserved_bytes, 0);

        let ample = MemoryBudget::tracked_with_quantum(1);
        let out_df = df
            .map_columns_funded(&ample, |_, col, b| col.unary_funded(op, b))
            .unwrap()
            .unwrap();
        assert_eq!(out_df.width(), 4);
        drop(out_df);
        assert_eq!(ample.report().reserved_bytes, 0);
        assert_ar7_reclaimed(&ample, per_col * 4);
    }
}

#[test]
fn python_ingress_and_html_hold_reservations_under_cap() {
    let cap = 2048u64;
    let budget = ar7_capped_budget_with_quantum(cap, 1);
    let prior = budget.try_reserve(1536, "existing committed bytes").unwrap();
    assert_eq!(budget.report().reserved_bytes, 1536);

    // Any additional reservation whose reserved + next > limit must be refused even when next < limit.
    let err = budget.try_reserve(1024, "formatted HTML").unwrap_err();
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory refusal, got {err:?}");
    assert!(budget.report().refusal_count >= 1);
    assert_eq!(budget.report().reserved_bytes, 1536);

    drop(prior);
    assert_eq!(budget.report().reserved_bytes, 0);
    assert_ar7_reclaimed(&budget, 1536);
}

#[test]
fn frame_budget_holds_pending_guard_mid_build() {
    // Regression test for V-17(AR5): a pending column guard stays held on the
    // shared ledger while the active column builds, so simultaneous peak
    // `pending + active` is enforced without a TOCTOU drop gap.
    const ROWS: usize = 256;
    let col_bytes = (ROWS * std::mem::size_of::<f64>()) as u64;
    let cap = col_bytes * 2 - 1;
    let budget = ar7_capped_budget_with_quantum(cap, 1);

    let pending = budget.try_reserve(u128::from(col_bytes), "frame input bytes").unwrap();
    assert_eq!(budget.report().reserved_bytes, col_bytes);

    // Building the active column while `pending` is held must refuse under 2x - 1.
    {
        let mut res = budget.try_reserve(0, "frame input bytes").unwrap();
        let err = try_alloc_exact_vec::<f64>(ROWS, &mut res, "frame input bytes").unwrap_err();
        assert!(
            matches!(err, VolasError::Memory(_)),
            "expected Memory refusal while pending guard is held, got {err:?}"
        );
    }
    assert!(budget.report().refusal_count >= 1);
    assert_eq!(budget.report().reserved_bytes, col_bytes);
    drop(pending);
    assert_eq!(budget.report().reserved_bytes, 0);
    assert_ar7_reclaimed(&budget, col_bytes);
}

#[test]
fn planned_source_admit_cells_and_text_refuse_under_tight_cap() {
    // Regression test for V-17(AR5): combined cell-hold + UTF-8 column build
    // hits the exact cap boundary and rolls back to zero on refusal.
    const ROWS: usize = 128;
    const PAYLOAD: usize = 1024;
    let held_slots = (ROWS * std::mem::size_of::<usize>()) as u128;
    let run = |budget: &MemoryBudget| -> volas_core::Result<volas_core::StrBuffer> {
        let _held = budget.try_reserve(held_slots, "str values")?;
        let mut res = budget.try_reserve(0, "str values")?;
        let mut builder = FundedStrBuilder::try_with_capacity(ROWS, PAYLOAD, &mut res)?;
        for _ in 0..ROWS {
            builder.try_push("abcdefgh")?;
        }
        let buf = builder.finish()?;
        drop(_held);
        drop(res);
        Ok(buf)
    };

    let track = MemoryBudget::tracked_with_quantum(1);
    let buf = run(&track).unwrap();
    let peak = track.report().peak_reserved_bytes;
    assert_eq!(buf.len(), ROWS);
    drop(buf);
    assert_eq!(track.report().reserved_bytes, 0);
    assert_ar7_reclaimed(&track, peak);

    let exact = ar7_capped_budget_with_quantum(peak, 1);
    let exact_buf = run(&exact).unwrap();
    assert_eq!(exact_buf.len(), ROWS);
    drop(exact_buf);
    assert_eq!(exact.report().reserved_bytes, 0);
    assert_ar7_cap_bounded(&exact);
    assert_ar7_reclaimed(&exact, peak);

    let tight = ar7_capped_budget_with_quantum(peak - 1, 1);
    let err = run(&tight).unwrap_err();
    assert!(tight.is_explicit_cap_refusal(&err));
    assert!(tight.report().refusal_count >= 1);
    assert_eq!(tight.report().reserved_bytes, 0);
}
