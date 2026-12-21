//! Public boundary contract tests for `volas-python` dependencies and interop invariants:
//! - `DuplicateIndexLabel::detail()` carries no redundant `"value error: "` prefix.
//! - `DuplicateKeep::from_name("none")` is accepted alongside `"first"` / `"last"`.
//! - Arrow text export flows through `volas-arrow` under a `MemoryBudget` and refunds on drop.
//! - DLPack copy allocations via `AllocSink::vec` obey `MemoryBudget` and refund on drop.
//! - `ContinuationIndexKind` and `VisibleView` provide typed boundaries without raw wire tags or offsets.

mod support;

use support::{assert_exact_cap_boundary, assert_reclaimed, capped_budget, tracked_budget};
use volas_core::materialization::{
    AllocLayout, AllocPlan, BufferLayout, ExternalLayout, Utf8BufferLayout,
};
use volas_core::{Column, DataFrame, DuplicateKeep, Index, IndexKind, StrBufferBuilder, Validity, VolasError};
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
    let (handle, mut budget) = tracked_budget();
    let exported = volas_arrow::column_to_c_data_in(&col, &mut budget).unwrap();
    drop(exported);
    assert_eq!(handle.report().committed_bytes, 0);
}

#[test]
fn dlpack_copy_sink_obeys_memory_budget_and_refunds_on_drop() {
    let (tight_handle, mut tight) = capped_budget(64);
    {
        let mut scope = tight.scope();
        let mut sink = scope.sink("DLPack copy cells");
        let err = sink.vec::<f64>(1024).unwrap_err();
        assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err:?}");
    }
    assert_eq!(tight_handle.report().committed_bytes, 0);

    let (ample_handle, mut ample) = tracked_budget();
    let buf = {
        let mut scope = ample.scope();
        let buf = {
            let mut sink = scope.sink("DLPack copy cells");
            let mut buf = sink.vec::<f64>(16).unwrap();
            buf.try_extend_from_slice(&[1.5; 16], &mut sink).unwrap();
            buf
        };
        scope.commit();
        buf
    };
    assert!(ample_handle.report().committed_bytes > 0);
    drop(buf);
    assert_reclaimed(&ample_handle, 16 * std::mem::size_of::<f64>() as u128);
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
    let per_col = BufferLayout::<f64>::new(ROWS).exact_bytes().unwrap();
    let tight_cap = (per_col * 2) as u64;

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
        let (tight_handle, mut tight) = capped_budget(tight_cap);
        let res = {
            let mut scope = tight.scope();
            let mut sink = scope.sink("unary frame op");
            df.map_columns_in(&mut sink, |_, col, sink| col.unary_in(op, sink))
        };
        let err = match res {
            Err(e) | Ok(Err(e)) => e,
            Ok(Ok(_)) => panic!("expected Memory refusal for {op:?} under tight cap {tight_cap}"),
        };
        assert!(
            matches!(err, VolasError::Memory(_)),
            "expected VolasError::Memory for {op:?}, got {err:?}"
        );
        assert_eq!(tight_handle.report().committed_bytes, 0);

        let (ample_handle, mut ample) = tracked_budget();
        let cols = {
            let mut scope = ample.scope();
            let cols = {
                let mut sink = scope.sink("unary frame op");
                df.map_columns_in(&mut sink, |_, col, sink| col.unary_in(op, sink))
                    .unwrap()
                    .unwrap()
            };
            scope.commit();
            cols
        };
        assert_eq!(cols.len(), 4);
        drop(cols);
        assert_reclaimed(&ample_handle, per_col * 4);
    }
}

#[test]
fn python_ingress_and_html_hold_reservations_under_cap() {
    let cap = 2048u64;
    let (handle, mut budget) = capped_budget(cap);
    let prior = {
        let mut scope = budget.scope();
        let guard = {
            let mut sink = scope.sink("existing committed bytes");
            sink.reserve(1, 1536).unwrap()
        };
        scope.commit();
        guard
    };
    assert_eq!(handle.committed(), 1536);

    // Any additional reservation whose committed + next > limit must be refused even when next < limit.
    {
        let mut scope = budget.scope();
        let mut sink = scope.sink("formatted HTML");
        let err = sink.reserve(1, 1024).unwrap_err();
        assert!(matches!(err, VolasError::Memory(_)), "expected Memory refusal, got {err:?}");
    }
    assert_eq!(handle.committed(), 1536);

    drop(prior);
    assert_reclaimed(&handle, 1536);
}

#[test]
fn frame_budget_holds_pending_guard_mid_build() {
    // Regression test for V-17(AR5): a pending column guard stays held on the
    // shared ledger while the active column builds, so simultaneous peak
    // `pending + active` is enforced without a TOCTOU drop gap.
    const ROWS: usize = 256;
    let col_bytes = BufferLayout::<f64>::new(ROWS).exact_bytes().unwrap();
    let cap = (col_bytes * 2 - 1) as u64;
    let (handle, mut budget) = capped_budget(cap);

    let pending = {
        let mut plan = AllocPlan::empty();
        let tok = plan
            .output(ExternalLayout::new(ROWS, col_bytes))
            .unwrap();
        let mut scope = budget.scope();
        let funded = plan.fund(&mut scope, "frame input bytes", ROWS).unwrap();
        let guard = funded.alloc(tok).unwrap();
        drop(funded);
        scope.commit();
        guard
    };
    assert_eq!(handle.committed(), col_bytes);

    // Building the active column while `pending` is held must refuse under 2x - 1.
    {
        let mut plan = AllocPlan::empty();
        let _tok = plan.output(BufferLayout::<f64>::new(ROWS)).unwrap();
        let mut scope = budget.scope();
        let err = plan
            .fund(&mut scope, "frame input bytes", ROWS)
            .unwrap_err();
        assert!(
            matches!(err, VolasError::Memory(_)),
            "expected Memory refusal while pending guard is held, got {err:?}"
        );
    }
    assert_eq!(handle.committed(), col_bytes);
    drop(pending);
    assert_reclaimed(&handle, col_bytes);
}

#[test]
fn planned_source_admit_cells_and_text_refuse_under_tight_cap() {
    // Regression test for V-17(AR5): combined cell-hold + UTF-8 column build
    // hits the exact cap boundary and rolls back to zero on refusal.
    const ROWS: usize = 128;
    const PAYLOAD: usize = 1024;
    let held_slots = (ROWS * std::mem::size_of::<usize>()) as u128;
    assert_exact_cap_boundary(|budget| {
        let mut plan = AllocPlan::empty();
        let held_tok = plan.scratch(ExternalLayout::new(ROWS, held_slots))?;
        let text_tok = plan.output(Utf8BufferLayout::new(ROWS, PAYLOAD))?;
        let mut scope = budget.scope();
        let funded = plan.fund(&mut scope, "str values", ROWS)?;
        let _held = funded.alloc_scratch(held_tok)?;
        let mut builder = funded.alloc(text_tok)?;
        for _ in 0..ROWS {
            builder.push("abcdefgh")?;
        }
        let buf = builder.finish()?;
        drop(_held);
        drop(funded);
        scope.commit();
        Ok(buf)
    });
}
