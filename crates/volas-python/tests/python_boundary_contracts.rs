//! Public boundary contract tests for `volas-python` dependencies and interop invariants:
//! - `DuplicateIndexLabel::detail()` carries no redundant `"value error: "` prefix.
//! - `DuplicateKeep::from_name("none")` is accepted alongside `"first"` / `"last"`.
//! - Arrow text export flows through `volas-arrow` under a `MemoryBudget` and refunds on drop.
//! - DLPack copy allocations via `AdmittedWorkspace::vec` obey `MemoryBudget` and refund on drop.
//! - `ContinuationIndexKind` and `VisibleView` provide typed boundaries without raw wire tags or offsets.

use volas_core::{Column, DataFrame, DuplicateKeep, Index, IndexKind, MemoryBudget, VolasError};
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
    let col = Column::str_from_options([Some("alpha".into()), None, Some("beta".into())]);
    let mut budget = MemoryBudget::host_default();
    let exported = volas_arrow::column_to_c_data_in(&col, &mut budget).unwrap();
    drop(exported);
    assert_eq!(budget.report().committed_bytes, 0);
}

#[test]
fn dlpack_copy_workspace_obeys_memory_budget_and_refunds_on_drop() {
    let tight = MemoryBudget::with_cap(Some(64));
    let ws = tight.workspace("DLPack copy cells");
    let err = ws.vec::<f64>(1024).unwrap_err();
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err:?}");
    assert_eq!(tight.report().committed_bytes, 0);

    let ample = MemoryBudget::host_default();
    let ws = ample.workspace("DLPack copy cells");
    let mut buf = ws.vec::<f64>(16).unwrap();
    buf.try_extend_from_slice(&[1.5; 16], &ws).unwrap();
    assert!(ample.report().committed_bytes > 0);
    drop(buf);
    assert_eq!(ample.report().committed_bytes, 0);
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
