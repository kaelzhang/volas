//! Boundary contract tests for Lane 7 (`volas-directive`):
//! - In-place single-row stepping falls back to `FrameTransaction` when `generations`
//!   needs growth or an anchor must be written (never truncating `generations` or
//!   dropping anchor errors).
//! - Callback failure in `LiveFrame::with_series` rolls back the target cell and all
//!   carried-state metadata (`state`, `state_before_last`, `spare_state`, `anchors`).
//! - `VOLASCT1` continuation decoding propagates `VolasError::Memory` on OOM instead
//!   of swallowing it into `ContinuationError::History`.
//! - `F32` / `I32` single-row step results stay dtype-consistent across single-kernel
//!   and chained directives.
//! - `VisibleView` enforces bounds across compacted bounded windows.

use volas_compute::IndicatorOptions;
use volas_core::budget::MemoryBudget;
use volas_core::{CellWrite, Column, DType, DataFrame, Scalar, VolasError};
use volas_directive::{
    parse, AbsRow, ContinuationIndexKind, LiveFrame, ServiceError, VisRow,
};

fn close_frame(values: &[f64]) -> DataFrame {
    DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(values.to_vec())],
        None,
    )
    .expect("close frame")
}

#[test]
fn in_place_step_falls_back_on_generation_growth_and_anchor_write() {
    let mut budget = MemoryBudget::tracked();
    let initial: Vec<f64> = (1..=16).map(|i| i as f64).collect();
    let mut live = LiveFrame::new_in_budget(close_frame(&initial), &mut budget).unwrap();

    // Install a recursive directive so anchors and generation spans are actively tracked.
    let (_vals, changed) = live
        .with_series(
            "ema:5",
            None,
            &mut budget,
            |e| e,
            |s, _| Ok(s.data().as_f64().unwrap().to_vec()),
        )
        .unwrap();
    assert!(changed);

    // Fragment source generations via interior cell writes so `source.spans().len()` grows
    // past the cached binding's initial capacity, then append rows through anchor boundaries.
    for row in [2usize, 6, 10, 14] {
        live.write_cells(
            &[CellWrite {
                col: 0,
                rows: vec![row],
                values: Column::f64(vec![100.0 + row as f64]),
            }],
            &mut budget,
        )
        .unwrap();
    }
    live.refresh_cached(Some("ema:5"), &mut budget).unwrap();

    for step in 17..=280 {
        let next_row = close_frame(&[step as f64]);
        live.append_rows(&next_row, &mut budget).unwrap();
        let (values, refreshed) = live
            .with_series(
                "ema:5",
                None,
                &mut budget,
                |e| e,
                |s, _| Ok(s.data().as_f64().unwrap().to_vec()),
            )
            .unwrap();
        assert!(refreshed);
        assert_eq!(values.len(), step);
    }

    // Continuation round-trip must succeed, proving no generation span was truncated.
    let encoded = live.encode_continuation(&mut budget).unwrap();
    let restored = LiveFrame::restore(live.frame().clone(), encoded.as_bytes(), &mut budget)
        .expect("full generation spans survive continuation restore");
    assert_eq!(restored.visible_view().height(), live.visible_view().height());
}

#[test]
fn with_series_callback_failure_rolls_back_in_place_step_completely() {
    let mut budget = MemoryBudget::tracked();
    let mut live = LiveFrame::new_in_budget(close_frame(&[10.0, 12.0, 14.0, 16.0, 18.0]), &mut budget)
        .unwrap();

    let (baseline, changed) = live
        .with_series(
            "ema:3",
            None,
            &mut budget,
            |e| e,
            |s, _| Ok(s.data().as_f64().unwrap().to_vec()),
        )
        .unwrap();
    assert!(changed);

    // Append one row so `with_series` enters the single-row in-place fast path.
    live.append_rows(&close_frame(&[20.0]), &mut budget).unwrap();
    assert!(live.has_stale_computed());

    // Fail inside the materialization callback; `InPlaceStepGuard` must roll back the
    // stepped cell and all carried-state metadata so the frame remains stale and clean.
    let err: Result<((), bool), &'static str> = live.with_series(
        "ema:3",
        None,
        &mut budget,
        |_| "service error",
        |_, _| Err("callback failed"),
    );
    assert_eq!(err, Err("callback failed"));
    assert!(live.has_stale_computed());

    // A subsequent succeeding call must produce the exact stepped result and report changed=true.
    let (after, changed_after) = live
        .with_series(
            "ema:3",
            None,
            &mut budget,
            |e| e,
            |s, _| Ok(s.data().as_f64().unwrap().to_vec()),
        )
        .unwrap();
    assert!(changed_after);
    assert_eq!(after.len(), baseline.len() + 1);
    assert_eq!(&after[..baseline.len()], &baseline[..]);
    assert!((after[5] - 18.0).abs() < 1e-12);
}

#[test]
fn continuation_decode_propagates_oom_as_memory_error() {
    let mut ample = MemoryBudget::tracked();
    let values: Vec<f64> = (1..=64).map(|i| i as f64).collect();
    let mut live = LiveFrame::new_in_budget(close_frame(&values), &mut ample).unwrap();
    live.with_series(
        "ema:5",
        None,
        &mut ample,
        |e| e,
        |_, _| Ok(()),
    )
    .unwrap();
    let encoded = live.encode_continuation(&mut ample).unwrap();

    // Preflight accepts the typed ContinuationIndexKind without materializing columns.
    LiveFrame::preflight_continuation(
        encoded.as_bytes(),
        live.height(),
        &[("close", DType::F64), ("ema:5", DType::F64)],
        ContinuationIndexKind::Range,
        None,
        None,
    )
    .expect("typed ContinuationIndexKind preflight succeeds");

    // Restoring under a tight budget that admits the DataFrame but refuses state decoding
    // must surface `ServiceError::Core(VolasError::Memory(_))`, never `ContinuationError::History`.
    let base_bytes: u128 = live.frame().columns().iter().map(|c| c.storage_bytes()).sum();
    let mut tight = MemoryBudget::with_cap_and_quantum(base_bytes as u64 + 16, 1);
    let err = match LiveFrame::restore(live.frame().clone(), encoded.as_bytes(), &mut tight) {
        Err(e) => e,
        Ok(_) => panic!("tight budget must fail restore"),
    };
    assert!(
        matches!(err, ServiceError::Core(VolasError::Memory(_))),
        "expected Core(Memory) on OOM during continuation decode, got {err:?}"
    );
}

#[test]
fn f32_and_i32_single_row_steps_preserve_consistent_dtypes_in_single_and_chain() {
    let mut budget = MemoryBudget::tracked();
    let f32_df = DataFrame::new(
        vec!["close".into()],
        vec![Column::f32(vec![1.0, 2.0, 3.0, 4.0, 5.0])],
        None,
    )
    .unwrap();
    let i32_df = DataFrame::new(
        vec!["close".into()],
        vec![Column::i32(vec![1, 2, 3, 4, 5])],
        None,
    )
    .unwrap();

    for (df, next_row) in [
        (
            f32_df,
            DataFrame::new(vec!["close".into()], vec![Column::f32(vec![6.0])], None).unwrap(),
        ),
        (
            i32_df,
            DataFrame::new(vec!["close".into()], vec![Column::i32(vec![6])], None).unwrap(),
        ),
    ] {
        let mut single = LiveFrame::new_in_budget(df.clone(), &mut budget).unwrap();
        let mut chain = LiveFrame::new_in_budget(df, &mut budget).unwrap();

        let (s0_dtype, _) = single
            .with_series("ema:3", None, &mut budget, |e| e, |s, _| Ok(s.data().dtype()))
            .unwrap();
        let (c0_dtype, _) = chain
            .with_series(
                "ema:3 + 1",
                None,
                &mut budget,
                |e| e,
                |s, _| Ok(s.data().dtype()),
            )
            .unwrap();

        single.append_rows(&next_row, &mut budget).unwrap();
        chain.append_rows(&next_row, &mut budget).unwrap();

        let (s1_dtype, s_changed) = single
            .with_series("ema:3", None, &mut budget, |e| e, |s, _| Ok(s.data().dtype()))
            .unwrap();
        let (c1_dtype, c_changed) = chain
            .with_series(
                "ema:3 + 1",
                None,
                &mut budget,
                |e| e,
                |s, _| Ok(s.data().dtype()),
            )
            .unwrap();

        assert!(s_changed && c_changed);
        assert_eq!(s0_dtype, s1_dtype);
        assert_eq!(c0_dtype, c1_dtype);
        assert_eq!(s1_dtype, c1_dtype);
    }
}

#[test]
fn visible_view_bounds_hold_across_compacted_bounded_window() {
    let mut budget = MemoryBudget::tracked();
    let initial: Vec<f64> = (1..=6).map(|i| i as f64).collect();
    let mut live = LiveFrame::bounded(
        close_frame(&initial),
        4,
        &["ema:3"],
        IndicatorOptions::default(),
        &mut budget,
    )
    .unwrap();

    // Push past drop bound to trigger head compaction multiple times.
    for v in 7..=40 {
        live.append_rows(&close_frame(&[v as f64]), &mut budget).unwrap();
        let view = live.visible_view();
        assert_eq!(view.height(), 4);
        assert!(!view.is_empty());
        assert_eq!(view.origin(), AbsRow(v - 4));

        // Valid visible rows resolve inside physical height; out-of-range returns None.
        for vis in 0..4 {
            let phys = view
                .resolve_visible_row(VisRow(vis))
                .expect("in-bounds visible row resolves");
            assert!(phys.as_usize() < view.physical_frame().height());
        }
        assert_eq!(view.resolve_visible_row(VisRow(4)), None);
        assert_eq!(view.resolve_visible_row(VisRow(usize::MAX)), None);

        // Slice resolution checks overflow and upper bound.
        let slice = view
            .resolve_visible_slice(VisRow(1), 3)
            .expect("valid visible slice");
        assert_eq!(slice.end.as_usize() - slice.start.as_usize(), 3);
        assert_eq!(view.resolve_visible_slice(VisRow(2), 3), None);
        assert_eq!(view.resolve_visible_slice(VisRow(1), usize::MAX), None);

        let visible_df = view.slice_frame_in(&mut budget).unwrap();
        assert_eq!(visible_df.height(), 4);
        assert_eq!(
            visible_df.column("close").unwrap().numeric_scalar_at(3).unwrap(),
            Scalar::F64(v as f64)
        );
    }
    let _ = parse("ema:3").unwrap();
}

#[test]
fn in_place_step_rollback_restores_na_when_last_hole_collapsed_to_dense() {
    let mut budget = MemoryBudget::tracked();
    let mut live = LiveFrame::new_in_budget(close_frame(&[10.0, 12.0, 14.0, 16.0]), &mut budget)
        .unwrap();

    // Zero-lookback directive has no warmup nulls, so after appending 1 row the
    // appended trailing NA is the ONLY null (`null_count == 1`), causing an in-place
    // write to collapse Packed validity to Dense.
    for expr in ["ma:1", "close+1"] {
        let (_, changed) = live
            .with_series(expr, None, &mut budget, |e| e, |s, _| Ok(s.len()))
            .unwrap();
        assert!(changed);
    }

    live.append_rows(&close_frame(&[20.0]), &mut budget).unwrap();
    let last = live.frame().height() - 1;
    for expr in ["ma:1", "close+1"] {
        assert!(!live.frame().column(expr).unwrap().is_valid(last));
        let err: Result<((), bool), &'static str> = live.with_series(
            expr,
            None,
            &mut budget,
            |_| "service error",
            |_, _| Err("callback failed"),
        );
        assert_eq!(err, Err("callback failed"));
        assert!(
            !live.frame().column(expr).unwrap().is_valid(last),
            "{expr}: rolled-back cell must remain NA even after Packed->Dense collapse"
        );
    }

    // Subsequent succeeding refresh must fill both columns accurately.
    let outcome = live.refresh_cached(None, &mut budget).unwrap();
    assert!(outcome.changed);
    assert_eq!(live.frame().column("ma:1").unwrap().numeric_scalar_at(last).unwrap(), Scalar::F64(20.0));
    assert_eq!(live.frame().column("close+1").unwrap().numeric_scalar_at(last).unwrap(), Scalar::F64(21.0));
}
