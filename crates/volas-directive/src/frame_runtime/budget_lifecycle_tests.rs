use super::*;
use crate::live::{CachePublication, LiveFrame};
use volas_core::{Column, DataFrame, MemoryBudget, VolasError};
use volas_compute::IndicatorOptions;

fn f64_frame(rows: usize, offset: usize) -> DataFrame {
    DataFrame::new(
        vec!["close".into()],
        vec![Column::f64((offset..offset + rows).map(|i| 10.0 + (i % 19) as f64).collect())],
        None,
    )
    .unwrap()
}

fn i64_frame(rows: usize, offset: usize) -> DataFrame {
    DataFrame::new(
        vec!["close".into()],
        vec![Column::i64((offset..offset + rows).map(|i| 10 + (i % 19) as i64).collect())],
        None,
    )
    .unwrap()
}

fn multi_col_f64_frame(rows: usize) -> DataFrame {
    DataFrame::new(
        vec!["close".into(), "x1".into(), "x2".into(), "x3".into()],
        vec![
            Column::f64((0..rows).map(|i| 10.0 + (i % 19) as f64).collect()),
            Column::f64(vec![1.0; rows]),
            Column::f64(vec![2.0; rows]),
            Column::f64(vec![3.0; rows]),
        ],
        None,
    )
    .unwrap()
}

fn install_unanchored_ema(data: &mut LiveFrame, name: &str) {
    let options = IndicatorOptions::default();
    let node = crate::bind_frame(&crate::parse("ema:5").unwrap(), &|c| data.frame().has_column(c)).unwrap();
    let prepared = PreparedCache::prepare_in(data, &node, name, 0, options, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let ws = MemoryBudget::host_default().workspace("test");
    let binding = crate::exec_resume::history::source_binding(
        crate::operands::Frame::live(data, &ws).with_proof(data).with_options(options),
        &node,
        0,
        data.height(),
    )
    .unwrap();
    let reach = crate::lookback::reach(&node);
    let col = crate::exec::execute(data.frame(), &node, options).unwrap();
    let binding_key = std::sync::Arc::clone(&prepared.binding_key);
    data.publish_computed_in(
        name,
        CachePublication::Install {
            values: col,
            directive: node,
            reach,
            states: [None, None],
            anchors: Vec::new(),
            options,
            binding_key,
            source_binding: Some(binding),
        },
        &mut MemoryBudget::host_default(),
    )
    .unwrap();
}

#[test]
fn append_rows_in_does_not_leak_transient_lossless_cast_bytes() {
    let base = f64_frame(16, 0);
    let batch_f64 = f64_frame(500, 16);
    let batch_i64 = i64_frame(500, 16);

    let mut live_f64 = LiveFrame::new(base.clone()).unwrap();
    let mut budget_f64 = MemoryBudget::with_cap(Some(4 * 1024 * 1024));
    live_f64.append_rows(&batch_f64, &mut budget_f64).unwrap();

    let mut live_i64 = LiveFrame::new(base).unwrap();
    let mut budget_i64 = MemoryBudget::with_cap(Some(4 * 1024 * 1024));
    live_i64.append_rows(&batch_i64, &mut budget_i64).unwrap();

    assert_eq!(
        budget_i64.committed(),
        budget_f64.committed(),
        "transient lossless-cast rows must not stay permanently committed to caller budget",
    );
}

fn indexed_f64_frame(start: i64, rows: usize) -> DataFrame {
    let idx = volas_core::Index::new(
        None,
        volas_core::IndexKind::Int64((start..start + rows as i64).collect::<Vec<_>>().into()),
    )
    .unwrap();
    DataFrame::new(
        vec!["close".into()],
        vec![Column::f64((0..rows).map(|i| 10.0 + (i % 19) as f64).collect())],
        Some(idx),
    )
    .unwrap()
}

fn indexed_i64_frame(start: i64, rows: usize) -> DataFrame {
    let idx = volas_core::Index::new(
        None,
        volas_core::IndexKind::Int64((start..start + rows as i64).collect::<Vec<_>>().into()),
    )
    .unwrap();
    DataFrame::new(
        vec!["close".into()],
        vec![Column::i64((0..rows).map(|i| 10 + (i % 19) as i64).collect())],
        Some(idx),
    )
    .unwrap()
}

#[test]
fn append_folded_in_does_not_leak_transient_slices_or_casts() {
    let base = indexed_f64_frame(0, 16);
    let batch_f64 = indexed_f64_frame(15, 500);
    let batch_i64 = indexed_i64_frame(15, 500);

    // Baseline: plain append replacing row 15 and appending 499 rows (identical net mutation).
    let mut baseline_live = LiveFrame::new(base.clone()).unwrap();
    let mut baseline_budget = MemoryBudget::with_cap(Some(4 * 1024 * 1024));
    baseline_live
        .append_rows(&batch_f64, &mut baseline_budget)
        .unwrap();

    let mut folded_f64 = LiveFrame::new(base.clone()).unwrap();
    let mut budget_f64 = MemoryBudget::with_cap(Some(4 * 1024 * 1024));
    folded_f64
        .append_folded(&batch_f64, true, &mut budget_f64)
        .unwrap();
    assert_eq!(
        budget_f64.committed(),
        baseline_budget.committed(),
        "folded same-dtype append must not permanently commit transient first_row/tail_slice bytes",
    );

    let mut folded_i64 = LiveFrame::new(base).unwrap();
    let mut budget_i64 = MemoryBudget::with_cap(Some(4 * 1024 * 1024));
    folded_i64
        .append_folded(&batch_i64, true, &mut budget_i64)
        .unwrap();
    assert_eq!(
        budget_i64.committed(),
        baseline_budget.committed(),
        "folded cross-dtype append must not permanently commit transient slice/cast bytes",
    );
}

#[test]
fn slice_rows_in_budget_does_not_mutate_source_anchors_on_failure() {
    let mut data = LiveFrame::new(multi_col_f64_frame(1200)).unwrap();
    install_unanchored_ema(&mut data, "ema5");
    assert!(data.computed_anchors_ref("ema5").unwrap().nearest(599).is_none());

    let mut lo = 0_u64;
    let mut hi = 4 * 1024 * 1024_u64;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let probe = data.try_clone(&mut MemoryBudget::host_default()).unwrap();
        let mut b = MemoryBudget::with_cap(Some(mid));
        if probe.slice_rows(600, 1200, &mut b).is_ok() {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    assert!(lo > 0);
    let mut tight = MemoryBudget::with_cap(Some(lo - 1));
    let Err(err) = data.slice_rows(600, 1200, &mut tight) else {
        panic!("tight budget must refuse slice_rows_in_budget");
    };
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err:?}");
    assert_eq!(tight.committed(), 0, "refused slice_rows_in_budget must roll back budget");
    assert!(
        data.computed_anchors_ref("ema5").unwrap().nearest(599).is_none(),
        "refused slice_rows_in_budget must not leave uncharged anchors in source frame",
    );
}

#[test]
fn compact_to_is_atomic_when_retention_replay_produces_anchors() {
    let mut data = LiveFrame::new(multi_col_f64_frame(1200)).unwrap();
    install_unanchored_ema(&mut data, "ema5");
    assert!(data.computed_anchors_ref("ema5").unwrap().nearest(599).is_none());

    let mut lo = 0_u64;
    let mut hi = 4 * 1024 * 1024_u64;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let mut probe = data.try_clone(&mut MemoryBudget::host_default()).unwrap();
        let mut b = MemoryBudget::with_cap(Some(mid));
        if probe.compact_to(600, &mut b).is_ok() {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    assert!(lo > 0);
    let _pin = data.try_clone(&mut MemoryBudget::host_default()).unwrap();
    let mut tight = MemoryBudget::with_cap(Some(lo - 1));
    let err = data
        .compact_to(600, &mut tight)
        .expect_err("tight budget must refuse compact_to");
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err:?}");
    assert_eq!(tight.committed(), 0, "refused compact_to must roll back budget completely");
    assert!(
        data.computed_anchors_ref("ema5").unwrap().nearest(599).is_none(),
        "refused compact_to must leave self.anchors completely unchanged",
    );
}

#[test]
fn compact_to_does_not_leak_discarded_execute_probe_budget() {
    let options = IndicatorOptions::default();
    let full = LiveFrame::new(f64_frame(200, 0)).unwrap();
    let node = crate::bind_frame(&crate::parse("ema:5").unwrap(), &|c| full.frame().has_column(c)).unwrap();
    let mut full = full;
    PreparedCache::prepare_in(&full, &node, "ema5", 0, options, &mut volas_core::MemoryBudget::host_default())
        .unwrap()
        .publish_in(&mut full, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    // Slice at start=50, then strip checkpoint/anchors by re-installing with origin=50, since=0.
    let mut sliced = full
        .slice_rows(50, 200, &mut MemoryBudget::host_default())
        .unwrap();
    let mut cont = sliced.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    cont.computed[0].checkpoint = None;
    cont.lead.clear();
    cont.lead_rows = 0;
    let base = LiveFrame::new(sliced.frame().clone()).unwrap();
    let bound = node.clone();
    let reach = crate::lookback::reach(&bound);
    sliced = base
        .with_continuation(cont, |_| Ok((bound.clone(), reach)), |_, _| true, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default())
        .unwrap();

    // Baseline: same frame but with history_lost already recorded, so compact_to skips execute_in.
    let mut with_lost = sliced.try_clone(&mut MemoryBudget::host_default()).unwrap();
    crate::live::active_boundary_fixtures::transition(&mut with_lost, "ema5", Some(VolasError::Overflow("lost".into())), &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    let _pin_lost = with_lost.try_clone(&mut MemoryBudget::host_default()).unwrap();
    let mut lost_budget = MemoryBudget::with_cap(Some(4 * 1024 * 1024));
    with_lost.compact_to(100, &mut lost_budget).unwrap();

    let _pin = sliced.try_clone(&mut MemoryBudget::host_default()).unwrap();
    let mut budget = MemoryBudget::with_cap(Some(4 * 1024 * 1024));
    sliced.compact_to(100, &mut budget).unwrap();

    assert_eq!(
        budget.committed(),
        lost_budget.committed(),
        "compact_to must not leak discarded execute_in probe bytes",
    );
}

#[test]
fn append_rows_in_with_compaction_and_state_share_does_not_double_charge() {
    let options = IndicatorOptions::default();
    let make_live = || {
        let base = indexed_f64_frame(0, 64);
        let mut live = LiveFrame::new(base).unwrap();
        let node =
            crate::bind_frame(&crate::parse("ema:5").unwrap(), &|c| live.frame().has_column(c))
                .unwrap();
        PreparedCache::prepare_in(&live, &node, "ema5", 0, options, &mut volas_core::MemoryBudget::host_default())
            .unwrap()
            .publish_in(&mut live, &mut volas_core::MemoryBudget::host_default())
            .unwrap();
        live.set_window(crate::live::WindowState::new(32, 0).unwrap());
        live
    };
    let mut live_f64 = make_live();
    let mut live_i64 = make_live();

    // Label 0 lies in the hidden margin (0..32) of the 64-row window (capacity 32),
    // forcing plan.compact_from() > 0 inside append_rows_in so candidate.compact_to
    // runs and allocates a StateShare checkpoint under the same scope.
    let batch_f64 = indexed_f64_frame(0, 10);
    let batch_i64 = indexed_i64_frame(0, 10);

    let mut budget_f64 = MemoryBudget::with_cap(Some(4 * 1024 * 1024));
    live_f64.append_rows(&batch_f64, &mut budget_f64).unwrap();

    let mut budget_i64 = MemoryBudget::with_cap(Some(4 * 1024 * 1024));
    live_i64.append_rows(&batch_i64, &mut budget_i64).unwrap();

    assert_eq!(live_f64.origin(), 32, "expected compact > 0 inside append_rows_in");
    assert_eq!(live_i64.origin(), 32, "expected compact > 0 inside append_rows_in");
    assert_eq!(
        budget_i64.committed(),
        budget_f64.committed(),
        "compacting cross-dtype append must not leak transient cast or double-charge StateShare",
    );
}

#[test]
fn cache_pass_in_budget_rolls_back_on_execution_error() {
    let df = DataFrame::new(
        vec!["close".into()],
        vec![Column::i64(vec![(1_i64 << 53) + 1; 64])],
        None,
    )
    .unwrap();
    let live = LiveFrame::new(df).unwrap();
    let node = crate::bind_frame(&crate::parse("ma:3").unwrap(), &|c| live.frame().has_column(c)).unwrap();
    let mut budget = MemoryBudget::with_cap(Some(4 * 1024 * 1024));
    let err = PreparedCache::prepare_in(&live, &node, "ma3", 0, IndicatorOptions::default(), &mut budget)
        .err()
        .expect("inexact i64 must fail precision check");
    assert!(matches!(err, VolasError::PrecisionLoss(_)), "expected PrecisionLoss, got {err:?}");
    assert_eq!(
        budget.committed(),
        0,
        "failed cache_pass_in_budget must roll back admitted output budget",
    );
}

#[test]
fn retained_cache_in_does_not_leak_transient_slice_or_values() {
    let mut vals = vec![(1_i64 << 53) + 1; 10];
    vals.extend((0..500).map(|i| 10 + i));
    let df = DataFrame::new(vec!["close".into()], vec![Column::i64(vals)], None).unwrap();
    let live = LiveFrame::new(df).unwrap();
    let node = crate::bind_frame(&crate::parse("close + 1.0").unwrap(), &|c| live.frame().has_column(c)).unwrap();
    let mut budget = MemoryBudget::with_cap(Some(4 * 1024 * 1024));
    let prepared = PreparedCache::prepare_in(&live, &node, "plus1", 10, IndicatorOptions::default(), &mut budget)
        .expect("retained window cache should succeed");
    let (_, col) = prepared.into_values();
    assert_eq!(
        budget.committed(),
        col.allocated_bytes(),
        "retained_cache_in must commit only final prepended column bytes, not transient slice + pre-prepend values",
    );
}

#[test]
fn install_computed_live_rolls_back_prepare_budget_on_publish_failure() {
    let ast = (*crate::parse("ema:5").unwrap()).clone();
    let df_with_conflict = DataFrame::new(
        vec!["close".into(), "target".into()],
        vec![
            Column::f64((0..64).map(|i| 10.0 + i as f64).collect()),
            Column::f64(vec![0.0; 64]),
        ],
        None,
    )
    .unwrap();
    let mut conflicting = LiveFrame::new(df_with_conflict).unwrap();
    let mut budget = MemoryBudget::with_cap(Some(4 * 1024 * 1024));
    let err = conflicting
        .install_computed("target", ast, IndicatorOptions::default(), &mut budget)
        .expect_err("installing over conflicting data column must fail");
    assert!(matches!(err, VolasError::Value(_)), "expected Value error, got {err:?}");
    assert_eq!(
        budget.committed(),
        0,
        "failed install_computed must roll back PreparedCache::prepare_in budget",
    );
}

#[test]
fn compact_to_counts_staged_checkpoints_across_multiple_recursive_columns() {
    // Compare two frames with identical schema and row count, compacting to a small tail (16 of 4096
    // rows) so the retention replay peak dominates the final frame-slice peak.
    // In `both_unanchored`, both recursive columns must replay; in `one_unanchored`, the first
    // already holds a valid checkpoint so only the second replays.
    let mut one_unanchored = LiveFrame::new(f64_frame(4096, 0)).unwrap();
    let options = IndicatorOptions::default();
    let node = crate::bind_frame(&crate::parse("ema:5").unwrap(), &|c| one_unanchored.frame().has_column(c)).unwrap();
    PreparedCache::prepare_in(&one_unanchored, &node, "ema5", 0, options, &mut volas_core::MemoryBudget::host_default())
        .unwrap()
        .publish_in(&mut one_unanchored, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    install_unanchored_ema(&mut one_unanchored, "ema5_b");

    let mut both_unanchored = LiveFrame::new(f64_frame(4096, 0)).unwrap();
    install_unanchored_ema(&mut both_unanchored, "ema5");
    install_unanchored_ema(&mut both_unanchored, "ema5_b");

    let keep = 16;
    let head = 4096 - keep;
    let starting_resident = one_unanchored.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap().max(both_unanchored.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
    let min_cap = |frame: &LiveFrame| -> u64 {
        let mut lo = 0_u64;
        let mut hi = 4 * 1024 * 1024_u64;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let mut probe = frame.try_clone(&mut MemoryBudget::host_default()).unwrap();
            let mut b = MemoryBudget::with_cap(Some(mid));
            // The preseeded fixture holds its original anchors and endpoint
            // storage during replay. Match that starting footprint in both probes.
            let extra = starting_resident.saturating_sub(probe.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
            let baseline = volas_core::materialization::MemoryReservation::try_reserve(&mut b, 1, extra, "comparison source");
            if baseline.is_ok() && probe.compact_to(keep, &mut b).is_ok() {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        lo
    };

    let mut stage_budget = MemoryBudget::host_default();
    let (cp, anchors) = crate::replay::stage_checkpoint_for_retention_in(
        &both_unanchored,
        "ema5",
        head,
        head,
        &mut stage_budget,
    )
    .unwrap()
    .expect("unanchored ema must stage a retention checkpoint");
    let kept_anchors: Vec<_> = anchors
        .into_iter()
        .filter(|point| point.at >= head && point.at < head + keep)
        .collect();
    let staged_one = crate::exec_resume::history::checkpoint_bytes(&cp)
        + kept_anchors.iter().map(crate::exec_resume::history::checkpoint_bytes).sum::<u128>();
    assert!(staged_one > 0, "staged checkpoint + anchors must be non-empty");

    let cap_one = min_cap(&one_unanchored);
    let cap_both = min_cap(&both_unanchored);
    assert!(
        u128::from(cap_both) >= u128::from(cap_one) + staged_one,
        "two-column compact_to peak ({cap_both}) must include first column's staged checkpoint/anchors ({staged_one}) above single-replay peak ({cap_one})",
    );
}

#[test]
fn execute_in_downstream_failure_rolls_back_admitted_output_budget() {
    let df = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(vec![1.0, 2.0, f64::NAN, 4.0, 5.0, 6.0, 7.0, 8.0])],
        None,
    )
    .unwrap();
    let node = crate::parse("ema:3 + close").unwrap();
    let options = IndicatorOptions {
        nan_policy: volas_core::NanPolicy::Raise,
        ..IndicatorOptions::default()
    };
    let mut budget = MemoryBudget::with_cap(Some(1024 * 1024));
    let err = crate::exec::execute_in(&df, &node, options, &mut budget).unwrap_err();
    assert!(matches!(err, VolasError::Value(_)), "expected NaN raise error, got {err:?}");
    assert_eq!(
        budget.committed(),
        0,
        "failed execute_in must roll back admitted persistent output bytes",
    );
}

#[test]
fn slice_rows_in_budget_counts_staged_checkpoints_across_multiple_recursive_columns() {
    // Build fresh frames so each probe begins with an independent source reservation.
    let rows = 4096;
    let keep = 16;
    let head = rows - keep;
    let options = IndicatorOptions::default();

    let make_one_unanchored = || {
        let mut frame = LiveFrame::new(f64_frame(rows, 0)).unwrap();
        let node = crate::bind_frame(&crate::parse("ema:5").unwrap(), &|c| frame.frame().has_column(c)).unwrap();
        PreparedCache::prepare_in(&frame, &node, "ema5", 0, options, &mut volas_core::MemoryBudget::host_default())
            .unwrap()
            .publish_in(&mut frame, &mut volas_core::MemoryBudget::host_default())
            .unwrap();
        install_unanchored_ema(&mut frame, "ema5_b");
        frame
    };
    let make_both_unanchored = || {
        let mut frame = LiveFrame::new(f64_frame(rows, 0)).unwrap();
        install_unanchored_ema(&mut frame, "ema5");
        install_unanchored_ema(&mut frame, "ema5_b");
        frame
    };

    let starting_resident = make_one_unanchored().retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap().max(make_both_unanchored().retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
    let min_cap = |make_frame: &dyn Fn() -> LiveFrame| -> u64 {
        let mut lo = 0_u64;
        let mut hi = 4 * 1024 * 1024_u64;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let frame = make_frame();
            let mut b = MemoryBudget::with_cap(Some(mid));
            // A foreign-ledger slice admits its source. Compare the two
            // replay peaks with the same initial resident allowance.
            let extra = starting_resident.saturating_sub(frame.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
            let baseline = volas_core::materialization::MemoryReservation::try_reserve(&mut b, 1, extra, "comparison source");
            if baseline.is_ok() && frame.slice_rows(head, rows, &mut b).is_ok() {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        lo
    };

    let sample = make_both_unanchored();
    let mut stage_budget = MemoryBudget::host_default();
    let (cp, anchors) = crate::replay::stage_checkpoint_for_retention_in(
        &sample,
        "ema5",
        head - 1,
        head,
        &mut stage_budget,
    )
    .unwrap()
    .expect("unanchored ema must stage a retention checkpoint");
    let staged_one = crate::exec_resume::history::checkpoint_bytes(&cp)
        + anchors.iter().filter(|point| point.at >= head && point.at < rows - 1)
            .map(crate::exec_resume::history::checkpoint_bytes).sum::<u128>();
    assert!(staged_one > 0, "staged checkpoint + anchors must be non-empty");

    let cap_one = min_cap(&make_one_unanchored);
    let cap_both = min_cap(&make_both_unanchored);
    assert!(
        u128::from(cap_both) >= u128::from(cap_one) + staged_one,
        "two-column slice_rows_in_budget peak ({cap_both}) must include first column's staged checkpoint/anchors ({staged_one}) above single-replay peak ({cap_one})",
    );
}

#[test]
fn compact_to_counts_live_checkpoints_during_final_slice_admission() {
    // Keep 4000 of 4096 rows so the final frame-slice `mat.admit` peak dominates
    // the 96-row retention replay peak. Compare identical unanchored frames where
    // `pre_checkpointed` already holds the retention checkpoints (0 new staged)
    // while `unanchored` must stage both checkpoints and keep them live through `mat.admit`.
    let rows = 4096;
    let keep = 4000;
    let head = rows - keep;

    let mut unanchored = LiveFrame::new(f64_frame(rows, 0)).unwrap();
    install_unanchored_ema(&mut unanchored, "ema5");
    install_unanchored_ema(&mut unanchored, "ema5_b");

    let mut stage_budget = MemoryBudget::host_default();
    let (cp1, _) = crate::replay::stage_checkpoint_for_retention_in(
        &unanchored,
        "ema5",
        head - 1,
        head,
        &mut stage_budget,
    )
    .unwrap()
    .expect("unanchored ema must stage a retention checkpoint");
    let (cp2, _) = crate::replay::stage_checkpoint_for_retention_in(
        &unanchored,
        "ema5_b",
        head - 1,
        head,
        &mut stage_budget,
    )
    .unwrap()
    .expect("unanchored ema5_b must stage a retention checkpoint");
    let staged_two = crate::exec_resume::history::checkpoint_bytes(&cp1)
        + crate::exec_resume::history::checkpoint_bytes(&cp2);
    assert!(staged_two > 0);

    let mut pre_checkpointed = unanchored.try_clone(&mut MemoryBudget::host_default()).unwrap();
    {
        let boundary = cp1;
        crate::live::active_boundary_fixtures::seed(&mut pre_checkpointed, "ema5", boundary, &mut volas_core::MemoryBudget::host_default())
    }.unwrap();
    {
        let boundary = cp2;
        crate::live::active_boundary_fixtures::seed(&mut pre_checkpointed, "ema5_b", boundary, &mut volas_core::MemoryBudget::host_default())
    }.unwrap();

    let min_headroom = |frame: &LiveFrame| -> u64 {
        let base = u64::try_from(frame.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap()).unwrap();
        let mut lo = 0_u64;
        let mut hi = 4 * 1024 * 1024_u64;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let mut b = MemoryBudget::with_cap(Some(base.saturating_add(mid)));
            if let Ok(mut probe) = frame.try_clone(&mut b) {
                if probe.compact_to(keep, &mut b).is_ok() {
                    hi = mid;
                    continue;
                }
            }
            lo = mid + 1;
        }
        lo
    };

    let headroom_pre = min_headroom(&pre_checkpointed);
    let headroom_unanchored = min_headroom(&unanchored);
    assert!(
        u128::from(headroom_unanchored) >= u128::from(headroom_pre) + staged_two,
        "compact_to final slice admission headroom ({headroom_unanchored}) must include live staged checkpoints ({staged_two}) above pre-checkpointed baseline ({headroom_pre})",
    );
}
