//! RAII memory-reservation, streaming-budget, and index-bounds tests for
//! `FormingBar` and `Cumulator`.

#[path = "support/forming_bar.rs"]
mod forming_bar;

use forming_bar::{capture_batch, restore_raw_period};

use volas_core::materialization::{buffer_bytes, utf8_buffer_bytes};
use volas_core::{Column, DataFrame, Index, IndexKind, MemoryBudget, Tz, VolasError};
use volas_time::{CombineOp, AggSpec, Cumulator, FoldOutcome, FormingBar, TimeFrame};

const SEC: i64 = 1_000_000_000;
const MIN: i64 = 60 * SEC;

fn i64_bars(ts: &[i64], vals: &[i64]) -> DataFrame {
    DataFrame::new(
        vec!["volume".into()],
        vec![Column::i64(vals.to_vec())],
        Some(Index::new(None, IndexKind::Datetime(ts.to_vec().into(), Tz::Utc)).unwrap()),
    )
    .unwrap()
}

fn str_bars(ts: &[i64], vals: Vec<String>) -> DataFrame {
    DataFrame::new(
        vec!["label".into()],
        vec![Column::str(vals)],
        Some(Index::new(None, IndexKind::Datetime(ts.to_vec().into(), Tz::Utc)).unwrap()),
    )
    .unwrap()
}

fn ohlcv_bars(ts: &[i64]) -> DataFrame {
    let n = ts.len();
    let vals = |base: f64| (0..n).map(|i| base + i as f64).collect::<Vec<f64>>();
    DataFrame::new(
        vec![
            "open".into(),
            "high".into(),
            "low".into(),
            "close".into(),
            "volume".into(),
        ],
        vec![
            Column::f64(vals(10.0)),
            Column::f64(vals(15.0)),
            Column::f64(vals(5.0)),
            Column::f64(vals(12.0)),
            Column::f64(vals(100.0)),
        ],
        Some(Index::new(None, IndexKind::Datetime(ts.to_vec().into(), Tz::Utc)).unwrap()),
    )
    .unwrap()
}

#[test]
fn forming_bar_canceling_i64_sum_succeeds_across_all_paths() {
    let spec = AggSpec::new(CombineOp::Sum, []);
    let canceling = i64_bars(&[0, MIN, 2 * MIN], &[i64::MAX, 1, -1]);
    let mut budget = MemoryBudget::host_default();

    let mut fb =
        FormingBar::from_bars(canceling.clone(), TimeFrame::Min5, spec.clone(), &mut budget)
            .expect("from_bars must not overflow on canceling i64 sum");
    assert_eq!(fb.bars().unwrap().height(), 3);

    let refolded = fb
        .refold(&mut budget)
        .expect("refold must not overflow on canceling i64 sum");
    assert_eq!(refolded.column("volume").unwrap().as_i64().unwrap(), &[i64::MAX]);

    let resend = i64_bars(&[2 * MIN], &[-2]);
    let FoldOutcome::Updated {
        row,
        replaced_last_fine,
    } = fb
        .fold_bar(&resend, 0, &mut budget)
        .expect("resend after canceling sum must succeed")
    else {
        panic!("expected same-period resend update");
    };
    assert!(replaced_last_fine);
    assert_eq!(row.column("volume").unwrap().as_i64().unwrap(), &[i64::MAX - 1]);

    let (frame, forming) = Cumulator::from_frame(&canceling, TimeFrame::Min5, spec.clone())
        .expect("from_frame must accept canceling i64 sum")
        .into_parts(&mut budget)
        .expect("into_parts must succeed on canceling i64 sum");
    assert_eq!(frame.column("volume").unwrap().as_i64().unwrap(), &[i64::MAX]);
    let mut forming = forming.expect("open forming bar must be returned");

    let FoldOutcome::Updated {
        row,
        replaced_last_fine,
    } = forming
        .fold_bar(&i64_bars(&[3 * MIN], &[0]), 0, &mut budget)
        .expect("fold_bar after into_parts must succeed")
    else {
        panic!("expected same-period update");
    };
    assert!(!replaced_last_fine);
    assert_eq!(row.column("volume").unwrap().as_i64().unwrap(), &[i64::MAX]);

    let FoldOutcome::RolledOver { new_row, .. } = forming
        .fold_bar(&i64_bars(&[5 * MIN], &[42]), 0, &mut budget)
        .expect("rollover after canceling sum must succeed")
    else {
        panic!("expected rollover");
    };
    assert_eq!(new_row.column("volume").unwrap().as_i64().unwrap(), &[42]);

    let mut unseeded = FormingBar::from_bars(
        i64_bars(&[0], &[0]), TimeFrame::Min5, spec.clone(), &mut budget,
    ).unwrap();
    unseeded.follow(None, None, None, &mut budget).unwrap();
    assert!(unseeded.raw_bars_or_seed().is_none());
    let (rows, replaces) = capture_batch(&mut unseeded, &canceling, &Tz::Utc, None, &mut budget)
        .expect("Unseeded::fold_batch must not overflow on canceling same-period batch");
    assert!(!replaces);
    assert_eq!(rows.height(), 1);
    assert_eq!(rows.column("volume").unwrap().as_i64().unwrap(), &[i64::MAX]);

    let mut open = FormingBar::from_bars(
        i64_bars(&[0], &[i64::MAX]),
        TimeFrame::Min5,
        spec,
        &mut budget,
    )
    .unwrap();
    let tail = i64_bars(&[MIN, 2 * MIN], &[1, -1]);
    let (rows, replaces) = capture_batch(&mut open, &tail, &Tz::Utc, None, &mut budget)
        .expect("Open::fold_batch must not overflow on canceling same-period tail");
    assert!(replaces);
    assert_eq!(rows.height(), 1);
    assert_eq!(rows.column("volume").unwrap().as_i64().unwrap(), &[i64::MAX]);
}

#[test]
fn cumulator_streaming_methods_enforce_tight_memory_budget() {
    let spec = AggSpec::new(CombineOp::Replace, []);
    let two_periods = str_bars(&[0, MIN], vec!["a".repeat(4096), "b".repeat(4096)]);

    let mut cum = Cumulator::new(TimeFrame::Min1, spec);
    let mut tight = MemoryBudget::with_cap(Some(64));
    let err = cum
        .append(&two_periods, &mut tight)
        .expect_err("append must fail under 64B budget");
    assert!(matches!(err, volas_time::TimeError::Core(VolasError::Memory(_))), "{err:?}");
    assert_eq!(tight.committed(), 0);
    assert!(cum.forming_bar().is_none());

    let mut generous = MemoryBudget::host_default();
    cum.append(&two_periods, &mut generous).unwrap();

    let mut tight_last = MemoryBudget::with_cap(Some(0));
    let err = cum
        .last(&mut tight_last)
        .expect_err("last must fail under 0B budget");
    assert!(matches!(err, VolasError::Memory(_)), "{err:?}");
    assert_eq!(tight_last.committed(), 0);
    assert!(cum.last(&mut generous).unwrap().is_some());

    let mut tight_frame = MemoryBudget::with_cap(Some(256));
    let err = cum
        .frame(&mut tight_frame)
        .expect_err("frame must fail under 256B budget");
    assert!(matches!(err, VolasError::Memory(_)), "{err:?}");
    assert_eq!(tight_frame.committed(), 0);
    assert_eq!(cum.frame(&mut generous).unwrap().height(), 2);

    let mut tight_into = MemoryBudget::with_cap(Some(256));
    let err = cum
        .into_frame(&mut tight_into)
        .expect_err("into_frame must fail under 256B budget");
    assert!(matches!(err, VolasError::Memory(_)), "{err:?}");
    assert_eq!(tight_into.committed(), 0);
}

#[test]
fn forming_bar_refold_rolls_back_budget_on_failure() {
    let spec = AggSpec::new(CombineOp::Replace, []);
    let bars = str_bars(&[0, MIN], vec!["a".repeat(4096), "b".repeat(4096)]);
    let mut source = MemoryBudget::host_default();
    let mut fb = restore_raw_period(TimeFrame::Min5, spec, &bars, &mut source).unwrap();

    let baseline = 128_u128;
    let mut tight = MemoryBudget::with_cap(Some((baseline + 512) as u64));
    {
        let mut s = tight.scope();
        s.charge_persistent(1, baseline, "baseline").unwrap();
        s.commit();
    }
    let err = fb
        .refold(&mut tight)
        .expect_err("refold must fail under tight budget");
    assert!(matches!(err, volas_time::TimeError::Core(VolasError::Memory(_))), "{err:?}");
    assert_eq!(tight.committed(), baseline);

    let overflow_bars = i64_bars(&[0, MIN], &[i64::MAX, 1]);
    let overflow = Cumulator::from_frame_in_budget(
        &overflow_bars, TimeFrame::Min5, AggSpec::new(CombineOp::Sum, []), &mut source,
    ).unwrap();
    let mut overflow_fb = overflow.forming_bar().unwrap().try_clone(&mut source).unwrap();
    let mut generous = MemoryBudget::host_default();
    {
        let mut s = generous.scope();
        s.charge_persistent(1, baseline, "baseline").unwrap();
        s.commit();
    }
    let err = overflow_fb
        .refold(&mut generous)
        .expect_err("overflowing refold must return Overflow");
    assert!(matches!(err, volas_time::TimeError::Core(VolasError::Overflow(_))), "{err:?}");
    assert_eq!(generous.committed(), baseline);
}

#[test]
fn forming_bar_out_of_bounds_row_returns_index_error() {
    let mut budget = MemoryBudget::host_default();
    let seed = ohlcv_bars(&[0]);
    let mut fb = FormingBar::from_bars(seed.clone(), TimeFrame::Min5, AggSpec::ohlcv(), &mut budget).unwrap();

    let err_fold = fb.fold_bar(&seed, 1, &mut budget).unwrap_err();
    assert!(
        matches!(err_fold, volas_time::TimeError::Core(VolasError::Index(_))),
        "expected VolasError::Index from fold_bar OOB, got {err_fold:?}"
    );
    let err_roll = fb.rollover(&seed, 5, &mut budget).unwrap_err();
    assert!(
        matches!(err_roll, volas_time::TimeError::Core(VolasError::Index(_))),
        "expected VolasError::Index from rollover OOB, got {err_roll:?}"
    );
    assert!(budget.committed() > 0);
    drop((fb, seed));
    assert_eq!(budget.committed(), 0);
}


#[test]
fn detached_last_and_frame_hold_their_capacity_until_the_last_view() {
    let source = str_bars(&[0, MIN], vec!["early".repeat(1024), "late".repeat(1024)]);
    let mut budget = MemoryBudget::host_default();
    let cumulator = Cumulator::from_frame_in_budget(
        &source, TimeFrame::Min1, AggSpec::new(CombineOp::Replace, []), &mut budget,
    ).unwrap();
    drop(source);
    let baseline = budget.committed();
    let last = cumulator.last(&mut budget).unwrap().unwrap();
    let one_snapshot = budget.committed();
    assert!(one_snapshot > baseline);
    let second = cumulator.last(&mut budget).unwrap().unwrap();
    assert_eq!(budget.committed() - one_snapshot, one_snapshot - baseline);
    let full = cumulator.frame(&mut budget).unwrap();
    let last_view = last.columns()[0].clone();
    let full_view = full.columns()[0].clone();
    drop((last, second, full, cumulator));
    assert!(
        budget.committed() >= utf8_buffer_bytes(1, 4096) + utf8_buffer_bytes(2, 5120 + 4096)
    );
    assert_eq!(last_view.str_at(0).unwrap().len(), 4096);
    assert_eq!(full_view.str_at(0).unwrap().len(), 5120);
    drop((last_view, full_view));
    assert_eq!(budget.committed(), 0);
}

#[test]
fn returned_forming_row_keeps_storage_after_its_period_rolls_over() {
    let mut budget = MemoryBudget::host_default();
    let mut forming = FormingBar::from_bars(
        str_bars(&[0], vec!["old".into()]), TimeFrame::Min1,
        AggSpec::new(CombineOp::Replace, []), &mut budget,
    ).unwrap();
    let FoldOutcome::Updated { row, .. } = forming.fold_bar(
        &str_bars(&[1], vec!["held".repeat(1024)]), 0, &mut budget,
    ).unwrap() else {
        panic!("same-period append must return the forming row");
    };
    let view = row.columns()[0].clone();
    drop(row);
    let rolled = forming.rollover(&str_bars(&[MIN], vec!["new".into()]), 0, &mut budget).unwrap();
    assert_eq!(rolled.columns()[0].str_at(0), Some("new"));
    drop((rolled, forming));
    assert!(budget.committed() >= utf8_buffer_bytes(1, 4096));
    assert_eq!(view.str_at(0).unwrap().len(), 4096);
    drop(view);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn a_snapshot_refusal_with_a_second_holder_can_be_retried() {
    let mut budget = MemoryBudget::with_cap(Some(256 * 1024));
    let source = str_bars(&[0, MIN], vec!["one".repeat(1024), "two".repeat(1024)]);
    let sibling = FormingBar::from_bars(
        str_bars(&[0], vec!["sibling".repeat(1024)]), TimeFrame::Min1,
        AggSpec::new(CombineOp::Keep, []), &mut budget,
    ).unwrap();
    let cumulator = Cumulator::from_frame_in_budget(
        &source, TimeFrame::Min1, AggSpec::new(CombineOp::Replace, []), &mut budget,
    ).unwrap();
    drop(source);
    let limit = budget.limit();
    let remaining = budget.remaining();
    let filler = budget.workspace("held allocation").reserve(1, remaining).unwrap();
    assert!(matches!(cumulator.frame(&mut budget), Err(VolasError::Memory(_))));
    assert_eq!(budget.committed(), limit);
    assert_eq!(sibling.bars().unwrap().columns()[0].str_at(0).unwrap().len(), 7168);
    drop(filler);
    let frame = cumulator.frame(&mut budget).unwrap();
    assert_eq!(frame.height(), 2);
    drop((frame, cumulator, sibling));
    assert_eq!(budget.committed(), 0);
}

#[test]
fn foreign_budget_refusal_preserves_source_and_retry_uses_the_serving_budget() {
    let mut source = MemoryBudget::host_default();
    let mut forming = FormingBar::from_bars(
        str_bars(&[0], vec!["old".repeat(4096)]), TimeFrame::Min5,
        AggSpec::new(CombineOp::Keep, []), &mut source,
    ).unwrap();
    let old_view = forming.bars().unwrap().columns()[0].clone();
    let source_bytes = source.committed();
    let fine = str_bars(&[1], vec![String::new()]);
    let mut foreign = MemoryBudget::with_cap(Some(4096));
    assert!(matches!(forming.fold_bar(&fine, 0, &mut foreign), Err(volas_time::TimeError::Core(VolasError::Memory(_)))));
    assert_eq!(foreign.committed(), 0);
    assert_eq!(source.committed(), source_bytes);
    assert_eq!(forming.last_ts(), Some(0));
    assert_eq!(old_view.str_at(0).unwrap().len(), 12_288);

    let mut foreign = MemoryBudget::host_default();
    let row = forming.rollover(&str_bars(&[5 * MIN], vec!["next".into()]), 0, &mut foreign).unwrap();
    assert_eq!(row.columns()[0].str_at(0), Some("next"));
    assert!(source.committed() >= utf8_buffer_bytes(1, 12_288));
    assert!(foreign.committed() > 0);
    drop((forming, old_view, row));
    assert_eq!(source.committed(), 0);
    assert_eq!(foreign.committed(), 0);
}

#[test]
fn cumulator_snapshot_enforces_exact_buffer_layout_lower_bound() {
    let payload_a = "a".repeat(2048);
    let payload_b = "b".repeat(2048);
    let source = str_bars(&[0, MIN], vec![payload_a, payload_b]);
    let mut build_budget = MemoryBudget::host_default();
    let cumulator = Cumulator::from_frame_in_budget(
        &source, TimeFrame::Min1, AggSpec::new(CombineOp::Replace, []), &mut build_budget,
    ).unwrap();
    drop(source);

    let min_snapshot = buffer_bytes::<i64>(2) + utf8_buffer_bytes(2, 4096);
    let mut short = MemoryBudget::with_cap(Some((min_snapshot - 1) as u64));
    assert!(matches!(cumulator.frame(&mut short), Err(VolasError::Memory(_))));
    assert_eq!(short.committed(), 0);

    let mut serve = MemoryBudget::host_default();
    let frame = cumulator.frame(&mut serve).unwrap();
    assert_eq!(frame.height(), 2);
    let served = serve.committed();
    assert!(served >= min_snapshot);
    drop(frame);
    // `Cumulator::frame` admits `cumulator`'s closed and forming storage into `serve`,
    // so dropping `frame` releases the snapshot's own buffers while `cumulator` keeps
    // its admitted storage until dropped.
    assert!(serve.committed() < served);
    drop(cumulator);
    assert_eq!(serve.committed(), 0);
    assert_eq!(build_budget.committed(), 0);
}
