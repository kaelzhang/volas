//! RAII memory-reservation, streaming-budget, and index-bounds tests for
//! `FormingBar` and `Cumulator`.

use volas_core::{Column, DataFrame, Index, IndexKind, MemoryBudget, SliceMode, Tz, VolasError};
use volas_time::{Agg, AggSpec, Cumulator, FoldOutcome, FormingBar, TimeFrame};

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
    let spec = AggSpec::new(Agg::Sum, []);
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

    let mut unseeded =
        FormingBar::from_cumulated(TimeFrame::Min5, spec.clone(), None, None).unwrap();
    let (rows, replaces) = unseeded
        .fold_batch(&canceling, &Tz::Utc, None, &mut budget)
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
    let (rows, replaces) = open
        .fold_batch(&tail, &Tz::Utc, None, &mut budget)
        .expect("Open::fold_batch must not overflow on canceling same-period tail");
    assert!(replaces);
    assert_eq!(rows.height(), 1);
    assert_eq!(rows.column("volume").unwrap().as_i64().unwrap(), &[i64::MAX]);
}

#[test]
fn cumulator_streaming_methods_enforce_tight_memory_budget() {
    let spec = AggSpec::new(Agg::Last, []);
    let two_periods = str_bars(&[0, MIN], vec!["a".repeat(4096), "b".repeat(4096)]);

    let mut cum = Cumulator::new(TimeFrame::Min1, spec);
    let mut tight = MemoryBudget::with_cap(Some(64));
    let err = cum
        .append(&two_periods, &mut tight)
        .expect_err("append must fail under 64B budget");
    assert!(matches!(err, VolasError::Memory(_)), "{err:?}");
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
    let spec = AggSpec::new(Agg::Last, []);
    let bars = str_bars(&[0, MIN], vec!["a".repeat(4096), "b".repeat(4096)]);
    let mut fb = FormingBar::from_cumulated(TimeFrame::Min5, spec, Some(bars), None).unwrap();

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
    assert!(matches!(err, VolasError::Memory(_)), "{err:?}");
    assert_eq!(tight.committed(), baseline);

    let overflow_bars = i64_bars(&[0, MIN], &[i64::MAX, 1]);
    let mut overflow_fb = FormingBar::from_cumulated(
        TimeFrame::Min5,
        AggSpec::new(Agg::Sum, []),
        Some(overflow_bars),
        None,
    )
    .unwrap();
    let mut generous = MemoryBudget::host_default();
    {
        let mut s = generous.scope();
        s.charge_persistent(1, baseline, "baseline").unwrap();
        s.commit();
    }
    let err = overflow_fb
        .refold(&mut generous)
        .expect_err("overflowing refold must return Overflow");
    assert!(matches!(err, VolasError::Overflow(_)), "{err:?}");
    assert_eq!(generous.committed(), baseline);
}

#[test]
fn forming_bar_out_of_bounds_row_returns_index_error() {
    let mut budget = MemoryBudget::host_default();
    let seed = ohlcv_bars(&[0]);
    let mut fb = FormingBar::from_bars(seed.clone(), TimeFrame::Min5, AggSpec::ohlcv(), &mut budget).unwrap();

    let err_fold = fb.fold_bar(&seed, 1, &mut budget).unwrap_err();
    assert!(
        matches!(err_fold, VolasError::Index(_)),
        "expected VolasError::Index from fold_bar OOB, got {err_fold:?}"
    );
    let err_roll = fb.rollover(&seed, 5, &mut budget).unwrap_err();
    assert!(
        matches!(err_roll, VolasError::Index(_)),
        "expected VolasError::Index from rollover OOB, got {err_roll:?}"
    );
    assert_eq!(budget.committed(), fb.retained_bytes());
    drop(fb);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn forming_bar_shared_budget_across_all_streaming_entries_and_drop_refund() {
    let mut budget = MemoryBudget::with_cap(Some(1 << 20));
    let spec = AggSpec::ohlcv();

    let mut fb_single = FormingBar::from_bars(ohlcv_bars(&[0]), TimeFrame::Min1, spec.clone(), &mut budget).unwrap();
    let mut fb_batch = FormingBar::from_bars(ohlcv_bars(&[0]), TimeFrame::Min1, spec.clone(), &mut budget).unwrap();
    let mut fb_into = FormingBar::from_bars(ohlcv_bars(&[0]), TimeFrame::Min1, spec.clone(), &mut budget).unwrap();

    let check_sum = |b: &MemoryBudget, a: &FormingBar, c: &FormingBar, d: &FormingBar| {
        let sum = a.reservation_bytes() + c.reservation_bytes() + d.reservation_bytes();
        assert_eq!(b.committed(), sum);
        assert_eq!(a.reservation_bytes(), a.retained_bytes());
        assert_eq!(c.reservation_bytes(), c.retained_bytes());
        assert_eq!(d.reservation_bytes(), d.retained_bytes());
    };
    check_sum(&budget, &fb_single, &fb_batch, &fb_into);

    // 500 steps across periods via fold_bar, fold_batch (3 rows/step), and fold_batch_into.
    for step in 1..=500_i64 {
        let t = step * 20 * SEC;
        fb_single.fold_bar(&ohlcv_bars(&[t]), 0, &mut budget).unwrap();
        let batch = ohlcv_bars(&[t, t + 5 * SEC, t + 10 * SEC]);
        let _ = fb_batch.fold_batch(&batch, &Tz::Utc, None, &mut budget).unwrap();
        let mut published = 0usize;
        fb_into
            .fold_batch_into(
                &mut published,
                &batch,
                &Tz::Utc,
                None,
                &mut budget,
                |_, _, _| Ok(()),
                |n, rows, _, _| {
                    *n += rows.height();
                    Ok(())
                },
                |e| e,
            )
            .unwrap();
        assert!(published > 0);
        check_sum(&budget, &fb_single, &fb_batch, &fb_into);
    }

    // projected shares budget conservatively and refunds on drop.
    let row = fb_single.refold(&mut budget).unwrap();
    let subset = row.select(&["close".into(), "volume".into()]).unwrap();
    let projected = fb_single.projected(&subset, &mut budget).unwrap();
    assert_eq!(
        budget.committed(),
        fb_single.retained_bytes() + fb_batch.retained_bytes() + fb_into.retained_bytes() + projected.retained_bytes()
    );
    drop(projected);
    check_sum(&budget, &fb_single, &fb_batch, &fb_into);

    // follow transitions: Open -> EmptySeed -> Unseeded -> Open.
    let empty_seed = subset.slice_rows(0, 0, SliceMode::ReadOnly).unwrap();
    fb_single.follow(None, None, Some(&empty_seed), &mut budget).unwrap();
    check_sum(&budget, &fb_single, &fb_batch, &fb_into);
    fb_single.follow(None, None, None, &mut budget).unwrap();
    check_sum(&budget, &fb_single, &fb_batch, &fb_into);
    let one = ohlcv_bars(&[600 * MIN]);
    fb_single.follow(Some(&one), Some(&one), None, &mut budget).unwrap();
    check_sum(&budget, &fb_single, &fb_batch, &fb_into);

    drop(fb_single);
    drop(fb_batch);
    drop(fb_into);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn cumulator_repeated_frame_and_last_polling_does_not_leak_budget() {
    let mut budget = MemoryBudget::with_cap(Some(256 * 1024));
    let mut cum = Cumulator::new(TimeFrame::Min5, AggSpec::ohlcv());

    for i in 0..100_i64 {
        cum.append(&ohlcv_bars(&[i * 30 * SEC]), &mut budget).unwrap();
        assert_eq!(budget.committed(), cum.retained_bytes());
    }
    let baseline = cum.retained_bytes();

    for _ in 0..1000 {
        let last = cum.last(&mut budget).unwrap().expect("open period");
        assert_eq!(last.height(), 1);
        drop(last);
        assert_eq!(budget.committed(), baseline);

        let frame = cum.frame(&mut budget).unwrap();
        assert!(frame.height() >= 10);
        drop(frame);
        assert_eq!(budget.committed(), baseline);
    }

    let final_frame = cum.into_frame(&mut budget).unwrap();
    assert!(final_frame.height() >= 10);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn cumulator_from_frame_into_parts_rollover_never_undercharges_sibling_object() {
    let mut budget = MemoryBudget::with_cap(Some(1 << 20));
    let sibling = FormingBar::from_bars(
        ohlcv_bars(&(0..20).map(|i| i * SEC).collect::<Vec<_>>()),
        TimeFrame::Min5,
        AggSpec::ohlcv(),
        &mut budget,
    )
    .unwrap();
    let sibling_bytes = sibling.retained_bytes();
    assert_eq!(budget.committed(), sibling_bytes);

    let fine = ohlcv_bars(&(0..50).map(|i| i * SEC).collect::<Vec<_>>());
    let cum = Cumulator::from_frame(&fine, TimeFrame::Min5, AggSpec::ohlcv()).unwrap();
    let (_frame, forming) = cum.into_parts(&mut budget).unwrap();
    let mut forming = forming.expect("open forming bar");
    assert_eq!(
        budget.committed(),
        sibling_bytes + forming.retained_bytes(),
        "into_parts must reserve the handed-off FormingBar on budget"
    );

    // Rolling over shrinks `forming` dramatically; sibling's reservation must stay intact.
    forming
        .fold_bar(&ohlcv_bars(&[10 * MIN]), 0, &mut budget)
        .unwrap();
    assert_eq!(
        budget.committed(),
        sibling_bytes + forming.retained_bytes(),
        "rollover must never under-charge sibling objects"
    );

    drop(forming);
    assert_eq!(budget.committed(), sibling_bytes);
    drop(sibling);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn owner_gate_every_budgeted_time_entry_tracks_reservations_and_refunds_to_zero() {
    let mut budget = MemoryBudget::with_cap(Some(1 << 20));
    let spec = AggSpec::ohlcv();

    // FormingBar entries: from_bars, fold_bar, rollover, refold, follow,
    // fold_batch, fold_batch_checked, fold_batch_into, projected.
    let mut fb = FormingBar::from_bars(ohlcv_bars(&[0]), TimeFrame::Min5, spec.clone(), &mut budget).unwrap();
    assert_eq!(budget.committed(), fb.reservation_bytes());

    fb.fold_bar(&ohlcv_bars(&[MIN]), 0, &mut budget).unwrap();
    assert_eq!(budget.committed(), fb.reservation_bytes());

    let _ = fb.refold(&mut budget).unwrap();
    assert_eq!(budget.committed(), fb.reservation_bytes());

    let _ = fb.rollover(&ohlcv_bars(&[5 * MIN]), 0, &mut budget).unwrap();
    assert_eq!(budget.committed(), fb.reservation_bytes());

    let _ = fb.fold_batch(&ohlcv_bars(&[6 * MIN, 10 * MIN]), &Tz::Utc, None, &mut budget).unwrap();
    assert_eq!(budget.committed(), fb.reservation_bytes());

    let _ = fb
        .fold_batch_checked(&ohlcv_bars(&[11 * MIN, 15 * MIN]), &Tz::Utc, None, &mut budget, |_, _| Ok(()))
        .unwrap();
    assert_eq!(budget.committed(), fb.reservation_bytes());

    let mut count = 0usize;
    fb.fold_batch_into(
        &mut count,
        &ohlcv_bars(&[16 * MIN, 20 * MIN]),
        &Tz::Utc,
        None,
        &mut budget,
        |_, _, _| Ok(()),
        |n, rows, _, _| {
            *n += rows.height();
            Ok(())
        },
        |e| e,
    )
    .unwrap();
    assert_eq!(budget.committed(), fb.reservation_bytes());

    let row = fb.refold(&mut budget).unwrap();
    let proj = fb.projected(&row.select(&["close".into()]).unwrap(), &mut budget).unwrap();
    assert_eq!(budget.committed(), fb.reservation_bytes() + proj.reservation_bytes());
    drop(proj);
    assert_eq!(budget.committed(), fb.reservation_bytes());

    fb.follow(Some(&row), Some(&row), None, &mut budget).unwrap();
    assert_eq!(budget.committed(), fb.reservation_bytes());

    // Cumulator entries: append, last, frame, into_parts, into_frame.
    let mut cum1 = Cumulator::new(TimeFrame::Min5, spec.clone());
    cum1.append(&ohlcv_bars(&[0, MIN, 5 * MIN]), &mut budget).unwrap();
    assert_eq!(budget.committed(), fb.reservation_bytes() + cum1.reservation_bytes());
    let _ = cum1.last(&mut budget).unwrap();
    assert_eq!(budget.committed(), fb.reservation_bytes() + cum1.reservation_bytes());
    let _ = cum1.frame(&mut budget).unwrap();
    assert_eq!(budget.committed(), fb.reservation_bytes() + cum1.reservation_bytes());
    let (_df, handed) = cum1.into_parts(&mut budget).unwrap();
    let handed = handed.unwrap();
    assert_eq!(budget.committed(), fb.reservation_bytes() + handed.reservation_bytes());

    let mut cum2 = Cumulator::new(TimeFrame::Min5, spec);
    cum2.append(&ohlcv_bars(&[0, 5 * MIN]), &mut budget).unwrap();
    assert_eq!(
        budget.committed(),
        fb.reservation_bytes() + handed.reservation_bytes() + cum2.reservation_bytes()
    );
    let _ = cum2.into_frame(&mut budget).unwrap();
    assert_eq!(budget.committed(), fb.reservation_bytes() + handed.reservation_bytes());

    drop(handed);
    drop(fb);
    assert_eq!(budget.committed(), 0);
}
