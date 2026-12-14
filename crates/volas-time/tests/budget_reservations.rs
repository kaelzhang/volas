//! RAII memory-reservation, streaming-budget, and index-bounds tests for
//! `FormingBar` and `Cumulator`.

#[path = "support/allocation.rs"]
mod allocation;

#[path = "../../test-support/prod_source.rs"]
mod prod_source;

use std::fs;
use std::path::Path;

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

    let mut unseeded = FormingBar::from_bars(
        i64_bars(&[0], &[0]), TimeFrame::Min5, spec.clone(), &mut budget,
    ).unwrap();
    unseeded.follow(None, None, None, &mut budget).unwrap();
    assert!(unseeded.raw_bars_or_seed().is_none());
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
    let mut source = MemoryBudget::host_default();
    let mut fb = FormingBar::from_cumulated(TimeFrame::Min5, spec, &bars, &mut source).unwrap();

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
        &overflow_bars,
        &mut source,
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
    let cloned = fb.try_clone(&mut budget).unwrap();
    assert_eq!(
        budget.committed(),
        fb.reservation_bytes() + cloned.reservation_bytes()
    );
    drop(cloned);
    assert_eq!(budget.committed(), fb.reservation_bytes());

    let rezoned = fb
        .rezoned(&row, &mut budget, |b, _| b.tz_convert(Tz::Utc))
        .unwrap()
        .expect("on-grid rezone");
    assert_eq!(
        budget.committed(),
        fb.reservation_bytes() + rezoned.reservation_bytes()
    );
    drop(rezoned);
    assert_eq!(budget.committed(), fb.reservation_bytes());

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

#[test]
fn resident_heap_bounded_by_committed_after_doubling_appends() {
    // Fixed constant slack for small non-column metadata shells (Arc headers, HashMap, Vec shells).
    const SHELL_SLACK: u128 = 8192;
    // 1026 rows forces geometric capacity doubling to 2048 elements across 5 f64 columns + 1 i64 index.
    let expected_doubled_floor: u128 = 6 * 2048 * 8;

    let ((fb, fb_budget), fb_heap) = allocation::measure_net_live(|| {
        let mut budget = MemoryBudget::with_cap(Some(1 << 24));
        let mut fb =
            FormingBar::from_bars(ohlcv_bars(&[0]), TimeFrame::Day1, AggSpec::ohlcv(), &mut budget)
                .unwrap();
        for i in 1..1026_i64 {
            let bar = ohlcv_bars(&[i * SEC]);
            fb.fold_bar(&bar, 0, &mut budget).unwrap();
            drop(bar);
        }
        (fb, budget)
    });
    assert!(
        fb_budget.committed() >= expected_doubled_floor,
        "FormingBar committed ({}) must reflect doubled capacity (>= {expected_doubled_floor})",
        fb_budget.committed()
    );
    assert!(
        fb_heap <= fb_budget.committed() + SHELL_SLACK,
        "FormingBar resident heap ({fb_heap}) must not exceed committed ({}) + {SHELL_SLACK}",
        fb_budget.committed()
    );
    drop(fb);
    assert_eq!(fb_budget.committed(), 0);

    let ((cum, cum_budget), cum_heap) = allocation::measure_net_live(|| {
        let mut budget = MemoryBudget::with_cap(Some(1 << 24));
        let mut cum = Cumulator::new(TimeFrame::Min1, AggSpec::ohlcv());
        for i in 0..1027_i64 {
            let bar = ohlcv_bars(&[i * MIN]);
            cum.append(&bar, &mut budget).unwrap();
            drop(bar);
        }
        (cum, budget)
    });
    assert!(
        cum_budget.committed() >= expected_doubled_floor,
        "Cumulator committed ({}) must reflect doubled closed capacity (>= {expected_doubled_floor})",
        cum_budget.committed()
    );
    assert!(
        cum_heap <= cum_budget.committed() + SHELL_SLACK,
        "Cumulator resident heap ({cum_heap}) must not exceed committed ({}) + {SHELL_SLACK}",
        cum_budget.committed()
    );
    drop(cum);
    assert_eq!(cum_budget.committed(), 0);
}

#[test]
fn multi_object_shared_cap_rejects_before_resident_heap_exceeds_cap() {
    const CAP: u64 = 600_000;
    const SHELL_SLACK: u128 = 8_192;

    let ((admitted, budget, rejected), resident_heap) = allocation::measure_net_live(|| {
        let mut budget = MemoryBudget::with_cap(Some(CAP));
        let mut bars: Vec<FormingBar> = Vec::new();
        let mut rejected = false;
        'outer: for _ in 0..8 {
            let seed = ohlcv_bars(&[0]);
            let mut fb = match FormingBar::from_bars(
                seed,
                TimeFrame::Day1,
                AggSpec::ohlcv(),
                &mut budget,
            ) {
                Ok(fb) => fb,
                Err(VolasError::Memory(_)) => {
                    rejected = true;
                    break 'outer;
                }
                Err(other) => panic!("unexpected error: {other:?}"),
            };
            for i in 1..1026_i64 {
                let step = ohlcv_bars(&[i * SEC]);
                match fb.fold_bar(&step, 0, &mut budget) {
                    Ok(_) => {}
                    Err(VolasError::Memory(_)) => {
                        drop(step);
                        drop(fb);
                        rejected = true;
                        break 'outer;
                    }
                    Err(other) => panic!("unexpected error: {other:?}"),
                }
                drop(step);
            }
            bars.push(fb);
        }
        (bars, budget, rejected)
    });

    assert!(
        rejected,
        "8 doubled FormingBars (~100 KB each) must be rejected under {CAP}-byte shared cap"
    );
    assert!(
        budget.committed() <= u128::from(CAP),
        "committed ({}) must stay within cap ({CAP})",
        budget.committed()
    );
    assert!(
        resident_heap <= u128::from(CAP) + SHELL_SLACK,
        "resident heap ({resident_heap}) must stay bounded by cap ({CAP}) + {SHELL_SLACK}"
    );
    drop(admitted);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn streaming_cap_sweep_preserves_state_and_committed_on_error() {
    let spec = AggSpec::ohlcv();

    // 1. Untracked Cumulator::from_frame + append cap sweep.
    {
        let seed = ohlcv_bars(&(0..6).map(|i| i * 10 * SEC).collect::<Vec<_>>());
        let incoming = ohlcv_bars(&[51 * SEC]);
        let mut cum = Cumulator::from_frame(&seed, TimeFrame::Min1, spec.clone()).unwrap();
        let retained = cum.retained_bytes() as u64;
        let before_bars = cum.forming_bar().unwrap().bars().unwrap().try_clone().unwrap();
        let before_last_ts = cum.forming_bar().unwrap().last_ts();

        let mut saw_err = false;
        for cap in (0..=retained + 256).step_by(64).chain((retained..=retained + 128).step_by(8)) {
            let mut tight = MemoryBudget::with_cap(Some(cap));
            match cum.append(&incoming, &mut tight) {
                Err(VolasError::Memory(_)) => {
                    saw_err = true;
                    assert_eq!(tight.committed(), 0, "cap={cap}: committed must stay 0 on Err");
                    assert_eq!(cum.reservation_bytes(), 0, "cap={cap}: must stay untracked on Err");
                    assert_eq!(cum.forming_bar().unwrap().last_ts(), before_last_ts);
                    assert!(cum.forming_bar().unwrap().bars().unwrap().equals(&before_bars));
                }
                Ok(()) => {
                    assert_eq!(tight.committed(), cum.retained_bytes());
                    break;
                }
                Err(other) => panic!("unexpected error at cap={cap}: {other:?}"),
            }
        }
        assert!(saw_err, "expected at least one Memory refusal during Cumulator untracked sweep");
    }

    // 2. Move a derived FormingBar between budgets via each single-row entry.
    for entry in ["fold_bar", "rollover", "fold_single_row_batch"] {
        let seed = ohlcv_bars(&[0]);
        let mut source = MemoryBudget::host_default();
        let mut fb =
            FormingBar::from_cumulated(TimeFrame::Min1, spec.clone(), &seed, &mut source).unwrap();
        let retained = fb.retained_bytes() as u64;
        let before_bars = fb.bars().unwrap().try_clone().unwrap();
        let before_key = fb.open_key();
        let before_last_ts = fb.last_ts();
        let incoming = if entry == "rollover" {
            ohlcv_bars(&[MIN])
        } else {
            ohlcv_bars(&[10 * SEC])
        };

        let mut saw_err = false;
        for cap in (0..=retained + 1024).step_by(64) {
            let mut tight = MemoryBudget::with_cap(Some(cap));
            let res: volas_core::Result<()> = match entry {
                "fold_bar" => fb.fold_bar(&incoming, 0, &mut tight).map(|_| ()),
                "rollover" => fb.rollover(&incoming, 0, &mut tight).map(|_| ()),
                "fold_single_row_batch" => fb
                    .fold_batch_checked(&incoming, &Tz::Utc, None, &mut tight, |_, _| Ok(()))
                    .map(|_| ()),
                _ => unreachable!(),
            };
            match res {
                Err(VolasError::Memory(_)) => {
                    saw_err = true;
                    assert_eq!(tight.committed(), 0, "{entry} cap={cap}: committed must stay 0");
                    assert_eq!(source.committed(), u128::from(retained));
                    assert_eq!(fb.reservation_bytes(), u128::from(retained));
                    assert_eq!(fb.open_key(), before_key);
                    assert_eq!(fb.last_ts(), before_last_ts);
                    assert!(fb.bars().unwrap().equals(&before_bars));
                }
                Ok(()) => {
                    assert_eq!(tight.committed(), fb.retained_bytes());
                    break;
                }
                Err(other) => panic!("{entry} unexpected error at cap={cap}: {other:?}"),
            }
        }
        assert!(saw_err, "{entry}: expected at least one Memory refusal");
    }

    // 3. Cross-budget (B1 -> B2) failure atomicity for FormingBar (including fold_batch_into publish Err)
    //    and Cumulator::append.
    {
        let mut b1 = MemoryBudget::with_cap(Some(1 << 20));
        let mut fb =
            FormingBar::from_bars(ohlcv_bars(&[0]), TimeFrame::Min1, spec.clone(), &mut b1)
                .unwrap();
        fb.fold_bar(&ohlcv_bars(&[10 * SEC]), 0, &mut b1).unwrap();
        let b1_before = b1.committed();
        let before_bars = fb.bars().unwrap().try_clone().unwrap();

        let next = ohlcv_bars(&[20 * SEC]);
        let roll = ohlcv_bars(&[MIN]);

        let roll_after = {
            let mut probe_b = MemoryBudget::with_cap(Some(1 << 20));
            let mut probe = fb.try_clone(&mut probe_b).unwrap();
            probe.rollover(&roll, 0, &mut probe_b).unwrap();
            probe.retained_bytes() as u64
        };
        for cap in [0u64, 64, (b1_before as u64).saturating_sub(1), b1_before as u64] {
            let mut b2 = MemoryBudget::with_cap(Some(cap));
            let err = fb.fold_bar(&next, 0, &mut b2).unwrap_err();
            assert!(matches!(err, VolasError::Memory(_)), "{err:?}");
            assert_eq!(b1.committed(), b1_before);
            assert_eq!(b2.committed(), 0);
            assert_eq!(fb.reservation_bytes(), b1_before);
            assert!(fb.bars().unwrap().equals(&before_bars));

            let err = fb
                .fold_batch_checked(&next, &Tz::Utc, None, &mut b2, |_, _| Ok(()))
                .unwrap_err();
            assert!(matches!(err, VolasError::Memory(_)), "{err:?}");
            assert_eq!(b1.committed(), b1_before);
            assert_eq!(b2.committed(), 0);
            assert_eq!(fb.reservation_bytes(), b1_before);
            assert!(fb.bars().unwrap().equals(&before_bars));
        }
        for cap in [0u64, 64, roll_after.saturating_sub(1)] {
            let mut b2 = MemoryBudget::with_cap(Some(cap));
            let err = fb.rollover(&roll, 0, &mut b2).unwrap_err();
            assert!(matches!(err, VolasError::Memory(_)), "{err:?}");
            assert_eq!(b1.committed(), b1_before);
            assert_eq!(b2.committed(), 0);
            assert_eq!(fb.reservation_bytes(), b1_before);
            assert!(fb.bars().unwrap().equals(&before_bars));
        }

        // Cross-budget fold_batch_into when publish returns Err must keep B1 intact and refund B2.
        let mut b2_generous = MemoryBudget::with_cap(Some(1 << 20));
        let mut target = 0usize;
        let err: VolasError = fb
            .fold_batch_into(
                &mut target,
                &next,
                &Tz::Utc,
                None,
                &mut b2_generous,
                |_, _, _| Ok(()),
                |_, _, _, _| Err(VolasError::Value("synthetic publish failure".into())),
                |e| e,
            )
            .unwrap_err();
        assert!(matches!(err, VolasError::Value(_)), "{err:?}");
        assert_eq!(b1.committed(), b1_before, "B1 must stay intact after cross-budget publish Err");
        assert_eq!(b2_generous.committed(), 0, "B2 must be refunded after cross-budget publish Err");
        assert_eq!(fb.reservation_bytes(), b1_before);
        assert!(fb.bars().unwrap().equals(&before_bars));

        // Cross-budget Cumulator::append on tight B2 must leave B1 and cumulator unchanged.
        let mut cum = Cumulator::new(TimeFrame::Min1, spec.clone());
        cum.append(&ohlcv_bars(&[0, 10 * SEC]), &mut b1).unwrap();
        let cum_b1_before = b1.committed();
        let cum_res_before = cum.reservation_bytes();
        let cum_bars_before = cum.forming_bar().unwrap().bars().unwrap().try_clone().unwrap();
        let mut b2_tight = MemoryBudget::with_cap(Some(cum_res_before as u64));
        let err = cum.append(&next, &mut b2_tight).unwrap_err();
        assert!(matches!(err, VolasError::Memory(_)), "{err:?}");
        assert_eq!(b1.committed(), cum_b1_before);
        assert_eq!(b2_tight.committed(), 0);
        assert_eq!(cum.reservation_bytes(), cum_res_before);
        assert!(cum.forming_bar().unwrap().bars().unwrap().equals(&cum_bars_before));

        drop(cum);
        drop(fb);
        assert_eq!(b1.committed(), 0);
    }

    // 4. Tracked tight-headroom failure atomicity on the object's own budget.
    {
        let mut tight = MemoryBudget::with_cap(Some(8192));
        let mut fb = FormingBar::from_bars(
            str_bars(&[0], vec!["a".repeat(512)]),
            TimeFrame::Min1,
            AggSpec::new(Agg::Last, []),
            &mut tight,
        )
        .unwrap();
        let committed_before = tight.committed();
        let bars_before = fb.bars().unwrap().try_clone().unwrap();
        let huge = str_bars(&[10 * SEC], vec!["x".repeat(16_384)]);
        let err = fb.fold_bar(&huge, 0, &mut tight).unwrap_err();
        assert!(matches!(err, VolasError::Memory(_)), "{err:?}");
        assert_eq!(tight.committed(), committed_before);
        assert!(fb.bars().unwrap().equals(&bars_before));

        let huge_roll = str_bars(&[MIN], vec!["y".repeat(16_384)]);
        let err = fb.rollover(&huge_roll, 0, &mut tight).unwrap_err();
        assert!(matches!(err, VolasError::Memory(_)), "{err:?}");
        assert_eq!(tight.committed(), committed_before);
        assert!(fb.bars().unwrap().equals(&bars_before));

        let err = fb
            .fold_batch_checked(&huge, &Tz::Utc, None, &mut tight, |_, _| Ok(()))
            .unwrap_err();
        assert!(matches!(err, VolasError::Memory(_)), "{err:?}");
        assert_eq!(tight.committed(), committed_before);
        assert!(fb.bars().unwrap().equals(&bars_before));

        drop(fb);
        assert_eq!(tight.committed(), 0);
    }
}

#[test]
fn cumulator_frame_snapshot_uses_exact_capacity_and_checks_transient() {
    let spec = AggSpec::ohlcv();
    // 1000 closed 1-minute periods + 1 open period = 1001 snapshot rows.
    let ts: Vec<i64> = (0..1001_i64).map(|i| i * MIN).collect();
    let cum = Cumulator::from_frame(&ohlcv_bars(&ts), TimeFrame::Min1, spec.clone()).unwrap();

    // Independent exact snapshot size: 1001 rows * (5 f64 cols + 1 i64 index) * 8 bytes.
    let exact_data_bytes: u128 = 1001 * 6 * 8;
    // Tight cap well below 2x (96 KB) and 3x (144 KB) must succeed with exact-capacity concat.
    let mut tight = MemoryBudget::with_cap(Some((exact_data_bytes + 4096) as u64));
    let snap = cum
        .frame(&mut tight)
        .expect("exact-capacity snapshot must succeed without 2x/3x peak inflation");
    assert_eq!(snap.height(), 1001);
    assert_eq!(
        snap.allocated_bytes(),
        snap.storage_bytes(),
        "read-only snapshot must allocate exact capacity (no live-append doubling)"
    );
    assert_eq!(tight.committed(), 0, "snapshot must leave committed() at 0");

    // (Some(closed), None) branch (empty datetime frame -> EmptySeed, last() == None)
    // must still enforce transient admission on budget.
    let empty = ohlcv_bars(&[]);
    let empty_cum = Cumulator::from_frame(&empty, TimeFrame::Min1, spec).unwrap();
    let mut zero = MemoryBudget::with_cap(Some(0));
    let err = empty_cum
        .frame(&mut zero)
        .expect_err("closed-only snapshot must still check transient budget");
    assert!(matches!(err, VolasError::Memory(_)), "{err:?}");
    assert_eq!(zero.committed(), 0);

    let mut small = MemoryBudget::with_cap(Some(1024));
    let empty_snap = empty_cum.frame(&mut small).unwrap();
    assert_eq!(empty_snap.height(), 0);
    assert_eq!(small.committed(), 0);
}

#[test]
fn owner_gate_time_mutations_use_core_reservations() {
    // Compile-time negative trait bound: if `FormingBar` ever implements `Clone`,
    // this associated item call becomes ambiguous and fails to compile.
    trait AmbiguousIfImpl<A> {
        fn assert_not_clone() {}
    }
    impl<T: ?Sized> AmbiguousIfImpl<()> for T {}
    impl<T: Clone> AmbiguousIfImpl<u8> for T {}
    <FormingBar as AmbiguousIfImpl<_>>::assert_not_clone();

    let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    prod_source::collect_rs_files(&src_dir, &mut files);
    let mut violations = Vec::new();
    for path in files {
        if prod_source::is_test_file(&path) {
            continue;
        }
        let rel = path
            .strip_prefix(&src_dir)
            .unwrap_or(&path)
            .display()
            .to_string();
        if rel == "cumulate_fold_invariants.rs" {
            continue;
        }
        let content = fs::read_to_string(&path).expect("read volas-time source");
        let prod = prod_source::prod_source(&content);
        use prod_source::Token::{Ident, Punct};
        let tokens = prod_source::tokenize_rust(&prod);
        let mut owner = "";
        for window in tokens.windows(5) {
            let [(line, first), (_, second), (_, third), (_, fourth), (_, fifth)] = window else {
                unreachable!("five-token window");
            };
            if let (Ident("fn"), Ident(name)) = (first, second) {
                owner = name;
            }
            let path_call = matches!((second, third, fifth), (Punct(b':'), Punct(b':'), Punct(b'(')));
            let forbidden = owner == "with_atomic_reservation"
                || (path_call && matches!((first, fourth), (Ident("MemoryReservation"), Ident("untracked")))
                    && !matches!(owner, "clone_untracked" | "from_parts")
                    && (rel != "cumulate.rs" || owner != "from_frame"))
                || (path_call && matches!((first, fourth), (Ident("FoldLayout"), Ident("admit_cached")))
                    && !matches!(owner, "fold_one" | "stage_first_bar_inner"));
            if forbidden {
                violations.push(format!("{rel}:{line}: {first:?} in {owner}"));
            }
        }
        for (offset, _) in prod.match_indices("VolasError::Memory(") {
            let argument = prod[offset + "VolasError::Memory(".len()..].trim_start();
            let message = argument.strip_prefix('"').and_then(|literal| literal.split('"').next());
            if message.is_some_and(|literal| literal.to_ascii_lowercase().contains("overflow")) {
                let line = prod[..offset].lines().count();
                violations.push(format!("{rel}:{line}: capacity overflow uses Memory"));
            }
        }
    }
    assert!(
        violations.is_empty(),
        "volas-time reservation owner gate violations:\n{}",
        violations.join("\n")
    );
}
