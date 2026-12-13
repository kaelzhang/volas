//! Regression tests for `volas-time` cumulation and forming-bar admission.

use volas_core::{Column, DataFrame, Index, IndexKind, MemoryBudget, Tz, VolasError};
use volas_time::{Agg, AggSpec, Cumulator, FoldOutcome, FormingBar, TimeFrame};

const MIN: i64 = 60_000_000_000;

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

#[test]
fn r12_30_forming_bar_canceling_i64_sum_succeeds_across_all_paths() {
    let spec = AggSpec::new(Agg::Sum, []);
    let canceling = i64_bars(&[0, MIN, 2 * MIN], &[i64::MAX, 1, -1]);
    let mut budget = MemoryBudget::host_default();

    // 1. FormingBar::from_bars + refold + resend on canceling [i64::MAX, 1, -1].
    let mut fb =
        FormingBar::from_bars(canceling.clone(), TimeFrame::Min5, spec.clone(), &mut budget)
            .expect("from_bars must not overflow on canceling i64 sum");
    assert_eq!(fb.bars().unwrap().height(), 3);

    let refolded = fb
        .refold(&mut budget)
        .expect("refold must not overflow on canceling i64 sum");
    assert_eq!(refolded.column("volume").unwrap().as_i64().unwrap(), &[i64::MAX]);

    // Resending the latest bar uses CheckpointFold::previous (i128 sum = i64::MAX + 1).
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

    // 2. Cumulator::from_frame -> into_parts -> fold_bar.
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

    // 3. Unseeded::fold_batch on canceling [i64::MAX, 1, -1].
    let mut unseeded = FormingBar::from_cumulated(TimeFrame::Min5, spec.clone(), None, None).unwrap();
    let (rows, replaces) = unseeded
        .fold_batch(&canceling, &Tz::Utc, None, &mut budget)
        .expect("Unseeded::fold_batch must not overflow on canceling same-period batch");
    assert!(!replaces);
    assert_eq!(rows.height(), 1);
    assert_eq!(rows.column("volume").unwrap().as_i64().unwrap(), &[i64::MAX]);

    // 4. Open::fold_batch continuing with canceling [1, -1] in the same period.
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
fn r12_31_cumulator_streaming_methods_enforce_tight_memory_budget() {
    let spec = AggSpec::new(Agg::Last, []);
    let two_periods = str_bars(&[0, MIN], vec!["a".repeat(4096), "b".repeat(4096)]);

    // 1. Cumulator::append rejects tight budget and leaves cumulator and budget unchanged.
    let mut cum = Cumulator::new(TimeFrame::Min1, spec.clone());
    let mut tight = MemoryBudget::with_cap(Some(64));
    let err = cum
        .append(&two_periods, &mut tight)
        .expect_err("append must fail under 64B budget");
    assert!(matches!(err, VolasError::Memory(_)), "{err:?}");
    assert_eq!(tight.committed(), 0);
    assert!(cum.forming_bar().is_none());

    // Populate cumulator with a generous budget (non-materializing: closed has no spare).
    let mut generous = MemoryBudget::host_default();
    cum.append(&two_periods, &mut generous).unwrap();

    // 2. Cumulator::last rejects tight budget and leaves budget unchanged.
    let mut tight_last = MemoryBudget::with_cap(Some(0));
    let err = cum
        .last(&mut tight_last)
        .expect_err("last must fail under 0B budget");
    assert!(matches!(err, VolasError::Memory(_)), "{err:?}");
    assert_eq!(tight_last.committed(), 0);
    assert!(cum.last(&mut generous).unwrap().is_some());

    // 3. Cumulator::frame rejects tight budget and leaves budget unchanged.
    let mut tight_frame = MemoryBudget::with_cap(Some(256));
    let err = cum
        .frame(&mut tight_frame)
        .expect_err("frame must fail under 256B budget");
    assert!(matches!(err, VolasError::Memory(_)), "{err:?}");
    assert_eq!(tight_frame.committed(), 0);
    assert_eq!(cum.frame(&mut generous).unwrap().height(), 2);

    // 4. Cumulator::into_frame rejects tight budget and leaves budget unchanged.
    let mut tight_into = MemoryBudget::with_cap(Some(256));
    let err = cum
        .into_frame(&mut tight_into)
        .expect_err("into_frame must fail under 256B budget");
    assert!(matches!(err, VolasError::Memory(_)), "{err:?}");
    assert_eq!(tight_into.committed(), 0);
}

#[test]
fn r12_32_forming_bar_refold_rolls_back_budget_on_failure() {
    let spec = AggSpec::new(Agg::Last, []);
    let bars = str_bars(&[0, MIN], vec!["a".repeat(4096), "b".repeat(4096)]);
    let mut fb = FormingBar::from_cumulated(TimeFrame::Min5, spec, Some(bars), None).unwrap();

    // Budget refusal partway through refold must roll back to baseline.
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
    assert_eq!(
        tight.committed(),
        baseline,
        "failed refold must roll back budget to exact baseline"
    );

    // Overflow failure during refold must also roll back budget to baseline.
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
    assert_eq!(
        generous.committed(),
        baseline,
        "overflowing refold must not leak committed bytes"
    );
}
