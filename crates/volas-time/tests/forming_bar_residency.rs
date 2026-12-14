//! Resident storage and account rollback across budget ceilings.

use volas_core::{Column, DataFrame, Index, IndexKind, MemoryBudget, Tz, VolasError};
use volas_time::{Agg, AggSpec, Cumulator, FormingBar, TimeFrame};

const SEC: i64 = 1_000_000_000;
const MIN: i64 = 60 * SEC;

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
fn streaming_cap_sweep_preserves_state_and_committed_on_error() {
    let spec = AggSpec::ohlcv();

    // A one-shot cumulator starts on the host ledger and retains that credit on refusal.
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
                    assert_eq!(cum.reservation_bytes(), u128::from(retained), "cap={cap}: host credit must survive refusal");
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
            restore_raw_period(TimeFrame::Min1, spec.clone(), &seed, &mut source).unwrap();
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
                "fold_single_row_batch" => capture_checked(&mut fb, &incoming, &Tz::Utc, None, &mut tight, |_, _| Ok(()))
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

            let err = capture_checked(&mut fb, &next, &Tz::Utc, None, &mut b2, |_, _| Ok(()))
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

        let err = capture_checked(&mut fb, &huge, &Tz::Utc, None, &mut tight, |_, _| Ok(()))
            .unwrap_err();
        assert!(matches!(err, VolasError::Memory(_)), "{err:?}");
        assert_eq!(tight.committed(), committed_before);
        assert!(fb.bars().unwrap().equals(&bars_before));

        drop(fb);
        assert_eq!(tight.committed(), 0);
    }
}


#[test]
fn empty_text_fold_releases_payload_after_a_refused_batch() {
    let bars = |times: &[i64], left: &[usize], right: &[usize]| {
        DataFrame::new(
            vec!["left".into(), "right".into(), "value".into()],
            vec![
                Column::str(left.iter().map(|len| "x".repeat(*len)).collect()),
                Column::str(right.iter().map(|len| "y".repeat(*len)).collect()),
                Column::f64(vec![1.0; times.len()]),
            ],
            Some(Index::new(None, IndexKind::Datetime(times.to_vec().into(), Tz::Utc)).unwrap()),
        ).unwrap()
    };
    let spec = AggSpec::new(Agg::Last, [("right".to_owned(), Agg::First), ("value".to_owned(), Agg::Min)]);
    let mut budget = MemoryBudget::with_cap(Some(22_764));
    let mut bar = FormingBar::from_bars(bars(&[0], &[5000], &[3]), TimeFrame::Min5, spec, &mut budget).unwrap();
    for len in [700, 0] {
        bar.fold_bar(&bars(&[0], &[len], &[3]), 0, &mut budget).unwrap();
    }
    let before_capacity = bar.bars().unwrap().columns()[0].allocated_bytes();
    let before_resident = bar.retained_bytes();
    let before_raw = bars(&[0], &[0], &[3]);
    let incoming = bars(&[20, 31, 48, 66, 78], &[5000, 40, 0, 40, 700], &[700, 40, 0, 0, 0]);
    let result = bar.fold_batch_into(
        &mut (), &incoming, &Tz::Utc, None, &mut budget,
        |_, _, _| Ok(()),
        |_, _, _, _| panic!("refused batch published a row"),
        |error| error,
    );
    assert!(matches!(result, Err(VolasError::Memory(_))));
    assert!(bar.bars().unwrap().equals(&before_raw));
    assert_eq!(bar.bars().unwrap().columns()[0].allocated_bytes(), before_capacity);
    assert_eq!(bar.reservation_bytes(), before_resident);
    assert_eq!(budget.committed(), before_resident);

    bar.fold_bar(&bars(&[21], &[0], &[700]), 0, &mut budget).unwrap();
    let raw = bar.bars().unwrap();
    assert_eq!(raw.columns()[0].allocated_bytes(), 4 * 8);
    assert_eq!(before_capacity - raw.columns()[0].allocated_bytes(), 5000);
    assert_eq!(raw.columns()[0].str_at(1), Some(""));
    assert_eq!(raw.index().label_at(1), volas_core::Label::I64(21));
    let settled = bar.retained_bytes();
    assert_eq!(bar.reservation_bytes(), settled);
    assert_eq!(budget.committed(), settled);

    let other = FormingBar::from_bars(
        str_bars(&[0], vec!["z".repeat(6500)]), TimeFrame::Min5,
        AggSpec::new(Agg::First, []), &mut budget,
    ).unwrap();
    assert_eq!(budget.committed(), settled + other.reservation_bytes());
    drop(other);
    assert_eq!(budget.committed(), settled);
}

fn restore_raw_period(
    timeframe: TimeFrame,
    spec: AggSpec,
    data: &DataFrame,
    budget: &mut MemoryBudget,
) -> volas_core::Result<FormingBar> {
    let key = match data.index().kind() {
        IndexKind::Datetime(labels, tz) if !labels.is_empty() => timeframe.period_start(labels[0], tz)?,
        _ => 0,
    };
    FormingBar::from_restored(timeframe, spec, data.try_clone()?, key, None, budget)
}

fn capture_checked(
    bar: &mut FormingBar,
    fine: &DataFrame,
    tz: &Tz,
    index_name: Option<&str>,
    budget: &mut MemoryBudget,
    mut check: impl FnMut(&str, i64) -> volas_core::Result<()>,
) -> volas_core::Result<(DataFrame, bool)> {
    let mut result = None;
    bar.fold_batch_into(
        &mut result, fine, tz, index_name, budget,
        |_, name, value| check(name, value),
        |result, rows, replaces, _| {
            *result = Some((rows.try_clone()?, replaces));
            Ok(())
        },
        |error| error,
    )?;
    Ok(result.expect("a nonempty fine batch publishes rows"))
}

#[test]
fn one_shot_cumulator_owns_returned_buffer_capacity_on_the_host_ledger() {
    let labels: Vec<i64> = Vec::with_capacity(16);
    let empty = DataFrame::new(
        ["open", "high", "low", "close", "volume"].map(str::to_owned).to_vec(),
        (0..5).map(|_| Column::f64(Vec::with_capacity(16))).collect(),
        Some(Index::new(None, IndexKind::Datetime(labels.into(), Tz::Utc)).unwrap()),
    ).unwrap();
    let cumulator = Cumulator::from_frame(&empty, TimeFrame::Min1, AggSpec::ohlcv()).unwrap();
    // The closed empty frame and its raw seed share the same backing allocations.
    assert_eq!(cumulator.retained_bytes(), 6 * 16 * 8);
    assert_eq!(cumulator.reservation_bytes(), 6 * 16 * 8);

    let two_periods = ohlcv_bars(&[0, MIN]);
    let cumulator = Cumulator::from_frame(&two_periods, TimeFrame::Min1, AggSpec::ohlcv()).unwrap();
    assert!(cumulator.retained_bytes() >= 3 * 6 * 8);
    assert_eq!(cumulator.reservation_bytes(), cumulator.retained_bytes());
    let mut budget = MemoryBudget::host_default();
    let (display, forming) = cumulator.into_parts(&mut budget).unwrap();
    assert_eq!(display.height(), 2);
    assert_eq!(display.column("volume").unwrap().as_f64().unwrap(), [100.0, 101.0]);
    let forming = forming.unwrap();
    assert_eq!(budget.committed(), forming.reservation_bytes());
    drop(forming);
    assert_eq!(budget.committed(), 0);
}
