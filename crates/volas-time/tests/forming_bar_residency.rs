//! Resident storage and account rollback across budget ceilings.

#[path = "support/forming_bar.rs"]
mod forming_bar;

use forming_bar::{capture_checked, restore_raw_period};

#[path = "support/allocation.rs"]
mod allocation;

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
        let retained = cum.retained_bytes_in_budget(&mut MemoryBudget::host_default()).unwrap() as u64;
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
                    assert_eq!(tight.committed(), cum.retained_bytes_in_budget(&mut MemoryBudget::host_default()).unwrap());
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
        let retained = fb.retained_bytes_in_budget(&mut MemoryBudget::host_default()).unwrap() as u64;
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
                    assert_eq!(tight.committed(), fb.retained_bytes_in_budget(&mut MemoryBudget::host_default()).unwrap());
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
            probe.retained_bytes_in_budget(&mut MemoryBudget::host_default()).unwrap() as u64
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
    let before_resident = bar.retained_bytes_in_budget(&mut MemoryBudget::host_default()).unwrap();
    let before_raw = bars(&[0], &[0], &[3]);
    let incoming = bars(&[20, 31, 48, 66, 78], &[5000, 40, 0, 40, 700], &[700, 40, 0, 0, 0]);
    let mut other_holder = volas_core::materialization::MemoryReservation::default();
    // The first incoming text alone needs 5000 bytes. Keep the budget cap
    // and leave one byte fewer available while a second holder is active.
    other_holder.try_resize(&mut budget, 1, 22_764 - before_resident - 4_999, "live text holder").unwrap();
    let result = bar.fold_batch_into(
        &mut (), &incoming, &Tz::Utc, None, &mut budget,
        |_, _, _| Ok(()),
        |_, _, _, _| panic!("refused batch published a row"),
        |error| error,
    );
    assert!(matches!(result, Err(VolasError::Memory(_))));
    drop(other_holder);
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
    let settled = bar.retained_bytes_in_budget(&mut MemoryBudget::host_default()).unwrap();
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
    assert_eq!(cumulator.retained_bytes_in_budget(&mut MemoryBudget::host_default()).unwrap(), 6 * 16 * 8);
    assert_eq!(cumulator.reservation_bytes(), 6 * 16 * 8);

    let two_periods = ohlcv_bars(&[0, MIN]);
    let cumulator = Cumulator::from_frame(&two_periods, TimeFrame::Min1, AggSpec::ohlcv()).unwrap();
    assert!(cumulator.retained_bytes_in_budget(&mut MemoryBudget::host_default()).unwrap() >= 3 * 6 * 8);
    assert_eq!(cumulator.reservation_bytes(), cumulator.retained_bytes_in_budget(&mut MemoryBudget::host_default()).unwrap());
    let mut budget = MemoryBudget::host_default();
    let (display, forming) = cumulator.into_parts(&mut budget).unwrap();
    assert_eq!(display.height(), 2);
    assert_eq!(display.column("volume").unwrap().as_f64().unwrap(), [100.0, 101.0]);
    let forming = forming.unwrap();
    assert_eq!(budget.committed(), forming.reservation_bytes());
    drop(forming);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn refolding_shared_text_counts_the_raw_and_coarse_backing_once() {
    use volas_core::materialization::MemoryReservation;

    const MIB: usize = 1 << 20;
    let cap = (3 * MIB + 4096) as u64;
    let mut budget = MemoryBudget::with_cap(Some(cap));
    let mut forming = FormingBar::from_bars(
        str_bars(&[0], vec!["r".repeat(MIB)]),
        TimeFrame::Sec1,
        AggSpec::new(Agg::First, []),
        &mut budget,
    ).unwrap();
    let pointer = |raw: &DataFrame| raw.columns()[0].str_at(0).unwrap().as_ptr();
    let raw_ptr = pointer(forming.bars().unwrap());
    let raw_capacity = volas_core::DataFrame::allocated_storage_bytes_in_budget(
            forming.bars().unwrap().columns(), Some(forming.bars().unwrap().index()), &mut volas_core::MemoryBudget::host_default(),
        ).unwrap();
    let held = budget.committed();
    // One raw payload and one checkpoint payload, plus their headers and offsets.
    assert!((2 * MIB as u128..2 * MIB as u128 + 4096).contains(&held));
    let coarse = forming.refold(&mut budget).unwrap();
    assert_eq!(coarse.columns()[0].str_at(0).unwrap().len(), MIB);
    assert_eq!(pointer(&coarse), raw_ptr);
    assert_eq!(pointer(forming.bars().unwrap()), raw_ptr);
    assert_eq!(volas_core::DataFrame::allocated_storage_bytes_in_budget(
            forming.bars().unwrap().columns(), Some(forming.bars().unwrap().index()), &mut volas_core::MemoryBudget::host_default(),
        ).unwrap(), raw_capacity);
    assert_eq!(forming.retained_bytes_in_budget(&mut MemoryBudget::host_default()).unwrap(), held);
    assert_eq!((forming.reservation_bytes(), budget.committed()), (held, held));

    let filler_bytes = budget.remaining() - (MIB / 2) as u128;
    let filler = MemoryReservation::try_reserve(&mut budget, 1, filler_bytes, "test filler").unwrap();
    let before = budget.committed();
    assert!(matches!(forming.refold(&mut budget), Err(VolasError::Memory(_))));
    assert_eq!(forming.open_key(), Some(0));
    assert_eq!(pointer(forming.bars().unwrap()), raw_ptr);
    assert_eq!(volas_core::DataFrame::allocated_storage_bytes_in_budget(
            forming.bars().unwrap().columns(), Some(forming.bars().unwrap().index()), &mut volas_core::MemoryBudget::host_default(),
        ).unwrap(), raw_capacity);
    assert_eq!((forming.retained_bytes_in_budget(&mut MemoryBudget::host_default()).unwrap(), forming.reservation_bytes()), (held, held));
    assert_eq!(budget.committed(), before);
    drop(coarse);
    drop(forming);
    assert_eq!(budget.committed(), filler_bytes);
    drop(filler);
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
