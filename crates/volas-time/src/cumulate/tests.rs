use super::*;
use volas_core::{datetime, Column, Index};

#[test]
fn materializing_checks_coexisting_outputs_before_pricing_text() {
    let spec = AggSpec::new(crate::Agg::Last, []);
    let keys = [0, 1_000_000_000, 1_000_000_001];
    let raw = DataFrame::new(
        vec!["label".into(), "flag".into()],
        vec![
            Column::str(vec!["closed".into(), "previous".into(), "open".repeat(64)]),
            Column::bool(vec![true, false, true]),
        ],
        Some(Index::new(None, IndexKind::Datetime(keys.to_vec().into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    let mut planning = MemoryBudget::host_default();
    let runs = PeriodRuns::new(&keys, TimeFrame::Sec1, &Tz::Utc, &mut planning).unwrap();

    let columns = (2 * std::mem::size_of::<Column>()) as u128;
    let closing = columns + 4 * 8 + 4 * 8 + 8;
    let raw_open = columns + 2 * 8 + 3 * 8 + 2;
    // One aggregate frame and its index share the source layout.
    let endpoints = columns + 2 * 8 + 1 + 8;
    let floor = closing + raw_open + endpoints;
    let committed = 13;
    let mut insufficient = MemoryBudget::with_cap(Some((committed + floor - 1) as u64));
    { let mut scope = insufficient.scope(); scope.charge_persistent(1, committed, ROLE).unwrap(); scope.commit(); }
    let result = CumulatePlan::new(&raw, &runs, &spec, true, &mut insufficient);
    assert!(matches!(
        &result,
        Err(VolasError::Memory(message)) if message.contains(&format!("{} bytes exceed", committed + floor))
    ), "{:?}", result.err());
    assert_eq!(insufficient.committed(), committed);

    let mut exact_floor = MemoryBudget::with_cap(Some(floor as u64));
    let plan = CumulatePlan::new(&raw, &runs, &spec, true, &mut exact_floor).unwrap();
    assert!(matches!(
        plan.execute(&mut exact_floor, &spec, TimeFrame::Sec1, &Tz::Utc),
        Err(VolasError::Memory(message)) if message.contains("memory budget")
    ));
    assert_eq!(exact_floor.committed(), 0);
}

#[test]
fn closing_and_both_open_checkpoints_share_one_budget() {
    let spec = AggSpec::new(crate::Agg::Last, []);
    let keys = [0, 1_000_000_000, 1_000_000_001];
    let raw = DataFrame::new(
        vec!["label".into()],
        vec![Column::str(vec![
            "closed".into(),
            "previous".into(),
            "open".into(),
        ])],
        Some(Index::new(None, IndexKind::Datetime(keys.into_iter().collect(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    let mut planning = MemoryBudget::host_default();
    let runs = PeriodRuns::new(&keys, TimeFrame::Sec1, &Tz::Utc, &mut planning).unwrap();
    let mut measured = MemoryBudget::host_default();
    CumulatePlan::new(&raw, &runs, &spec, true, &mut measured)
        .unwrap()
        .execute(&mut measured, &spec, TimeFrame::Sec1, &Tz::Utc)
        .unwrap();
    let bytes = measured.committed() as u64;

    let mut insufficient = MemoryBudget::with_cap(Some(bytes - 1));
    assert!(matches!(
        CumulatePlan::new(&raw, &runs, &spec, true, &mut insufficient)
            .unwrap()
            .execute(&mut insufficient, &spec, TimeFrame::Sec1, &Tz::Utc),
        Err(VolasError::Memory(message)) if message.contains("memory budget")
    ));
    assert_eq!(insufficient.committed(), 0);

    let mut exact = MemoryBudget::with_cap(Some(bytes));
    let (closed, open, aggregate) = CumulatePlan::new(&raw, &runs, &spec, true, &mut exact)
        .unwrap()
        .execute(&mut exact, &spec, TimeFrame::Sec1, &Tz::Utc)
        .unwrap();
    let values = |frame: &DataFrame, expected: &[&str]| {
        assert_eq!(frame.height(), expected.len());
        for (row, expected) in expected.iter().enumerate() {
            assert_eq!(frame.columns()[0].str_at(row), Some(*expected));
        }
    };
    let aggregate = aggregate.unwrap();
    values(&closed.unwrap(), &["closed"]);
    values(&open, &["previous", "open"]);
    values(aggregate.current(), &["open"]);
    assert_eq!(exact.remaining(), 0);
    let mut forming = FormingBar::from_admitted(
        TimeFrame::Sec1,
        spec,
        FormingState::Open {
            bars: open,
            key: 1_000_000_000,
            aggregate: Some(aggregate),
        },
    );
    let correction = DataFrame::new(
        vec!["label".into()],
        vec![Column::str_from_options([None::<String>])],
        Some(Index::new(
            None,
            IndexKind::Datetime(vec![1_000_000_001].into(), Tz::Utc),
        ).unwrap()),
    ).unwrap();
    let outcome = forming.fold_bar(&correction, 0, &mut MemoryBudget::host_default()).unwrap();
    let crate::FoldOutcome::Updated { row, replaced_last_fine: true } = outcome else {
        panic!("expected a same-period resend");
    };
    values(&row, &["previous"]);
}

#[test]
fn consumption_keeps_closed_buffers_and_snapshot_isolation() {
    let fine = DataFrame::new(
        vec!["volume".into()],
        vec![Column::f64(vec![1., 2., 3.])],
        Some(
            Index::new(
                None,
                IndexKind::Datetime(vec![0, 60_000_000_000, 120_000_000_000].into(), Tz::Utc),
            )
            .unwrap(),
        ),
    )
    .unwrap();
    let cum = Cumulator::from_frame(&fine, TimeFrame::Min1, AggSpec::ohlcv()).unwrap();
    let closed = cum.closed.as_ref().unwrap();
    let values = closed.columns()[0].as_f64().unwrap().as_ptr();
    let labels = match closed.index().kind() {
        IndexKind::Datetime(v, _) => v.as_ptr(),
        _ => unreachable!(),
    };
    let mut budget = MemoryBudget::host_default();
    let (out, forming) = cum.into_parts(&mut budget).unwrap();
    assert_eq!(values, out.columns()[0].as_f64().unwrap().as_ptr());
    match out.index().kind() {
        IndexKind::Datetime(v, _) => assert_eq!(labels, v.as_ptr()),
        _ => unreachable!(),
    }
    assert!(out.equals(&fine));
    let forming = forming.unwrap();
    assert_eq!(forming.bars().unwrap().height(), 1);
    assert!(forming.empty_raw_seed().is_none());

    let viewed = Cumulator::from_frame(&fine, TimeFrame::Min1, AggSpec::ohlcv()).unwrap();
    let earlier = viewed.frame(&mut budget).unwrap();
    assert!(viewed.into_frame(&mut budget).unwrap().equals(&earlier) && earlier.equals(&fine));
    let snapshot = out.clone();
    let mut changed = out;
    let next = DataFrame::new(
        vec!["volume".into()],
        vec![Column::f64(vec![4.])],
        Some(Index::new(None, IndexKind::Datetime(vec![180_000_000_000].into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    changed.append(&next).unwrap();
    assert!(snapshot.equals(&fine));
    assert_eq!(changed.height(), 4);

    let (empty, forming) = Cumulator::new(TimeFrame::Min1, AggSpec::ohlcv())
        .into_parts(&mut budget)
        .unwrap();
    assert_eq!(empty.height(), 0);
    assert!(forming.is_none());
    let closed_only = Cumulator {
        closed: Some(fine.clone()),
        ..Cumulator::new(TimeFrame::Min1, AggSpec::ohlcv())
    };
    assert!(closed_only.into_frame(&mut budget).unwrap().equals(&fine));
}

#[test]
fn empty_batch_keeps_its_schema_and_grid_without_an_open_period() {
    let empty = DataFrame::new(
        vec!["volume".into()],
        vec![Column::i64(vec![])],
        Some(
            Index::new(None, IndexKind::Datetime(vec![].into(), Tz::Utc))
                .unwrap()
                .with_name(Some("time".into())),
        ),
    )
    .unwrap();
    let mut budget = MemoryBudget::host_default();
    let mut cum = Cumulator::from_frame(&empty, TimeFrame::Min5, AggSpec::ohlcv()).unwrap();
    assert!(cum.frame(&mut budget).unwrap().equals(&empty));
    assert!(cum.last(&mut budget).unwrap().is_none());
    assert!(cum.forming_bar().unwrap().bars().is_none());
    assert!(cum.forming_bar().unwrap().empty_raw_seed().is_some());
    assert!(cum.append(&empty, &mut budget).is_err());
    let next = DataFrame::new(
        vec!["volume".into()],
        vec![Column::i64(vec![2])],
        Some(
            Index::new(None, IndexKind::Datetime(vec![0].into(), Tz::Utc))
                .unwrap()
                .with_name(Some("time".into())),
        ),
    )
    .unwrap();
    cum.append(&next, &mut budget).unwrap();
    assert!(cum.last(&mut budget).unwrap().unwrap().equals(&next));
    let revised = DataFrame::new(
        vec!["volume".into()],
        vec![Column::i64(vec![3])],
        Some(
            Index::new(None, IndexKind::Datetime(vec![0].into(), Tz::Utc))
                .unwrap()
                .with_name(Some("time".into())),
        ),
    )
    .unwrap();
    cum.append(&revised, &mut budget).unwrap();
    assert!(cum.last(&mut budget).unwrap().unwrap().equals(&revised));
    assert!(cum.into_frame(&mut budget).unwrap().equals(&revised));
    assert!(cumulate(&empty, TimeFrame::Min5, &AggSpec::ohlcv())
        .unwrap()
        .equals(&empty));
    let plain = DataFrame::new(vec!["volume".into()], vec![Column::i64(vec![])], None).unwrap();
    assert!(Cumulator::from_frame(&plain, TimeFrame::Min5, AggSpec::ohlcv()).is_err());
    let text = DataFrame::new(
        vec!["volume".into()],
        vec![Column::str(vec![])],
        Some(Index::new(None, IndexKind::Datetime(vec![].into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    assert!(Cumulator::from_frame(&text, TimeFrame::Min5, AggSpec::ohlcv()).is_err());
}

#[test]
fn an_empty_cumulator_uses_its_seed_timezone_for_the_first_bucket() {
    let empty = DataFrame::new(
        vec!["volume".into()],
        vec![Column::i64(vec![])],
        Some(Index::new(None, IndexKind::Datetime(vec![].into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    let mut budget = MemoryBudget::host_default();
    let mut cum = Cumulator::from_frame(&empty, TimeFrame::Hour1, AggSpec::ohlcv()).unwrap();
    let next = DataFrame::new(
        vec!["volume".into()],
        vec![Column::i64(vec![2])],
        Some(
            Index::new(
                None,
                IndexKind::Datetime(vec![600_000_000_000].into(), Tz::fixed(1800).unwrap()),
            )
            .unwrap(),
        ),
    )
    .unwrap();
    cum.append(&next, &mut budget).unwrap();
    let out = cum.into_frame(&mut budget).unwrap();
    match out.index().kind() {
        IndexKind::Datetime(stamps, tz) => {
            assert_eq!(stamps.as_slice(), &[0]);
            assert_eq!(tz, &Tz::Utc);
        }
        _ => panic!("expected datetime index"), // LCOV_EXCL_LINE
    }
}

fn frame(
    times: &[&str],
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    vol: &[f64],
) -> DataFrame {
    let idx: Vec<i64> = times
        .iter()
        .map(|t| datetime::parse_ns(t).unwrap())
        .collect();
    DataFrame::new(
        vec![
            "open".into(),
            "high".into(),
            "low".into(),
            "close".into(),
            "volume".into(),
        ],
        vec![
            Column::f64(open.to_vec()),
            Column::f64(high.to_vec()),
            Column::f64(low.to_vec()),
            Column::f64(close.to_vec()),
            Column::f64(vol.to_vec()),
        ],
        Some(Index::new(None, IndexKind::Datetime(idx.into(), Tz::Utc)).unwrap()),
    )
    .unwrap()
}

fn sample() -> DataFrame {
    frame(
        &[
            "2020-01-01 00:00:00",
            "2020-01-01 00:01:00",
            "2020-01-01 00:02:00",
            "2020-01-01 00:03:00",
            "2020-01-01 00:04:00",
            "2020-01-01 00:05:00",
        ],
        &[10.0, 11.0, 12.0, 13.0, 14.0, 20.0],
        &[15.0, 16.0, 17.0, 18.0, 19.0, 25.0],
        &[5.0, 6.0, 7.0, 8.0, 9.0, 15.0],
        &[11.0, 12.0, 13.0, 14.0, 15.0, 21.0],
        &[100.0, 100.0, 100.0, 100.0, 100.0, 50.0],
    )
}

#[test]
fn cumulate_5m_aggregates_each_group() {
    let df = sample();
    let out = cumulate(&df, TimeFrame::Min5, &AggSpec::ohlcv()).unwrap();
    assert_eq!(out.height(), 2);
    assert_eq!(out.column("open").unwrap().as_f64().unwrap()[0], 10.0);
    assert_eq!(out.column("high").unwrap().as_f64().unwrap()[0], 19.0);
    assert_eq!(out.column("low").unwrap().as_f64().unwrap()[0], 5.0);
    assert_eq!(out.column("close").unwrap().as_f64().unwrap()[0], 15.0);
    assert_eq!(out.column("volume").unwrap().as_f64().unwrap()[0], 500.0);
    assert_eq!(out.column("open").unwrap().as_f64().unwrap()[1], 20.0);
    assert_eq!(out.column("volume").unwrap().as_f64().unwrap()[1], 50.0);
    match out.index().kind() {
        IndexKind::Datetime(v, _) => {
            assert_eq!(v[0], datetime::parse_ns("2020-01-01 00:00:00").unwrap());
            assert_eq!(v[1], datetime::parse_ns("2020-01-01 00:05:00").unwrap());
        }
        _ => panic!("expected DatetimeIndex"), // LCOV_EXCL_LINE
    }
}

#[test]
fn cumulate_is_idempotent() {
    let df = sample();
    let once = cumulate(&df, TimeFrame::Min5, &AggSpec::ohlcv()).unwrap();
    let twice = cumulate(&once, TimeFrame::Min5, &AggSpec::ohlcv()).unwrap();
    assert!(once.equals(&twice));
}

#[test]
fn incremental_matches_one_shot() {
    let df = sample();
    let one_shot = cumulate(&df, TimeFrame::Min5, &AggSpec::ohlcv()).unwrap();

    let mut budget = MemoryBudget::host_default();
    let mut cum = Cumulator::new(TimeFrame::Min5, AggSpec::ohlcv());
    for i in 0..df.height() {
        cum.append(&df.slice_rows_in_budget(i, i + 1, SliceMode::ReadOnly, &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut budget)
            .unwrap();
    }
    assert!(cum.frame(&mut budget).unwrap().equals(&one_shot));
}

#[test]
fn cumulator_empty_then_open_only() {
    let mut budget = MemoryBudget::host_default();
    let mut cum = Cumulator::new(TimeFrame::Min5, AggSpec::ohlcv());
    assert_eq!(cum.frame(&mut budget).unwrap().height(), 0);
    assert!(cum.last(&mut budget).unwrap().is_none());
    cum.append(&sample().slice_rows_in_budget(0, 2, SliceMode::ReadOnly, &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut budget)
        .unwrap();
    assert!(cum.last(&mut budget).unwrap().is_some());
    assert_eq!(cum.frame(&mut budget).unwrap().height(), 1);
}

#[test]
fn resend_replaces_last_bar_without_double_counting() {
    let mut budget = MemoryBudget::host_default();
    let mut cum = Cumulator::new(TimeFrame::Min5, AggSpec::ohlcv());
    cum.append(
        &frame(
            &["2020-01-01 00:00:00", "2020-01-01 00:01:00"],
            &[10.0, 11.0],
            &[12.0, 30.0],
            &[9.0, 9.5],
            &[11.0, 12.0],
            &[10.0, 5.0],
        ),
        &mut budget,
    )
    .unwrap();
    let resend = frame(
        &["2020-01-01 00:01:00"],
        &[12.0],
        &[13.5],
        &[9.5],
        &[12.9],
        &[8.0],
    );
    cum.append(&resend, &mut budget).unwrap();
    let bars = cum.forming_bar().unwrap().bars().unwrap();
    assert_eq!(bars.height(), 2);
    assert_eq!(bars.column("high").unwrap().as_f64().unwrap(), &[12.0, 13.5][..]);
    let out = cum.frame(&mut budget).unwrap();
    assert_eq!(out.column("high").unwrap().as_f64().unwrap(), &[13.5][..]);
    assert_eq!(out.column("volume").unwrap().as_f64().unwrap(), &[18.0][..]);
}

#[test]
fn closed_periods_accumulate_across_calls() {
    let df = sample();
    let mut budget = MemoryBudget::host_default();
    let mut cum = Cumulator::new(TimeFrame::Min1, AggSpec::ohlcv());
    cum.append(&df.slice_rows_in_budget(0, 3, SliceMode::ReadOnly, &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut budget)
        .unwrap();
    cum.append(&df.slice_rows_in_budget(3, 6, SliceMode::ReadOnly, &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut budget)
        .unwrap();
    assert!(cum
        .frame(&mut budget)
        .unwrap()
        .equals(&cumulate(&df, TimeFrame::Min1, &AggSpec::ohlcv()).unwrap()));
}

#[test]
fn a_rejected_append_changes_nothing() {
    let at = |s: &str| datetime::parse_ns(s).unwrap();
    let vol = |ts: &[i64], v: &[i64]| {
        DataFrame::new(
            vec!["volume".into()],
            vec![Column::i64(v.to_vec())],
            Some(Index::new(None, IndexKind::Datetime(ts.to_vec().into(), Tz::Utc)).unwrap()),
        )
        .unwrap()
    };
    let mut budget = MemoryBudget::host_default();
    let mut cum = Cumulator::new(TimeFrame::Min5, AggSpec::ohlcv());
    cum.append(&vol(&[at("2020-01-01 00:00:00")], &[i64::MAX]), &mut budget)
        .unwrap();
    let before = cum.frame(&mut budget).unwrap();
    let overflow = vol(&[at("2020-01-01 00:01:00"), at("2020-01-01 00:05:00")], &[1, 1]);
    assert!(matches!(cum.append(&overflow, &mut budget).unwrap_err(), VolasError::Overflow(_)));
    assert!(Index::new(None, IndexKind::Datetime(vec![i64::MIN].into(), Tz::Utc)).is_err());
    assert!(cum.frame(&mut budget).unwrap().equals(&before));
    cum.append(&vol(&[at("2020-01-01 00:06:00")], &[2]), &mut budget).unwrap();
    let out = cum.frame(&mut budget).unwrap();
    assert_eq!(out.column("volume").unwrap().as_i64().unwrap(), &[i64::MAX, 2][..]);
}

#[test]
fn empty_append_errors() {
    let mut budget = MemoryBudget::host_default();
    let mut cum = Cumulator::new(TimeFrame::Min5, AggSpec::ohlcv());
    let empty = DataFrame::new(
        vec!["open".into()],
        vec![Column::f64(vec![])],
        Some(Index::new(None, IndexKind::Datetime(vec![].into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    assert!(cum.append(&empty, &mut budget).is_err());
}

#[test]
fn non_datetime_index_errors() {
    let df = DataFrame::new(
        vec!["open".into()],
        vec![Column::f64(vec![1.0, 2.0])],
        None,
    )
    .unwrap();
    assert!(cumulate(&df, TimeFrame::Min5, &AggSpec::ohlcv()).is_err());
}

#[test]
fn aggregate_period_rejects_non_datetime_index() {
    let df = DataFrame::new(vec!["open".into()], vec![Column::f64(vec![1.0])], None).unwrap();
    assert!(aggregate_period(&df, &AggSpec::ohlcv(), TimeFrame::Min5, &Tz::Utc).is_err());
    let empty = frame(&[], &[], &[], &[], &[], &[]);
    let err = aggregate_period(&empty, &AggSpec::ohlcv(), TimeFrame::Min5, &Tz::Utc).unwrap_err();
    assert!(err.to_string().contains("no bars"), "{err}");
}

#[test]
fn aggregate_period_uses_the_grid_zone() {
    let bar = frame(&["2024-01-02 20:00:00"], &[1.0], &[1.0], &[1.0], &[1.0], &[1.0]);
    let sh = Tz::parse("+08:00").unwrap();
    let out = aggregate_period(&bar, &AggSpec::ohlcv(), TimeFrame::Day1, &sh).unwrap();
    match out.index().kind() {
        IndexKind::Datetime(v, tz) => {
            assert_eq!(
                v.as_slice(),
                &[datetime::parse_ns("2024-01-02 16:00:00").unwrap()]
            );
            assert_eq!(*tz, sh);
        }
        other => panic!("{other:?}"), // LCOV_EXCL_LINE
    }
}

#[test]
fn dst_fall_back_repeated_hour_is_two_bars() {
    let ny = Tz::parse("America/New_York").unwrap();
    let mut times = Vec::new();
    let mut t = datetime::parse_ns("2026-11-01 04:00:00").unwrap();
    while t < datetime::parse_ns("2026-11-01 08:00:00").unwrap() {
        times.push(t);
        t += 60_000_000_000;
    }
    let n = times.len();
    let df = DataFrame::new(
        vec!["volume".into()],
        vec![Column::f64(vec![1.0; n])],
        Some(Index::new(None, IndexKind::Datetime(times.into(), ny)).unwrap()),
    )
    .unwrap();
    let spec = AggSpec::ohlcv();
    let hourly = cumulate(&df, TimeFrame::Hour1, &spec).unwrap();
    let labels: Vec<i64> = match hourly.index().kind() {
        IndexKind::Datetime(v, _) => v.to_vec(),
        _ => unreachable!(), // LCOV_EXCL_LINE
    };
    let at = |s: &str| datetime::parse_ns(s).unwrap();
    assert_eq!(
        labels,
        vec![
            at("2026-11-01 04:00:00"),
            at("2026-11-01 05:00:00"),
            at("2026-11-01 06:00:00"),
            at("2026-11-01 07:00:00"),
        ]
    );
    assert_eq!(
        hourly.columns()[0].as_f64().unwrap(),
        &[60.0, 60.0, 60.0, 60.0][..]
    );
    assert_eq!(cumulate(&df, TimeFrame::Day1, &spec).unwrap().height(), 1);
}

#[test]
fn a_period_start_outside_the_range_is_an_error() {
    let df = DataFrame::new(
        vec!["volume".into()],
        vec![Column::f64(vec![1.0])],
        Some(Index::new(None, IndexKind::Datetime(vec![i64::MIN + 1].into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    let err = cumulate(&df, TimeFrame::Week1, &AggSpec::ohlcv()).unwrap_err();
    assert!(matches!(err, VolasError::Overflow(_)), "{err}");
}

#[test]
fn label_is_period_start_not_first_bar() {
    let df = frame(
        &[
            "2024-01-02 09:07:00",
            "2024-01-02 09:09:00",
            "2024-01-02 09:11:00",
        ],
        &[1.0, 2.0, 3.0],
        &[1.0, 2.0, 3.0],
        &[1.0, 2.0, 3.0],
        &[1.0, 2.0, 3.0],
        &[1.0, 1.0, 1.0],
    );
    let out = cumulate(&df, TimeFrame::Min5, &AggSpec::ohlcv()).unwrap();
    let labels: Vec<i64> = match out.index().kind() {
        IndexKind::Datetime(v, _) => v.to_vec(),
        _ => unreachable!(), // LCOV_EXCL_LINE
    };
    assert_eq!(
        labels,
        vec![
            datetime::parse_ns("2024-01-02 09:05:00").unwrap(),
            datetime::parse_ns("2024-01-02 09:10:00").unwrap(),
        ]
    );
}

#[test]
fn append_one_rollover_failure_preserves_forming_period_and_budget() {
    const SEC: i64 = 1_000_000_000;
    let spec = AggSpec::new(crate::Agg::Last, []);
    let make_bar = |ts: i64, payload: String| {
        DataFrame::new(
            vec!["label".into()],
            vec![Column::str(vec![payload])],
            Some(Index::new(None, IndexKind::Datetime(vec![ts].into(), Tz::Utc)).unwrap()),
        )
        .unwrap()
    };

    // Period 0 (closed) and period 1 (open) carry large string payloads;
    // period 2 (incoming) carries a tiny payload so fold_bar fits in a budget
    // that is too small to append period 1 into `self.closed`.
    let initial = DataFrame::new(
        vec!["label".into()],
        vec![Column::str(vec!["a".repeat(2048), "b".repeat(2048)])],
        Some(Index::new(None, IndexKind::Datetime(vec![0, SEC].into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    let mut budget = MemoryBudget::host_default();
    let mut cum = Cumulator::new(TimeFrame::Sec1, spec);
    cum.append(&initial, &mut budget).unwrap();
    assert!(cum.closed.is_some());

    let before_frame = cum.frame(&mut budget).unwrap();
    let before_open_key = cum.forming_bar().unwrap().open_key();
    let next = make_bar(2 * SEC, "c".into());

    // Measure the exact budget needed by `forming.fold_bar` alone on a clone.
    let mut probe_budget = MemoryBudget::host_default();
    let mut probe_forming = cum
        .forming_bar()
        .unwrap()
        .try_clone(&mut probe_budget)
        .unwrap();
    probe_forming.fold_bar(&next, 0, &mut probe_budget).unwrap();
    let fold_only_bytes = probe_budget.committed() as u64;

    // Tight budget: enough for `fold_bar` to materialize period 2, but not
    // enough for `closed.append_new_with_budget(&prev_row, ...)` to copy period 0 + 1.
    let mut tight = MemoryBudget::with_cap(Some(fold_only_bytes));
    let err = cum.append_one(&next, &mut tight).unwrap_err();
    assert!(matches!(err, VolasError::Memory(_)), "{err}");
    assert!(
        cum.frame(&mut budget).unwrap().equals(&before_frame),
        "failed rollover must not drop the previous open period"
    );
    assert_eq!(cum.forming_bar().unwrap().open_key(), before_open_key);
    assert_eq!(tight.committed(), 0);
}

#[test]
fn aggregate_period_named_releases_row_positions_and_rolls_back_on_failure() {
    let make_period = |n: usize| {
        DataFrame::new(
            vec!["x".into()],
            vec![Column::f64(vec![1.0; n])],
            Some(
                Index::new(
                    None,
                    IndexKind::Datetime((0..n as i64).collect::<Vec<_>>().into(), Tz::Utc),
                )
                .unwrap(),
            ),
        )
        .unwrap()
    };
    let spec = AggSpec::new(crate::Agg::Sum, []);

    // Failure rollback: 850B fits 100 * 8B row_positions but not the output frame + labels.
    let p100 = make_period(100);
    let mut tight = MemoryBudget::with_cap(Some(810));
    let err = super::aggregate_period_named(&p100, &spec, TimeFrame::Min1, &Tz::Utc, None, &mut tight)
        .unwrap_err();
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory, got {err}");
    assert_eq!(tight.committed(), 0, "failed aggregate_period_named must roll back row_positions");

    // Success non-leak: committed bytes must reflect only the 1-row output, independent of input height.
    let mut b_small = MemoryBudget::host_default();
    let _ = super::aggregate_period_named(&make_period(10), &spec, TimeFrame::Min1, &Tz::Utc, None, &mut b_small).unwrap();
    let mut b_large = MemoryBudget::host_default();
    let _ = super::aggregate_period_named(&make_period(1000), &spec, TimeFrame::Min1, &Tz::Utc, None, &mut b_large).unwrap();
    assert_eq!(
        b_large.committed(),
        b_small.committed(),
        "transient row_positions must not remain in committed()"
    );
}
