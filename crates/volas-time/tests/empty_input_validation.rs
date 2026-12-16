//! Table tests verifying that schema/dtype/spec validation runs before any
//! empty-input short-circuit across every public `volas-time` entry point.

#[path = "support/forming_bar.rs"]
mod forming_bar;

use forming_bar::{capture_batch, capture_checked, restore_raw_period};

use volas_core::{
    datetime, Column, DataFrame, Index, IndexKind, MemoryBudget, ReductionOptions, Tz, VolasError,
};
use volas_time::{aggregate_period, cumulate, Agg, AggSpec, Cumulator, FormingBar, TimeFrame};

const TF: TimeFrame = TimeFrame::Min5;

fn ts(s: &str) -> i64 {
    datetime::parse_ns(s).unwrap()
}

fn dt_index(stamps: &[i64], tz: Tz) -> Index {
    Index::new(Some("t".into()), IndexKind::Datetime(stamps.to_vec().into(), tz)).unwrap()
}

fn f64_frame(name: &str, stamps: &[i64], tz: Tz) -> DataFrame {
    let vals = vec![1.0; stamps.len()];
    DataFrame::new(vec![name.into()], vec![Column::f64(vals)], Some(dt_index(stamps, tz))).unwrap()
}

fn utf8_frame(name: &str, stamps: &[i64], tz: Tz) -> DataFrame {
    let vals = vec!["bad".to_string(); stamps.len()];
    DataFrame::new(vec![name.into()], vec![Column::str(vals)], Some(dt_index(stamps, tz))).unwrap()
}

fn range_f64_frame(name: &str, rows: usize) -> DataFrame {
    DataFrame::new(vec![name.into()], vec![Column::f64(vec![1.0; rows])], None).unwrap()
}

fn assert_same_error(case: &str, empty_res: Result<(), VolasError>, non_empty_res: Result<(), VolasError>) {
    let empty_err = empty_res.unwrap_err_or_panic(case, "empty");
    let non_empty_err = non_empty_res.unwrap_err_or_panic(case, "non-empty");
    assert_eq!(
        empty_err, non_empty_err,
        "{case}: empty input error ({empty_err:?}) must match non-empty input error ({non_empty_err:?})"
    );
}

trait UnwrapErrCase {
    fn unwrap_err_or_panic(self, case: &str, kind: &str) -> VolasError;
}

impl<T> UnwrapErrCase for Result<T, VolasError> {
    fn unwrap_err_or_panic(self, case: &str, kind: &str) -> VolasError {
        match self {
            Ok(_) => panic!("{case}: expected {kind} input to fail, but it succeeded"),
            Err(e) => e,
        }
    }
}

fn make_unseeded() -> FormingBar {
    let mut open = make_open();
    open.follow(None, None, None, &mut MemoryBudget::host_default()).unwrap();
    assert!(open.raw_bars_or_seed().is_none());
    open
}

fn make_empty_seed() -> FormingBar {
    let seed = f64_frame("volume", &[], Tz::Utc);
    restore_raw_period(TF, AggSpec::ohlcv(), &seed, &mut MemoryBudget::host_default()).unwrap()
}

fn make_open() -> FormingBar {
    let bars = f64_frame("volume", &[ts("2024-01-01 00:00:00")], Tz::Utc);
    FormingBar::from_bars(bars, TF, AggSpec::ohlcv(), &mut MemoryBudget::host_default()).unwrap()
}

#[test]
fn table_empty_and_non_empty_bad_inputs_match_across_volas_time() {
    let t0 = ts("2024-01-01 00:00:00");
    let t1 = ts("2024-01-01 00:01:00");
    let t_next = ts("2024-01-01 00:05:00");

    let empty_utf8_vol = utf8_frame("volume", &[], Tz::Utc);
    let one_utf8_vol = utf8_frame("volume", &[t1], Tz::Utc);
    let next_utf8_vol = utf8_frame("volume", &[t_next], Tz::Utc);

    let empty_extra = f64_frame("bogus", &[], Tz::Utc);
    let one_extra = f64_frame("bogus", &[t1], Tz::Utc);
    let next_extra = f64_frame("bogus", &[t_next], Tz::Utc);

    let empty_range = range_f64_frame("volume", 0);
    let one_range = range_f64_frame("volume", 1);

    let empty_naive = f64_frame("volume", &[], Tz::Naive);
    let one_naive = f64_frame("volume", &[t1], Tz::Naive);

    let spec = AggSpec::ohlcv();

    // 1. Agg::reduce
    let str_col = Column::str(vec!["a".into()]);
    assert_same_error(
        "Agg::reduce(Sum, str)",
        Agg::Sum.reduce(&str_col, &[], ReductionOptions::default()).map(|_| ()),
        Agg::Sum.reduce(&str_col, &[0], ReductionOptions::default()).map(|_| ()),
    );

    // 2. AggSpec::check
    assert_same_error(
        "AggSpec::check(utf8 volume)",
        spec.check(&empty_utf8_vol),
        spec.check(&one_utf8_vol),
    );

    // 3. Cumulator::from_frame & cumulate
    for (label, empty_df, non_empty_df) in [
        ("utf8 volume", &empty_utf8_vol, &one_utf8_vol),
        ("range index", &empty_range, &one_range),
    ] {
        assert_same_error(
            &format!("Cumulator::from_frame({label})"),
            Cumulator::from_frame(empty_df, TF, spec.clone()).map(|_| ()),
            Cumulator::from_frame(non_empty_df, TF, spec.clone()).map(|_| ()),
        );
        assert_same_error(
            &format!("cumulate({label})"),
            cumulate(empty_df, TF, &spec).map(|_| ()),
            cumulate(non_empty_df, TF, &spec).map(|_| ()),
        );
    }

    // 4. Cumulator::append (fresh + open)
    for (label, empty_df, non_empty_df) in [
        ("fresh utf8 volume", &empty_utf8_vol, &one_utf8_vol),
        ("fresh range index", &empty_range, &one_range),
    ] {
        let mut c1 = Cumulator::new(TF, spec.clone());
        let mut c2 = Cumulator::new(TF, spec.clone());
        assert_same_error(
            &format!("Cumulator::append({label})"),
            c1.append(empty_df, &mut MemoryBudget::host_default()),
            c2.append(non_empty_df, &mut MemoryBudget::host_default()),
        );
    }
    for (label, empty_df, non_empty_df) in [
        ("open utf8 volume", &empty_utf8_vol, &one_utf8_vol),
        ("open extra col", &empty_extra, &one_extra),
    ] {
        let seed = f64_frame("volume", &[t0], Tz::Utc);
        let mut c1 = Cumulator::from_frame(&seed, TF, spec.clone()).unwrap();
        let mut c2 = Cumulator::from_frame(&seed, TF, spec.clone()).unwrap();
        assert_same_error(
            &format!("Cumulator::append({label})"),
            c1.append(empty_df, &mut MemoryBudget::host_default()),
            c2.append(non_empty_df, &mut MemoryBudget::host_default()),
        );
    }

    // 5. aggregate_period
    for (label, empty_df, non_empty_df) in [
        ("utf8 volume", &empty_utf8_vol, &one_utf8_vol),
        ("range index", &empty_range, &one_range),
    ] {
        assert_same_error(
            &format!("aggregate_period({label})"),
            aggregate_period(empty_df, &spec, TF, &Tz::Utc).map(|_| ()),
            aggregate_period(non_empty_df, &spec, TF, &Tz::Utc).map(|_| ()),
        );
    }

    // 6. FormingBar::from_bars
    for (label, empty_df, non_empty_df) in [
        ("utf8 volume", &empty_utf8_vol, &one_utf8_vol),
        ("range index", &empty_range, &one_range),
    ] {
        assert_same_error(
            &format!("FormingBar::from_bars({label})"),
            FormingBar::from_bars(empty_df.clone(), TF, spec.clone(), &mut MemoryBudget::host_default()).map(|_| ()),
            FormingBar::from_bars(non_empty_df.clone(), TF, spec.clone(), &mut MemoryBudget::host_default()).map(|_| ()),
        );
    }

    // 7. FormingBar::from_cumulated admits open bars and empty raw seeds
    for (label, empty_df, non_empty_df) in [
        ("open_bars utf8 volume", &empty_utf8_vol, &one_utf8_vol),
        ("open_bars range index", &empty_range, &one_range),
    ] {
        assert_same_error(
            &format!("restore_raw_period({label})"),
            restore_raw_period(TF, spec.clone(), empty_df, &mut MemoryBudget::host_default()).map(|_| ()),
            restore_raw_period(TF, spec.clone(), non_empty_df, &mut MemoryBudget::host_default()).map(|_| ()),
        );
    }

    // 8. FormingBar::seeded / reseeded / relabelled
    let open_fb = make_open();
    let on_grid_utf8 = utf8_frame("volume", &[t0], Tz::Utc);
    assert_same_error(
        "FormingBar::seeded(utf8 volume)",
        FormingBar::seeded(TF, spec.clone(), &empty_utf8_vol, &mut MemoryBudget::host_default()).map(|_| ()),
        FormingBar::seeded(TF, spec.clone(), &on_grid_utf8, &mut MemoryBudget::host_default()).map(|_| ()),
    );
    assert_same_error(
        "FormingBar::seeded(range index)",
        FormingBar::seeded(TF, spec.clone(), &empty_range, &mut MemoryBudget::host_default()).map(|_| ()),
        FormingBar::seeded(TF, spec.clone(), &one_range, &mut MemoryBudget::host_default()).map(|_| ()),
    );
    assert_same_error(
        "FormingBar::reseeded(utf8 volume)",
        open_fb.reseeded(&empty_utf8_vol, &mut MemoryBudget::host_default()).map(|_| ()),
        open_fb.reseeded(&on_grid_utf8, &mut MemoryBudget::host_default()).map(|_| ()),
    );
    assert_same_error(
        "FormingBar::relabelled(utf8 volume)",
        open_fb.relabelled(&empty_utf8_vol, &mut MemoryBudget::host_default()).map(|_| ()),
        open_fb.relabelled(&on_grid_utf8, &mut MemoryBudget::host_default()).map(|_| ()),
    );

    // Batch publication across unseeded, empty-seed and open states.
    type StateBuilder = (&'static str, fn() -> FormingBar);
    let states: [StateBuilder; 3] = [
        ("Unseeded", make_unseeded),
        ("EmptySeed", make_empty_seed),
        ("Open", make_open),
    ];
    for (state_name, make_fb) in states {
        let mut cases: Vec<(&str, &DataFrame, &DataFrame)> = vec![
            ("utf8 volume", &empty_utf8_vol, &one_utf8_vol),
            ("range index", &empty_range, &one_range),
            ("tz awareness mismatch", &empty_naive, &one_naive),
        ];
        if state_name != "Unseeded" {
            cases.push(("extra col", &empty_extra, &one_extra));
        }
        for (case_name, empty_df, non_empty_df) in cases {
            let tag = format!("{state_name}/{case_name}");
            let mut b1 = MemoryBudget::host_default();
            let mut b2 = MemoryBudget::host_default();
            assert_same_error(
                &format!("fold_batch({tag})"),
                capture_batch(&mut make_fb(), empty_df, &Tz::Utc, Some("t"), &mut b1).map(|_| ()),
                capture_batch(&mut make_fb(), non_empty_df, &Tz::Utc, Some("t"), &mut b2).map(|_| ()),
            );
            assert_eq!(b1.committed(), 0, "fold_batch({tag}) empty failure leaked budget");

            let mut b3 = MemoryBudget::host_default();
            let mut b4 = MemoryBudget::host_default();
            assert_same_error(
                &format!("batch callback validation ({tag})"),
                capture_checked(&mut make_fb(), empty_df, &Tz::Utc, Some("t"), &mut b3, |_, _| Ok(()))
                    .map(|_| ()),
                capture_checked(&mut make_fb(), non_empty_df, &Tz::Utc, Some("t"), &mut b4, |_, _| Ok(()))
                    .map(|_| ()),
            );
            assert_eq!(b3.committed(), 0, "batch callback validation ({tag}) empty failure leaked budget");

            let mut b5 = MemoryBudget::host_default();
            let mut b6 = MemoryBudget::host_default();
            let mut published = false;
            let r_empty = make_fb().fold_batch_into(
                &mut (),
                empty_df,
                &Tz::Utc,
                Some("t"),
                &mut b5,
                |_, _, _| Ok(()),
                |_, _, _, _| {
                    published = true;
                    Ok(())
                },
                |e| e,
            );
            assert!(!published, "fold_batch_into({tag}) must not publish on empty error");
            assert_eq!(b5.committed(), 0, "fold_batch_into({tag}) empty failure leaked budget");
            let r_non_empty = make_fb().fold_batch_into(
                &mut (),
                non_empty_df,
                &Tz::Utc,
                Some("t"),
                &mut b6,
                |_, _, _| Ok(()),
                |_, _, _, _| Ok(()),
                |e| e,
            );
            assert_same_error(&format!("fold_batch_into({tag})"), r_empty, r_non_empty);
        }
    }

    // 10. FormingBar::fold_bar & rollover across Unseeded, EmptySeed, Open
    for (state_name, make_fb) in states {
        let mut cases: Vec<(&str, &DataFrame, &DataFrame)> = vec![
            ("utf8 volume", &empty_utf8_vol, &next_utf8_vol),
            ("range index", &empty_range, &one_range),
        ];
        if state_name != "Unseeded" {
            cases.push(("extra col", &empty_extra, &next_extra));
        }
        for (case_name, empty_df, non_empty_df) in cases {
            let tag = format!("{state_name}/{case_name}");
            assert_same_error(
                &format!("fold_bar({tag})"),
                make_fb().fold_bar(empty_df, 0, &mut MemoryBudget::host_default()).map(|_| ()),
                make_fb().fold_bar(non_empty_df, 0, &mut MemoryBudget::host_default()).map(|_| ()),
            );
            assert_same_error(
                &format!("rollover({tag})"),
                make_fb().rollover(empty_df, 0, &mut MemoryBudget::host_default()).map(|_| ()),
                make_fb().rollover(non_empty_df, 0, &mut MemoryBudget::host_default()).map(|_| ()),
            );
        }
    }

    // 11. FormingBar::follow & projected
    assert_same_error(
        "FormingBar::follow(utf8 volume)",
        make_open()
            .follow(None, None, Some(&empty_utf8_vol), &mut MemoryBudget::host_default()),
        make_open().follow(
            Some(&f64_frame("volume", &[t0], Tz::Utc)),
            Some(&utf8_frame("volume", &[t0], Tz::Utc)),
            None,
            &mut MemoryBudget::host_default(),
        ),
    );
    assert_same_error(
        "FormingBar::projected(utf8 volume)",
        make_open()
            .projected(&empty_utf8_vol, &mut MemoryBudget::host_default())
            .map(|_| ()),
        make_open()
            .projected(&utf8_frame("volume", &[t0], Tz::Utc), &mut MemoryBudget::host_default())
            .map(|_| ()),
    );

    // 12. FormingBar::admit_restored_header & from_restored
    assert_same_error(
        "FormingBar::admit_restored_header(utf8 volume)",
        FormingBar::admit_restored_header(false, Some(&Tz::Utc), None, &empty_utf8_vol, TF, &spec, false)
            .map(|_| ()),
        FormingBar::admit_restored_header(true, Some(&Tz::Utc), Some(t0), &on_grid_utf8, TF, &spec, true)
            .map(|_| ()),
    );
    assert_same_error(
        "FormingBar::from_restored(utf8 volume)",
        FormingBar::from_restored(TF, spec.clone(), empty_utf8_vol.clone(), t0, None, &mut MemoryBudget::host_default())
            .map(|_| ()),
        FormingBar::from_restored(TF, spec.clone(), on_grid_utf8.clone(), t0, None, &mut MemoryBudget::host_default())
            .map(|_| ()),
    );
}

#[test]
fn restoration_rejects_invalid_empty_raw_schemas() {
    let spec = AggSpec::ohlcv();

    // Bad dtype on empty_raw_seed -> DType
    let bad_dtype_seed = utf8_frame("volume", &[], Tz::Utc);
    let err = restore_raw_period(TF, spec.clone(), &bad_dtype_seed, &mut MemoryBudget::host_default())
        .err()
        .expect("utf8 volume empty_raw_seed must be rejected");
    assert!(matches!(err, VolasError::DType(_)), "expected DType, got {err:?}");

    // Non-DatetimeIndex on empty_raw_seed -> DType
    let bad_index_seed = range_f64_frame("volume", 0);
    let err = restore_raw_period(TF, spec.clone(), &bad_index_seed, &mut MemoryBudget::host_default())
        .err()
        .expect("range-indexed empty_raw_seed must be rejected");
    assert!(matches!(err, VolasError::DType(_)), "expected DType, got {err:?}");

}

#[test]
fn rust_aggregation_entries_reject_explicit_unknown_columns() {
    let frame = |labels: &[i64]| {
        DataFrame::new(
            vec!["volume".into()],
            vec![Column::f64(vec![2.0; labels.len()])],
            Some(Index::new(None, IndexKind::Datetime(labels.to_vec().into(), Tz::Utc)).unwrap()),
        ).unwrap()
    };
    for labels in [&[][..], &[0][..]] {
        let rows = frame(labels);
        let spec = AggSpec::new(Agg::Last, [("volum".to_owned(), Agg::Sum)]);
        assert!(matches!(Cumulator::from_frame(&rows, TF, spec.clone()),
            Err(VolasError::Value(message)) if message.contains("\"volum\"")));
        let mut budget = MemoryBudget::host_default();
        assert!(matches!(FormingBar::from_restored(TF, spec, rows, 0, None, &mut budget),
            Err(VolasError::Value(message)) if message.contains("\"volum\"")));
        assert_eq!(budget.committed(), 0);
    }
    let only_volume = frame(&[0]);
    let sum = cumulate(&only_volume, TF, &AggSpec::ohlcv()).unwrap();
    assert_eq!(sum.column("volume").unwrap().as_f64().unwrap(), [2.0]);
}

#[test]
fn an_explicit_override_for_an_absent_column_is_rejected_at_every_time_entry() {
    for (name, agg) in [("typo", Agg::Max), ("open", Agg::First)] {
        let mut spec = AggSpec::ohlcv();
        spec.set(name, agg);
        let expected = VolasError::Value(format!("aggregation spec: column {name:?} is not in the input frame"));
        for stamps in [&[][..], &[0_i64][..]] {
            let frame = f64_frame("close", stamps, Tz::Utc);
            let mut budget = MemoryBudget::host_default();
            assert_eq!(cumulate(&frame, TF, &spec).unwrap_err(), expected);
            assert_eq!(aggregate_period(&frame, &spec, TF, &Tz::Utc).unwrap_err(), expected);
            assert_eq!(FormingBar::seeded(TF, spec.clone(), &frame, &mut budget).err(), Some(expected.clone()));
            let mut cumulator = Cumulator::new(TF, spec.clone());
            assert_eq!(cumulator.append(&frame, &mut budget).unwrap_err(), expected);
            assert_eq!(budget.committed(), 0);
    }
    }
}

#[test]
fn bound_append_pads_omitted_overrides_and_casts_before_aggregation() {
    use volas_core::DType;

    let start = DataFrame::new(
        vec!["close".into(), "volume".into()],
        vec![Column::f64(vec![1.0]), Column::f64(vec![5.0])],
        Some(dt_index(&[0], Tz::Utc)),
    ).unwrap();
    let mut spec = AggSpec::ohlcv();
    spec.set("volume", Agg::Sum);
    for ticks in [&[1][..], &[1, 2][..]] {
        let mut budget = MemoryBudget::host_default();
        let mut cum = Cumulator::from_frame_in_budget(&start, TF, spec.clone(), &mut budget).unwrap();
        let narrow = f64_frame("close", ticks, Tz::Utc);
        cum.append(&narrow, &mut budget).unwrap();
        let open = cum.forming_bar().unwrap().bars().unwrap();
        let volume = open.column("volume").unwrap();
        assert_eq!(volume.dtype(), DType::F64);
        assert_eq!(open.height(), 1 + ticks.len());
        assert!((1..open.height()).all(|row| !volume.is_valid(row)));
        assert_eq!(cum.last(&mut budget).unwrap().unwrap().column("volume").unwrap().get_f64(0), 5.0);

        let incoming = DataFrame::new(
            vec!["close".into(), "volume".into()],
            vec![Column::f64(vec![4.0]), Column::bool(vec![true])],
            Some(dt_index(&[3], Tz::Utc)),
        ).unwrap();
        cum.append(&incoming, &mut budget).unwrap();
        let row = cum.last(&mut budget).unwrap().unwrap();
        assert_eq!(row.column("close").unwrap().get_f64(0), 4.0);
        assert_eq!(row.column("volume").unwrap().get_f64(0), 6.0);
        let before = budget.committed();
        let extra = f64_frame("extra", &[4], Tz::Utc);
        assert!(matches!(
            cum.append(&extra, &mut budget),
            Err(VolasError::Value(message)) if message.contains("not in the target frame")
        ));
        assert_eq!(budget.committed(), before);
        assert_eq!(cum.forming_bar().unwrap().last_ts(), Some(3));
    }

    let empty = start.slice_rows_in_budget(0, 0, volas_core::SliceMode::ReadOnly, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let mut budget = MemoryBudget::host_default();
    let mut cum = Cumulator::from_frame_in_budget(&empty, TF, spec, &mut budget).unwrap();
    assert!(cum.forming_bar().unwrap().empty_raw_seed().unwrap().equals(&empty));
    cum.append(&f64_frame("close", &[1, 2], Tz::Utc), &mut budget).unwrap();
    let raw = cum.forming_bar().unwrap().bars().unwrap();
    assert_eq!(raw.column("volume").unwrap().dtype(), DType::F64);
    assert_eq!(raw.column("volume").unwrap().null_count(), 2);
    assert!(!cum.last(&mut budget).unwrap().unwrap().column("volume").unwrap().is_valid(0));

}

#[test]
fn empty_bound_append_validates_without_padding_a_missing_column() {
    let raw = DataFrame::new(
        vec!["close".into(), "label".into()],
        vec![Column::f64(vec![]), Column::str(vec![])],
        Some(dt_index(&[], Tz::Utc)),
    ).unwrap();
    let mut source = MemoryBudget::host_default();
    let mut cum = Cumulator::from_frame_in_budget(&raw, TF, AggSpec::ohlcv(), &mut source).unwrap();
    let mut zero = MemoryBudget::with_cap(Some(0));
    let narrow = f64_frame("close", &[], Tz::Utc);
    assert!(matches!(
        cum.append(&narrow, &mut zero),
        Err(VolasError::Value(message)) if message == "the data frame to be appended is empty"
    ));
    assert_eq!(zero.committed(), 0);
    assert!(cum.forming_bar().unwrap().empty_raw_seed().unwrap().equals(&raw));
    let narrow = f64_frame("close", &[1, 2], Tz::Utc);
    cum.append(&narrow, &mut source).unwrap();
    let held = cum.forming_bar().unwrap().bars().unwrap();
    assert_eq!(held.height(), 2);
    assert_eq!(held.column("label").unwrap().dtype(), volas_core::DType::Utf8);
    assert_eq!(held.column("label").unwrap().null_count(), 2);
}

#[test]
fn resent_rows_clear_omitted_columns_and_reject_additional_columns() {
    let raw = DataFrame::new(
        vec!["close".into(), "volume".into()],
        vec![Column::f64(vec![1., 2.]), Column::f64(vec![5., 7.])],
        Some(dt_index(&[0, 1], Tz::Utc)),
    ).unwrap();
    let resend = DataFrame::new(
        vec!["close".into()], vec![Column::f64(vec![4.])], Some(dt_index(&[1], Tz::Utc)),
    ).unwrap();
    for bulk in [false, true] {
        let mut budget = MemoryBudget::host_default();
        let mut forming = FormingBar::from_bars(raw.clone(), TF, AggSpec::ohlcv(), &mut budget).unwrap();
        let row = if bulk {
            let mut incoming = resend.clone();
            incoming.append(&f64_frame("close", &[2], Tz::Utc)).unwrap();
            let (row, replaces) = capture_batch(&mut forming, &incoming, &Tz::Utc, None, &mut budget).unwrap();
            assert!(replaces);
            row
        } else {
            let volas_time::FoldOutcome::Updated { row, replaced_last_fine: true } =
                forming.fold_bar(&resend, 0, &mut budget).unwrap()
            else { panic!("expected a same-period resend"); };
            row
        };
        let held = forming.bars().unwrap();
        assert_eq!(held.height(), if bulk { 3 } else { 2 });
        assert_eq!(held.index().label_at(1), volas_core::Label::I64(1));
        assert_eq!(held.column("close").unwrap().get_f64(1), 4.);
        assert!(!held.column("volume").unwrap().is_valid(1));
        assert_eq!(row.column("volume").unwrap().as_f64().unwrap(), [5.]);
        let before = held.clone();
        let committed = budget.committed();
        let extra = f64_frame("extra", &[2], Tz::Utc);
        assert!(matches!(forming.fold_bar(&extra, 0, &mut budget), Err(VolasError::Value(message))
            if message.contains("not in the target frame")));
        assert!(forming.bars().unwrap().equals(&before));
        assert_eq!(budget.committed(), committed);
    }
}
