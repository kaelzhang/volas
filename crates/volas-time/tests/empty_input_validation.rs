//! Table tests verifying that schema/dtype/spec validation runs before any
//! empty-input short-circuit across every public `volas-time` entry point.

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

fn range_utf8_frame(name: &str, rows: usize) -> DataFrame {
    DataFrame::new(
        vec![name.into()],
        vec![Column::str(vec!["bad".to_string(); rows])],
        None,
    )
    .unwrap()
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
    FormingBar::from_cumulated(TF, AggSpec::ohlcv(), None, None).unwrap()
}

fn make_empty_seed() -> FormingBar {
    let seed = f64_frame("volume", &[], Tz::Utc);
    FormingBar::from_cumulated(TF, AggSpec::ohlcv(), None, Some(seed)).unwrap()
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

    // 7. FormingBar::from_cumulated (open_bars = Some)
    for (label, empty_df, non_empty_df) in [
        ("open_bars utf8 volume", &empty_utf8_vol, &one_utf8_vol),
        ("open_bars range index", &empty_range, &one_range),
    ] {
        assert_same_error(
            &format!("FormingBar::from_cumulated({label})"),
            FormingBar::from_cumulated(TF, spec.clone(), Some(empty_df.clone()), None).map(|_| ()),
            FormingBar::from_cumulated(TF, spec.clone(), Some(non_empty_df.clone()), None).map(|_| ()),
        );
    }

    // 8. FormingBar::seeded / reseeded / relabelled
    let open_fb = make_open();
    let on_grid_utf8 = utf8_frame("volume", &[t0], Tz::Utc);
    assert_same_error(
        "FormingBar::seeded(utf8 volume)",
        FormingBar::seeded(TF, spec.clone(), &empty_utf8_vol).map(|_| ()),
        FormingBar::seeded(TF, spec.clone(), &on_grid_utf8).map(|_| ()),
    );
    assert_same_error(
        "FormingBar::seeded(range index)",
        FormingBar::seeded(TF, spec.clone(), &empty_range).map(|_| ()),
        FormingBar::seeded(TF, spec.clone(), &one_range).map(|_| ()),
    );
    assert_same_error(
        "FormingBar::reseeded(utf8 volume)",
        open_fb.reseeded(&empty_utf8_vol).map(|_| ()),
        open_fb.reseeded(&on_grid_utf8).map(|_| ()),
    );
    assert_same_error(
        "FormingBar::relabelled(utf8 volume)",
        open_fb.relabelled(&empty_utf8_vol).map(|_| ()),
        open_fb.relabelled(&on_grid_utf8).map(|_| ()),
    );

    // 9. FormingBar::fold_batch / fold_batch_checked / fold_batch_into across all 3 states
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
                make_fb().fold_batch(empty_df, &Tz::Utc, Some("t"), &mut b1).map(|_| ()),
                make_fb().fold_batch(non_empty_df, &Tz::Utc, Some("t"), &mut b2).map(|_| ()),
            );
            assert_eq!(b1.committed(), 0, "fold_batch({tag}) empty failure leaked budget");

            let mut b3 = MemoryBudget::host_default();
            let mut b4 = MemoryBudget::host_default();
            assert_same_error(
                &format!("fold_batch_checked({tag})"),
                make_fb()
                    .fold_batch_checked(empty_df, &Tz::Utc, Some("t"), &mut b3, |_, _| Ok(()))
                    .map(|_| ()),
                make_fb()
                    .fold_batch_checked(non_empty_df, &Tz::Utc, Some("t"), &mut b4, |_, _| Ok(()))
                    .map(|_| ()),
            );
            assert_eq!(b3.committed(), 0, "fold_batch_checked({tag}) empty failure leaked budget");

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
        FormingBar::from_restored(&empty_utf8_vol, TF, spec.clone(), None, Some(empty_utf8_vol.clone()))
            .map(|_| ()),
        FormingBar::from_restored(&on_grid_utf8, TF, spec.clone(), Some(on_grid_utf8.clone()), None)
            .map(|_| ()),
    );
}

#[test]
fn from_cumulated_validates_empty_raw_seed_and_mutual_exclusion() {
    let spec = AggSpec::ohlcv();
    let t0 = ts("2024-01-01 00:00:00");

    // Bad dtype on empty_raw_seed -> DType
    let bad_dtype_seed = utf8_frame("volume", &[], Tz::Utc);
    let err = FormingBar::from_cumulated(TF, spec.clone(), None, Some(bad_dtype_seed))
        .err()
        .expect("utf8 volume empty_raw_seed must be rejected");
    assert!(matches!(err, VolasError::DType(_)), "expected DType, got {err:?}");

    // Non-DatetimeIndex on empty_raw_seed -> Value
    let bad_index_seed = range_f64_frame("volume", 0);
    let err = FormingBar::from_cumulated(TF, spec.clone(), None, Some(bad_index_seed))
        .err()
        .expect("range-indexed empty_raw_seed must be rejected");
    assert!(matches!(err, VolasError::Value(_)), "expected Value, got {err:?}");

    // Non-empty frame passed as empty_raw_seed -> Value (and bad dtype + non-empty -> DType)
    let non_empty_seed = f64_frame("volume", &[t0], Tz::Utc);
    let err = FormingBar::from_cumulated(TF, spec.clone(), None, Some(non_empty_seed.clone()))
        .err()
        .expect("non-empty empty_raw_seed must be rejected");
    assert!(matches!(err, VolasError::Value(_)), "expected Value, got {err:?}");

    let non_empty_bad_seed = range_utf8_frame("volume", 1);
    assert!(
        FormingBar::from_cumulated(TF, spec.clone(), None, Some(non_empty_bad_seed)).is_err(),
        "non-empty range-indexed utf8 empty_raw_seed must be rejected"
    );

    // Both open_bars and empty_raw_seed -> Value
    let valid_seed = f64_frame("volume", &[], Tz::Utc);
    let err = FormingBar::from_cumulated(TF, spec, Some(non_empty_seed), Some(valid_seed))
        .err()
        .expect("both open_bars and empty_raw_seed must be rejected");
    assert!(matches!(err, VolasError::Value(_)), "expected Value, got {err:?}");
}
