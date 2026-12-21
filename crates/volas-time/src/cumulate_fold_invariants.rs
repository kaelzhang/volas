use crate::{aggregate_period, cumulate, AggSpec, CombineOp, Cumulator, TimeFrame};
use volas_core::budget::MemoryBudget;
use volas_core::{Column, ColumnView, DataFrame, Index, SliceMode, Tz, Validity, VolasError};

const MINUTE: i64 = 60_000_000_000;

fn frame(stamps: &[i64], columns: Vec<Column>) -> DataFrame {
    DataFrame::new(
        (0..columns.len()).map(|i| format!("v{i}")).collect(),
        columns,
        Some(
            Index::new(
                None,
                volas_core::IndexKind::Datetime(stamps.to_vec().into(), Tz::Utc),
            )
            .unwrap()
            .with_name(Some("time".into())),
        ),
    )
    .unwrap()
}

fn spec(agg: CombineOp, count: usize) -> AggSpec {
    let mut spec = AggSpec::ohlcv();
    for i in 0..count {
        spec.set(format!("v{i}"), agg);
    }
    spec
}

fn same_bits(got: &DataFrame, want: &DataFrame) {
    assert_eq!(got.index(), want.index());
    assert_eq!(got.names(), want.names());
    for (got, want) in got.columns().iter().zip(want.columns()) {
        assert_eq!(got.dtype(), want.dtype());
        assert!(got.equals(want), "{got:?} != {want:?}");
        match (got.view(), want.view()) {
            (ColumnView::F64(a, _), ColumnView::F64(b, _)) => assert_eq!(
                a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                b.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            ),
            (ColumnView::F32(a, _), ColumnView::F32(b, _)) => assert_eq!(
                a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                b.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            ),
            _ => {}
        }
    }
}

fn columns() -> Vec<Column> {
    let valid =
        Validity::from_valid_iter(8, [true, true, false, true, true, true, true, true]).unwrap();
    vec![
        Column::f64(vec![1e20, 3., f64::NAN, 4., -0., 0., -1e20, 1.]),
        Column::f32(vec![1e20, 3., f32::NAN, 4., -0., 0., -1e20, 1.]),
        Column::i64_with(vec![1, 3, i64::MAX, 4, 5, 6, 7, 8], valid.clone()).unwrap(),
        Column::i32_with(vec![1, 3, i32::MIN, 4, 5, 6, 7, 8], valid.clone()).unwrap(),
        {
            let values = vec![8, 7, i64::MIN, 5, 4, 3, 2, 1];
            let valid = Validity::from_valid_iter(
                values.len(),
                values.iter().map(|&value| value != i64::MIN),
            )
            .unwrap();
            Column::datetime_with(values, valid).unwrap()
        },
        Column::bool_with(
            vec![true, false, true, false, true, false, true, false],
            valid.clone(),
        )
        .unwrap(),
        Column::str_with(
            vec![
                "a".into(),
                "长".into(),
                String::new(),
                "four".into(),
                "".into(),
                "z".into(),
                "longer text".into(),
                "last".into(),
            ],
            valid.clone(),
        )
        .unwrap(),
    ]
}

#[test]
fn column_builders_match_the_period_fold_for_every_dtype_and_aggregator() {
    for agg in [
        CombineOp::Keep,
        CombineOp::Replace,
        CombineOp::Max,
        CombineOp::Min,
        CombineOp::Sum,
        CombineOp::Count,
    ] {
        for col in columns() {
            let kept = col.take(&[1, 3, 4, 5, 6, 7]).unwrap();
            let df = frame(
                &[0, MINUTE, 5 * MINUTE, 6 * MINUTE, 7 * MINUTE, 10 * MINUTE],
                vec![kept],
            );
            let spec = spec(agg, 1);
            if !agg.supports(df.columns()[0].dtype()) {
                assert!(cumulate(&df, TimeFrame::Min5, &spec).is_err());
                continue;
            }
            let mut want = aggregate_period(
                &df.slice_rows_funded(0, 2, SliceMode::ReadOnly, &MemoryBudget::tracked())
                    .unwrap(),
                &spec,
                TimeFrame::Min5,
                &Tz::Utc,
            )
            .unwrap();
            for (a, b) in [(2, 5), (5, 6)] {
                want.append_new_funded(
                    &aggregate_period(
                        &df.slice_rows_funded(a, b, SliceMode::ReadOnly, &MemoryBudget::tracked())
                            .unwrap(),
                        &spec,
                        TimeFrame::Min5,
                        &Tz::Utc,
                    )
                    .unwrap(),
                    &MemoryBudget::tracked(),
                )
                .unwrap();
            }
            same_bits(&cumulate(&df, TimeFrame::Min5, &spec).unwrap(), &want);
            let mut budget = MemoryBudget::tracked();
            let mut live = Cumulator::new(TimeFrame::Min5, spec.clone());
            live.append(&df, &mut budget).unwrap();
            let snapshot = live.frame(&mut budget).unwrap();
            let (owned, forming) = live.into_parts(&mut budget).unwrap();
            same_bits(&owned, &snapshot);
            assert!(forming.is_some_and(|f| f.bars().is_some()));
        }
    }
}

#[test]
fn grouped_reductions_keep_missing_endpoints_and_the_first_failure_position() {
    let rows = [vec![0, 1, 2, 3], vec![4, 5, 6, 7]];
    for col in columns() {
        for agg in [
            CombineOp::Keep,
            CombineOp::Replace,
            CombineOp::Sum,
            CombineOp::Max,
            CombineOp::Min,
        ] {
            let got = volas_core::RowGroups::new(&rows, col.len())
                .unwrap()
                .reduce(&col, agg);
            if !agg.supports(col.dtype()) {
                assert_eq!(got.unwrap_err().0, 0);
                continue;
            }
            let budget = MemoryBudget::tracked();
            let mut want = col
                .reduce_selection_funded(agg, &rows[0], Default::default(), &budget)
                .unwrap();
            let second = col
                .reduce_selection_funded(agg, &rows[1], Default::default(), &budget)
                .unwrap();
            want.append_funded(&second, &budget).unwrap();
            same_bits(
                &frame(&[0, MINUTE], vec![got.unwrap()]),
                &frame(&[0, MINUTE], vec![want]),
            );
        }
    }
    let mut assignment = spec(CombineOp::Sum, 2);
    let same_period = frame(
        &[0, MINUTE, 5 * MINUTE],
        vec![
            Column::i64(vec![i64::MAX, 1, 0]),
            Column::i32(vec![i32::MAX, 1, 0]),
        ],
    );
    assert!(cumulate(&same_period, TimeFrame::Min5, &assignment)
        .unwrap_err()
        .to_string()
        .contains("int64"));
    assignment.set("v0", CombineOp::Replace);
    assert!(cumulate(&same_period, TimeFrame::Min5, &assignment)
        .unwrap_err()
        .to_string()
        .contains("int32"));
}

#[test]
fn live_checkpoints_match_refolding_after_first_last_and_middle_corrections() {
    for agg in [
        CombineOp::Keep,
        CombineOp::Replace,
        CombineOp::Max,
        CombineOp::Min,
        CombineOp::Sum,
    ] {
        for col in columns() {
            if !agg.supports(col.dtype()) {
                continue;
            }
            let values = frame(
                &(0..8).map(|i| i * MINUTE).collect::<Vec<_>>(),
                vec![col],
            );
            let spec = spec(agg, 1);
            let mut budget = MemoryBudget::tracked();
            let mut live = Cumulator::new(TimeFrame::Day1, spec.clone());
            let mut raw = values
                .slice_rows_funded(0, 1, SliceMode::ReadOnly, &MemoryBudget::tracked())
                .unwrap();
            live.append(&raw, &mut budget).unwrap();
            for i in 0..8 {
                let bar = values
                    .slice_rows_funded(i, i + 1, SliceMode::ReadOnly, &MemoryBudget::tracked())
                    .unwrap();
                raw.append_in_window_funded(&bar, 0, 0, &budget).unwrap();
                live.append(&bar, &mut budget).unwrap();
                // Revise first, middle, and last bars while each is latest, then
                // restore it: a missing/NaN/extreme last value must be removable.
                for j in [7, 2, i] {
                    let correction = frame(
                        &[i as i64 * MINUTE],
                        vec![values.columns()[0].take(&[j]).unwrap()],
                    );
                    raw.append_in_window_funded(&correction, 0, 0, &budget)
                        .unwrap();
                    live.append(&correction, &mut budget).unwrap();
                    same_bits(
                        &live.last(&mut budget).unwrap().unwrap(),
                        &aggregate_period(&raw, &spec, TimeFrame::Day1, &Tz::Utc).unwrap(),
                    );
                }
            }
            let before = live.frame(&mut budget).unwrap();
            for i in [0, 3] {
                let slice = values
                    .slice_rows_funded(i, i + 1, SliceMode::ReadOnly, &MemoryBudget::tracked())
                    .unwrap();
                assert!(live.append(&slice, &mut budget).is_err());
                same_bits(&live.frame(&mut budget).unwrap(), &before);
            }
        }
    }
}

#[test]
fn overflow_priority_is_period_then_column_and_open_errors_stay_deferred() {
    let df = frame(
        &[0, MINUTE, 5 * MINUTE, 6 * MINUTE, 10 * MINUTE],
        vec![
            Column::i64(vec![0, 1, i64::MAX, 1, 0]),
            Column::i32(vec![i32::MAX, 1, 0, 1, 0]),
        ],
    );
    let spec = spec(CombineOp::Sum, 2);
    let err = cumulate(&df, TimeFrame::Min5, &spec).unwrap_err();
    assert!(err.to_string().contains("int32"), "{err}");
    let mut budget = MemoryBudget::tracked();
    let mut live = Cumulator::new(TimeFrame::Min5, spec.clone());
    live.append(
        &df.slice_rows_funded(0, 1, SliceMode::ReadOnly, &MemoryBudget::tracked())
            .unwrap(),
        &mut budget,
    )
    .unwrap();
    live.append(
        &df.slice_rows_funded(1, 2, SliceMode::ReadOnly, &MemoryBudget::tracked())
            .unwrap(),
        &mut budget,
    )
    .unwrap(); // only the open aggregate overflows
    assert!(matches!(live.last(&mut budget), Err(VolasError::Overflow(_))));
    let mut failing = Cumulator::new(TimeFrame::Min5, spec.clone());
    failing
        .append(
            &df.slice_rows_funded(0, 2, SliceMode::ReadOnly, &MemoryBudget::tracked())
                .unwrap(),
            &mut budget,
        )
        .unwrap();
    assert!(matches!(
        failing.into_parts(&mut budget),
        Err(VolasError::Overflow(_))
    ));
    let batch = Cumulator::from_frame(
        &df.slice_rows_funded(0, 2, SliceMode::ReadOnly, &MemoryBudget::tracked())
            .unwrap(),
        TimeFrame::Min5,
        spec.clone(),
    )
    .unwrap();
    assert!(matches!(
        batch.into_parts(&mut budget),
        Err(VolasError::Overflow(_))
    ));
    let held = live.forming_bar().unwrap().bars().unwrap().clone();
    assert!(live
        .append(
            &df.slice_rows_funded(2, 3, SliceMode::ReadOnly, &MemoryBudget::tracked())
                .unwrap(),
            &mut budget
        )
        .is_err()); // cannot close it
    assert!(live.forming_bar().unwrap().bars().unwrap().equals(&held));
    let fix = frame(&[MINUTE], vec![Column::i64(vec![1]), Column::i32(vec![-1])]);
    live.append(&fix, &mut budget).unwrap();
    assert!(live.last(&mut budget).is_ok());
    live.append(
        &df.slice_rows_funded(2, 3, SliceMode::ReadOnly, &MemoryBudget::tracked())
            .unwrap(),
        &mut budget,
    )
    .unwrap();
    assert_eq!(live.frame(&mut budget).unwrap().height(), 2);
}

#[test]
fn float_folds_preserve_zero_signs_nan_payloads_and_exact_cancellation() {
    let nan = f64::from_bits(0x7ff8_0000_0000_0042);
    let infinity = f64::INFINITY;
    let indeterminate = f64::NAN;
    let ops = [
        CombineOp::Keep,
        CombineOp::Replace,
        CombineOp::Max,
        CombineOp::Min,
        CombineOp::Sum,
    ];
    for (values, prefixes) in [
        (
            [-0.0, 0.0, -0.0],
            [
                [-0.0; 3],
                [-0.0, 0.0, -0.0],
                [-0.0; 3],
                [-0.0; 3],
                [-0.0, 0.0, 0.0],
            ],
        ),
        (
            [1e20, 1.0, -1e20],
            [
                [1e20; 3],
                [1e20, 1.0, -1e20],
                [1e20; 3],
                [1e20, 1.0, -1e20],
                [1e20, 1e20, 1.0],
            ],
        ),
        (
            [infinity, -infinity, nan],
            [
                [infinity, infinity, nan],
                [infinity, -infinity, nan],
                [infinity, infinity, indeterminate],
                [infinity, -infinity, indeterminate],
                [infinity, indeterminate, indeterminate],
            ],
        ),
        (
            [nan, 2.0, 3.0],
            [
                [nan; 3],
                [nan; 3],
                [indeterminate; 3],
                [indeterminate; 3],
                [indeterminate; 3],
            ],
        ),
    ] {
        let raw = frame(
            &[0, MINUTE, 2 * MINUTE],
            vec![
                Column::f32(values.map(|x| x as f32).to_vec()),
                Column::f64(values.to_vec()),
            ],
        );
        for (agg, expected) in ops.into_iter().zip(prefixes) {
            let spec = spec(agg, 2);
            let mut budget = MemoryBudget::tracked();
            let mut live = Cumulator::new(TimeFrame::Day1, spec.clone());
            for (i, value) in expected.into_iter().enumerate() {
                live.append(
                    &raw.slice_rows_funded(i, i + 1, SliceMode::ReadOnly, &MemoryBudget::tracked())
                        .unwrap(),
                    &mut budget,
                )
                .unwrap();
                let last = live.last(&mut budget).unwrap().unwrap();
                let rebuilt = aggregate_period(
                    &raw.slice_rows_funded(0, i + 1, SliceMode::ReadOnly, &MemoryBudget::tracked())
                        .unwrap(),
                    &spec,
                    TimeFrame::Day1,
                    &Tz::Utc,
                )
                .unwrap();
                same_bits(&last, &rebuilt);
                assert_eq!(last.index().label_at(0), volas_core::Label::I64(0));
                let ColumnView::F32(narrow, _) = last.columns()[0].view() else {
                    panic!("expected float32");
                };
                let wide = last.columns()[1].as_f64().unwrap()[0];
                assert!(last.columns().iter().all(|column| column.is_valid(0)));
                // Opposing infinities produce a valid NaN. Its sign is platform dependent.
                if agg == CombineOp::Sum && values[0].is_infinite() && i == 1 {
                    assert!(wide.is_nan() && narrow[0].is_nan());
                } else {
                    assert_eq!(wide.to_bits(), value.to_bits(), "{agg:?} prefix {i}");
                    assert_eq!(
                        narrow[0].to_bits(),
                        (value as f32).to_bits(),
                        "{agg:?} prefix {i}"
                    );
                }
            }
        }
    }
}

#[test]
fn rollover_keeps_the_original_grid_when_incoming_bars_use_another_zone() {
    let spec = spec(CombineOp::Sum, 1);
    let seed = frame(&[0], vec![Column::f64(vec![1.])]);
    let mut budget = MemoryBudget::tracked();
    let mut live = Cumulator::new(TimeFrame::Day1, spec.clone());
    live.append(&seed, &mut budget).unwrap();
    let mut raw = seed;
    for stamp in [1_440 * MINUTE, 2_500 * MINUTE, 2_880 * MINUTE] {
        let bar = frame(&[stamp], vec![Column::f64(vec![2.])])
            .set_index_tz(Tz::parse("+08:00").unwrap())
            .unwrap();
        raw.append_in_window_funded(&bar, 0, 0, &budget).unwrap();
        live.append(&bar, &mut budget).unwrap();
        same_bits(
            &live.frame(&mut budget).unwrap(),
            &cumulate(&raw, TimeFrame::Day1, &spec).unwrap(),
        );
    }
}

#[test]
fn ieee_inputs_participate_in_initial_fold_and_resend_checkpoints() {
    use crate::{FoldOutcome, FormingBar};
    for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        for col in [
            Column::f64(vec![bad, 2., 3.]),
            Column::f32(vec![bad as f32, 2., 3.]),
        ] {
            for agg in [
                CombineOp::Keep,
                CombineOp::Replace,
                CombineOp::Max,
                CombineOp::Min,
                CombineOp::Sum,
            ] {
                let spec = spec(agg, 1);
                let mut budget = MemoryBudget::tracked();
                let seed_two = frame(&[0], vec![col.take(&[1]).unwrap()]);
                let bar_bad_same = frame(&[MINUTE], vec![col.take(&[0]).unwrap()]);
                let bar_bad_next = frame(&[5 * MINUTE], vec![col.take(&[0]).unwrap()]);

                let mut initial = FormingBar::from_bars(
                    seed_two.clone(),
                    TimeFrame::Min5,
                    spec.clone(),
                    &mut budget,
                )
                .unwrap();
                let rolled = initial.rollover(&bar_bad_next, 0, &mut budget).unwrap();
                assert_ieee(&rolled.columns()[0], bad, "initial", agg);

                let mut fold = FormingBar::from_bars(
                    seed_two.clone(),
                    TimeFrame::Min5,
                    spec.clone(),
                    &mut budget,
                )
                .unwrap();
                let FoldOutcome::Updated { row, .. } =
                    fold.fold_bar(&bar_bad_same, 0, &mut budget).unwrap()
                else {
                    panic!("expected same-period update");
                };
                let combined = match (agg, bad) {
                    (_, bad) if bad.is_nan() => bad,
                    (CombineOp::Keep, _)
                    | (CombineOp::Min, f64::INFINITY)
                    | (CombineOp::Max, f64::NEG_INFINITY) => 2.,
                    _ => bad,
                };
                assert_ieee(&row.columns()[0], combined, "fold", agg);

                let src_bad = frame(&[0], vec![col.take(&[0]).unwrap()]);
                let mut checkpoint =
                    FormingBar::from_bars(src_bad, TimeFrame::Min5, spec.clone(), &mut budget)
                        .unwrap();
                let refolded = checkpoint.refold(&mut budget).unwrap();
                assert_ieee(&refolded.columns()[0], bad, "checkpoint", agg);

                let raw = frame(&[0, MINUTE, 2 * MINUTE], vec![col.clone()]);
                let mut live = Cumulator::from_frame(&raw, TimeFrame::Min5, spec.clone()).unwrap();
                live.append(
                    &frame(&[2 * MINUTE], vec![col.take(&[1]).unwrap()]),
                    &mut budget,
                )
                .unwrap();
                let expected = match (agg, bad) {
                    (_, bad) if bad.is_nan() => bad,
                    (CombineOp::Replace, _)
                    | (CombineOp::Min, f64::INFINITY)
                    | (CombineOp::Max, f64::NEG_INFINITY) => 2.,
                    _ => bad,
                };
                assert_ieee(
                    &live.last(&mut budget).unwrap().unwrap().columns()[0],
                    expected,
                    "resend",
                    agg,
                );
            }
        }
    }
}

fn assert_ieee(column: &Column, expected: f64, stage: &str, op: CombineOp) {
    assert!(column.is_valid(0), "{stage} {op:?} {expected}");
    let actual = column.get_f64(0);
    if expected.is_nan() {
        assert!(actual.is_nan(), "{stage} {op:?} {actual}");
    } else {
        assert_eq!(actual, expected, "{stage} {op:?}");
    }
}
