mod support;
use support::forming_bar;
use support::{ar7_capped_budget, ar7_tracked_budget, assert_ar7_reclaimed};

use volas_core::budget::MemoryBudget;
use volas_core::{
    Column, ColumnView, DType, DataFrame, Index, IndexKind, NanPolicy, ReductionOptions, Tz,
    Validity, VolasError,
};
use volas_time::{aggregate_period, cumulate, CombineOp, AggSpec, Cumulator, FoldOutcome, FormingBar, TimeFrame};

const MINUTE: i64 = 60_000_000_000;
const FRAME: TimeFrame = TimeFrame::Min5;
const AGGS: [CombineOp; 6] = [CombineOp::Keep, CombineOp::Replace, CombineOp::Max, CombineOp::Min, CombineOp::Sum, CombineOp::Count];

fn bars(minutes: &[i64], columns: Vec<(&str, Column)>) -> DataFrame {
    let (names, columns) = columns.into_iter().map(|(name, col)| (name.to_owned(), col)).unzip();
    let stamps = minutes.iter().map(|&minute| minute * MINUTE).collect();
    let zone = Tz::parse("+08:00").unwrap();
    let index = Index::new(Some("time".into()), IndexKind::Datetime(stamps, zone)).unwrap();
    DataFrame::new(names, columns, Some(index)).unwrap()
}

fn bits(values: &[bool]) -> Validity {
    Validity::from_valid_iter(values.len(), values.iter().copied()).unwrap()
}

fn masked(values: Vec<f64>, valid: &[bool]) -> Column {
    Column::f64_with(values, bits(valid)).unwrap()
}

fn volume(minutes: &[i64], values: Vec<f64>, valid: &[bool]) -> DataFrame {
    bars(minutes, vec![("volume", masked(values, valid))])
}

fn f32_values(column: &Column) -> &[f32] {
    let ColumnView::F32(values, _) = column.view() else { panic!("expected F32") };
    values
}

fn assert_same_values(actual: &DataFrame, expected: &DataFrame) {
    assert_eq!(actual.names(), expected.names());
    assert_eq!(actual.height(), expected.height());
    assert_eq!(actual.index().name(), expected.index().name());
    assert_eq!(actual.index().tz(), expected.index().tz());
    let IndexKind::Datetime(actual_labels, _) = actual.index().kind() else { panic!("missing datetime grid") };
    let IndexKind::Datetime(expected_labels, _) = expected.index().kind() else { panic!("missing datetime grid") };
    assert_eq!(actual_labels.as_slice(), expected_labels.as_slice());

    for (left, right) in actual.columns().iter().zip(expected.columns()) {
        assert_eq!(left.dtype(), right.dtype());
        assert_eq!(left.validity_mask(true).unwrap(), right.validity_mask(true).unwrap());
        for row in 0..left.len() {
            if left.is_valid(row) {
                match left.dtype() {
                    DType::F64 => assert_eq!(
                        left.as_f64().unwrap()[row].to_bits(),
                        right.as_f64().unwrap()[row].to_bits(),
                    ),
                    DType::F32 => assert_eq!(
                        f32_values(left)[row].to_bits(),
                        f32_values(right)[row].to_bits(),
                    ),
                    DType::I64 => assert_eq!(left.as_i64().unwrap()[row], right.as_i64().unwrap()[row]),
                    dtype => panic!("unexpected comparison dtype {dtype}"),
                }
            }
        }
    }
}

#[test]
fn ohlcv_skips_edge_and_interior_na() {
    let raw = bars(&[0, 1, 2], vec![
        ("open", masked(vec![f64::NAN, 10., 11.], &[false, true, true])),
        ("high", masked(vec![10., f64::INFINITY, 12.], &[true, false, true])),
        ("low", masked(vec![5., f64::NEG_INFINITY, 6.], &[true, false, true])),
        ("close", masked(vec![11., 12., f64::NAN], &[true, true, false])),
        ("volume", masked(vec![100., f64::NAN, 50.], &[true, false, true])),
    ]);
    let spec = AggSpec::ohlcv();
    let expected = bars(&[0], vec![
        ("open", Column::f64(vec![10.])),
        ("high", Column::f64(vec![12.])),
        ("low", Column::f64(vec![5.])),
        ("close", Column::f64(vec![12.])),
        ("volume", Column::f64(vec![150.])),
    ]);
    assert_same_values(&aggregate_period(&raw, &spec, FRAME, &raw.index().tz()).unwrap(), &expected);
    assert_same_values(&cumulate(&raw, FRAME, &spec).unwrap(), &expected);
}

#[test]
fn empty_and_all_na_groups_use_their_result_dtype_and_identity() {
    let options = ReductionOptions::default();
    let zero = ReductionOptions { min_count: 0, ..options };
    let budget = MemoryBudget::tracked();
    for dtype in [DType::F32, DType::F64, DType::I32, DType::I64] {
        let mut res = budget.try_reserve(0, "na col").unwrap();
        let source = Column::na_of_funded(dtype, 2, &mut res).unwrap();
        drop(res);
        for rows in [&[][..], &[0, 1][..]] {
            for agg in AGGS {
                let result = source.reduce_selection_funded(agg, rows, options, &budget).unwrap();
                if agg == CombineOp::Count {
                    assert!(result.is_valid(0));
                    assert_eq!(result.as_i64(), Some(&[0][..]));
                } else {
                    assert_eq!(result.dtype(), dtype);
                    assert!(!result.is_valid(0), "{agg:?} {dtype}");
                }
            }
            let sum = source.reduce_selection_funded(CombineOp::Sum, rows, zero, &budget).unwrap();
            assert_eq!(sum.dtype(), dtype);
            assert!(sum.is_valid(0));
            assert_eq!(sum.get_f64(0), 0.);
        }
    }

    let empty = bars(&[], vec![("observed", Column::str(vec![]))]);
    let spec = AggSpec::new(CombineOp::Count, []);
    let output = cumulate(&empty, FRAME, &spec).unwrap();
    assert_eq!(output.column("observed").unwrap().dtype(), DType::I64);
    assert_eq!(output.height(), 0);
    assert_eq!(output.index().name(), Some("time"));
    assert_eq!(output.index().tz(), empty.index().tz());
}

#[test]
fn nan_policies_use_validity_and_keep_infinities() {
    let defaults = ReductionOptions::default();
    let omit = ReductionOptions { nan_policy: NanPolicy::Omit, ..defaults };
    let raise = ReductionOptions { nan_policy: NanPolicy::Raise, ..defaults };
    let nan = f64::from_bits(0x7ff8_0000_0000_0021);
    let source = masked(vec![1., f64::NAN, nan, 3.], &[true, false, true, true]);
    let rows = [0, 1, 2, 3];
    let budget = MemoryBudget::tracked();
    for (agg, ordinary) in [(CombineOp::Keep, 1.), (CombineOp::Replace, 3.), (CombineOp::Max, 3.), (CombineOp::Min, 1.), (CombineOp::Sum, 4.)] {
        let propagated = source.reduce_selection_funded(agg, &rows, defaults, &budget).unwrap();
        assert!(propagated.is_valid(0));
        assert!(propagated.get_f64(0).is_nan(), "{agg:?}");
        let omitted = source.reduce_selection_funded(agg, &rows, omit, &budget).unwrap();
        assert!(omitted.is_valid(0));
        assert_eq!(omitted.get_f64(0), ordinary, "{agg:?}");
        assert!(matches!(source.reduce_selection_funded(agg, &rows, raise, &budget), Err(VolasError::Value(_))));
        assert!(source.reduce_selection_funded(agg, &[0, 1, 3], raise, &budget).unwrap().is_valid(0));
        assert!(!source.reduce_selection_funded(agg, &[2], omit, &budget).unwrap().is_valid(0));
    }
    for options in [defaults, omit, raise] {
        let count = source.reduce_selection_funded(CombineOp::Count, &rows, options, &budget).unwrap();
        assert_eq!(count.as_i64(), Some(&[3][..]));
    }
    let infinities = Column::f32(vec![f32::NEG_INFINITY, f32::INFINITY]);
    assert_eq!(infinities.reduce_selection_funded(CombineOp::Count, &[0, 1], raise, &budget).unwrap().as_i64(), Some(&[2][..]));
    let sum = infinities.reduce_selection_funded(CombineOp::Sum, &[0, 1], raise, &budget).unwrap();
    assert!(sum.is_valid(0) && f32_values(&sum)[0].is_nan());
    let max = infinities.reduce_selection_funded(CombineOp::Max, &[0, 1], omit, &budget).unwrap();
    assert!(max.is_valid(0));
    assert_eq!(f32_values(&max), &[f32::INFINITY]);

    let strict = ReductionOptions { skipna: false, ..defaults };
    assert!(!source.reduce_selection_funded(CombineOp::Sum, &[0, 1, 3], strict, &budget).unwrap().is_valid(0));
    let threshold = ReductionOptions { min_count: 3, ..omit };
    assert!(!source.reduce_selection_funded(CombineOp::Sum, &rows, threshold, &budget).unwrap().is_valid(0));
}

#[test]
fn count_plans_its_own_type_for_batch_and_live() {
    let make = |time: i64, present: bool| {
        let b = MemoryBudget::tracked();
        let mut res = b.try_reserve(0, "str opt").unwrap();
        let text = Column::str_from_options_funded([present.then_some("trade")].into_iter(), &mut res).unwrap();
        drop(res);
        bars(&[time], vec![
            ("text", text),
            ("price", masked(vec![f64::INFINITY], &[present])),
            ("nan_price", masked(vec![f64::NAN], &[present])),
            ("condition", Column::bool_from_options([present.then_some(false)])),
        ])
    };
    let spec = AggSpec::new(CombineOp::Count, []);
    let first = make(0, true);
    let second = bars(&[1], vec![
        ("text", Column::str(vec!["trade".into()])),
        ("price", Column::f64(vec![f64::INFINITY])),
        ("nan_price", Column::f64(vec![f64::NAN])),
        ("condition", Column::bool(vec![false])),
    ]);
    let third = make(5, false);
    let mut budget = MemoryBudget::tracked();
    let mut live = Cumulator::from_frame(&first, FRAME, spec.clone()).unwrap();
    live.append(&second, &mut budget).unwrap();
    live.append(&third, &mut budget).unwrap();

    let mut raw = first;
    raw.append_in_window_funded(&second, 0, 0, &budget).unwrap();
    raw.append_in_window_funded(&third, 0, 0, &budget).unwrap();
    let expected = bars(&[0, 5], ["text", "price", "nan_price", "condition"].into_iter()
        .map(|name| (name, Column::i64(vec![2, 0]))).collect());
    assert_same_values(&cumulate(&raw, FRAME, &spec).unwrap(), &expected);
    assert_same_values(&live.into_frame(&mut budget).unwrap(), &expected);
    let selections = [vec![0, 1], vec![2]];
    let groups = volas_core::RowGroups::new(&selections, 3).unwrap();
    for source in raw.columns() {
        let count = groups.reduce(source, CombineOp::Count).unwrap();
        assert_eq!(count.as_i64().unwrap(), [2, 0]);
        assert!(count.is_valid(0) && count.is_valid(1));
    }
}

#[test]
fn into_parts_preserves_empty_raw_schema() {
    let raw = bars(
        &[],
        vec![("price", Column::f32(vec![])), ("lots", Column::i32(vec![]))],
    );
    let mut budget = MemoryBudget::tracked();
    let spec = AggSpec::new(CombineOp::Count, []);
    assert!(Cumulator::new(FRAME, spec.clone()).forming_bar().is_none());
    let cumulator = Cumulator::from_frame(&raw, FRAME, spec).unwrap();
    assert!(cumulator.forming_bar().unwrap().empty_raw_seed().is_some());
    let (output, forming) = cumulator.into_parts(&mut budget).unwrap();

    let forming = forming.expect("empty input should retain its FormingBar seed");
    assert!(forming.bars().is_none());
    let empty_seed = forming.empty_raw_seed().expect("empty input should retain its raw schema");
    assert_same_values(empty_seed, &raw);
    assert_eq!(output.height(), 0);
    assert_eq!(output.names(), raw.names());
    assert!(output.columns().iter().all(|column| column.dtype() == DType::I64));
}

#[test]
fn threshold_survives_seed_correction_and_rollover() {
    let options = ReductionOptions { min_count: 2, nan_policy: NanPolicy::Omit, ..ReductionOptions::default() };
    let spec = AggSpec::ohlcv().with_reduction_options(options);
    let mut raw = volume(&[0, 1], vec![10., f64::NAN], &[true, false]);
    let mut budget = MemoryBudget::tracked();
    let mut live = Cumulator::from_frame(&raw, FRAME, spec.clone()).unwrap();
    assert!(!live.last(&mut budget).unwrap().unwrap().columns()[0].is_valid(0));
    for (bar, valid, value) in [
        (volume(&[1], vec![5.], &[true]), true, 15.),
        (volume(&[2], vec![f64::NAN], &[true]), true, 15.),
        (volume(&[2], vec![f64::NAN], &[false]), true, 15.),
        (volume(&[5], vec![20.], &[true]), false, 0.),
        (volume(&[6], vec![30.], &[true]), true, 50.),
    ] {
        live.append(&bar, &mut budget).unwrap();
        raw.append_in_window_funded(&bar, 0, 0, &budget).unwrap();
        let last = live.last(&mut budget).unwrap().unwrap();
        assert_eq!(last.columns()[0].is_valid(0), valid);
        if valid { assert_eq!(last.columns()[0].get_f64(0), value); }
        assert_same_values(&live.frame(&mut budget).unwrap(), &cumulate(&raw, FRAME, &spec).unwrap());
        let bars = live.forming_bar().unwrap().bars().unwrap().clone();
        let mut rebuilt = FormingBar::from_bars(bars, FRAME, spec.clone(), &mut budget).unwrap();
        assert_same_values(&rebuilt.refold(&mut budget).unwrap(), &last);
    }
    let last = live.last(&mut budget).unwrap().unwrap();
    let seeded = live.forming_bar().unwrap().bars().unwrap().clone();
    let mut restart = FormingBar::from_bars(seeded, FRAME, spec.clone(), &mut budget).unwrap();
    assert_same_values(&restart.refold(&mut budget).unwrap(), &last);
    let next = volume(&[10], vec![40.], &[true]);
    let different = spec.clone().with_reduction_options(ReductionOptions { min_count: 1, ..options });
    assert!(!restart.spec().equivalent_for(&different, &["volume".into()]));
    let rolled = restart.rollover(&next, 0, &mut budget).unwrap();
    assert!(!rolled.columns()[0].is_valid(0));
}

#[test]
fn invalid_live_and_bulk_input_leave_every_snapshot_unchanged() {
    let options = ReductionOptions { nan_policy: NanPolicy::Raise, ..ReductionOptions::default() };
    let spec = AggSpec::ohlcv().with_reduction_options(options);
    let raw = volume(&[0, 5, 6], vec![10., 20., 30.], &[true; 3]);
    let mut budget = MemoryBudget::tracked();
    let mut live = Cumulator::from_frame(&raw, FRAME, spec).unwrap();
    let before = live.frame(&mut budget).unwrap();
    let before_raw = live.forming_bar().unwrap().bars().unwrap().clone();
    for invalid in [
        volume(&[6], vec![f64::NAN], &[true]),
        volume(&[7, 10, 11], vec![40., 50., f64::NAN], &[true; 3]),
    ] {
        assert!(matches!(live.append(&invalid, &mut budget), Err(volas_time::TimeError::Core(VolasError::Value(_)))));
        assert_same_values(&live.frame(&mut budget).unwrap(), &before);
        assert_same_values(live.forming_bar().unwrap().bars().unwrap(), &before_raw);
    }
    // Verify the before-last checkpoint (20.0) survived the rejected appends via a valid re-send.
    live.append(&volume(&[6], vec![100.], &[true]), &mut budget).unwrap();
    assert_eq!(live.last(&mut budget).unwrap().unwrap().columns()[0].get_f64(0), 120.);
}

#[test]
fn forming_fold_checks_every_column_before_publication() {
    let original = bars(&[0], vec![("high", Column::f64(vec![10.])), ("volume", Column::f64(vec![100.]))]);
    let incoming = bars(&[1], vec![("high", Column::f64(vec![12.])), ("volume", Column::f64(vec![f64::NAN]))]);
    let options = ReductionOptions { nan_policy: NanPolicy::Raise, ..ReductionOptions::default() };
    let spec = AggSpec::ohlcv().with_reduction_options(options);
    let mut budget = MemoryBudget::tracked();
    let mut forming = FormingBar::from_bars(original.clone(), FRAME, spec, &mut budget).unwrap();
    assert!(matches!(forming.fold_bar(&incoming, 0, &mut budget), Err(volas_time::TimeError::Core(VolasError::Value(_)))));
    assert_same_values(forming.bars().unwrap(), &original);
    assert_same_values(&forming.refold(&mut budget).unwrap(), &original);
}

#[test]
fn forming_replay_revises_only_the_changed_generation() {
    let seed = bars(&[5], vec![("close", Column::f64(vec![0.]))]);
    let incoming = bars(&[6], vec![("close", Column::f64(vec![-0.]))]);
    let mut budget = MemoryBudget::tracked();
    let mut forming = FormingBar::from_bars(seed, FRAME, AggSpec::ohlcv(), &mut budget).unwrap();
    let FoldOutcome::Updated { row, .. } = forming.fold_bar(&incoming, 0, &mut budget).unwrap() else {
        panic!("expected same-period update");
    };
    assert_eq!(row.columns()[0].get_f64(0).to_bits(), (-0.0_f64).to_bits());
    let FoldOutcome::Updated { row, .. } = forming.fold_bar(&incoming, 0, &mut budget).unwrap() else {
        panic!("expected same-period resend");
    };
    assert_eq!(row.columns()[0].get_f64(0).to_bits(), (-0.0_f64).to_bits());
}

#[test]
fn raw_source_directory_reservation_shares_the_fold_budget() {
    let seed = bars(&[0], vec![("volume", Column::f64(vec![1.]))]);
    let next = bars(&[1], vec![("volume", Column::f64(vec![2.]))]);
    let mut forming = FormingBar::from_bars(seed, FRAME, AggSpec::ohlcv(), &mut MemoryBudget::tracked()).unwrap();

    let mut tight = ar7_capped_budget(0);
    let error = forming.fold_bar(&next, 0, &mut tight).unwrap_err();
    assert!(matches!(error, volas_time::TimeError::Core(VolasError::Memory(_))), "{error:?}");
    assert_eq!(tight.report().reserved_bytes, 0);
    assert!(tight.report().refusal_count >= 1);
    assert_eq!(forming.bars().unwrap().height(), 1);

    let FoldOutcome::Updated { row, replaced_last_fine } =
        forming.fold_bar(&next, 0, &mut MemoryBudget::tracked()).unwrap()
    else {
        panic!("expected same-period update");
    };
    assert!(!replaced_last_fine);
    assert_eq!(forming.bars().unwrap().height(), 2);
    assert_eq!(row.columns()[0].get_f64(0), 3.);
}

#[test]
fn forming_fold_continues_below_threshold_with_the_raw_participation() {
    for skipna in [true, false] {
        let options = ReductionOptions { skipna, min_count: 2, ..ReductionOptions::default() };
        let spec = AggSpec::new(CombineOp::Sum, [("open".into(), CombineOp::Keep)])
            .with_reduction_options(options);
        let raw = bars(&[0, 1], vec![
            ("volume", Column::f64(vec![100., 50.])),
            ("open", Column::f64(vec![10., 20.])),
        ]);
        let mut budget = MemoryBudget::tracked();
        let first = raw.slice_rows_funded(0, 1, volas_core::SliceMode::ReadOnly, &budget).unwrap();
        let mut forming = FormingBar::from_bars(first.clone(), FRAME, spec.clone(), &mut budget).unwrap();
        assert!(forming.refold(&mut budget).unwrap().columns().iter().all(|col| !col.is_valid(0)));

        let rejected = forming.fold_bar(&raw, 1, &mut MemoryBudget::with_cap(0));
        assert!(matches!(rejected, Err(volas_time::TimeError::Core(VolasError::Memory(_)))));
        assert_eq!(forming.bars().unwrap().height(), 1);
        assert!(forming.refold(&mut budget).unwrap().columns().iter().all(|col| !col.is_valid(0)));

        let FoldOutcome::Updated { row: target, replaced_last_fine } =
            forming.fold_bar(&raw, 1, &mut budget).unwrap()
        else {
            panic!("expected same-period update");
        };
        assert!(!replaced_last_fine);
        assert!(target.columns().iter().all(|col| col.is_valid(0)));
        assert_eq!(target.columns()[0].as_f64(), Some(&[150.][..]));
        assert_eq!(target.columns()[1].as_f64(), Some(&[10.][..]));
        assert_same_values(&target, &cumulate(&raw, FRAME, &spec).unwrap());

        let mut live = Cumulator::from_frame(&first, FRAME, spec).unwrap();
        live.append(&raw.slice_rows_funded(1, 2, volas_core::SliceMode::ReadOnly, &budget).unwrap(), &mut budget).unwrap();
        assert_same_values(&live.frame(&mut budget).unwrap(), &target);
    }
}

#[test]
fn forming_fold_retains_valid_nan_and_actual_na_below_threshold() {
    let options = ReductionOptions { skipna: false, min_count: 2, ..ReductionOptions::default() };
    let spec = AggSpec::new(CombineOp::Sum, []).with_reduction_options(options);
    let raw = bars(&[0, 1, 2], vec![
        ("nan", Column::f64(vec![f64::NAN, 10., 20.])),
        ("na", masked(vec![99., 10., 20.], &[false, true, true])),
    ]);
    let mut budget = MemoryBudget::tracked();
    let mut forming = FormingBar::from_bars(raw.slice_rows_funded(0, 1, volas_core::SliceMode::ReadOnly, &budget).unwrap(), FRAME, spec.clone(), &mut budget).unwrap();
    assert!(forming.refold(&mut budget).unwrap().columns().iter().all(|col| !col.is_valid(0)));
    let mut target = forming.refold(&mut budget).unwrap();
    for row in 1..raw.height() {
        let FoldOutcome::Updated { row: updated, .. } = forming.fold_bar(&raw, row, &mut budget).unwrap() else {
            panic!("expected same-period update");
        };
        target = updated;
    }
    assert!(target.columns()[0].is_valid(0));
    assert!(target.columns()[0].get_f64(0).is_nan());
    assert!(!target.columns()[1].is_valid(0));
    assert_same_values(&target, &cumulate(&raw, FRAME, &spec).unwrap());
}

#[test]
fn grouped_fold_prices_the_output_without_executing_the_reduction() {
    use volas_core::RowGroups;

    let column = Column::i64(vec![3, i64::MAX, 1]);
    let groups = RowGroups::from_offsets(&[0, 1, 2], &[0, 1, 3], 3).unwrap();
    let fold = groups.plan_fold(&column, CombineOp::Sum, ReductionOptions::default(), 0, 0).unwrap();
    let tight = ar7_capped_budget(1);
    assert!(matches!(fold.execute_funded(&tight), Err(VolasError::Memory(_))));
    assert_eq!(tight.report().reserved_bytes, 0);
    assert!(tight.report().refusal_count >= 1);
    let fold = groups.plan_fold(&column, CombineOp::Sum, ReductionOptions::default(), 0, 0).unwrap();
    let budget = ar7_tracked_budget();
    assert!(matches!(fold.execute_funded(&budget), Err(VolasError::Overflow(_))));
    assert_eq!(budget.report().reserved_bytes, 0);
}

#[test]
fn grouped_string_fold_prices_the_selected_valid_endpoint() {
    use volas_core::RowGroups;

    let setup = MemoryBudget::tracked();
    let mut res = setup.try_reserve(0, "str opt").unwrap();
    let column = Column::str_from_options_funded(
        [
            None,
            Some("left"),
            Some("right"),
            None,
            Some("below threshold"),
        ]
        .into_iter(),
        &mut res,
    )
    .unwrap();
    drop(res);
    let groups = RowGroups::from_offsets(&[0, 1, 2, 3, 4], &[0, 4, 5], 5).unwrap();
    let options = ReductionOptions { min_count: 2, ..ReductionOptions::default() };
    for (op, text) in [(CombineOp::Keep, "left"), (CombineOp::Replace, "right")] {
        let fold = groups.plan_fold(&column, op, options, 0, 0).unwrap();
        let budget = ar7_tracked_budget();
        let result = fold.execute_funded(&budget).unwrap();
        assert!(result.is_valid(0));
        assert_eq!(result.str_at(0), Some(text));
        assert!(!result.is_valid(1));
        assert!(budget.report().reserved_bytes > 0);
        drop(result);
        assert_ar7_reclaimed(&budget, 1);
    }
}

#[test]
fn snapshot_and_live_seed_preserve_effective_options() {
    let options = ReductionOptions { skipna: false, min_count: 2, nan_policy: NanPolicy::Omit };
    let spec = AggSpec::ohlcv().with_reduction_options(options);
    let input = volume(&[0, 1], vec![-0.0, f64::NAN], &[true, false]);
    let mut budget = MemoryBudget::tracked();
    let display = cumulate(&input, FRAME, &spec).unwrap();
    let source = FormingBar::from_bars(input.clone(), FRAME, spec.clone(), &mut budget).unwrap();
    let mut forming = forming_bar::checkpoint(&source, &display, &mut budget).unwrap();
    assert_eq!(forming.spec().reduction_options(), options);
    assert!(forming.spec().equivalent_for(&spec, display.names()));
    assert!(!forming.spec().equivalent_for(&AggSpec::ohlcv(), display.names()));
    let current = forming.refold(&mut budget).unwrap();
    assert_same_values(&current, &cumulate(&input, FRAME, &spec).unwrap());
    assert!(!current.columns()[0].is_valid(0));
}

#[test]
fn valid_nan_payloads_match_before_and_after_resend() {
    let spec = AggSpec::new(CombineOp::Sum, [
        ("first".into(), CombineOp::Keep),
        ("last".into(), CombineOp::Replace),
        ("min".into(), CombineOp::Min),
        ("max".into(), CombineOp::Max),
    ]);
    let same_columns = |minutes: &[i64], values: &[f64]| {
        let cols = ["first", "last", "min", "max", "sum"].into_iter()
            .map(|name| (name, Column::f64(values.to_vec()))).collect();
        bars(minutes, cols)
    };
    let start = same_columns(&[0, 1], &[f64::INFINITY, f64::NEG_INFINITY]);
    let mut raw = start.clone();
    let mut budget = MemoryBudget::tracked();
    let mut live = Cumulator::from_frame(&start, FRAME, spec.clone()).unwrap();
    assert!(live.last(&mut budget).unwrap().unwrap().columns().iter().all(|col| col.is_valid(0)));
    let nan = f64::from_bits(0x7ff8_0000_0000_0042);
    for (phase, revised) in [same_columns(&[2], &[nan]), same_columns(&[2], &[7.]), same_columns(&[5], &[2.])].into_iter().enumerate() {
        live.append(&revised, &mut budget).unwrap();
        raw.append_in_window_funded(&revised, 0, 0, &budget).unwrap();
        let got = live.frame(&mut budget).unwrap();
        assert_same_values(&got, &cumulate(&raw, FRAME, &spec).unwrap());
        let expected = if phase == 0 {
            [nan, nan, f64::NAN, f64::NAN]
        } else {
            [f64::INFINITY, 7., f64::NEG_INFINITY, f64::INFINITY]
        };
        for (column, expected) in got.columns()[..4].iter().zip(expected) {
            assert!(column.is_valid(0));
            assert_eq!(column.get_f64(0).to_bits(), expected.to_bits());
        }
        assert!(got.columns()[4].is_valid(0) && got.columns()[4].get_f64(0).is_nan());
        if phase == 0 {
            assert_eq!(got.columns()[4].get_f64(0).to_bits(), f64::NAN.to_bits());
        }
        if phase == 2 {
            assert_same_values(&live.last(&mut budget).unwrap().unwrap(), &same_columns(&[5], &[2.]));
        }
    }
}

#[test]
fn sum_retains_time_column_width_and_checks_integer_range() {
    let budget = MemoryBudget::tracked();
    let defaults = ReductionOptions::default();
    let integers = Column::i32(vec![i32::MAX, 1]);
    assert_eq!(integers.reduce_selection_funded(CombineOp::Sum, &[0], defaults, &budget).unwrap().dtype(), DType::I32);
    assert!(matches!(integers.reduce_selection_funded(CombineOp::Sum, &[0, 1], defaults, &budget), Err(VolasError::Overflow(_))));
    let exact = Column::i64(vec![9_007_199_254_740_993, 2]);
    let sum = exact.reduce_selection_funded(CombineOp::Sum, &[0, 1], defaults, &budget).unwrap();
    assert_eq!(sum.as_i64(), Some(&[9_007_199_254_740_995][..]));
}

#[test]
fn grouped_count_admits_i64_storage_for_narrow_sources() {
    use volas_core::RowGroups;

    let selections = [vec![0, 1], vec![2]];
    let groups = RowGroups::new(&selections, 3).unwrap();
    let sources = [
        Column::f32_with(vec![f32::NAN, 2., 3.], bits(&[true, false, true])).unwrap(),
        Column::i32_with(vec![1, 2, 3], bits(&[true, false, true])).unwrap(),
        Column::bool_with(vec![false, true, true], bits(&[true, false, true])).unwrap(),
    ];
    let options = ReductionOptions { nan_policy: NanPolicy::Raise, ..ReductionOptions::default() };
    let bytes = (selections.len() * std::mem::size_of::<i64>()) as u64;
    for source in &sources {
        let fold = groups.plan_fold(source, CombineOp::Count, options, 0, 0).unwrap();
        let tight = ar7_capped_budget(bytes - 1);
        assert!(matches!(fold.execute_funded(&tight), Err(VolasError::Memory(_))));
        assert_eq!(tight.report().reserved_bytes, 0);
        assert!(tight.report().refusal_count >= 1);

        let fold = groups.plan_fold(source, CombineOp::Count, options, 0, 0).unwrap();
        let budget = ar7_tracked_budget();
        let count = fold.execute_funded(&budget).unwrap();
        assert_eq!(count.as_i64(), Some(&[1, 1][..]));
        assert_eq!(count.null_count(), 0);
        assert!(budget.report().reserved_bytes >= bytes);
        drop(count);
        assert_ar7_reclaimed(&budget, bytes);
    }

    let raw = bars(&[0, 1, 5], ["f32", "i32", "bool"].into_iter().zip(sources).collect());
    let output = cumulate(&raw, FRAME, &AggSpec::new(CombineOp::Count, [])).unwrap();
    for column in output.columns() {
        assert_eq!(column.as_i64(), Some(&[1, 1][..]));
    }
}

#[test]
fn thresholded_float_prefix_keeps_unrounded_contributions() {
    let options = ReductionOptions { min_count: 3, ..ReductionOptions::default() };
    let spec = AggSpec::ohlcv().with_reduction_options(options);
    let mut raw = volume(&[0, 1], vec![1e20, 1.], &[true; 2]);
    let mut budget = MemoryBudget::tracked();
    let mut live = Cumulator::from_frame(&raw, FRAME, spec.clone()).unwrap();
    assert!(!live.last(&mut budget).unwrap().unwrap().columns()[0].is_valid(0));

    for incoming in [volume(&[2], vec![-1e20], &[true]), volume(&[2], vec![0.], &[true]),
        volume(&[2], vec![-1e20], &[true])]
    {
        live.append(&incoming, &mut budget).unwrap();
        raw.append_in_window_funded(&incoming, 0, 0, &budget).unwrap();
        assert_same_values(&live.frame(&mut budget).unwrap(), &cumulate(&raw, FRAME, &spec).unwrap());
        let prefix_bars = live.forming_bar().unwrap().bars().unwrap().slice_rows_funded(0, 2, volas_core::SliceMode::ReadOnly, &budget).unwrap();
        assert!(!aggregate_period(&prefix_bars, &spec, FRAME, &raw.index().tz()).unwrap().columns()[0].is_valid(0));
    }
    assert_eq!(live.last(&mut budget).unwrap().unwrap().columns()[0].as_f64(), Some(&[1.][..]));
}

#[test]
fn failed_displayed_fold_preserves_raw_current_previous_and_target() {
    let options = ReductionOptions { nan_policy: NanPolicy::Raise, ..ReductionOptions::default() };
    let spec = AggSpec::new(CombineOp::Sum, []).with_reduction_options(options);
    let initial = bars(&[0, 1], vec![
        ("first", Column::f64(vec![1., 2.])), ("second", Column::f64(vec![3., 4.])),
    ]);
    let tz = initial.index().tz();
    let mut budget = MemoryBudget::tracked();
    let mut forming = FormingBar::from_bars(initial.clone(), FRAME, spec.clone(), &mut budget).unwrap();
    let snapshot = forming.refold(&mut budget).unwrap();

    let invalid = bars(&[1], vec![
        ("first", Column::f64(vec![20.])), ("second", Column::f64(vec![f64::NAN])),
    ]);
    assert!(matches!(forming.fold_bar(&invalid, 0, &mut budget), Err(volas_time::TimeError::Core(VolasError::Value(_)))));
    assert_same_values(&forming.refold(&mut budget).unwrap(), &snapshot);
    assert_same_values(forming.bars().unwrap(), &initial);

    let corrected = bars(&[1], vec![
        ("first", Column::f64(vec![5.])), ("second", Column::f64(vec![6.])),
    ]);
    let FoldOutcome::Updated { row: target, replaced_last_fine } =
        forming.fold_bar(&corrected, 0, &mut budget).unwrap()
    else {
        panic!("expected same-period correction");
    };
    assert!(replaced_last_fine);
    assert_same_values(&target, &aggregate_period(forming.bars().unwrap(), &spec, FRAME, &tz).unwrap());
    assert_same_values(&target, &forming.refold(&mut budget).unwrap());
    assert_eq!(target.columns()[0].as_f64(), Some(&[6.][..]));
    assert_eq!(target.columns()[1].as_f64(), Some(&[9.][..]));
}

#[test]
fn grouped_and_batch_folds_apply_availability_before_nan_raise() {
    use volas_core::RowGroups;

    let reduce_groups = |source: &Column, agg: CombineOp, options, selections: &[Vec<usize>]| {
        let groups = RowGroups::new(selections, source.len()).unwrap();
        let budget = MemoryBudget::tracked();
        let fold = groups.plan_fold(source, agg, options, 0, 0).map_err(|(_, e)| e)?;
        fold.execute_funded(&budget)
    };
    let nan = f64::from_bits(0x7ff8_0000_0000_0042);
    let raise = ReductionOptions { nan_policy: NanPolicy::Raise, ..ReductionOptions::default() };
    for agg in [CombineOp::Sum, CombineOp::Keep, CombineOp::Replace] {
        let minimum = ReductionOptions { min_count: 2, ..raise };
        let strict = ReductionOptions { skipna: false, ..raise };
        for (options, open) in [
            (minimum, volume(&[5], vec![nan], &[true])),
            (strict, volume(&[5, 6], vec![0.0, nan], &[false, true])),
        ] {
            let mut input = volume(&[0, 1], vec![2., 3.], &[true; 2]);
            let sel_budget = MemoryBudget::tracked();
            input.append_in_window_funded(&open, 0, 0, &sel_budget).unwrap();
            let rows = (2..input.height()).collect::<Vec<_>>();
            let selected = input.columns()[0].reduce_selection_funded(agg, &rows, options, &sel_budget).unwrap();
            assert!(!selected.is_valid(0), "{agg:?}");
            let grouped = reduce_groups(&input.columns()[0], agg, options, &[vec![0, 1], rows]).unwrap();
            let expected = match agg { CombineOp::Sum => 5., CombineOp::Keep => 2., CombineOp::Replace => 3., _ => unreachable!() };
            assert!(grouped.is_valid(0));
            assert_eq!(grouped.get_f64(0), expected);
            assert!(!grouped.is_valid(1), "{agg:?}");

            let spec = AggSpec::new(agg, []).with_reduction_options(options);
            let batch = cumulate(&input, FRAME, &spec).unwrap();
            let literal = volume(&[0, 5], vec![expected, 0.], &[true, false]);
            assert_same_values(&batch, &literal);
            let period = aggregate_period(&open, &spec, FRAME, &open.index().tz()).unwrap();
            assert_same_values(&period, &volume(&[5], vec![0.], &[false]));

            let mut budget = MemoryBudget::tracked();
            let mut live = Cumulator::from_frame_in_budget(&input, FRAME, spec, &mut budget).unwrap();
            assert_same_values(&live.frame(&mut budget).unwrap(), &literal);
            if options.skipna {
                input.append_in_window_funded(&volume(&[6], vec![4.], &[true]), 0, 0, &budget).unwrap();
                assert!(matches!(cumulate(&input, FRAME, &AggSpec::new(agg, []).with_reduction_options(options)), Err(volas_time::TimeError::Core(VolasError::Value(_)))));
                let rows = [vec![0, 1], vec![2, 3]];
                assert!(matches!(
                    reduce_groups(&input.columns()[0], agg, options, &rows),
                    Err(VolasError::Value(_))
                ));
            } else {
                live.append(&volume(&[7], vec![4.], &[true]), &mut budget).unwrap();
                assert_same_values(&live.frame(&mut budget).unwrap(), &literal);
            }
        }
    }
}

#[test]
fn a_finite_tick_that_qualifies_a_pending_nan_refuses_without_publishing() {
    let nan = f64::from_bits(0x7ff8_0000_0000_0042);
    let options = ReductionOptions { min_count: 2, nan_policy: NanPolicy::Raise, ..ReductionOptions::default() };
    let open = volume(&[5], vec![nan], &[true]);
    let finite = volume(&[6], vec![4.], &[true]);
    for agg in [CombineOp::Sum, CombineOp::Keep, CombineOp::Replace] {
        let spec = AggSpec::new(agg, []).with_reduction_options(options);
        let mut budget = ar7_tracked_budget();
        let mut live = Cumulator::new(FRAME, spec);
        live.append(&volume(&[0, 1], vec![2., 3.], &[true; 2]), &mut budget).unwrap();
        live.append(&open, &mut budget).unwrap();
        let closed = match agg { CombineOp::Sum => 5., CombineOp::Keep => 2., CombineOp::Replace => 3., _ => unreachable!() };
        let before = volume(&[0, 5], vec![closed, 0.], &[true, false]);
        let snapshot = live.frame(&mut budget).unwrap();
        assert_same_values(&snapshot, &before);
        let reserved = budget.report().reserved_bytes;
        assert!(matches!(live.append(&finite, &mut budget), Err(volas_time::TimeError::Core(VolasError::Value(message)))
            if message == "reduction input contains NaN"));
        assert_eq!(budget.report().reserved_bytes, reserved);
        assert_eq!(live.forming_bar().unwrap().last_ts(), Some(5 * MINUTE));
        assert_eq!(live.forming_bar().unwrap().open_key(), Some(5 * MINUTE));
        assert_same_values(live.forming_bar().unwrap().bars().unwrap(), &open);
        assert_same_values(&live.frame(&mut budget).unwrap(), &before);
        assert_same_values(&snapshot, &before);
        assert_eq!(budget.report().reserved_bytes, reserved);

        live.append(&volume(&[5], vec![-0.], &[true]), &mut budget).unwrap();
        live.append(&finite, &mut budget).unwrap();
        let value = if agg == CombineOp::Keep { -0. } else { 4. };
        let expected = volume(&[0, 5], vec![closed, value], &[true; 2]);
        assert_same_values(&live.frame(&mut budget).unwrap(), &expected);
    }
}

#[test]
fn streaming_missing_cells_suppress_nan_raise_in_the_same_bucket() {
    let options = ReductionOptions {
        skipna: false, nan_policy: NanPolicy::Raise, ..ReductionOptions::default()
    };
    let missing = volume(&[0], vec![0.], &[false]);
    let nan = volume(&[1], vec![f64::from_bits(0x7ff8_0000_0000_0042)], &[true]);
    for agg in [CombineOp::Sum, CombineOp::Keep, CombineOp::Replace] {
        let spec = AggSpec::new(agg, []).with_reduction_options(options);
        let mut budget = MemoryBudget::tracked();
        let mut bar = FormingBar::from_bars(missing.clone(), FRAME, spec, &mut budget).unwrap();
        let FoldOutcome::Updated { row, replaced_last_fine } = bar.fold_bar(&nan, 0, &mut budget).unwrap() else {
            panic!("expected same-period fold");
        };
        assert!(!replaced_last_fine);
        assert_same_values(&row, &missing);
        assert_eq!(bar.last_ts(), Some(MINUTE));
        assert_eq!(bar.bars().unwrap().height(), 2);
        assert!(bar.bars().unwrap().columns()[0].is_valid(1));
        assert_eq!(bar.bars().unwrap().columns()[0].get_f64(1).to_bits(), 0x7ff8_0000_0000_0042);
    }
}

#[test]
fn preaggregated_count_seed_requires_i64_and_preserves_valid_display_and_raw_count() {
    let spec = AggSpec::new(CombineOp::Count, []);
    let mut ledger = ar7_tracked_budget();
    let wrong = bars(&[0], vec![("x", Column::f64(vec![9.0]))]);
    assert!(matches!(
        FormingBar::seeded(FRAME, spec.clone(), &wrong, &mut ledger),
        Err(volas_time::TimeError::Core(VolasError::DType(message)))
            if message.contains("count column \"x\" requires int64")
    ));
    assert_eq!(wrong.columns()[0].as_f64().unwrap(), [9.0]);
    assert_eq!(ledger.report().reserved_bytes, 0);

    let display = bars(&[0], vec![("x", Column::i64(vec![99]))]);
    let mut seeded = FormingBar::seeded(FRAME, spec.clone(), &display, &mut ledger).unwrap();
    assert_eq!(display.columns()[0].as_i64().unwrap(), [99]);
    for (value, replaces) in [(42, false), (32, true)] {
        let next = bars(&[1], vec![("x", Column::i64(vec![value]))]);
        let FoldOutcome::Updated { row, replaced_last_fine } = seeded.fold_bar(&next, 0, &mut ledger).unwrap()
            else { panic!("expected a same-period Count row"); };
        assert_eq!(replaced_last_fine, replaces);
        assert_eq!(row.columns()[0].dtype(), DType::I64);
        assert!(row.columns()[0].is_valid(0));
        assert_eq!(row.columns()[0].as_i64().unwrap(), [2]);
        assert_eq!(row.index().name(), Some("time"));
        let IndexKind::Datetime(labels, zone) = row.index().kind() else {
            panic!("expected a labelled datetime grid");
        };
        assert_eq!(labels.as_slice(), &[0]);
        assert_eq!(zone, &Tz::Offset(8 * 3600));
    }
    let before_drop = ledger.report().reserved_bytes;
    drop((seeded, display));
    assert!(ledger.report().reserved_bytes < before_drop);
    assert_ar7_reclaimed(&ledger, 1);

    let empty = bars(&[], vec![("x", Column::f64(vec![]))]);
    let mut seeded = FormingBar::seeded(FRAME, spec, &empty, &mut ledger).unwrap();
    assert_eq!(seeded.empty_raw_seed().unwrap().columns()[0].dtype(), DType::F64);
    let tick = bars(&[1], vec![("x", Column::f64(vec![f64::NAN]))]);
    let FoldOutcome::Updated { row, replaced_last_fine: false } = seeded.fold_bar(&tick, 0, &mut ledger).unwrap()
        else { panic!("expected first coarse row"); };
    assert_eq!(row.height(), 1);
    assert!(row.columns()[0].is_valid(0));
    assert_eq!(row.columns()[0].as_i64().unwrap(), [1]);
}

#[test]
fn checkpoint_free_append_and_resend_gate_nan_at_the_published_minimum() {
    let nan = f64::from_bits(0x7ff8_0000_0000_0857);
    for min_count in [1, 2, 3] {
        for minute in [0, 1] {
            let spec = AggSpec::new(CombineOp::Sum, []).with_reduction_options(ReductionOptions {
                nan_policy: NanPolicy::Raise, min_count, ..Default::default()
            });
            let held = volume(&[0], vec![nan], &[true]);
            let incoming = volume(&[minute], vec![nan], &[true]);
            let mut ledger = ar7_tracked_budget();
            let mut seeded = FormingBar::seeded(FRAME, spec.clone(), &held, &mut ledger).unwrap();
            let mut restored = forming_bar::checkpoint(&seeded, &held, &mut ledger).unwrap();
            for state in [&mut seeded, &mut restored] {
                let before = ledger.report().reserved_bytes;
                let out = state.fold_bar(&incoming, 0, &mut ledger);
                let eligible = if minute == 0 { 1 } else { 2 };
                if min_count <= eligible {
                    assert!(matches!(out, Err(volas_time::TimeError::Core(VolasError::Value(_)))));
                    assert_eq!(ledger.report().reserved_bytes, before);
                    assert_eq!(state.bars().unwrap().height(), 1);
                    assert!(state.bars().unwrap().columns()[0].is_valid(0));
                    assert_eq!(state.bars().unwrap().columns()[0].as_f64().unwrap()[0].to_bits(), nan.to_bits());
                    assert_eq!(state.last_ts(), Some(0));
                } else {
                    let FoldOutcome::Updated { row, replaced_last_fine } = out.unwrap()
                        else { panic!("expected one coarse row"); };
                    assert_eq!(replaced_last_fine, minute == 0);
                    assert_eq!(row.height(), 1);
                    assert_eq!(row.columns()[0].dtype(), DType::F64);
                    assert!(!row.columns()[0].is_valid(0));
                    assert_eq!(state.bars().unwrap().height(), eligible);
                    assert_eq!(state.last_ts(), Some(minute * MINUTE));
                }
            }
            drop((seeded, restored, held, spec));
            assert_ar7_reclaimed(&ledger, 1);
        }
    }
}
