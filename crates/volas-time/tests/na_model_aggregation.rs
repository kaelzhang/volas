use volas_core::{
    Column, ColumnView, CombineOp, DType, DataFrame, Index, IndexKind, NanPolicy, ReductionOptions, Tz, Validity,
    VolasError,
};
use volas_time::{aggregate_period, cumulate, Agg, AggSpec, Cumulator, OpenPeriod, PeriodAggregate, TimeFrame};

const MINUTE: i64 = 60_000_000_000;
const FRAME: TimeFrame = TimeFrame::Min5;
const AGGS: [Agg; 6] = [Agg::First, Agg::Last, Agg::Max, Agg::Min, Agg::Sum, Agg::Count];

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
        assert_eq!(left.validity_mask(true), right.validity_mask(true));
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
    for dtype in [DType::F32, DType::F64, DType::I32, DType::I64] {
        let source = Column::na_of(dtype, 2).unwrap();
        for rows in [&[][..], &[0, 1][..]] {
            for agg in AGGS {
                let result = agg.reduce(&source, rows, options).unwrap();
                if agg == Agg::Count {
                    assert!(result.is_valid(0));
                    assert_eq!(result.as_i64(), Some(&[0][..]));
                } else {
                    assert_eq!(result.dtype(), dtype);
                    assert!(!result.is_valid(0), "{agg:?} {dtype}");
                }
            }
            let sum = Agg::Sum.reduce(&source, rows, zero).unwrap();
            assert_eq!(sum.dtype(), dtype);
            assert!(sum.is_valid(0));
            assert_eq!(sum.get_f64(0), 0.);
        }
    }

    let empty = bars(&[], vec![("observed", Column::str(vec![]))]);
    let spec = AggSpec::new(Agg::Count, []);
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
    for (agg, ordinary) in [(Agg::First, 1.), (Agg::Last, 3.), (Agg::Max, 3.), (Agg::Min, 1.), (Agg::Sum, 4.)] {
        let propagated = agg.reduce(&source, &rows, defaults).unwrap();
        assert!(propagated.is_valid(0));
        assert!(propagated.get_f64(0).is_nan(), "{agg:?}");
        let omitted = agg.reduce(&source, &rows, omit).unwrap();
        assert!(omitted.is_valid(0));
        assert_eq!(omitted.get_f64(0), ordinary, "{agg:?}");
        assert!(matches!(agg.reduce(&source, &rows, raise), Err(VolasError::Value(_))));
        assert!(agg.reduce(&source, &[0, 1, 3], raise).unwrap().is_valid(0));
        assert!(!agg.reduce(&source, &[2], omit).unwrap().is_valid(0));
    }
    for options in [defaults, omit, raise] {
        let count = Agg::Count.reduce(&source, &rows, options).unwrap();
        assert_eq!(count.as_i64(), Some(&[3][..]));
    }
    let infinities = Column::f32(vec![f32::NEG_INFINITY, f32::INFINITY]);
    assert_eq!(Agg::Count.reduce(&infinities, &[0, 1], raise).unwrap().as_i64(), Some(&[2][..]));
    let sum = Agg::Sum.reduce(&infinities, &[0, 1], raise).unwrap();
    assert!(sum.is_valid(0) && f32_values(&sum)[0].is_nan());
    let max = Agg::Max.reduce(&infinities, &[0, 1], omit).unwrap();
    assert!(max.is_valid(0));
    assert_eq!(f32_values(&max), &[f32::INFINITY]);

    let strict = ReductionOptions { skipna: false, ..defaults };
    assert!(!Agg::Sum.reduce(&source, &[0, 1, 3], strict).unwrap().is_valid(0));
    let threshold = ReductionOptions { min_count: 3, ..omit };
    assert!(!Agg::Sum.reduce(&source, &rows, threshold).unwrap().is_valid(0));
}

#[test]
fn count_plans_its_own_type_for_batch_and_live() {
    let make = |time: i64, present: bool| bars(&[time], vec![
        ("text", Column::str_from_options([present.then(|| "trade".to_owned())])),
        ("price", masked(vec![f64::INFINITY], &[present])),
        ("condition", Column::bool_from_options([present.then_some(false)])),
    ]);
    let spec = AggSpec::new(Agg::Count, []);
    let first = make(0, true);
    let second = make(1, true);
    let third = make(5, false);
    let mut live = Cumulator::from_frame(&first, FRAME, spec.clone()).unwrap();
    live.append(&second).unwrap();
    live.append(&third).unwrap();

    let mut raw = first;
    raw.append(&second).unwrap();
    raw.append(&third).unwrap();
    let expected = bars(&[0, 5], ["text", "price", "condition"].into_iter()
        .map(|name| (name, Column::i64(vec![2, 0]))).collect());
    assert_same_values(&cumulate(&raw, FRAME, &spec).unwrap(), &expected);
    assert_same_values(&live.into_frame().unwrap(), &expected);
}

#[test]
fn into_parts_preserves_empty_raw_schema() {
    let raw = bars(
        &[],
        vec![("price", Column::f32(vec![])), ("lots", Column::i32(vec![]))],
    );
    let cumulator = Cumulator::from_frame(&raw, FRAME, AggSpec::new(Agg::Count, [])).unwrap();
    let (output, open, aggregate, empty_seed) = cumulator.into_parts().unwrap();

    assert!(open.is_none());
    assert!(aggregate.is_none());
    let empty_seed = empty_seed.expect("empty input should retain its raw schema");
    assert_same_values(&empty_seed, &raw);
    assert_eq!(output.height(), 0);
    assert_eq!(output.names(), raw.names());
    assert!(output.columns().iter().all(|column| column.dtype() == DType::I64));
}

#[test]
fn threshold_survives_seed_correction_and_rollover() {
    let options = ReductionOptions { min_count: 2, nan_policy: NanPolicy::Omit, ..ReductionOptions::default() };
    let spec = AggSpec::ohlcv().with_reduction_options(options);
    let mut raw = volume(&[0, 1], vec![10., f64::NAN], &[true, false]);
    let mut live = Cumulator::from_frame(&raw, FRAME, spec.clone()).unwrap();
    assert!(!live.last().unwrap().unwrap().columns()[0].is_valid(0));
    for (bar, valid, value) in [
        (volume(&[1], vec![5.], &[true]), true, 15.),
        (volume(&[2], vec![f64::NAN], &[true]), true, 15.),
        (volume(&[2], vec![f64::NAN], &[false]), true, 15.),
        (volume(&[5], vec![20.], &[true]), false, 0.),
        (volume(&[6], vec![30.], &[true]), true, 50.),
    ] {
        live.append(&bar).unwrap();
        raw.append(&bar).unwrap();
        let last = live.last().unwrap().unwrap();
        assert_eq!(last.columns()[0].is_valid(0), valid);
        if valid { assert_eq!(last.columns()[0].get_f64(0), value); }
        assert_same_values(&live.frame().unwrap(), &cumulate(&raw, FRAME, &spec).unwrap());
        let open = live.open_period().unwrap();
        let rebuilt = PeriodAggregate::new(open, &spec, FRAME, &raw.index().tz()).unwrap();
        assert_same_values(rebuilt.current(), &last);
    }
    let last = live.last().unwrap().unwrap();
    let seeded = live.open_period().unwrap().clone();
    let mut restart = PeriodAggregate::new(&seeded, &spec, FRAME, &raw.index().tz()).unwrap();
    assert_same_values(restart.current(), &last);
    let next = volume(&[10], vec![40.], &[true]);
    let different = spec.clone().with_reduction_options(ReductionOptions { min_count: 1, ..options });
    assert!(matches!(restart.check_restart(&next, &different), Err(VolasError::Value(_))));
    restart.check_restart(&next, &spec).unwrap().land();
    assert!(!restart.current().columns()[0].is_valid(0));
}

#[test]
fn invalid_live_and_bulk_input_leave_every_snapshot_unchanged() {
    let options = ReductionOptions { nan_policy: NanPolicy::Raise, ..ReductionOptions::default() };
    let spec = AggSpec::ohlcv().with_reduction_options(options);
    let raw = volume(&[0, 5, 6], vec![10., 20., 30.], &[true; 3]);
    let mut live = Cumulator::from_frame(&raw, FRAME, spec).unwrap();
    let before = live.frame().unwrap();
    let before_raw = live.open_period().unwrap().bars().clone();
    let before_prefix = live.period_aggregate().unwrap().prefix(true).unwrap().clone();
    for invalid in [
        volume(&[6], vec![f64::NAN], &[true]),
        volume(&[7, 10, 11], vec![40., 50., f64::NAN], &[true; 3]),
    ] {
        assert!(matches!(live.append(&invalid), Err(VolasError::Value(_))));
        assert_same_values(&live.frame().unwrap(), &before);
        assert_same_values(live.open_period().unwrap().bars(), &before_raw);
        assert_same_values(live.period_aggregate().unwrap().prefix(true).unwrap(), &before_prefix);
    }
}

#[test]
fn forming_fold_checks_every_column_before_publication() {
    use volas_core::{FoldLayout, MemoryBudget};

    let mut target = bars(&[0], vec![("high", Column::f64(vec![10.])), ("volume", Column::f64(vec![100.]))]);
    let incoming = bars(&[1], vec![("high", Column::f64(vec![12.])), ("volume", Column::f64(vec![f64::NAN]))]);
    let ops = [(0, 0, CombineOp::Max), (1, 1, CombineOp::Sum)];
    let options = ReductionOptions { nan_policy: NanPolicy::Raise, ..ReductionOptions::default() };
    let original = target.clone();
    let spec = AggSpec::ohlcv();
    let layout = FoldLayout::new(&original, |name| spec.agg_for(name).as_combine_op(), options).unwrap();
    let mut budget = MemoryBudget::host_default();
    let mut checkpoint = layout.seed_checkpoint(&original, &[0], &mut budget).unwrap();
    let fold = target.check_forming_fold(0, &incoming, 0, &ops, options, &mut checkpoint).unwrap();
    assert!(matches!(fold.land_with_budget(&mut budget), Err(VolasError::Value(_))));
    assert_same_values(&target, &original);
    assert!(!checkpoint.has_previous());
}

#[test]
fn forming_replay_revises_only_the_changed_generation() {
    use volas_core::IndicatorOptions;

    let mut target = bars(&[0, 5], vec![("close", Column::f64(vec![10., 0.]))]);
    let incoming = bars(&[6], vec![("close", Column::f64(vec![-0.]))]);
    let ops = [(0, 0, CombineOp::Replace)];
    let options = ReductionOptions::default();
    let binding = |frame: &DataFrame, end| {
        frame.checkpoint_binding("close".into(), IndicatorOptions::default(), 0, end).unwrap()
    };
    let prefix = binding(&target, 1);
    let former = binding(&target, 2);

    target.check_refold_forming_row(1, &incoming, &ops, options).unwrap()
        .land().unwrap();
    assert!(target.proves_checkpoint(&prefix));
    assert!(!target.proves_checkpoint(&former));
    assert_eq!(target.columns()[0].get_f64(1).to_bits(), (-0.0_f64).to_bits());

    let revised = binding(&target, 2);
    target.check_refold_forming_row(1, &incoming, &ops, options).unwrap()
        .land().unwrap();
    assert!(target.proves_checkpoint(&revised));
    let probe = target.forming_fold_probe().unwrap();
    let history = probe.continuation().unwrap().source_history;
    assert_eq!(probe.origin(), 1);
    assert_eq!(history.spans.len(), 1);
    assert_eq!(history.generation_at(1), Some(revised.source));
}

#[test]
fn raw_source_directory_reservation_shares_the_fold_budget() {
    use volas_core::{FoldLayout, MemoryBudget};

    let seed = DataFrame::from_columns(vec![], vec![], 1).unwrap();
    let layout = FoldLayout::new(&seed, |_| CombineOp::Keep, ReductionOptions::default()).unwrap();
    let mut checkpoint = layout.seed_checkpoint(&seed, &[0], &mut MemoryBudget::host_default()).unwrap();
    let mut raw = seed.clone();
    let mut current = seed.clone();
    let mut before = seed.clone();
    let input = layout.admit(&seed, &seed).unwrap();
    let bar = input.bar(0).unwrap();
    let mut raw_layout = None;
    let original = raw.continuation().unwrap();

    // Price the candidate in the same layout with the raw append absent.
    // The forked raw frame then has to seal its old span in the same budget.
    let branch_bytes = bar.prepare_checkpoint(
        &mut current.clone(), &mut before.clone(), &[], &mut checkpoint.clone(), false,
    ).unwrap().land(&mut MemoryBudget::host_default(), |budget| Ok(budget.committed())).unwrap();
    let mut budget = MemoryBudget::with_cap(Some(u64::try_from(branch_bytes).unwrap()));
    let append = bar.prepare_append_cached(&mut raw, &mut raw_layout).unwrap();
    let error = bar.prepare_checkpoint(&mut current, &mut before, &[], &mut checkpoint, false).unwrap()
        .land(&mut budget, |budget| append.reserve(budget)).err().unwrap();
    assert!(matches!(&error, VolasError::Memory(message) if message.contains("source history")), "{error:?}");
    assert_eq!(budget.committed(), 0);
    assert_eq!(raw.height(), 1);
    assert_eq!(raw.continuation().unwrap(), original);
    assert!(!checkpoint.has_previous());

    let append = bar.prepare_append_cached(&mut raw, &mut raw_layout).unwrap();
    bar.prepare_checkpoint(&mut current, &mut before, &[], &mut checkpoint, false).unwrap()
        .land(&mut MemoryBudget::host_default(), |budget| append.reserve(budget)).unwrap().land();
    let history = raw.continuation().unwrap().source_history;
    assert_eq!(raw.height(), 2);
    assert_eq!(history.generation_at(0), original.source_history.generation_at(0));
    assert_ne!(history.generation_at(0), history.generation_at(1));
    assert!(checkpoint.has_previous());
}

#[test]
fn forming_fold_continues_below_threshold_with_the_raw_participation() {
    use volas_core::{FoldLayout, MemoryBudget};

    for skipna in [true, false] {
        let options = ReductionOptions { skipna, min_count: 2, ..ReductionOptions::default() };
        let spec = AggSpec::new(Agg::Sum, [("open".into(), Agg::First)])
            .with_reduction_options(options);
        let raw = bars(&[0, 1], vec![
            ("volume", Column::f64(vec![100., 50.])),
            ("open", Column::f64(vec![10., 20.])),
        ]);
        let first = raw.slice_data(0, 1).unwrap();
        let mut target = cumulate(&first, FRAME, &spec).unwrap();
        assert!(target.columns().iter().all(|col| !col.is_valid(0)));
        let mut budget = MemoryBudget::host_default();
        let layout = FoldLayout::new(&raw, |name| spec.agg_for(name).as_combine_op(), options).unwrap();
        let mut checkpoint = layout.seed_checkpoint(&raw, &[0], &mut budget).unwrap();
        let ops = [(0, 0, CombineOp::Sum), (1, 1, CombineOp::Keep)];
        let rejected = target.check_forming_fold(0, &raw, 1, &ops, options, &mut checkpoint).unwrap()
            .land_with_budget(&mut MemoryBudget::with_cap(Some(0)));
        assert!(matches!(rejected, Err(VolasError::Memory(_))));
        assert!(target.columns().iter().all(|col| !col.is_valid(0)));
        assert!(!checkpoint.has_previous());
        target.check_forming_fold(0, &raw, 1, &ops, options, &mut checkpoint).unwrap()
            .land_with_budget(&mut budget).unwrap();

        assert!(target.columns().iter().all(|col| col.is_valid(0)));
        assert_eq!(target.columns()[0].as_f64(), Some(&[150.][..]));
        assert_eq!(target.columns()[1].as_f64(), Some(&[10.][..]));
        assert_same_values(&target, &cumulate(&raw, FRAME, &spec).unwrap());

        let mut live = Cumulator::from_frame(&first, FRAME, spec).unwrap();
        live.append(&raw.slice_data(1, 2).unwrap()).unwrap();
        assert_same_values(&live.frame().unwrap(), &target);
    }
}

#[test]
fn forming_fold_retains_valid_nan_and_actual_na_below_threshold() {
    use volas_core::{FoldLayout, MemoryBudget};

    let options = ReductionOptions { skipna: false, min_count: 2, ..ReductionOptions::default() };
    let spec = AggSpec::new(Agg::Sum, []).with_reduction_options(options);
    let raw = bars(&[0, 1, 2], vec![
        ("nan", Column::f64(vec![f64::NAN, 10., 20.])),
        ("na", masked(vec![99., 10., 20.], &[false, true, true])),
    ]);
    let mut target = cumulate(&raw.slice_data(0, 1).unwrap(), FRAME, &spec).unwrap();
    assert!(target.columns().iter().all(|col| !col.is_valid(0)));
    let layout = FoldLayout::new(&raw, |_| CombineOp::Sum, options).unwrap();
    let mut budget = MemoryBudget::host_default();
    let mut checkpoint = layout.seed_checkpoint(&raw, &[0], &mut budget).unwrap();
    let ops = [(0, 0, CombineOp::Sum), (1, 1, CombineOp::Sum)];
    for row in 1..raw.height() {
        target.check_forming_fold(0, &raw, row, &ops, options, &mut checkpoint).unwrap()
            .land_with_budget(&mut budget).unwrap();
    }
    assert!(target.columns()[0].is_valid(0));
    assert!(target.columns()[0].get_f64(0).is_nan());
    assert!(!target.columns()[1].is_valid(0));
    assert_same_values(&target, &cumulate(&raw, FRAME, &spec).unwrap());
}

#[test]
fn grouped_fold_prices_the_output_without_executing_the_reduction() {
    use volas_core::{MaterializationPlan, MemoryBudget, RowGroups};

    let column = Column::i64(vec![3, i64::MAX, 1]);
    let groups = RowGroups::from_offsets(&[0, 1, 2], &[0, 1, 3], 3).unwrap();
    let mut plan = MaterializationPlan::new("grouped sum", 2);
    let fold = groups.plan_fold(&mut plan, &column, CombineOp::Sum, ReductionOptions::default(), 0, 0).unwrap();
    let mut budget = MemoryBudget::with_cap(Some(u64::try_from(plan.peak_bytes()).unwrap()));
    let mut admitted = plan.admit(&mut budget).unwrap();
    assert!(matches!(fold.execute(&mut admitted), Err((1, VolasError::Overflow(_)))));
}

#[test]
fn grouped_string_fold_prices_the_selected_valid_endpoint() {
    use volas_core::{MaterializationPlan, MemoryBudget, RowGroups};

    let column = Column::str_from_options([
        None, Some("left".into()), Some("right".into()), None, Some("below threshold".into()),
    ]);
    let groups = RowGroups::from_offsets(&[0, 1, 2, 3, 4], &[0, 4, 5], 5).unwrap();
    let options = ReductionOptions { min_count: 2, ..ReductionOptions::default() };
    for (op, text) in [(CombineOp::Keep, "left"), (CombineOp::Replace, "right")] {
        let mut plan = MaterializationPlan::new("grouped string fold", 2);
        let fold = groups.plan_fold(&mut plan, &column, op, options, 0, 0).unwrap();
        let mut budget = MemoryBudget::with_cap(Some(u64::try_from(plan.peak_bytes()).unwrap()));
        let mut admitted = plan.admit(&mut budget).unwrap();
        let result = fold.execute(&mut admitted).unwrap();
        admitted.finish();
        assert!(result.is_valid(0));
        assert_eq!(result.str_at(0), Some(text));
        assert!(!result.is_valid(1));
    }
}

#[test]
fn snapshot_and_live_seed_preserve_effective_options() {
    let options = ReductionOptions { skipna: false, min_count: 2, nan_policy: NanPolicy::Omit };
    let spec = AggSpec::ohlcv().with_reduction_options(options);
    let snapshot = spec.assignments();
    let restored = AggSpec::from_assignments(snapshot.clone()).unwrap();
    let columns = vec!["volume".into()];
    assert_eq!(snapshot.options, options);
    assert_eq!(restored.assignments(), snapshot);
    assert!(restored.equivalent_for(&spec, &columns));
    assert!(!restored.equivalent_for(&AggSpec::ohlcv(), &columns));

    let input = volume(&[0, 1], vec![-0.0, f64::NAN], &[true, false]);
    let seeded = OpenPeriod::new(input.clone()).unwrap();
    let aggregate = PeriodAggregate::new(&seeded, &restored, FRAME, &input.index().tz()).unwrap();
    assert_same_values(aggregate.current(), &cumulate(&input, FRAME, &spec).unwrap());
    assert!(!aggregate.current().columns()[0].is_valid(0));
}

#[test]
fn valid_nan_payloads_match_before_and_after_resend() {
    let spec = AggSpec::new(Agg::Sum, [
        ("first".into(), Agg::First),
        ("last".into(), Agg::Last),
        ("min".into(), Agg::Min),
        ("max".into(), Agg::Max),
    ]);
    let same_columns = |minutes: &[i64], values: &[f64]| {
        let cols = ["first", "last", "min", "max", "sum"].into_iter()
            .map(|name| (name, Column::f64(values.to_vec()))).collect();
        bars(minutes, cols)
    };
    let start = same_columns(&[0, 1], &[f64::INFINITY, f64::NEG_INFINITY]);
    let mut raw = start.clone();
    let mut live = Cumulator::from_frame(&start, FRAME, spec.clone()).unwrap();
    assert!(live.last().unwrap().unwrap().columns().iter().all(|col| col.is_valid(0)));
    let nan = f64::from_bits(0x7ff8_0000_0000_0042);
    for revised in [same_columns(&[2], &[nan]), same_columns(&[2], &[7.]), same_columns(&[5], &[2.])] {
        live.append(&revised).unwrap();
        raw.append(&revised).unwrap();
        assert_same_values(&live.frame().unwrap(), &cumulate(&raw, FRAME, &spec).unwrap());
    }
}

#[test]
fn sum_retains_time_column_width_and_checks_integer_range() {
    let defaults = ReductionOptions::default();
    let integers = Column::i32(vec![i32::MAX, 1]);
    assert_eq!(Agg::Sum.reduce(&integers, &[0], defaults).unwrap().dtype(), DType::I32);
    assert!(matches!(Agg::Sum.reduce(&integers, &[0, 1], defaults), Err(VolasError::Overflow(_))));
    let exact = Column::i64(vec![9_007_199_254_740_993, 2]);
    let sum = Agg::Sum.reduce(&exact, &[0, 1], defaults).unwrap();
    assert_eq!(sum.as_i64(), Some(&[9_007_199_254_740_995][..]));
}

#[test]
fn grouped_count_admits_i64_storage_for_narrow_sources() {
    use volas_core::{MaterializationPlan, MemoryBudget, RowGroups};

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
        let make_plan = || {
            let mut mat = MaterializationPlan::new("count values", selections.len());
            let fold = groups.plan_fold(&mut mat, source, CombineOp::Count, options, 0, 0).unwrap();
            (mat, fold)
        };
        let (mat, _) = make_plan();
        assert_eq!(mat.persistent_bytes(), u128::from(bytes));
        assert!(matches!(mat.admit(&mut MemoryBudget::with_cap(Some(bytes - 1))), Err(VolasError::Memory(_))));
        let (mat, fold) = make_plan();
        let mut admitted = mat.admit(&mut MemoryBudget::with_cap(Some(bytes))).unwrap();
        let count = fold.execute(&mut admitted).unwrap();
        admitted.finish();
        assert_eq!(count.as_i64(), Some(&[1, 1][..]));
        assert_eq!(count.null_count(), 0);
    }

    let raw = bars(&[0, 1, 5], ["f32", "i32", "bool"].into_iter().zip(sources).collect());
    let output = cumulate(&raw, FRAME, &AggSpec::new(Agg::Count, [])).unwrap();
    for column in output.columns() {
        assert_eq!(column.as_i64(), Some(&[1, 1][..]));
    }
}

#[test]
fn thresholded_float_prefix_keeps_unrounded_contributions() {
    let options = ReductionOptions { min_count: 3, ..ReductionOptions::default() };
    let spec = AggSpec::ohlcv().with_reduction_options(options);
    let mut raw = volume(&[0, 1], vec![1e20, 1.], &[true; 2]);
    let mut live = Cumulator::from_frame(&raw, FRAME, spec.clone()).unwrap();
    assert!(!live.last().unwrap().unwrap().columns()[0].is_valid(0));

    for incoming in [volume(&[2], vec![-1e20], &[true]), volume(&[2], vec![0.], &[true]),
        volume(&[2], vec![-1e20], &[true])]
    {
        live.append(&incoming).unwrap();
        raw.append(&incoming).unwrap();
        assert_same_values(&live.frame().unwrap(), &cumulate(&raw, FRAME, &spec).unwrap());
        assert!(!live.period_aggregate().unwrap().prefix(true).unwrap().columns()[0].is_valid(0));
    }
    assert_eq!(live.last().unwrap().unwrap().columns()[0].as_f64(), Some(&[1.][..]));
}

#[test]
fn failed_displayed_fold_preserves_raw_current_previous_and_target() {
    use volas_core::FoldLayout;
    use volas_time::TimedBar;

    let options = ReductionOptions { nan_policy: NanPolicy::Raise, ..ReductionOptions::default() };
    let spec = AggSpec::new(Agg::Sum, []).with_reduction_options(options);
    let initial = bars(&[0, 1], vec![
        ("first", Column::f64(vec![1., 2.])), ("second", Column::f64(vec![3., 4.])),
    ]);
    let tz = initial.index().tz();
    let mut open = OpenPeriod::new(initial.clone()).unwrap();
    let mut state = PeriodAggregate::new(&open, &spec, FRAME, &tz).unwrap();
    let mut target = state.current().clone();
    let snapshot = target.clone();
    let previous = state.prefix(true).unwrap().clone();
    let layout = FoldLayout::new(open.bars(), |_| CombineOp::Sum, options).unwrap().project(&target).unwrap();

    let invalid = bars(&[1], vec![
        ("first", Column::f64(vec![20.])), ("second", Column::f64(vec![f64::NAN])),
    ]);
    let batch = layout.admit(open.bars(), &invalid).unwrap();
    let bar = batch.bar(0).unwrap();
    let timed = TimedBar::new(&bar, FRAME, &tz).unwrap();
    let push = open.check_timed(&timed).unwrap();
    assert!(matches!(state.fold_bar(&mut target, push), Err(VolasError::Value(_))));
    assert_same_values(&target, &snapshot);
    assert_same_values(state.current(), &snapshot);
    assert_same_values(state.prefix(true).unwrap(), &previous);
    assert_same_values(open.bars(), &initial);

    let corrected = bars(&[1], vec![
        ("first", Column::f64(vec![5.])), ("second", Column::f64(vec![6.])),
    ]);
    let batch = layout.admit(open.bars(), &corrected).unwrap();
    let bar = batch.bar(0).unwrap();
    let timed = TimedBar::new(&bar, FRAME, &tz).unwrap();
    let push = open.check_timed(&timed).unwrap();
    state.fold_bar(&mut target, push).unwrap();
    assert_same_values(&target, &aggregate_period(open.bars(), &spec, FRAME, &tz).unwrap());
    assert_same_values(&target, state.current());
    assert_same_values(state.prefix(true).unwrap(), &previous);
}
