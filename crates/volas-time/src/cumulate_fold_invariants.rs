use volas_core::ColumnView;
use crate::{aggregate_period, cumulate, Agg, AggSpec, Cumulator, TimeFrame};
use volas_core::{Column, DataFrame, Index, MemoryBudget, SliceMode, Tz, Validity, VolasError};

const MINUTE: i64 = 60_000_000_000;

fn frame(stamps: &[i64], columns: Vec<Column>) -> DataFrame {
    DataFrame::new(
        (0..columns.len()).map(|i| format!("v{i}")).collect(), columns,
        Some(Index::new(None, volas_core::IndexKind::Datetime(stamps.to_vec().into(), Tz::Utc)).unwrap().with_name(Some("time".into()))),
    ).unwrap()
}

fn spec(agg: Agg, count: usize) -> AggSpec {
    let mut spec = AggSpec::ohlcv();
    for i in 0..count { spec.set(format!("v{i}"), agg); }
    spec
}

fn same_bits(got: &DataFrame, want: &DataFrame) {
    assert_eq!(got.index(), want.index());
    assert_eq!(got.names(), want.names());
    for (got, want) in got.columns().iter().zip(want.columns()) {
        assert_eq!(got.dtype(), want.dtype());
        assert!(got.equals(want), "{got:?} != {want:?}");
        match (got.view(), want.view()) {
            (ColumnView::F64(a, _), ColumnView::F64(b, _)) => assert_eq!(a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), b.iter().map(|x| x.to_bits()).collect::<Vec<_>>()),
            (ColumnView::F32(a, _), ColumnView::F32(b, _)) => assert_eq!(a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), b.iter().map(|x| x.to_bits()).collect::<Vec<_>>()),
            _ => {}
        }
    }
}

fn columns() -> Vec<Column> {
    let valid = Validity::from_valid_iter(8, [true, true, false, true, true, true, true, true]).unwrap();
    vec![
        Column::f64(vec![1e20, 3., f64::NAN, 4., -0., 0., -1e20, 1.]),
        Column::f32(vec![1e20, 3., f32::NAN, 4., -0., 0., -1e20, 1.]),
        Column::i64_with(vec![1, 3, i64::MAX, 4, 5, 6, 7, 8], valid.clone()).unwrap(),
        Column::i32_with(vec![1, 3, i32::MIN, 4, 5, 6, 7, 8], valid.clone()).unwrap(),
        { let values = vec![8, 7, i64::MIN, 5, 4, 3, 2, 1]; let valid = volas_core::Validity::from_valid_iter(values.len(), values.iter().map(|&value| value != i64::MIN)).unwrap(); Column::datetime_with(values, valid).unwrap() },
        Column::bool_with(vec![true, false, true, false, true, false, true, false], valid.clone()).unwrap(),
        Column::str_from_options([Some("a".into()), Some("长".into()), None, Some("four".into()), Some("".into()), Some("z".into()), Some("longer text".into()), Some("last".into())]),
    ]
}

#[test]
fn column_builders_match_the_period_fold_for_every_dtype_and_aggregator() {
    for agg in [Agg::First, Agg::Last, Agg::Max, Agg::Min, Agg::Sum, Agg::Count] {
        for col in columns() {
            let kept = col.take(&[1, 3, 4, 5, 6, 7]).unwrap();
            let df = frame(
                &[0, MINUTE, 5 * MINUTE, 6 * MINUTE, 7 * MINUTE, 10 * MINUTE],
                vec![kept],
            );
            let spec = spec(agg, 1);
            if !agg.as_combine_op().supports(df.columns()[0].dtype()) {
                assert!(cumulate(&df, TimeFrame::Min5, &spec).is_err());
                continue;
            }
            let mut want = aggregate_period(
                &df.slice_rows_in_budget(0, 2, SliceMode::ReadOnly, &mut volas_core::MemoryBudget::host_default()).unwrap(),
                &spec,
                TimeFrame::Min5,
                &Tz::Utc,
            )
            .unwrap();
            for (a, b) in [(2, 5), (5, 6)] {
                want.append(
                    &aggregate_period(
                        &df.slice_rows_in_budget(a, b, SliceMode::ReadOnly, &mut volas_core::MemoryBudget::host_default()).unwrap(),
                        &spec,
                        TimeFrame::Min5,
                        &Tz::Utc,
                    )
                    .unwrap(),
                )
                .unwrap();
            }
            same_bits(&cumulate(&df, TimeFrame::Min5, &spec).unwrap(), &want);
            let mut budget = MemoryBudget::host_default();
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
        for agg in [Agg::First, Agg::Last, Agg::Sum, Agg::Max, Agg::Min] {
            let got = volas_core::RowGroups::new(&rows, col.len()).unwrap().reduce(&col, agg.as_combine_op());
            if !agg.as_combine_op().supports(col.dtype()) {
                assert_eq!(got.unwrap_err().0, 0);
                continue;
            }
            let mut want = agg.reduce(&col, &rows[0], Default::default()).unwrap();
            want.append(&agg.reduce(&col, &rows[1], Default::default()).unwrap()).unwrap();
            same_bits(&frame(&[0, MINUTE], vec![got.unwrap()]), &frame(&[0, MINUTE], vec![want]));
        }
    }
    let mut assignment = spec(Agg::Sum, 2);
    let same_period = frame(&[0, MINUTE, 5 * MINUTE], vec![Column::i64(vec![i64::MAX, 1, 0]), Column::i32(vec![i32::MAX, 1, 0])]);
    assert!(cumulate(&same_period, TimeFrame::Min5, &assignment).unwrap_err().to_string().contains("int64"));
    assignment.set("v0", Agg::Last);
    assert!(cumulate(&same_period, TimeFrame::Min5, &assignment).unwrap_err().to_string().contains("int32"));
}

#[test]
fn live_checkpoints_match_refolding_after_first_last_and_middle_corrections() {
    for agg in [Agg::First, Agg::Last, Agg::Max, Agg::Min, Agg::Sum] {
        for col in columns() {
            if !agg.as_combine_op().supports(col.dtype()) { continue; }
            let values = frame(&(0..8).map(|i| i * MINUTE).collect::<Vec<_>>(), vec![col]);
            let spec = spec(agg, 1);
            let mut budget = MemoryBudget::host_default();
            let mut live = Cumulator::new(TimeFrame::Day1, spec.clone());
            let mut raw = values.slice_rows_in_budget(0, 1, SliceMode::ReadOnly, &mut volas_core::MemoryBudget::host_default()).unwrap();
            live.append(&raw, &mut budget).unwrap();
            for i in 0..8 {
                let bar = values.slice_rows_in_budget(i, i + 1, SliceMode::ReadOnly, &mut volas_core::MemoryBudget::host_default()).unwrap();
                raw.append(&bar).unwrap();
                live.append(&bar, &mut budget).unwrap();
                // Revise first, middle, and last bars while each is latest, then
                // restore it: a missing/NaN/extreme last value must be removable.
                for j in [7, 2, i] {
                    let correction = frame(&[i as i64 * MINUTE], vec![values.columns()[0].slice(j, j + 1).unwrap()]);
                    raw.append(&correction).unwrap();
                    live.append(&correction, &mut budget).unwrap();
                    same_bits(&live.last(&mut budget).unwrap().unwrap(), &aggregate_period(&raw, &spec, TimeFrame::Day1, &Tz::Utc).unwrap());
                }
            }
            let before = live.frame(&mut budget).unwrap();
            for i in [0, 3] {
                assert!(live.append(&values.slice_rows_in_budget(i, i + 1, SliceMode::ReadOnly, &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut budget).is_err());
                same_bits(&live.frame(&mut budget).unwrap(), &before);
            }
        }
    }
}

#[test]
fn overflow_priority_is_period_then_column_and_open_errors_stay_deferred() {
    let df = frame(&[0, MINUTE, 5 * MINUTE, 6 * MINUTE, 10 * MINUTE], vec![
        Column::i64(vec![0, 1, i64::MAX, 1, 0]),
        Column::i32(vec![i32::MAX, 1, 0, 1, 0]),
    ]);
    let spec = spec(Agg::Sum, 2);
    let err = cumulate(&df, TimeFrame::Min5, &spec).unwrap_err();
    assert!(err.to_string().contains("int32"), "{err}");
    let mut budget = MemoryBudget::host_default();
    let mut live = Cumulator::new(TimeFrame::Min5, spec.clone());
    live.append(&df.slice_rows_in_budget(0, 1, SliceMode::ReadOnly, &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut budget).unwrap();
    live.append(&df.slice_rows_in_budget(1, 2, SliceMode::ReadOnly, &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut budget).unwrap(); // only the open aggregate overflows
    assert!(matches!(live.last(&mut budget), Err(VolasError::Overflow(_))));
    let mut failing = Cumulator::new(TimeFrame::Min5, spec.clone());
    failing.append(&df.slice_rows_in_budget(0, 2, SliceMode::ReadOnly, &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut budget).unwrap();
    assert!(matches!(failing.into_parts(&mut budget), Err(VolasError::Overflow(_))));
    let batch = Cumulator::from_frame(&df.slice_rows_in_budget(0, 2, SliceMode::ReadOnly, &mut volas_core::MemoryBudget::host_default()).unwrap(), TimeFrame::Min5, spec.clone()).unwrap();
    assert!(matches!(batch.into_parts(&mut budget), Err(VolasError::Overflow(_))));
    let held = live.forming_bar().unwrap().bars().unwrap().clone();
    assert!(live.append(&df.slice_rows_in_budget(2, 3, SliceMode::ReadOnly, &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut budget).is_err()); // cannot close it
    assert!(live.forming_bar().unwrap().bars().unwrap().equals(&held));
    let fix = frame(&[MINUTE], vec![Column::i64(vec![1]), Column::i32(vec![-1])]);
    live.append(&fix, &mut budget).unwrap();
    assert!(live.last(&mut budget).is_ok());
    live.append(&df.slice_rows_in_budget(2, 3, SliceMode::ReadOnly, &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut budget).unwrap();
    assert_eq!(live.frame(&mut budget).unwrap().height(), 2);
}

#[test]
fn float_folds_preserve_zero_signs_nan_payloads_and_exact_cancellation() {
    let nan = f64::from_bits(0x7ff8_0000_0000_0042);
    let infinity = f64::INFINITY;
    let indeterminate = f64::NAN;
    let ops = [Agg::First, Agg::Last, Agg::Max, Agg::Min, Agg::Sum];
    for (values, prefixes) in [
        ([-0.0, 0.0, -0.0], [
            [-0.0; 3], [-0.0, 0.0, -0.0], [-0.0; 3], [-0.0; 3], [-0.0, 0.0, 0.0],
        ]),
        ([1e20, 1.0, -1e20], [
            [1e20; 3], [1e20, 1.0, -1e20], [1e20; 3], [1e20, 1.0, -1e20], [1e20, 1e20, 1.0],
        ]),
        ([infinity, -infinity, nan], [
            [infinity, infinity, nan], [infinity, -infinity, nan], [infinity, infinity, indeterminate],
            [infinity, -infinity, indeterminate], [infinity, indeterminate, indeterminate],
        ]),
        ([nan, 2.0, 3.0], [[nan; 3], [nan; 3], [indeterminate; 3], [indeterminate; 3], [indeterminate; 3]]),
    ] {
        let raw = frame(&[0, MINUTE, 2 * MINUTE], vec![
            Column::f32(values.map(|x| x as f32).to_vec()),
            Column::f64(values.to_vec()),
        ]);
        for (agg, expected) in ops.into_iter().zip(prefixes) {
            let spec = spec(agg, 2);
            let mut budget = MemoryBudget::host_default();
            let mut live = Cumulator::new(TimeFrame::Day1, spec.clone());
            for (i, value) in expected.into_iter().enumerate() {
                live.append(&raw.slice_rows_in_budget(i, i + 1, SliceMode::ReadOnly, &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut budget).unwrap();
                let last = live.last(&mut budget).unwrap().unwrap();
                let rebuilt = aggregate_period(&raw.slice_rows_in_budget(0, i + 1, SliceMode::ReadOnly, &mut volas_core::MemoryBudget::host_default()).unwrap(), &spec, TimeFrame::Day1, &Tz::Utc).unwrap();
                same_bits(&last, &rebuilt);
                assert_eq!(last.index().label_at(0), volas_core::Label::I64(0));
                let ColumnView::F32(narrow, _) = last.columns()[0].view() else { panic!("expected float32"); };
                let wide = last.columns()[1].as_f64().unwrap()[0];
                assert!(last.columns().iter().all(|column| column.is_valid(0)));
                // Opposing infinities produce a valid NaN. Its sign is platform dependent.
                if agg == Agg::Sum && values[0].is_infinite() && i == 1 {
                    assert!(wide.is_nan() && narrow[0].is_nan());
                } else {
                    assert_eq!(wide.to_bits(), value.to_bits(), "{agg:?} prefix {i}");
                    assert_eq!(narrow[0].to_bits(), (value as f32).to_bits(), "{agg:?} prefix {i}");
                }
            }
        }
    }
}

#[test]
fn rollover_keeps_the_original_grid_when_incoming_bars_use_another_zone() {
    let spec = spec(Agg::Sum, 1);
    let seed = frame(&[0], vec![Column::f64(vec![1.])]);
    let mut budget = MemoryBudget::host_default();
    let mut live = Cumulator::new(TimeFrame::Day1, spec.clone());
    live.append(&seed, &mut budget).unwrap();
    let mut raw = seed;
    for stamp in [1_440 * MINUTE, 2_500 * MINUTE, 2_880 * MINUTE] {
        let bar = frame(&[stamp], vec![Column::f64(vec![2.])]).set_index_tz(Tz::parse("+08:00").unwrap()).unwrap();
        raw.append(&bar).unwrap();
        live.append(&bar, &mut budget).unwrap();
        same_bits(&live.frame(&mut budget).unwrap(), &cumulate(&raw, TimeFrame::Day1, &spec).unwrap());
    }
}

#[test]
fn ieee_inputs_participate_in_initial_fold_and_resend_checkpoints() {
    use crate::{FoldOutcome, FormingBar};
    use volas_core::MemoryBudget;
    for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        for col in [Column::f64(vec![bad, 2., 3.]), Column::f32(vec![bad as f32, 2., 3.])] {
            for agg in [Agg::First, Agg::Last, Agg::Max, Agg::Min, Agg::Sum] {
                let spec = spec(agg, 1);
                let mut budget = MemoryBudget::host_default();
                let seed_two = frame(&[0], vec![col.take(&[1]).unwrap()]);
                let bar_bad_same = frame(&[MINUTE], vec![col.take(&[0]).unwrap()]);
                let bar_bad_next = frame(&[5 * MINUTE], vec![col.take(&[0]).unwrap()]);

                let mut initial = FormingBar::from_bars(seed_two.clone(), TimeFrame::Min5, spec.clone(), &mut budget).unwrap();
                let rolled = initial.rollover(&bar_bad_next, 0, &mut budget).unwrap();
                assert_ieee(&rolled.columns()[0], bad, "initial", agg);

                let mut fold = FormingBar::from_bars(seed_two.clone(), TimeFrame::Min5, spec.clone(), &mut budget).unwrap();
                let FoldOutcome::Updated { row, .. } = fold.fold_bar(&bar_bad_same, 0, &mut budget).unwrap() else {
                    panic!("expected same-period update");
                };
                let combined = match (agg, bad) {
                    (_, bad) if bad.is_nan() => bad,
                    (Agg::First, _) | (Agg::Min, f64::INFINITY) | (Agg::Max, f64::NEG_INFINITY) => 2.,
                    _ => bad,
                };
                assert_ieee(&row.columns()[0], combined, "fold", agg);

                let src_bad = frame(&[0], vec![col.take(&[0]).unwrap()]);
                let mut checkpoint = FormingBar::from_bars(src_bad, TimeFrame::Min5, spec.clone(), &mut budget).unwrap();
                let refolded = checkpoint.refold(&mut budget).unwrap();
                assert_ieee(&refolded.columns()[0], bad, "checkpoint", agg);

                let raw = frame(&[0, MINUTE, 2 * MINUTE], vec![col.clone()]);
                let mut live = Cumulator::from_frame(&raw, TimeFrame::Min5, spec.clone()).unwrap();
                live.append(&frame(&[2 * MINUTE], vec![col.slice(1, 2).unwrap()]), &mut budget).unwrap();
                let expected = match (agg, bad) {
                    (_, bad) if bad.is_nan() => bad,
                    (Agg::Last, _) | (Agg::Min, f64::INFINITY) | (Agg::Max, f64::NEG_INFINITY) => 2.,
                    _ => bad,
                };
                assert_ieee(&live.last(&mut budget).unwrap().unwrap().columns()[0], expected, "resend", agg);
            }
        }
    }
}

fn assert_ieee(column: &Column, expected: f64, stage: &str, agg: Agg) {
    assert!(column.is_valid(0), "{stage} {agg:?} {expected}");
    let actual = column.get_f64(0);
    if expected.is_nan() {
        assert!(actual.is_nan(), "{stage} {agg:?} {actual}");
    } else {
        assert_eq!(actual, expected, "{stage} {agg:?}");
    }
}

pub(crate) fn land_checkpoint(
    plan: crate::fold_input::PreparedCheckpoint<'_, '_>,
    budget: &mut MemoryBudget,
    admit_raw: impl FnOnce(&mut MemoryBudget) -> volas_core::Result<()>,
) -> volas_core::Result<()> {
    plan.land_checked(
        budget, 0, |scope| admit_raw(scope).map(|()| ((), 0)),
        crate::forming_bar::CheckpointLanding::Draft, &mut |_, _| Ok(()),
    )
}

pub(crate) fn reduce_first_bar(
    bar: &crate::fold_input::AdmittedBar<'_, '_>,
    index: Index,
    budget: &mut MemoryBudget,
) -> volas_core::Result<DataFrame> {
    let mut mat = volas_core::MaterializationPlan::new("cumulated frame bytes", 1);
    let plan = bar.plan_reduction(&mut mat, budget)?;
    let mut scope = budget.scope();
    let mut admitted = mat.admit(&mut scope)?;
    let row = plan.execute(index, &mut admitted)?;
    admitted.finish();
    scope.commit();
    Ok(row)
}

pub(crate) fn layout_for(
    frame: &DataFrame,
    operation: impl Fn(&str) -> volas_core::CombineOp,
    options: volas_core::ReductionOptions,
) -> volas_core::Result<crate::fold_input::FoldLayout> {
    crate::fold_input::FoldLayout::new_in_budget(
        frame, operation, options, &mut MemoryBudget::host_default(),
    )
}

pub(crate) fn admit_fold_rows<'a, 'p>(
    cache: &'p mut Option<crate::fold_input::FoldLayout>,
    raw: &DataFrame,
    rows: &'a DataFrame,
    op: volas_core::CombineOp,
    options: volas_core::ReductionOptions,
) -> volas_core::Result<crate::fold_input::AdmittedBars<'a, 'p>> {
    crate::fold_input::FoldLayout::admit_cached(
        cache, raw, rows, |_| op, options, &mut MemoryBudget::host_default(),
    )
}

mod fold_layout_admission {
    use super::{land_checkpoint, reduce_first_bar};
    use std::cell::Cell;
    use volas_core::{
        Column, ColumnView, CombineOp, DType, DataFrame, Index, IndexKind, MemoryBudget,
        ReductionOptions, Result, SliceMode, Tz, VolasError,
    };

    use crate::fold_input::{AdmittedBar, CheckpointFold, FoldLayout};
    use super::{layout_for, admit_fold_rows};

    const SUM: [(usize, usize, CombineOp); 1] = [(0, 0, CombineOp::Sum)];

    fn f64_frame(values: Vec<f64>) -> DataFrame {
        let n = values.len();
        DataFrame::new(
            vec!["x".into()],
            vec![Column::f64(values)],
            Some(Index::new(None, IndexKind::Datetime((0..n as i64).collect(), Tz::Utc)).unwrap()),
        )
        .unwrap()
    }

    fn seed(layout: &FoldLayout, raw: &DataFrame, positions: &[usize]) -> CheckpointFold {
        layout
            .seed_checkpoint(raw, positions, &mut MemoryBudget::host_default())
            .unwrap()
    }

    fn append_raw(frame: &mut DataFrame, bar: &AdmittedBar<'_, '_>) -> Result<()> {
        bar.prepare_append(frame)?
            .prepare(&mut MemoryBudget::host_default())?
            .land();
        Ok(())
    }

    #[test]
    fn schema_changes_retire_proofs_but_value_writes_keep_them() {
        let mut target = f64_frame(vec![1.]);
        let plan = layout_for(&target, |_| CombineOp::Sum, Default::default()).unwrap();
        target.set_column("x", Column::f64(vec![2.])).unwrap();
        assert!(plan.matches(&target));
        let original = target.clone();
        let incoming = f64_frame(vec![1.]);
        let mut cache = Some(plan.clone());
        let rows = admit_fold_rows(&mut cache, &original, &incoming, CombineOp::Sum, Default::default()).unwrap();
        let proof = rows.bar().unwrap();
        target.set_column("x", Column::i64(vec![2])).unwrap();
        assert!(!plan.matches(&target));
        assert!(proof.prepare_append(&mut target).is_err());
    }

    #[test]
    fn admitted_bar_updates_without_allocating_or_rechecking_positions() {
        let mut target = f64_frame(vec![2.]);
        let plan = layout_for(&target, |_| CombineOp::Sum, Default::default()).unwrap();
        let rows = f64_frame(vec![3.]);
        let mut cache = Some(plan.clone());
        let batch = admit_fold_rows(&mut cache, &target, &rows, CombineOp::Sum, Default::default()).unwrap();
        let two = f64_frame(vec![3., 4.]);
        let mut multiple = Some(plan.clone());
        assert!(admit_fold_rows(&mut multiple, &target, &two, CombineOp::Sum, Default::default()).unwrap().bar().is_err());
        let bar = batch.bar().unwrap();
        let mut current = f64_frame(vec![2.]);
        let mut fold = seed(&plan, &current, &[0]);
        land_checkpoint(bar.prepare_checkpoint(&mut current, SUM, &mut fold, false)
            .unwrap(), &mut MemoryBudget::host_default(), |_| Ok(()))
            .unwrap();
        assert_eq!(current.column("x").unwrap().as_f64().unwrap(), &[5.]);
        land_checkpoint(bar.prepare_checkpoint(&mut current, SUM, &mut fold, false)
            .unwrap(), &mut MemoryBudget::host_default(), |_| Ok(()))
            .unwrap();
        assert_eq!(current.column("x").unwrap().as_f64().unwrap(), &[8.]);
        let reduced = reduce_first_bar(&bar, current.index().as_ref().clone(), &mut MemoryBudget::host_default()).unwrap();
        assert_eq!(reduced.column("x").unwrap().as_f64().unwrap(), &[3.]);
        let raw = f64_frame(vec![f64::NAN, 3.]);
        let mut fold = seed(&plan, &raw, &[0, 1]);
        land_checkpoint(bar.prepare_checkpoint(&mut current, SUM, &mut fold, true)
            .unwrap(), &mut MemoryBudget::host_default(), |_| Ok(()))
            .unwrap();
        assert!(current.column("x").unwrap().is_valid(0));
        assert!(current.column("x").unwrap().get_f64(0).is_nan());
        append_raw(&mut target, &bar).unwrap(); // same timestamp replaces
        assert_eq!(target.height(), 1);
        assert_eq!(target.column("x").unwrap().get_f64(0), 3.);
    }

    #[test]
    fn foreign_and_retired_layouts_are_rejected_before_writing() {
        let target = f64_frame(vec![1.]);
        let plan = layout_for(&target, |_| CombineOp::Sum, Default::default()).unwrap();
        let rows = f64_frame(vec![2.]);
        let mut cache = Some(plan.clone());
        let batch = admit_fold_rows(&mut cache, &target, &rows, CombineOp::Sum, Default::default()).unwrap();
        let bar = batch.bar().unwrap();
        let mut foreign = f64_frame(vec![9.]);
        let mut current = target.clone();
        let mut fold = seed(&plan, &target, &[0]);
        assert!(bar
            .prepare_checkpoint(&mut current, std::iter::empty::<(usize, usize, CombineOp)>(), &mut fold, false)
            .is_err());
        let mut empty = f64_frame(vec![]);
        assert!(bar
            .prepare_checkpoint(&mut empty, SUM, &mut fold, false)
            .is_err());
        foreign
            .set_column("x", Column::str(vec!["bad".into()]))
            .unwrap();
        assert!(append_raw(&mut foreign, &bar).is_err());
        let unsupported =
            DataFrame::new(vec!["x".into()], vec![Column::str(vec!["s".into()])], None).unwrap();
        assert!(layout_for(&unsupported, |_| CombineOp::Sum, Default::default()).is_err());
    }

    #[test]
    fn integer_overflow_is_atomic_across_checkpoint_and_destination() {
        let target =
            DataFrame::new(vec!["x".into()], vec![Column::i64(vec![i64::MAX])], None).unwrap();
        let mut current = target.clone();
        let plan = layout_for(&target, |_| CombineOp::Sum, Default::default()).unwrap();
        let rows = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![1])], None).unwrap();
        let mut cache = Some(plan.clone());
        let batch = admit_fold_rows(&mut cache, &target, &rows, CombineOp::Sum, Default::default()).unwrap();
        let bar = batch.bar().unwrap();
        let mut fold = seed(&plan, &target, &[0]);
        assert!(land_checkpoint(
            bar.prepare_checkpoint(&mut current, SUM, &mut fold, false).unwrap(),
            &mut MemoryBudget::host_default(), |_| Ok(()),
        ).is_err());
        assert_eq!(current.column("x").unwrap().as_i64().unwrap(), &[i64::MAX]);
    }

    #[test]
    fn admitted_numeric_proofs_keep_float32_and_mixed_overflow_atomicity() {
        let make = |a, b| DataFrame::new(vec!["a".into(), "b".into()], vec![a, b], None).unwrap();
        let target = make(Column::f32(vec![2.]), Column::f64(vec![3.]));
        let rows = make(Column::f32(vec![4.]), Column::f64(vec![5.]));
        let plan = layout_for(&target, |_| CombineOp::Sum, Default::default()).unwrap();
        let mut cache = Some(plan.clone());
        let batch = admit_fold_rows(&mut cache, &target, &rows, CombineOp::Sum, Default::default()).unwrap();
        let bar = batch.bar().unwrap();
        let mut current = target.clone();
        let ops = [SUM[0], (1, 1, CombineOp::Sum)];
        let mut fold = seed(&plan, &target, &[0]);
        land_checkpoint(bar.prepare_checkpoint(&mut current, ops, &mut fold, false)
            .unwrap(), &mut MemoryBudget::host_default(), |_| Ok(()))
            .unwrap();
        assert_eq!(current.columns()[0].get_f64(0), 6.);
        assert_eq!(current.columns()[1].get_f64(0), 8.);
        let reduced = reduce_first_bar(&bar, current.index().as_ref().clone(), &mut MemoryBudget::host_default()).unwrap();
        assert_eq!(reduced.columns()[0].get_f64(0), 4.);

        let target = make(Column::f64(vec![2.]), Column::i64(vec![i64::MAX]));
        let snapshot = target.clone();
        let rows = make(Column::f64(vec![4.]), Column::i64(vec![1]));
        let plan = layout_for(&target, |_| CombineOp::Sum, Default::default()).unwrap();
        let mut cache = Some(plan.clone());
        let batch = admit_fold_rows(&mut cache, &target, &rows, CombineOp::Sum, Default::default()).unwrap();
        let bar = batch.bar().unwrap();
        let mut current = target.clone();
        let mut fold = seed(&plan, &target, &[0]);
        assert!(land_checkpoint(bar
            .prepare_checkpoint(&mut current, ops, &mut fold, false)
            .unwrap(), &mut MemoryBudget::host_default(), |_| Ok(()))
            .is_err());
        assert!(current.equals(&snapshot));
        let reduced = reduce_first_bar(&bar, current.index().as_ref().clone(), &mut MemoryBudget::host_default()).unwrap();
        assert_eq!(reduced.columns()[0].get_f64(0), 4.);
        assert_eq!(reduced.columns()[1].as_i64().unwrap(), &[1]);
    }

    #[test]
    fn schema_preserving_derivation_reuses_proof_and_coercion_retires_it() {
        let source = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![3, 4])], None).unwrap();
        let proof = layout_for(&source, |_| CombineOp::Sum, Default::default()).unwrap();
        assert!(proof.matches(&source.take_in_budget(&[1], &mut volas_core::MemoryBudget::host_default()).unwrap()));
        assert!(proof.matches(&source.slice_rows_in_budget(1, 2, SliceMode::ReadOnly, &mut volas_core::MemoryBudget::host_default()).unwrap()));
        let target = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![0.])], None).unwrap();
        let converted = target.admit_data_rows_in_budget(&source, &mut MemoryBudget::host_default()).unwrap();
        assert_eq!(converted.columns()[0].as_f64().unwrap(), &[3., 4.]);
        assert!(!proof.matches(&converted));
        assert!(proof.matches(&source));
        assert_eq!(source.columns()[0].as_i64().unwrap(), &[3, 4]);
    }

    #[test]
    fn cached_admission_and_bound_checkpoint_carry_each_target_once() {
        let mut target = f64_frame(vec![2.]);
        let rows = f64_frame(vec![3.]);
        let mut cached = None;
        let bars = FoldLayout::admit_cached(
            &mut cached,
            &target,
            &rows,
            |_| CombineOp::Sum,
            Default::default(),
            &mut MemoryBudget::host_default(),
        )
        .unwrap();
        let bar = bars.bar().unwrap();
        let mut current = f64_frame(vec![2.]);
        let mut checkpoint = seed(
            &layout_for(&current, |_| CombineOp::Sum, Default::default()).unwrap(),
            &current,
            &[0],
        );
        land_checkpoint(bar.prepare_checkpoint(&mut current, SUM, &mut checkpoint, false)
            .unwrap(), &mut MemoryBudget::host_default(), |_| Ok(()))
            .unwrap();
        assert_eq!(current.column("x").unwrap().get_f64(0), 5.);
        target.set_column("x", Column::i64(vec![7])).unwrap();
        // A changed schema is rebound at the single outer admission, not reused.
        let bars = FoldLayout::admit_cached(
            &mut cached,
            &target,
            &rows,
            |_| CombineOp::Sum,
            Default::default(),
            &mut MemoryBudget::host_default(),
        )
        .unwrap();
        assert_eq!(bars.rows().column("x").unwrap().dtype(), DType::I64);
    }

    #[test]
    fn bound_checkpoint_rejects_shape_schema_and_overflow_before_publication() {
        let target = f64_frame(vec![2.]);
        let rows = f64_frame(vec![3.]);
        let mut cached = None;
        let bars = FoldLayout::admit_cached(
            &mut cached,
            &target,
            &rows,
            |_| CombineOp::Sum,
            Default::default(),
            &mut MemoryBudget::host_default(),
        )
        .unwrap();
        let bar = bars.bar().unwrap();
        let mut current = target.clone();
        let mut checkpoint = seed(
            &layout_for(&current, |_| CombineOp::Sum, Default::default()).unwrap(),
            &current,
            &[0],
        );
        assert!(bar
            .prepare_checkpoint(&mut current, std::iter::empty::<(usize, usize, CombineOp)>(), &mut checkpoint, false)
            .is_err());
        let mut empty = f64_frame(vec![]);
        assert!(bar
            .prepare_checkpoint(&mut empty, SUM, &mut checkpoint, false)
            .is_err());
        assert!(current.equals(&target));
        land_checkpoint(
            bar.prepare_checkpoint(&mut current, SUM, &mut checkpoint, false).unwrap(),
            &mut MemoryBudget::host_default(), |_| Ok(()),
        ).unwrap();
        assert_eq!(current.column("x").unwrap().get_f64(0), 5.);

        let make =
            |value| DataFrame::new(vec!["x".into()], vec![Column::i64(vec![value])], None).unwrap();
        let target = make(i64::MAX);
        let source = make(1);
        let layout = layout_for(&target, |_| CombineOp::Sum, Default::default()).unwrap();
        let mut cache = Some(layout.clone());
        let bars = admit_fold_rows(&mut cache, &target, &source, CombineOp::Sum, Default::default()).unwrap();
        let bar = bars.bar().unwrap();
        let mut current = target.clone();
        let snapshot = current.clone();
        let mut checkpoint = seed(
            &layout_for(&current, |_| CombineOp::Sum, Default::default()).unwrap(),
            &current,
            &[0],
        );
        assert!(land_checkpoint(bar
            .prepare_checkpoint(&mut current, SUM, &mut checkpoint, false)
            .unwrap(), &mut MemoryBudget::host_default(), |_| Ok(()))
            .is_err());
        assert!(current.equals(&snapshot));
    }

    #[test]
    fn bound_checkpoint_cancelled_append_keeps_dense_mask() {
        let mut target =
            DataFrame::new(vec!["x".into()], vec![Column::i64(vec![1])], None).unwrap();
        let rows = DataFrame::new(
            vec!["x".into()],
            vec![Column::i64_from_options([None])],
            None,
        )
        .unwrap();
        let layout = layout_for(&target, |_| CombineOp::Sum, Default::default()).unwrap();
        let mut cache = Some(layout.clone());
        let bars = admit_fold_rows(&mut cache, &target, &rows, CombineOp::Sum, Default::default()).unwrap();
        let bar = bars.bar().unwrap();
        let snapshot = target.clone();
        let plan = bar.prepare_append(&mut target).unwrap();
        assert!(!plan.replaces());
        let _ = plan;
        assert!(target.equals(&snapshot));
        assert_eq!(target.column("x").unwrap().null_count(), 0);
        append_raw(&mut target, &bar).unwrap();
        assert_eq!(target.column("x").unwrap().null_count(), 1);
    }

    #[test]
    fn operation_admission_is_cached_only_after_its_owner_accepts_it() {
        let target = f64_frame(vec![2.]);
        let rows = f64_frame(vec![3.]);
        let layout = layout_for(&target, |_| CombineOp::Sum, Default::default()).unwrap();
        let mut cache = Some(layout.clone());
        let bars = admit_fold_rows(&mut cache, &target, &rows, CombineOp::Sum, Default::default()).unwrap();
        let bar = bars.bar().unwrap();
        let mut current = target.clone();
        let mut checkpoint = seed(&layout, &current, &[0]);
        let checks = Cell::new(0);
        let rejected = land_checkpoint(bar
            .prepare_checkpoint(&mut current, SUM, &mut checkpoint, false)
            .unwrap(), &mut MemoryBudget::host_default(), |_| {
                checks.set(checks.get() + 1);
                Err::<(), _>(VolasError::Value("operation rejected".into()))
            });
        assert!(rejected.is_err());
        let mut correction = checkpoint.clone();
        let mut corrected = current.clone();
        land_checkpoint(bar.prepare_checkpoint(&mut corrected, SUM, &mut correction, true)
            .unwrap(), &mut MemoryBudget::host_default(), |_| Ok(())).unwrap();
        assert_eq!(corrected.column("x").unwrap().get_f64(0), 3.);
        land_checkpoint(bar.prepare_checkpoint(&mut current, SUM, &mut checkpoint, false)
            .unwrap(), &mut MemoryBudget::host_default(), |_| {
                checks.set(checks.get() + 1);
                Ok(())
            })
            .unwrap();
        land_checkpoint(bar.prepare_checkpoint(&mut current, SUM, &mut checkpoint, false)
            .unwrap(), &mut MemoryBudget::host_default(), |_| Ok(()))
            .unwrap();
        assert_eq!(checks.get(), 2);
        assert_eq!(current.column("x").unwrap().get_f64(0), 8.);
    }

    #[test]
    fn a_rebound_operation_or_option_cannot_update_a_foreign_checkpoint() {
        let raw = f64_frame(vec![2.]);
        let incoming = f64_frame(vec![3.]);
        let plan = layout_for(&raw, |_| CombineOp::Sum, Default::default()).unwrap();
        let mut checkpoint = seed(&plan, &raw, &[0]);
        let mut current = raw.clone();
        let mut cache = Some(plan);
        for (operation, options) in [
            (CombineOp::Keep, ReductionOptions::default()),
            (CombineOp::Sum, ReductionOptions { min_count: 2, ..ReductionOptions::default() }),
        ] {
            let admitted = admit_fold_rows(&mut cache, &raw, &incoming, operation, options).unwrap();
            let proof = admitted.bar().unwrap();
            let rejected = proof.prepare_checkpoint(&mut current, SUM, &mut checkpoint, false);
            assert!(matches!(rejected, Err(VolasError::Value(message))
                if message == "period aggregate bar must keep its aggregation spec"));
            assert_eq!(current.columns()[0].get_f64(0), 2.);
        }

        let admitted = admit_fold_rows(&mut cache, &raw, &incoming, CombineOp::Sum, Default::default()).unwrap();
        let proof = admitted.bar().unwrap();
        land_checkpoint(proof.prepare_checkpoint(&mut current, SUM, &mut checkpoint, false).unwrap(),
            &mut MemoryBudget::host_default(), |_| Ok(())).unwrap();
        assert_eq!(current.columns()[0].get_f64(0), 5.);
    }

    #[test]
    fn missing_string_endpoint_live_forming_fold_clears_payload() {
        let target = DataFrame::new(
            vec!["s".into()],
            vec![Column::str(vec!["TOP_SECRET_PAYLOAD".into()])],
            None,
        )
        .unwrap();
        let mut current = target.clone();
        let incoming = DataFrame::new(
            vec!["s".into()],
            vec![Column::str_from_options([None::<String>])],
            None,
        )
        .unwrap();
        let layout = layout_for(
            &target,
            |_| CombineOp::Replace,
            ReductionOptions {
                skipna: false,
                ..Default::default()
            },
        )
        .unwrap();
        let mut checkpoint = seed(&layout, &target, &[0]);
        let mut cache = Some(layout.clone());
        let bars = admit_fold_rows(&mut cache, &target, &incoming, CombineOp::Replace, ReductionOptions { skipna: false, ..Default::default() }).unwrap();
        land_checkpoint(bars.bar()
            .unwrap()
            .prepare_checkpoint(
                &mut current,
                [(0, 0, CombineOp::Replace)],
                &mut checkpoint,
                false,
            )
            .unwrap(), &mut MemoryBudget::host_default(), |_| Ok(()))
            .unwrap();
        assert!(!current.columns()[0].is_valid(0));
        let ColumnView::Str(buf, _) = current.columns()[0].view() else {
            unreachable!()
        };
        assert_eq!(buf.buffers().1.as_slice(), b"");
    }

    #[test]
    fn first_bar_reduction_refuses_wide_text_output_before_allocating() {
        let cell_len = 16_000_000;
        let over_cols = (volas_core::host_memory() as usize) / cell_len + 2;
        let col = Column::str(vec!["x".repeat(cell_len)]);
        let names: Vec<String> = (0..over_cols).map(|i| format!("c_{i}")).collect();
        let idx = Index::new(None, IndexKind::Datetime(vec![0].into(), Tz::Utc)).unwrap();
        let bar_df = DataFrame::new(names, vec![col; over_cols], Some(idx.clone())).unwrap();
        let layout = layout_for(&bar_df, |_| CombineOp::Replace, Default::default()).unwrap();
        let mut cache = Some(layout.clone());
        let batch = admit_fold_rows(&mut cache, &bar_df, &bar_df, CombineOp::Replace, Default::default()).unwrap();
        let bar = batch.bar().unwrap();
        assert!(matches!(reduce_first_bar(&bar, idx, &mut MemoryBudget::host_default()), Err(VolasError::Memory(_))));
    }
}
