use super::*;
use volas_core::budget::MemoryBudget;
use volas_core::{Column, Index, IndexKind};

#[test]
fn follow_respects_passed_budget_for_column_plans() {
    let ncols = 32;
    let names: Vec<String> = (0..ncols).map(|i| format!("c_{i}")).collect();
    let cols: Vec<Column> = (0..ncols).map(|_| Column::f64(vec![1.0])).collect();
    let bar = DataFrame::new(
        names,
        cols,
        Some(Index::new(None, IndexKind::Datetime(vec![0].into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    let spec = AggSpec::new(crate::CombineOp::Replace, []);
    let mut init_budget = MemoryBudget::tracked();
    let mut forming =
        FormingBar::from_bars(bar.clone(), TimeFrame::Min5, spec, &mut init_budget).unwrap();

    // Output Vec<Column> alone costs ncols * size_of::<Column>().
    // The transient column-plans Vec and frame admission must also fit in the passed budget.
    let output_bytes = (ncols * std::mem::size_of::<Column>()) as u64;
    let mut tight = MemoryBudget::with_cap(output_bytes);
    let err = forming
        .follow(Some(&bar), Some(&bar), None, &mut tight)
        .unwrap_err();
    assert!(matches!(err, TimeError::Core(VolasError::Memory(_))), "{err}");
    assert_eq!(tight.report().reserved_bytes, 0);
    assert!(tight.report().refusal_count >= 1);
}

#[test]
fn follow_preserves_raw_dtype_for_count_and_rejects_count_overwrite() {
    use crate::{AggSpec, CombineOp, TimeFrame};
    use volas_core::{Column, DType, Index, IndexKind, Tz, Validity};

    let tf = TimeFrame::from_label("1D").unwrap();
    let spec = AggSpec::new(
        CombineOp::Sum,
        [("s".into(), CombineOp::Count), ("f".into(), CombineOp::Count)],
    );
    let mut budget = MemoryBudget::tracked();

    // Case 1: n == 2 with Utf8 + F64 Count columns; unchanged follow must succeed and preserve raw dtypes.
    let idx2 = Index::new(
        None,
        IndexKind::Datetime(vec![0, 60_000_000_000].into(), Tz::Utc),
    )
    .unwrap();
    let open2 = DataFrame::new(
        vec!["s".into(), "f".into(), "v".into()],
        vec![
            Column::str(vec!["a".into(), "b".into()]),
            Column::f64(vec![1.0, 2.0]),
            Column::f64(vec![10.0, 20.0]),
        ],
        Some(idx2),
    )
    .unwrap();
    let mut fb2 = FormingBar::from_bars(open2, tf, spec.clone(), &mut budget).unwrap();
    let idx_disp = Index::new(None, IndexKind::Datetime(vec![0].into(), Tz::Utc)).unwrap();
    let disp2 = DataFrame::new(
        vec!["s".into(), "f".into(), "v".into()],
        vec![
            Column::i64(vec![2]),
            Column::i64(vec![2]),
            Column::f64(vec![30.0]),
        ],
        Some(idx_disp.clone()),
    )
    .unwrap();
    fb2.follow(Some(&disp2), Some(&disp2), None, &mut budget)
        .unwrap();
    assert_eq!(
        fb2.bars().unwrap().column("s").unwrap().dtype(),
        DType::Utf8
    );
    assert_eq!(fb2.bars().unwrap().column("f").unwrap().dtype(), DType::F64);

    // Case 2: n == 1 with single NA Utf8 cell (count == 0); unchanged follow must keep Utf8 NA so refold stays 0.
    let idx1 = Index::new(None, IndexKind::Datetime(vec![0].into(), Tz::Utc)).unwrap();
    let na_str = Column::str_with(
        vec![String::new()],
        Validity::from_valid_iter(1, [false]).unwrap(),
    )
    .unwrap();
    let open1 = DataFrame::new(
        vec!["s".into(), "f".into(), "v".into()],
        vec![na_str, Column::f64(vec![1.0]), Column::f64(vec![10.0])],
        Some(idx1),
    )
    .unwrap();
    let mut fb1 = FormingBar::from_bars(open1, tf, spec, &mut budget).unwrap();
    let disp1 = DataFrame::new(
        vec!["s".into(), "f".into(), "v".into()],
        vec![
            Column::i64(vec![0]),
            Column::i64(vec![1]),
            Column::f64(vec![10.0]),
        ],
        Some(idx_disp.clone()),
    )
    .unwrap();
    fb1.follow(Some(&disp1), Some(&disp1), None, &mut budget)
        .unwrap();
    assert_eq!(
        fb1.bars().unwrap().column("s").unwrap().dtype(),
        DType::Utf8
    );
    assert_eq!(fb1.bars().unwrap().column("f").unwrap().dtype(), DType::F64);
    let refolded = fb1.refold(&mut budget).unwrap();
    assert_eq!(refolded.column("s").unwrap().as_i64().unwrap(), &[0]);

    // Case 3: overwriting a Count column even at n == 1 must be rejected.
    let modified = DataFrame::new(
        vec!["s".into(), "f".into(), "v".into()],
        vec![
            Column::i64(vec![5]),
            Column::i64(vec![1]),
            Column::f64(vec![10.0]),
        ],
        Some(idx_disp),
    )
    .unwrap();
    assert!(matches!(
        fb1.follow(Some(&disp1), Some(&modified), None, &mut budget),
        Err(TimeError::Core(VolasError::Value(_)))
    ));
}

#[test]
fn fold_bar_streaming_with_resends_keeps_the_last_fine_row() {
    use crate::{AggSpec, CombineOp, TimeFrame};
    use volas_core::{Column, Index, IndexKind, Tz};

    let tf = TimeFrame::from_label("1D").unwrap();
    let spec = AggSpec::new(CombineOp::Sum, []);
    let mut fb = FormingBar::from_admitted(tf, spec, FormingState::Unseeded);
    let mut budget = MemoryBudget::tracked();

    for i in 0..128_i64 {
        let ts = i * 1_000_000_000;
        let idx = Index::new(None, IndexKind::Datetime(vec![ts].into(), Tz::Utc)).unwrap();
        let bar = DataFrame::new(
            vec!["x".into()],
            vec![Column::f64(vec![i as f64])],
            Some(idx.clone()),
        )
        .unwrap();
        fb.fold_bar(&bar, 0, &mut budget).unwrap();

        // Resending the latest bar must overwrite the last fine row without double-counting.
        let resend = DataFrame::new(
            vec!["x".into()],
            vec![Column::f64(vec![(i as f64) + 0.5])],
            Some(idx),
        )
        .unwrap();
        fb.fold_bar(&resend, 0, &mut budget).unwrap();
    }
    assert_eq!(fb.bars().unwrap().height(), 128);
    assert_eq!(
        fb.refold(&mut budget).unwrap().columns()[0].as_f64().unwrap(),
        [8192.0]
    );
}

#[test]
fn fold_bar_and_follow_are_atomic_on_error() {
    use crate::{AggSpec, CombineOp, TimeFrame};
    use volas_core::{Column, Index, IndexKind, Tz};

    let tf = TimeFrame::from_label("1D").unwrap();
    let spec = AggSpec::new(CombineOp::Sum, []);
    let idx = Index::new(None, IndexKind::Datetime(vec![0].into(), Tz::Utc)).unwrap();
    let bar = DataFrame::new(
        vec!["x".into()],
        vec![Column::i64(vec![1_i64 << 54])],
        Some(idx.clone()),
    )
    .unwrap();

    // Case 1a: fold_bar_checked failure in check_i64 must leave empty FormingBar unchanged.
    let mut fb = FormingBar::from_admitted(tf, spec.clone(), FormingState::Unseeded);
    let mut budget = MemoryBudget::with_cap(1024 * 1024);
    let err = fb
        .fold_bar_checked(&bar, 0, &budget, &mut |_, _| {
            Err(VolasError::PrecisionLoss("too wide".into()))
        })
        .unwrap_err();
    assert!(matches!(err, TimeError::Core(VolasError::PrecisionLoss(_))));
    assert!(
        fb.bars().is_none(),
        "fold_bar_checked mutated open_bars before check_i64"
    );
    assert!(
        fb.open_key().is_none(),
        "fold_bar_checked mutated open_key before check_i64"
    );
    assert_eq!(
        budget.report().reserved_bytes,
        0,
        "fold_bar_checked leaked budget on check_i64 error"
    );

    // Refusing the history check also cancels a staged batch.
    let mut fb_batch = FormingBar::from_admitted(tf, spec.clone(), FormingState::Unseeded);
    let err = fb_batch
        .prepare(
            FormingEdit::Append {
                fine: &bar,
                tz: &Tz::Utc,
                index_name: None,
            },
            |_, _| Err(VolasError::PrecisionLoss("too wide".into())),
            &mut budget,
        )
        .err()
        .expect("history check must refuse the row");
    assert!(matches!(
        err,
        crate::TimeError::Core(VolasError::PrecisionLoss(_))
    ));
    assert!(
        fb_batch.bars().is_none(),
        "prepare published open bars before the history check"
    );
    assert_eq!(
        budget.report().reserved_bytes,
        0,
        "prepare leaked budget on a history-check error"
    );

    // Case 2: follow with open_bars == None must validate spec before mutating state.
    let empty_idx =
        Index::new(None, IndexKind::Datetime(Vec::<i64>::new().into(), Tz::Utc)).unwrap();
    let seed =
        DataFrame::new(vec!["x".into()], vec![Column::f64(vec![])], Some(empty_idx)).unwrap();
    let mut fb_follow = FormingBar::seeded(tf, spec, &seed, &mut budget).unwrap();
    let bad_after = DataFrame::new(
        vec!["x".into()],
        vec![Column::str(vec!["bad".into()])],
        Some(idx),
    )
    .unwrap();
    let err = fb_follow
        .follow(Some(&bad_after), Some(&bad_after), None, &mut budget)
        .unwrap_err();
    assert!(matches!(err, TimeError::Core(VolasError::DType(_))));
    assert!(
        fb_follow.bars().is_none(),
        "follow mutated open_bars on unsupported dtype"
    );
    assert!(
        fb_follow.empty_raw_seed().is_some(),
        "follow cleared empty_raw_seed on error"
    );
}

#[test]
fn fold_bar_rollover_and_projected_enforce_caller_budget_on_admit_and_slice() {
    use crate::{AggSpec, CombineOp, TimeFrame};
    use volas_core::{Column, Index, IndexKind, Tz};

    const SEC: i64 = 1_000_000_000;
    let width = 500;
    let names: Vec<String> = (0..width).map(|i| format!("c{i}")).collect();
    let dt = |ts: Vec<i64>| Some(Index::new(None, IndexKind::Datetime(ts.into(), Tz::Utc)).unwrap());
    let wide_i64 = |ts: i64| {
        DataFrame::new(
            names.clone(),
            (0..width).map(|_| Column::i64(vec![2])).collect(),
            dt(vec![ts]),
        )
        .unwrap()
    };
    let open_df = DataFrame::new(
        names.clone(),
        (0..width).map(|_| Column::f64(vec![1.0])).collect(),
        dt(vec![0]),
    )
    .unwrap();
    let spec = AggSpec::new(CombineOp::Sum, []);
    let mut fb =
        FormingBar::from_bars(open_df, TimeFrame::Min1, spec.clone(), &mut MemoryBudget::tracked())
            .unwrap();

    // Earlier-period timestamp: bypassing budget in admit_cached would return Value instead of Memory.
    let mut tiny = MemoryBudget::with_cap(512);
    let err = fb.fold_bar(&wide_i64(-SEC), 0, &mut tiny).unwrap_err();
    assert!(
        matches!(err, TimeError::Core(VolasError::Memory(_))),
        "fold_bar must enforce budget on admit_cached, got {err}"
    );
    assert_eq!(tiny.report().reserved_bytes, 0);
    assert!(tiny.report().refusal_count >= 1);

    // Same-period timestamp on rollover: bypassing budget in admit_cached would return Value.
    let wide_same = wide_i64(0);
    let mut tiny = MemoryBudget::with_cap(512);
    let err = fb.rollover(&wide_same, 0, &mut tiny).unwrap_err();
    assert!(
        matches!(err, TimeError::Core(VolasError::Memory(_))),
        "rollover must enforce budget on admit_cached, got {err}"
    );
    assert_eq!(tiny.report().reserved_bytes, 0);
    assert!(tiny.report().refusal_count >= 1);

    // EmptySeed start_first_bar path must also enforce budget on admit_cached.
    let empty_seed = DataFrame::new(
        names.clone(),
        (0..width).map(|_| Column::f64(vec![])).collect(),
        dt(vec![]),
    )
    .unwrap();
    let mut seeded =
        FormingBar::seeded(TimeFrame::Min1, spec, &empty_seed, &mut MemoryBudget::tracked())
            .unwrap();
    let mut tiny = MemoryBudget::with_cap(512);
    let err = seeded.fold_bar(&wide_same, 0, &mut tiny).unwrap_err();
    assert!(
        matches!(err, TimeError::Core(VolasError::Memory(_))),
        "start_first_bar must enforce budget on admit_cached, got {err}"
    );
    assert_eq!(tiny.report().reserved_bytes, 0);

    // Multi-row slice with large string cell & earlier period timestamp:
    // bypassing budget in single_row_slice would return Value instead of Memory.
    let str_open = DataFrame::new(
        vec!["s".into()],
        vec![Column::str(vec!["a".into()])],
        dt(vec![0]),
    )
    .unwrap();
    let mut str_fb = FormingBar::from_bars(
        str_open,
        TimeFrame::Min1,
        AggSpec::new(CombineOp::Replace, []),
        &mut MemoryBudget::tracked(),
    )
    .unwrap();
    let multi = DataFrame::new(
        vec!["s".into()],
        vec![Column::str(vec!["a".into(), "x".repeat(4096)])],
        dt(vec![-2 * SEC, -SEC]),
    )
    .unwrap();
    let mut tiny = MemoryBudget::with_cap(512);
    let err = str_fb.fold_bar(&multi, 1, &mut tiny).unwrap_err();
    assert!(
        matches!(err, TimeError::Core(VolasError::Memory(_))),
        "fold_bar must enforce budget on single_row_slice, got {err}"
    );
    assert_eq!(tiny.report().reserved_bytes, 0);

    let mut tiny = MemoryBudget::with_cap(512);
    let err = str_fb
        .projected(&multi, &mut tiny)
        .err()
        .expect("projected must enforce budget on slice_rows");
    assert!(
        matches!(err, TimeError::Core(VolasError::Memory(_))),
        "projected must enforce budget on slice_rows, got {err}"
    );
    assert_eq!(tiny.report().reserved_bytes, 0);
}
