//! Restore validation and batch timezone admission.

use super::{tests::capture_batch, *};

#[test]
fn admit_restored_open_meta_rejects_empty_open_ts_and_empty_fine_does_not_panic() {
    use crate::{Agg, AggSpec, TimeFrame};
    use volas_core::{Column, DType, Index, IndexKind, Tz};

    let tf = TimeFrame::from_label("1D").unwrap();
    let spec = AggSpec::new(Agg::Sum, []);
    let names = vec!["x".to_string()];
    let dtypes = vec![DType::F64];
    let err = FormingBar::admit_restored_open_meta(
        &RestoredOpenMeta {
            spec: &spec,
            data_names: &names,
            data_dtypes: &dtypes,
            main_tz: &Tz::Utc,
            time_frame: tf,
            forming_key: Some(0),
            open_names: &names,
            open_dtypes: &dtypes,
            open_tz: Some(&Tz::Utc),
        },
        std::iter::empty::<i64>(),
    )
    .unwrap_err();
    assert!(matches!(err, VolasError::Value(_)));

    let mut fb = FormingBar::from_admitted(tf, spec, FormingState::Unseeded);
    let empty_idx =
        Index::new(None, IndexKind::Datetime(Vec::<i64>::new().into(), Tz::Utc)).unwrap();
    let empty_fine =
        DataFrame::new(vec!["x".into()], vec![Column::f64(vec![])], Some(empty_idx)).unwrap();
    let mut budget = MemoryBudget::host_default();
    fb.fold_batch_into(
        &mut (), &empty_fine, &Tz::Utc, None, &mut budget,
        |_, _, _| Ok(()), |_, _, _, _| panic!("empty input published rows"), |error| error,
    ).unwrap();
    assert!(fb.bars().is_none());
    assert_eq!(budget.committed(), 0);
}

#[test]
fn admit_restored_header_propagates_period_start_overflow() {
    use crate::{Agg, AggSpec, TimeFrame};
    use volas_core::{Column, Index, IndexKind, Tz};

    let empty = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![])],
        Some(Index::new(None, IndexKind::Datetime(Vec::<i64>::new().into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    let spec = AggSpec::new(Agg::Last, []);
    let err = FormingBar::admit_restored_header(
        true,
        Some(&Tz::Utc),
        Some(i64::MIN + 1),
        &empty,
        TimeFrame::Day1,
        &spec,
        true,
    )
    .unwrap_err();
    assert!(matches!(err, VolasError::Overflow(_)), "expected Overflow, got {err:?}");
}

#[test]
fn fold_batch_rejects_tz_awareness_mismatch_including_empty_batch() {
    use crate::{Agg, AggSpec, TimeFrame};
    use volas_core::{Column, Index, IndexKind, Tz};

    let empty = |tz: Tz| {
        DataFrame::new(
            vec!["x".into()],
            vec![Column::f64(vec![])],
            Some(Index::new(None, IndexKind::Datetime(Vec::<i64>::new().into(), tz)).unwrap()),
        )
        .unwrap()
    };
    let single = |tz: Tz| {
        DataFrame::new(
            vec!["x".into()],
            vec![Column::f64(vec![1.0])],
            Some(Index::new(None, IndexKind::Datetime(vec![0].into(), tz)).unwrap()),
        )
        .unwrap()
    };

    let mut fb = FormingBar::from_admitted(
        TimeFrame::Day1,
        AggSpec::new(Agg::Sum, []),
        FormingState::Unseeded,
    );
    let mut budget = MemoryBudget::host_default();

    let err = capture_batch(&mut fb, &empty(Tz::Naive), &Tz::Utc, None, &mut budget)
        .unwrap_err();
    assert!(
        matches!(&err, VolasError::Value(m) if m == "cannot append a tz-naive bar to a tz-aware period-aggregated DataFrame"),
        "expected tz-naive/tz-aware mismatch for empty batch, got {err:?}"
    );

    let err = capture_batch(&mut fb, &empty(Tz::Utc), &Tz::Naive, None, &mut budget)
        .unwrap_err();
    assert!(
        matches!(&err, VolasError::Value(m) if m == "cannot append a tz-aware bar to a tz-naive period-aggregated DataFrame"),
        "expected tz-aware/tz-naive mismatch for empty batch, got {err:?}"
    );

    let err = capture_batch(&mut fb, &single(Tz::Utc), &Tz::Naive, None, &mut budget)
        .unwrap_err();
    assert!(
        matches!(&err, VolasError::Value(m) if m == "cannot append a tz-aware bar to a tz-naive period-aggregated DataFrame"),
        "expected tz-aware/tz-naive mismatch for non-empty batch, got {err:?}"
    );
    assert!(fb.bars().is_none());

    fb.fold_batch_into(
        &mut (), &empty(Tz::Naive), &Tz::Naive, None, &mut budget,
        |_, _, _| Ok(()), |_, _, _, _| panic!("empty input published rows"), |error| error,
    ).unwrap();
    assert!(fb.bars().is_none());
    assert_eq!(budget.committed(), 0);
}
