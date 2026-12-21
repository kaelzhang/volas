//! Projection, schema changes and label admission.

use std::collections::HashMap;

use crate::tz::Tz;

use super::{Column, DataFrame, Index, SliceMode, VolasError, frame};

#[test]
fn a_projection_keeps_the_rows_and_the_listed_columns() {
    let mut budget = crate::MemoryBudget::tracked();
    let tail = frame(10).slice_rows_in_budget(7, 10, SliceMode::ReadOnly, &mut budget).unwrap();
    let p = tail.project_in_budget(&["ema".to_string(), "close".to_string()], 0, tail.height(), &mut budget).unwrap();
    assert!(!p.has_column("ma"));
    assert!(p.column("ema").unwrap().equals(tail.column("ema").unwrap()));
    assert!(tail.project_in_budget(&["nope".to_string()], 0, tail.height(), &mut budget).is_err());
    let twice = tail.project_in_budget(&["close".to_string(), "close".to_string()], 0, tail.height(), &mut budget).unwrap_err();
    assert!(twice.to_string().contains("duplicate column name \"close\""));
}

#[test]
fn derivations_preserve_schema_and_labels() {
    let tail = frame(10).slice_rows_in_budget(7, 10, SliceMode::ReadOnly, &mut crate::MemoryBudget::tracked()).unwrap();
    let renamed = tail
        .rename_in_budget(
            &HashMap::from([("close".into(), "px".into()), ("ema".into(), "e".into())]),
            &mut crate::MemoryBudget::tracked(),
        )
        .unwrap();
    assert_eq!(renamed.names(), &["px".to_string(), "ma".to_string(), "e".to_string()]);
    let cast = tail
        .cast_columns(&[(tail.require_column_pos("close").unwrap(), crate::CastTarget::DType(crate::DType::F32))], &mut crate::MemoryBudget::tracked())
        .unwrap();
    assert_eq!(cast.columns()[0].dtype(), crate::DType::F32);
    let reset = tail.reset_index_in_budget(Some("i"), &mut crate::MemoryBudget::tracked()).unwrap();
    assert_eq!(
        reset.names(),
        &["i".to_string(), "close".to_string(), "ma".to_string(), "ema".to_string()]
    );
    assert_eq!(reset.column("i").unwrap().as_i64().unwrap(), &[7, 8, 9]);
    assert!(tail.reset_index_in_budget(Some("close"), &mut crate::MemoryBudget::tracked()).is_err());
    assert_eq!(tail.reset_index_in_budget(None, &mut crate::MemoryBudget::tracked()).unwrap().names(), tail.names());
    let indexed = reset.set_index_in_budget("i", &mut crate::MemoryBudget::tracked()).unwrap();
    assert_eq!((indexed.names(), indexed.index().name()), (tail.names(), Some("i")));
    assert!(tail.set_index_in_budget("nope", &mut crate::MemoryBudget::tracked()).is_err());
    assert!(tail.with_labels(&Column::i64(vec![1, 2]), Tz::Naive, None).is_err());
}

#[test]
fn time_zone_changes_relabel_datetime_index() {
    let df = DataFrame::new(
        vec!["close".into(), "ma".into()],
        vec![Column::f64(vec![1.0, 2.0]); 2],
        Some(Index::new(None, crate::IndexKind::Datetime(vec![0, 60_000_000_000].into(), Tz::Naive)).unwrap()),
    )
    .unwrap();
    let mut budget = crate::MemoryBudget::tracked();
    let utc = df.tz_localize(Some(Tz::Utc), &mut budget).unwrap();
    assert_eq!((utc.names(), utc.index().tz()), (df.names(), Tz::Utc));
    assert!(df.tz_convert(Tz::Utc).is_err()); // naive
    assert_eq!(utc.tz_convert(Tz::Naive).unwrap().index().tz(), Tz::Naive);
    assert_eq!(df.set_index_tz(Tz::Utc).unwrap().width(), 2);
    assert!(utc.tz_localize(Some(Tz::Utc), &mut budget).is_err()); // already aware
    let plain = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1.0])], None).unwrap();
    for e in [plain.tz_localize(Some(Tz::Utc), &mut budget), plain.tz_convert(Tz::Utc), plain.set_index_tz(Tz::Utc)] {
        assert!(matches!(e, Err(VolasError::DType(_))));
    }
}

#[test]
fn a_frame_has_unique_column_names_and_labels() {
    let twice = DataFrame::new(vec!["a".into(), "a".into()], vec![Column::f64(vec![1.0]); 2], None);
    assert!(matches!(twice, Err(VolasError::Value(_))));
    let col = Column::datetime(vec![5, 5]).unwrap();
    assert!(matches!(Index::from_column(&col), Err(VolasError::Value(_))));
    let col = Column::datetime(vec![5, 3]).unwrap();
    assert!(Index::from_column(&col).is_err());
    // Missing timestamps fail before a datetime index can be admitted.
    let nat = crate::datetime::NAT;
    assert!(Index::from_column(&Column::datetime_with(vec![nat, 1, nat], crate::Validity::from_valid_iter(3, [false, true, false]).unwrap()).unwrap()).is_err());
}

/// A frame's labels never repeat; datetime labels are present and time ordered.
#[test]
fn a_frame_is_labelled_by_unique_labels() {
    let df = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1.0, 2.0, 3.0, 4.0])], None).unwrap();
    let ts = |v: Vec<i64>| {
        let valid = crate::Validity::from_valid_iter(v.len(), v.iter().map(|&value| value != i64::MIN)).unwrap();
        Column::datetime_with(v, valid).unwrap()
    };
    let labelled = df.with_labels(&ts(vec![10, 20, 25, 30]), Tz::Utc, Some("t".into())).unwrap();
    assert_eq!((labelled.index().len(), labelled.index().tz(), labelled.index().name()), (4, Tz::Utc, Some("t")));
    for repeated in [vec![10, 20, 20, 30], vec![10, 20, 10, 30]] {
        assert!(matches!(df.with_labels(&ts(repeated), Tz::Naive, None), Err(VolasError::Value(_))));
    }
    assert!(matches!(df.with_labels(&ts(vec![10, 20]), Tz::Naive, None), Err(VolasError::Shape(_))));
    let nat = crate::datetime::NAT;
    assert!(df.with_labels(&ts(vec![nat, nat, 1, 2]), Tz::Naive, None).is_err());
    assert!(df.with_labels(&Column::i64(vec![1, 1, 2, 3]), Tz::Naive, None).is_err());
    assert_eq!(df.with_labels(&Column::i64(vec![4, 3, 2, 1]), Tz::Naive, None).unwrap().height(), 4);
    let mut with_t = df.clone();
    with_t
        .set_column_in_budget("t", ts(vec![10, 10, 20, 30]), &mut crate::MemoryBudget::tracked())
        .unwrap();
    assert!(with_t.set_index_in_budget("t", &mut crate::MemoryBudget::tracked()).is_err());
}

#[test]
fn project_slices_columns_and_rows() {
    let mut budget = crate::MemoryBudget::tracked();
    let tail = frame(10).slice_rows_in_budget(7, 10, SliceMode::ReadOnly, &mut budget).unwrap();
    let names = ["ema".to_string(), "close".to_string()];
    let public = tail.project_in_budget(&names, 1, 3, &mut budget).unwrap();
    assert_eq!(public.index().label_at(0), tail.index().label_at(1));
    assert!(public.column("ema").unwrap().equals(&tail.column("ema").unwrap().slice_in_budget(1, 3, &mut budget).unwrap()));
    assert_eq!(tail.project_in_budget(&names, 20, 1, &mut budget).unwrap().height(), 0);
    assert!(tail.project_in_budget(&["absent".into()], 0, 3, &mut budget).is_err());
}

#[test]
fn cast_and_set_index_keep_schema_and_labels_on_one_ledger() {
    let i64_labels = |idx: &Index| {
        let mut b = crate::MemoryBudget::tracked();
        let mut scope = b.scope();
        let out = {
            let mut sink = scope.sink("labels");
            idx.to_i64_labels_in(&mut sink).unwrap()
        };
        scope.commit();
        out.as_slice().to_vec()
    };
    let frame = DataFrame::new(
        vec!["key".into(), "x".into()],
        vec![Column::i32(vec![21, 5, 13]), Column::i64(vec![2, 7, 9])],
        None,
    ).unwrap();
    let old = frame.columns()[1].storage_identity();
    let mut short = crate::MemoryBudget::with_cap(24);
    assert!(matches!(frame.set_index_in_budget("key", &mut short), Err(crate::VolasError::Memory(_))));
    assert!(matches!(frame.set_index_in_budget("missing", &mut short), Err(crate::VolasError::ColumnNotFound(_))));
    assert!(matches!(
        frame.cast_columns(&[(1, crate::CastTarget::DType(crate::DType::F32))], &mut short),
        Err(crate::VolasError::Memory(_))
    ));
    assert_eq!(short.ledger().committed(), 0);
    assert_eq!(frame.names(), ["key", "x"]);
    assert_eq!(frame.columns()[1].storage_identity(), old);

    let mut budget = crate::MemoryBudget::tracked();
    let indexed = frame.set_index_in_budget("key", &mut budget).unwrap();
    assert_eq!(indexed.names(), ["x"]);
    assert_eq!(indexed.index().name(), Some("key"));
    assert_eq!(i64_labels(indexed.index()), [21, 5, 13]);
    assert_eq!(indexed.columns()[0].storage_identity(), old);
    let before = budget.ledger().committed();
    let cast = indexed.cast_columns(&[(0, crate::CastTarget::DType(crate::DType::F32))], &mut budget).unwrap();
    assert_eq!(cast.names(), ["x"]);
    assert_eq!(i64_labels(cast.index()), [21, 5, 13]);
    match cast.columns()[0].view() {
        crate::ColumnView::F32(values, _) => assert_eq!(values.as_slice(), [2., 7., 9.]),
        _ => panic!("expected a Float32 cast"),
    }
    assert!(budget.ledger().committed() > before);
    let before = budget.ledger().committed();
    assert!(matches!(
        cast.project_in_budget(&["x".into(), "x".into()], 0, 3, &mut budget),
        Err(crate::VolasError::Value(message)) if message.contains("duplicate")
    ));
    assert_eq!(budget.ledger().committed(), before);
}
