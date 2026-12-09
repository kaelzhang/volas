//! Projection, schema changes and label admission.

use std::collections::HashMap;

use crate::tz::Tz;

use super::{Column, DataFrame, History, Index, NoReplay, Reach, VolasError, frame};

#[test]
fn a_projection_keeps_the_rows_and_the_listed_columns_as_data() {
    // a listed cached column keeps its values as plain data, never continued; an
    // unlisted one is dropped; the frame keeps no history before its rows
    let tail = frame(10).rows(7, 10, &NoReplay).unwrap();
    let p = tail.select(&["ema".to_string(), "close".to_string()]).unwrap();
    assert_eq!((p.origin(), p.is_computed("ema"), p.has_column("ma")), (7, false, false));
    assert!(p.column("ema").unwrap().equals(tail.column("ema").unwrap()));
    assert!(p.computed_columns().is_empty() && p.lead.is_none());
    assert!(tail.select(&["nope".to_string()]).is_err());
    let twice = tail.select(&["close".to_string(), "close".to_string()]).unwrap_err();
    assert!(twice.to_string().contains("duplicate column name \"close\""));
}

#[test]
fn every_other_derivation_is_a_new_series_of_the_data_columns() {
    let tail = frame(10).rows(7, 10, &NoReplay).unwrap();
    let data = ["close".to_string()];
    let renamed = tail.rename(&HashMap::from([("close".into(), "px".into()), ("ema".into(), "e".into())])).unwrap();
    assert_eq!((renamed.names(), renamed.origin()), (&["px".to_string()][..], 0));
    let cast = tail.astype(&HashMap::from([("close".into(), crate::DType::F32)])).unwrap();
    assert_eq!((cast.names(), cast.columns()[0].dtype()), (&data[..], crate::DType::F32));
    assert!(tail.astype(&HashMap::from([("ema".into(), crate::DType::F32)])).is_err());
    let reset = tail.reset_index(Some("i")).unwrap();
    assert_eq!(reset.names(), &["i".to_string(), "close".to_string()]);
    assert_eq!(reset.column("i").unwrap().as_i64().unwrap(), &[7, 8, 9]);
    assert!(tail.reset_index(Some("close")).is_err());
    assert_eq!(tail.reset_index(None).unwrap().names(), &data[..]);
    let indexed = reset.set_index("i").unwrap();
    assert_eq!((indexed.names(), indexed.index().name()), (&data[..], Some("i")));
    assert!(tail.set_index("ema").is_err());
    assert!(tail.set_index("nope").is_err());
    assert!(tail.with_labels(&Column::i64(vec![1, 2]), Tz::Naive, None).is_err());
    for df in [renamed, cast, reset, indexed] {
        assert!(df.computed_columns().is_empty() && df.lead.is_none());
    }
}

#[test]
fn a_time_zone_change_is_a_new_series() {
    let mut df = DataFrame::new(
        vec!["close".into(), "ma".into()],
        vec![Column::f64(vec![1.0, 2.0]); 2],
        Some(Index::new(None, crate::IndexKind::Datetime(vec![0, 60_000_000_000].into(), Tz::Naive)).unwrap()),
    )
    .unwrap();
    df.set_computed("ma", std::sync::Arc::new(()), Reach { lookback: 1, resume: 0, continuation: 1, history: History::Window }).unwrap();
    let utc = df.tz_localize(Tz::Utc).unwrap();
    assert_eq!((utc.names(), utc.index().tz()), (&["close".to_string()][..], Tz::Utc));
    assert!(df.tz_convert(Tz::Utc).is_err()); // naive
    assert_eq!(utc.tz_convert(Tz::Naive).unwrap().index().tz(), Tz::Naive);
    assert_eq!(df.set_index_tz(Tz::Utc).unwrap().width(), 1);
    assert!(utc.tz_localize(Tz::Utc).is_err()); // already aware
    let plain = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1.0])], None).unwrap();
    for e in [plain.tz_localize(Tz::Utc), plain.tz_convert(Tz::Utc), plain.set_index_tz(Tz::Utc)] {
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
    with_t.set_column("t", ts(vec![10, 10, 20, 30])).unwrap();
    assert!(with_t.set_index("t").is_err());
}

#[test]
fn public_projection_owns_coordinates_but_internal_data_view_keeps_them() {
    let tail = frame(10).rows(7, 10, &NoReplay).unwrap();
    let names = ["ema".to_string(), "close".to_string()];
    let internal = tail.select(&names).unwrap();
    assert_eq!(internal.origin(), 7);
    let public = tail.project(&names, 1, 3).unwrap();
    assert_eq!(public.origin(), 0);
    assert_eq!(public.index().label_at(0), tail.index().label_at(1));
    assert!(public.computed_columns().is_empty() && public.lead.is_none());
    assert!(public.column("ema").unwrap().equals(&tail.column("ema").unwrap().slice(1, 3).unwrap()));
    assert_eq!(tail.project(&names, 0, 3).unwrap().origin(), 0);
    assert_eq!(tail.project(&names, 20, 1).unwrap().height(), 0);
    assert!(tail.project(&["absent".into()], 0, 3).is_err());
}
