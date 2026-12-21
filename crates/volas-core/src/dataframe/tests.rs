use super::*;
use crate::index::IndexKind;
use crate::DType;

fn sample() -> DataFrame {
    DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![
            Column::f64(vec![1.0, 2.0, 3.0]),
            Column::i64(vec![10, 20, 30]),
        ],
        None,
    )
    .unwrap()
}

#[test]
fn build_and_access() {
    let df = sample();
    assert_eq!(df.height(), 3);
    assert_eq!(df.width(), 2);
    assert_eq!(df.names(), &["a".to_string(), "b".to_string()]);
    assert_eq!(df.column("a").unwrap().as_f64().unwrap(), &[1.0, 2.0, 3.0]);
    assert!(df.column("missing").is_err());
}

#[test]
fn duplicate_names_report_the_first_repeated_encounter() {
    for (names, repeated) in [(["b", "a", "a", "b"], "a"), (["a", "b", "b", "a"], "b")] {
        let error = DataFrame::new(
            names.map(str::to_owned).to_vec(),
            vec![Column::f64(vec![1.0]); 4],
            None,
        )
        .unwrap_err();
        let VolasError::Value(message) = error else {
            panic!("duplicate name must be a value error")
        };
        assert_eq!(message, format!("duplicate column name \"{repeated}\""));
    }
}

#[test]
fn select_shares_index() {
    let df = sample();
    let sub = df.project_in_budget(&["b".into()], 0, df.height(), &mut crate::MemoryBudget::tracked()).unwrap();
    assert_eq!(sub.width(), 1);
    assert_eq!(sub.height(), 3);
    assert!(df.index().ptr_eq(sub.index()));
}

#[test]
fn slice_and_take() {
    let df = sample();
    let s = df.slice_rows_in_budget(1, 3, SliceMode::ReadOnly, &mut crate::MemoryBudget::tracked()).unwrap();
    assert_eq!(s.height(), 2);
    assert_eq!(s.column("a").unwrap().as_f64().unwrap(), &[2.0, 3.0]);

    let f = df.take_in_budget(&[0, 2], &mut crate::MemoryBudget::tracked()).unwrap();
    assert_eq!(f.height(), 2);
    assert_eq!(f.column("b").unwrap().as_i64().unwrap(), &[10, 30]);
}

#[test]
fn append_extends() {
    let mut df = sample();
    let other = sample();
    df.append_in_window(&other, 0, 0, &mut crate::MemoryBudget::tracked()).unwrap();
    assert_eq!(df.height(), 6);
    assert_eq!(
        df.column("a").unwrap().as_f64().unwrap(),
        &[1.0, 2.0, 3.0, 1.0, 2.0, 3.0]
    );
}

#[test]
fn row_append_preserves_the_named_schema() {
    let mut df = sample();
    let original = df.try_clone().unwrap();
    df.append_in_window(&sample(), 0, 0, &mut crate::MemoryBudget::tracked()).unwrap();
    assert_eq!(df.names(), original.names());
    assert_eq!(df.column("a").unwrap().dtype(), original.column("a").unwrap().dtype());
    assert_eq!(df.column("b").unwrap().dtype(), original.column("b").unwrap().dtype());
}

#[test]
fn set_index_moves_column_out() {
    let df = DataFrame::new(
        vec!["t".into(), "v".into()],
        vec![Column::i64(vec![100, 200]), Column::f64(vec![1.0, 2.0])],
        None,
    )
    .unwrap();
    let indexed = df.set_index_in_budget("t", &mut crate::MemoryBudget::tracked()).unwrap();
    assert_eq!(indexed.names(), &["v".to_string()]);
    assert_eq!(indexed.index().name(), Some("t"));
    assert_eq!(
        indexed.index().as_ref(),
        &Index::new(None, crate::IndexKind::Int64(vec![100, 200].into()))
            .unwrap()
            .with_name(Some("t".into()))
    );
    assert!(indexed.column("t").is_err());
    assert!(df.set_index_in_budget("v", &mut crate::MemoryBudget::tracked()).is_err());
    assert!(df.set_index_in_budget("missing", &mut crate::MemoryBudget::tracked()).is_err());
}

#[test]
fn float64_column_export_preserves_frame_values_and_missing_cells() {
    let df = sample();
    assert_eq!((df.height(), df.width()), (3, 2));
    assert_eq!(df.columns()[0].to_f64_vec().unwrap(), [1.0, 2.0, 3.0]);
    assert_eq!(df.columns()[1].to_f64_vec().unwrap(), [10.0, 20.0, 30.0]);
    let na_df = DataFrame::new(
        vec!["i".into(), "b".into(), "t".into()],
        vec![
            Column::i64_masked(
                vec![1, 0, 3],
                crate::Validity::from_valid_iter(3, [true, false, true]).unwrap(),
            ),
            Column::bool_masked(
                vec![true, false, false],
                crate::Validity::from_valid_iter(3, [true, false, true]).unwrap(),
            ),
            {
                let values = vec![100, i64::MIN, 300];
                let valid = crate::Validity::from_valid_iter(
                    values.len(),
                    values.iter().map(|&value| value != i64::MIN),
                )
                .unwrap();
                Column::datetime_with(values, valid).unwrap()
            },
        ],
        None,
    )
    .unwrap();
    let numeric = na_df.columns().iter().map(Column::to_f64_vec).collect::<Result<Vec<_>>>().unwrap();
    assert_eq!(numeric[0][0], 1.0);
    assert!(numeric.iter().all(|column| column[1].is_nan()));
    assert_eq!(numeric[0][2], 3.0);
}

#[test]
fn new_validates_shape() {
    assert!(DataFrame::new(vec!["a".into()], vec![], None).is_err());
    assert!(DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::f64(vec![1.0, 2.0]), Column::f64(vec![1.0])],
        None,
    )
    .is_err());
    assert!(DataFrame::new(
        vec!["a".into()],
        vec![Column::f64(vec![1.0, 2.0])],
        Some(Index::new(None, crate::IndexKind::Range { start: 0, len: 3 }).unwrap()),
    )
    .is_err());
}

#[test]
fn series_extracts_a_named_column() {
    let df = sample();
    let s = df.series("a").unwrap();
    assert_eq!(s.name(), Some("a"));
    assert_eq!(s.data().as_f64().unwrap(), &[1.0, 2.0, 3.0]);
    assert!(s.index().ptr_eq(df.index()));
    assert!(df.series("missing").is_err());
}

#[test]
fn set_column_add_replace_and_errors() {
    let mut budget = crate::MemoryBudget::tracked();
    let mut empty = DataFrame::new(vec![], vec![], None).unwrap();
    empty.set_column_in_budget("x", Column::f64(vec![1.0, 2.0]), &mut budget).unwrap();
    assert_eq!(empty.height(), 2);
    assert_eq!(
        empty.index().as_ref(),
        &Index::new(None, crate::IndexKind::Range { start: 0, len: 2 }).unwrap()
    );

    let mut df = sample();
    df.set_column_in_budget("a", Column::f64(vec![9.0, 9.0, 9.0]), &mut budget)
        .unwrap();
    assert_eq!(df.column("a").unwrap().as_f64().unwrap(), &[9.0, 9.0, 9.0]);
    df.set_column_in_budget("c", Column::f64(vec![7.0, 7.0, 7.0]), &mut budget)
        .unwrap();
    assert_eq!(df.width(), 3);
    assert!(df.set_column_in_budget("d", Column::f64(vec![1.0]), &mut budget).is_err());
}

#[test]
fn append_pads_missing_columns_by_dtype() {
    let mut budget = crate::MemoryBudget::tracked();
    let mut df = sample();
    let only_a = DataFrame::new(vec!["a".into()], vec![Column::f64(vec![4.0])], None).unwrap();
    df.append_in_window(&only_a, 0, 0, &mut budget).unwrap();
    assert_eq!(df.height(), 4);
    let b = df.column("b").unwrap();
    assert_eq!(b.dtype(), DType::I64);
    assert!(b.is_valid(0) && !b.is_valid(3));

    let mut g = DataFrame::new(
        vec!["a".into(), "flag".into()],
        vec![Column::f64(vec![1.0]), Column::bool(vec![true])],
        None,
    )
    .unwrap();
    let only_a2 = DataFrame::new(vec!["a".into()], vec![Column::f64(vec![2.0])], None).unwrap();
    g.append_in_window(&only_a2, 0, 0, &mut budget).unwrap();
    let flag = g.column("flag").unwrap();
    assert_eq!(flag.dtype(), DType::Bool);
    assert!(flag.is_valid(0) && !flag.is_valid(1));
}

#[test]
fn write_cells_scalar_and_array() {
    let mut df = sample();
    df.write_one(0, &[0, 2], &Column::f64(vec![9.0])).unwrap();
    assert_eq!(df.column("a").unwrap().as_f64().unwrap(), &[9.0, 2.0, 9.0]);
    df.write_one(1, &[1, 2], &Column::f64(vec![40.0, 50.0]))
        .unwrap();
    assert_eq!(df.column("b").unwrap().as_i64().unwrap(), &[10, 40, 50]);
}

#[test]
fn write_cells_fractional_into_int_errors() {
    let mut df = sample();
    assert!(df.write_one(1, &[0], &Column::f64(vec![1.5])).is_err());
    assert_eq!(df.column("b").unwrap().dtype(), DType::I64);
    assert_eq!(df.column("b").unwrap().as_i64().unwrap(), &[10, 20, 30]);
}

#[test]
fn write_cells_na_into_int_keeps_int_na() {
    let mut df = sample();
    assert!(matches!(
        df.write_one(1, &[0], &Column::f64(vec![f64::NAN])),
        Err(VolasError::InvalidCastValue(_))
    ));
    df.write_one(1, &[0], &crate::column::nullable_f64([None]))
        .unwrap();
    let b = df.column("b").unwrap();
    assert_eq!(b.dtype(), DType::I64);
    assert!(!b.is_valid(0) && b.is_valid(1) && b.is_valid(2));
    assert_eq!(b.as_i64().unwrap()[1..], [20, 30]);
}

#[test]
fn set_index_tz_requires_datetime_index() {
    let df = DataFrame::new(vec!["c".into()], vec![Column::f64(vec![1.0])], None).unwrap();
    assert!(df.set_index_tz(crate::tz::Tz::Utc).is_err());
}

#[test]
fn tz_convert_keeps_instant_localize_shifts() {
    use crate::tz::Tz;
    let ns = crate::datetime::parse_ns("2021-01-01 12:00:00").unwrap();
    let df = DataFrame::new(
        vec!["c".into()],
        vec![Column::f64(vec![1.0])],
        Some(Index::new(None, crate::IndexKind::Datetime(vec![ns].into(), Tz::Utc)).unwrap()),
    )
    .unwrap();

    let conv = df
        .tz_convert(Tz::parse("America/New_York").unwrap())
        .unwrap();
    match conv.index().kind() {
        IndexKind::Datetime(v, tz) => {
            assert_eq!(v[0], ns);
            assert_eq!(*tz, Tz::parse("America/New_York").unwrap());
        }
        _ => panic!("datetime"), // LCOV_EXCL_LINE
    }

    let mut budget = crate::MemoryBudget::tracked();
    assert!(df
        .tz_localize(Some(Tz::parse("America/New_York").unwrap()), &mut budget)
        .is_err());
    let naive = DataFrame::new(
        vec!["c".into()],
        vec![Column::f64(vec![1.0])],
        Some(Index::new(None, crate::IndexKind::Datetime(vec![ns].into(), Tz::Naive)).unwrap()),
    )
    .unwrap();
    assert!(naive.tz_convert(Tz::Utc).is_err());
    let loc = naive
        .tz_localize(Some(Tz::parse("America/New_York").unwrap()), &mut budget)
        .unwrap();
    match loc.index().kind() {
        IndexKind::Datetime(v, _) => {
            assert_eq!(crate::datetime::format_ns(v[0]), "2021-01-01 17:00:00");
        }
        _ => panic!("datetime"), // LCOV_EXCL_LINE
    }
}

#[test]
fn tz_ops_require_datetime_index() {
    use crate::tz::Tz;
    let df = sample();
    assert!(df.tz_convert(Tz::Utc).is_err());
    assert!(df.tz_localize(Some(Tz::Utc), &mut crate::MemoryBudget::tracked()).is_err());
}

#[test]
fn write_cells_length_and_dtype_guards() {
    let mut df = sample();
    assert!(df
        .write_one(0, &[0, 1], &Column::f64(vec![1.0, 2.0, 3.0]))
        .is_err());
    assert!(df.write_one(0, &[9], &Column::f64(vec![1.0])).is_err());
    df.write_one(0, &[0], &Column::bool(vec![true])).unwrap();
    assert_eq!(df.column("a").unwrap().as_f64().unwrap()[0], 1.0);
    assert!(df
        .write_one(0, &[0], &Column::str(vec!["x".into()]))
        .is_err());
    assert!(df
        .write_one(1, &[0], &Column::datetime(vec![123]).unwrap())
        .is_err());
}

#[test]
fn write_cells_type_combinations_and_col_out_of_range() {
    let mut df = DataFrame::new(
        vec!["f".into(), "b".into(), "s".into(), "d".into()],
        vec![
            Column::f64(vec![1.0, 2.0, 3.0]),
            Column::bool(vec![true, false, true]),
            Column::str(vec!["a".into(), "b".into(), "c".into()]),
            Column::datetime(vec![10, 20, 30]).unwrap(),
        ],
        None,
    )
    .unwrap();
    assert!(df.write_one(99, &[0], &Column::f64(vec![1.0])).is_err());
    df.write_one(0, &[1], &Column::i64(vec![7])).unwrap();
    df.write_one(1, &[0], &Column::bool(vec![false])).unwrap();
    df.write_one(2, &[0], &Column::str(vec!["z".into()]))
        .unwrap();
    df.write_one(3, &[2], &Column::datetime(vec![99]).unwrap())
        .unwrap();
    assert_eq!(df.columns()[0].as_f64().unwrap()[1], 7.0);
    assert_eq!(df.columns()[3].as_datetime().unwrap()[2], 99);
}

#[test]
fn tz_localize_rejects_nonexistent_wall_time() {
    use crate::tz::Tz;
    let ns = crate::datetime::parse_ns("2020-03-08 02:30:00").unwrap();
    let df = DataFrame::new(
        vec!["c".into()],
        vec![Column::f64(vec![1.0])],
        Some(Index::new(None, crate::IndexKind::Datetime(vec![ns].into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    assert!(df
        .tz_localize(Some(Tz::parse("America/New_York").unwrap()), &mut crate::MemoryBudget::tracked())
        .is_err());
}

#[test]
fn tz_localize_keeps_subseconds_and_nat() {
    use crate::tz::Tz;
    let a = crate::datetime::parse_ns("2026-03-08 06:59:59.123456789").unwrap();
    let df = DataFrame::new(
        vec!["c".into()],
        vec![Column::f64(vec![1.0, 2.0])],
        Some(
            Index::new(
                None,
                crate::IndexKind::Datetime(vec![a, a + 1].into(), Tz::Naive),
            )
            .unwrap(),
        ),
    )
    .unwrap();
    let sh = df
        .tz_localize(Some(Tz::parse("+08:00").unwrap()), &mut crate::MemoryBudget::tracked())
        .unwrap();
    assert!(Index::new(
        None,
        crate::IndexKind::Datetime(vec![a, a + 1, crate::datetime::NAT].into(), Tz::Naive)
    )
    .is_err());
    let eight_h = 8 * 3_600_000_000_000;
    match sh.index().kind() {
        IndexKind::Datetime(v, _) => {
            assert_eq!(v.as_slice(), &[a - eight_h, a + 1 - eight_h])
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn adding_to_a_zero_column_projection_preserves_the_shared_datetime_index() {
    let index = Index::new(
        Some("time".into()),
        IndexKind::Datetime(vec![10, 20].into(), crate::Tz::fixed(3600).unwrap()),
    )
    .unwrap();
    let source = DataFrame::new(
        vec!["close".into()],
        vec![Column::i64(vec![1, 2])],
        Some(index),
    )
    .unwrap();
    let shared = source.index().clone();
    let mut budget = crate::MemoryBudget::tracked();
    let mut projected = source.project_in_budget(&[], 0, source.height(), &mut budget).unwrap();
    assert_eq!((projected.width(), projected.height()), (0, 2));
    projected
        .set_column_in_budget("replacement", Column::i64(vec![3, 4]), &mut budget)
        .unwrap();
    assert!(projected.index().ptr_eq(&shared));
    let labels = {
        let mut scope = budget.scope();
        let out = {
            let mut sink = scope.sink("labels");
            projected.index().to_i64_labels_in(&mut sink).unwrap()
        };
        scope.commit();
        out.as_slice().to_vec()
    };
    assert_eq!(labels, vec![10, 20]);
    assert_eq!(projected.index().name(), Some("time"));
    assert_eq!(projected.index().tz(), crate::Tz::fixed(3600).unwrap());
    assert_eq!(
        projected.column("replacement").unwrap().as_i64().unwrap(),
        &[3, 4]
    );
}

#[test]
fn a_column_less_frame_with_rows_keeps_them_against_a_column_of_another_length() {
    let mut budget = crate::MemoryBudget::tracked();
    let index = Index::new(
        None,
        IndexKind::Datetime(vec![10, 20, 30].into(), crate::Tz::Naive),
    )
    .unwrap();
    let source = DataFrame::new(
        vec!["close".into()],
        vec![Column::i64(vec![1, 2, 3])],
        Some(index),
    )
    .unwrap();
    let mut projected = source.project_in_budget(&[], 0, source.height(), &mut budget).unwrap();
    let refused = projected
        .set_column_in_budget("short", Column::i64(vec![99]), &mut budget)
        .unwrap_err();
    assert!(
        matches!(&refused, VolasError::Shape(why) if why.contains("length 1 but frame height is 3")),
        "{refused}"
    );
    assert_eq!((projected.width(), projected.height()), (0, 3));
    let labels = {
        let mut scope = budget.scope();
        let out = {
            let mut sink = scope.sink("labels");
            projected.index().to_i64_labels_in(&mut sink).unwrap()
        };
        scope.commit();
        out.as_slice().to_vec()
    };
    assert_eq!(labels, vec![10, 20, 30]);
    let mut empty = DataFrame::new(vec![], vec![], None).unwrap();
    let labels = empty.index().clone();
    empty.set_column_in_budget("x", Column::f64(vec![]), &mut budget).unwrap();
    assert_eq!((empty.width(), empty.height()), (1, 0));
    assert!(empty.index().ptr_eq(&labels));
}

#[test]
fn replacement_before_an_unmaterializable_tail_preserves_index() {
    let len = crate::MAX_ROWS;
    let index = Index::new(
        None,
        IndexKind::Range {
            start: i64::MAX - (len as i64 - 1),
            len,
        },
    )
    .unwrap();
    let mut target = DataFrame::new(vec![], vec![], Some(index)).unwrap();
    let before_index = target.index().clone();
    let rows = DataFrame::new(
        vec![],
        vec![],
        Some(Index::new(None, IndexKind::Int64(vec![i64::MAX, -1].into())).unwrap()),
    )
    .unwrap();
    assert!(
        matches!(target.append_in_window(&rows, 0, 0, &mut crate::MemoryBudget::tracked()), Err(VolasError::Value(m)) if m.contains("a frame holds at most"))
    );
    assert!(target.index().ptr_eq(&before_index));
    assert_eq!(target.height(), len);
}
