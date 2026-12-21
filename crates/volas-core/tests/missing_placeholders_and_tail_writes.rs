//! Missing column placeholders and writes that reach the tail.

use volas_core::Column;

#[test]
fn every_dtype_takes_missing_placeholders_and_a_tail_write() {
    let present = |c: &Column| (0..c.len()).map(|i| c.is_valid(i)).collect::<Vec<_>>();
    let cols = [
        (Column::f64(vec![1.0, 2.0]), Column::f64(vec![7.0, f64::NAN])),
        (Column::f32(vec![1.0, 2.0]), Column::f32(vec![7.0, f32::NAN])),
        (Column::i64(vec![1, 2]), Column::i64_from_options([Some(7), None])),
        (Column::i32(vec![1, 2]), Column::i32(vec![7, 8])),
        (Column::bool(vec![true, false]), Column::bool_from_options([Some(true), None])),
        (Column::str(vec!["a".into(), "b".into()]), Column::str_from_options_in_budget([Some("z".into()), None], &mut volas_core::MemoryBudget::tracked()).unwrap()),
        (Column::datetime(vec![1, 2]).unwrap(), { let values = vec![7, i64::MIN]; let valid = volas_core::Validity::from_valid_iter(values.len(), values.iter().map(|&value| value != i64::MIN)).unwrap(); Column::datetime_with(values, valid).unwrap() }),
    ];
    for (mut col, tail) in cols {
        let mut b = volas_core::MemoryBudget::tracked();
        let na = Column::na_of_in_budget(col.dtype(), 2, &mut b).unwrap();
        col.append_in_budget(&na, &mut b).unwrap();
        assert_eq!(present(&col), [true, true, false, false], "{}", col.dtype());
        col.write_rows(2, &tail, &mut volas_core::MemoryBudget::tracked()).unwrap();
        let want_last = tail.is_valid(1);
        assert_eq!(present(&col), [true, true, true, want_last], "{}", col.dtype());
        col.write_rows(3, &tail, &mut volas_core::MemoryBudget::tracked()).unwrap(); // a tail running past the end writes what fits
        assert_eq!(col.len(), 4);
        assert!(col.write_rows(0, &Column::f64(vec![0.0]), &mut volas_core::MemoryBudget::tracked()).is_err() == (col.dtype() != volas_core::DType::F64));
    }
    let mut s = Column::str(vec!["a".into(), "b".into(), "c".into()]);
    s.write_rows(1, &Column::str(vec!["x".into()]), &mut volas_core::MemoryBudget::tracked()).unwrap();
    assert_eq!((s.str_at(1), s.str_at(2)), (Some("x"), Some("c"))); // later rows kept
}
