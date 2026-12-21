//! Dtype and allocation behavior when mutating columns.

use super::*;

#[test]
fn scatter_follows_dtype_rules() {
    // `scatter` is the single assignment primitive (a 1-element source is a
    // scalar write); it keeps the target dtype and updates validity.
    // F64 stays F64 for a number or a bool source.
    let f = Column::f64(vec![1.0, 2.0, 3.0]);
    assert_eq!(
        f.scattered(&[1], &Column::f64(vec![9.0])).unwrap(),
        Column::f64(vec![1.0, 9.0, 3.0])
    );
    assert_eq!(
        f.scattered(&[0], &Column::bool(vec![false])).unwrap(),
        Column::f64(vec![0.0, 2.0, 3.0])
    );
    // I64 keeps int for an integral number or a bool source.
    let i = Column::i64(vec![1, 2, 3]);
    assert_eq!(
        i.scattered(&[2], &Column::f64(vec![0.0])).unwrap(),
        Column::i64(vec![1, 2, 0])
    );
    assert_eq!(
        i.scattered(&[0], &Column::bool(vec![false])).unwrap(),
        Column::i64(vec![0, 2, 3])
    );
    // I64 + NaN keeps int64, marking that cell NA (the NA model; no float upcast).
    let na = i.scattered(&[1], &nullable_f64([None])).unwrap();
    assert_eq!(na.dtype(), DType::I64);
    assert!(na.is_valid(0) && !na.is_valid(1) && na.is_valid(2));
    // I64 + a non-integral number is lossy -> error.
    assert!(i.scattered(&[0], &Column::f64(vec![2.5])).is_err());
    // Bool keeps bool for a bool source; a number into bool is lossy -> error.
    let b = Column::bool(vec![true, false]);
    assert_eq!(
        b.scattered(&[1], &Column::bool(vec![true])).unwrap(),
        Column::bool(vec![true, true])
    );
    assert!(b.scattered(&[0], &Column::f64(vec![0.0])).is_err());
    // A number / datetime into a str column is unsupported -> error.
    assert!(Column::str(vec!["a".into()])
        .scattered(&[0], &Column::f64(vec![1.0]))
        .is_err());
}



/// A `Str` column must APPEND in place (amortised growth), not rebuild the whole
/// column on every call — otherwise a live row-by-row append is O(n²). We count
/// buffer reallocations across 100 single-row appends: a rebuild reallocates ~100
/// times (a fresh buffer each call), amortised growth ~log n (<20).
#[test]
fn str_append_is_amortised_not_quadratic() {
    fn data_ptr(c: &Column) -> *const u8 {
        match c {
            Column { data: ColumnValues::Str(s), .. } => s.buffers().1.as_ptr(),
            _ => unreachable!(),
        }
    }
    let mut a = Column::str(vec!["seed".into()]);
    let mut last = data_ptr(&a);
    let mut reallocs = 0;
    let mut budget = crate::MemoryBudget::tracked();
    for i in 0..100 {
        a.append_in_budget(&Column::str(vec![format!("row{i}")]), &mut budget).unwrap();
        let p = data_ptr(&a);
        if p != last {
            reallocs += 1;
            last = p;
        }
    }
    assert!(
        reallocs < 20,
        "str append rebuilt the buffer {reallocs} times over 100 appends (expected amortised <20)"
    );
    assert_eq!(a.len(), 101);
    assert_eq!(a.str_at(100).unwrap(), "row99");
}
