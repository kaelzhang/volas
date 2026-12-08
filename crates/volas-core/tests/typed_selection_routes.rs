#[path = "support/allocation.rs"]
mod allocation;

use std::sync::Arc;

use volas_core::{
    BoolOp, Column, DType, DataFrame, Index, IndexKind, MemoryBudget, Operand, Series, StrBuffer, Tz, UnaryOp,
    Validity, VolasError,
};

const ROWS: usize = 4096;

fn operands(dtype: DType) -> (Column, Column) {
    let left = Validity::from_valid_iter(ROWS, (0..ROWS).map(|i| i % 3 != 1)).unwrap();
    let right = Validity::from_valid_iter(ROWS, (0..ROWS).map(|i| i % 3 != 2)).unwrap();
    match dtype {
        DType::Bool => (
            Column::bool_with((0..ROWS).map(|i| i % 3 == 0).collect(), left).unwrap(),
            Column::bool_with((0..ROWS).map(|i| i % 3 == 1).collect(), right).unwrap(),
        ),
        DType::I32 => (Column::i32_with(vec![5; ROWS], left).unwrap(), Column::i32_with(vec![6; ROWS], right).unwrap()),
        DType::I64 => (Column::i64_with(vec![5; ROWS], left).unwrap(), Column::i64_with(vec![6; ROWS], right).unwrap()),
        DType::F32 => (Column::f32(vec![5.0; ROWS]), Column::f32(vec![6.0; ROWS])),
        DType::F64 => (Column::f64(vec![5.0; ROWS]), Column::f64(vec![6.0; ROWS])),
        DType::Datetime => (Column::datetime(vec![5; ROWS]).unwrap(), Column::datetime(vec![6; ROWS]).unwrap()),
        DType::Utf8 => (Column::str(vec!["a".into(); ROWS]), Column::str(vec!["b".into(); ROWS])),
    }
}

fn assert_cells(column: &Column, dtype: DType, pattern: [Option<i32>; 3]) {
    assert_eq!(column.dtype(), dtype);
    assert_eq!(column.len(), ROWS);
    for row in 0..ROWS {
        let expected = pattern[row % 3];
        assert_eq!(column.is_valid(row), expected.is_some(), "{dtype}, row {row}");
        if let Some(value) = expected {
            assert_eq!(column.get_f64(row), f64::from(value), "{dtype}, row {row}");
        }
    }
}

fn bitwise_routes() {
    use DType::{Bool, I32, I64};

    let cases = DType::ALL.map(|dtype| (dtype, operands(dtype)));
    let untyped_missing = Column::f64(vec![f64::NAN]);
    for (lhs_dtype, (lhs, _)) in &cases {
        let mut short = MemoryBudget::with_cap(Some(0));
        match lhs_dtype {
            Bool => assert_cells(&lhs.not().unwrap(), Bool, [Some(0), None, Some(1)]),
            I32 | I64 => assert_cells(&lhs.not().unwrap(), *lhs_dtype, [Some(!5), None, Some(!5)]),
            _ => {
                let (result, _, bytes) = allocation::measure(|| lhs.unary_in_budget(UnaryOp::Not, &mut short));
                assert!(matches!(result, Err(VolasError::DType(ref text)) if text == "bitwise operands require boolean or integer dtype"), "{result:?}");
                assert!(bytes < ROWS, "a rejected dtype reserved {bytes} bytes");
                assert_eq!(short.committed(), 0);
            }
        }
        if matches!(lhs_dtype, Bool | I32 | I64) {
            let result = lhs.logical(Operand::Cell { cell: &untyped_missing, reflected: true }, BoolOp::Xor).unwrap();
            assert_cells(&result, *lhs_dtype, [None; 3]);
        }
        for (rhs_dtype, (_, rhs)) in &cases {
            for (op, bools, integer) in [
                (BoolOp::And, [Some(0), None, Some(0)], 4),
                (BoolOp::Or, [Some(1), Some(1), None], 7),
                (BoolOp::Xor, [Some(1), None, None], 3),
            ] {
                match (*lhs_dtype, *rhs_dtype) {
                    (Bool, Bool) => assert_cells(&lhs.logical(rhs, op).unwrap(), Bool, bools),
                    (I32, I32) => assert_cells(&lhs.logical(rhs, op).unwrap(), I32, [Some(integer), None, None]),
                    (I32 | I64, I32 | I64) => assert_cells(&lhs.logical(rhs, op).unwrap(), I64, [Some(integer), None, None]),
                    pair => {
                        let (result, _, bytes) = allocation::measure(|| lhs.logical_in_budget(rhs.into(), op, &mut short));
                        let error = match pair {
                            (Bool, I32 | I64) | (I32 | I64, Bool) => "cannot mix boolean and integer bitwise operands.",
                            _ => "bitwise operands require boolean or integer dtype",
                        };
                        assert!(matches!(result, Err(VolasError::DType(ref text)) if text.starts_with(error)), "{pair:?}: {result:?}");
                        assert!(bytes < ROWS, "{pair:?}: refused after allocating {bytes} bytes");
                        assert_eq!(short.committed(), 0);
                    }
                }
            }
        }
    }
}

fn selection_routes() {
    for dtype in DType::ALL {
        let values = match dtype {
            DType::I32 => Column::i32(vec![7, 8, 9]),
            DType::I64 => Column::i64(vec![7, 8, 9]),
            DType::Datetime => Column::datetime(vec![7, 8, 9]).unwrap(),
            DType::Utf8 => Column::str(vec!["a".into(), "b".into(), "c".into()]),
            DType::Bool | DType::F32 | DType::F64 => {
                let (invalid, _) = operands(dtype);
                let (error, _, bytes) = allocation::measure(|| Index::from_column(&invalid));
                assert!(matches!(error, Err(VolasError::DType(message)) if message.contains(&format!("cannot use a {dtype} column as an index"))));
                assert!(bytes < ROWS, "a rejected index dtype reserved {bytes} bytes");
                continue;
            }
        };
        let index = Index::from_column(&values).unwrap();
        assert_eq!(index.take(&[1, 2]).unwrap().label_at(0), index.label_at(1));
    }

    let name = || Some("labels".into());
    let text = StrBuffer::try_from_slices(["a", "界", "long label"].into_iter()).unwrap();
    let tz = Tz::fixed(19_800).unwrap();
    let indexes = [
        Index::new(name(), IndexKind::Range { start: 7, len: 3 }).unwrap(),
        Index::integer_range(name(), 7, -2, 3).unwrap(),
        Index::new(name(), IndexKind::Int64(vec![7, -3, 4].into())).unwrap(),
        Index::new(name(), IndexKind::Str(text)).unwrap(),
        Index::new(name(), IndexKind::Datetime(vec![1, 7, 12].into(), tz.clone())).unwrap(),
    ];
    let data = Column::i64_from_options([Some(11), None, Some(37)]);
    for index in indexes {
        let frame = DataFrame::new(vec!["values".into()], vec![data.clone()], Some(index.clone())).unwrap();
        let index = Arc::new(index);
        let series = Series::new(Some("values".into()), data.clone(), index.clone()).unwrap();
        let expected = [index.label_at(0), index.label_at(2)];
        let taken = index.take(&[0, 2]).unwrap();
        let frame_taken = frame.take(&[0, 2]).unwrap();
        let series_taken = series.drop_missing(&mut MemoryBudget::host_default()).unwrap();
        for out in [&taken, frame_taken.index().as_ref(), series_taken.index().as_ref()] {
            assert_eq!(out.name(), index.name());
            assert_eq!(out.len(), expected.len());
            assert_eq!([out.label_at(0), out.label_at(1)], expected);
            if let IndexKind::Datetime(..) = index.kind() {
                assert!(matches!(out.kind(), IndexKind::Datetime(_, zone) if zone == &tz));
            }
        }
        assert_eq!(frame_taken.columns()[0].as_i64().unwrap(), &[11, 37]);
        assert_eq!(series_taken.data().as_i64().unwrap(), &[11, 37]);
        assert!(matches!(index.take(&[1, 1]), Err(VolasError::Value(message)) if message.contains("duplicate labels")));
        assert!(matches!(frame.take(&[3]), Err(VolasError::Shape(message)) if message.contains("out of bounds")));
        if matches!(index.kind(), IndexKind::Datetime(..)) {
            assert!(matches!(index.take(&[2, 0]), Err(VolasError::Value(message)) if message.contains("strictly increasing")));
        } else {
            assert_eq!(index.take(&[2, 0]).unwrap().label_at(0), expected[1]);
        }
        assert_eq!(index.label_at(0), expected[0]);
    }
}

#[test]
fn validated_index_and_bitwise_routes_are_exhaustive() {
    bitwise_routes();
    selection_routes();

    let ops = include_str!("../src/column/ops.rs");
    let bitwise = ops.split_once("fn logical_kernel(").unwrap().1.split_once("pub fn truth_at(").unwrap().0;
    let index = include_str!("../src/index/admission.rs");
    let take = index.split_once("fn take_prepriced_admitted(").unwrap().1.split_once("fn take_validated(").unwrap().0;
    assert!(!bitwise.contains("unreachable!") && !take.contains("unreachable!"),
        "bitwise and index selection must dispatch through exhaustive checked routes");
}
