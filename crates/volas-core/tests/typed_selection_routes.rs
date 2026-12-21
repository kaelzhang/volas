use volas_core::index::SharedIndex;
#[path = "support/allocation.rs"]
mod allocation;


use volas_core::{
    BoolOp, Column, DType, DataFrame, Index, IndexKind, Label, MemoryBudget, Operand, Series,
    StrBuffer, Tz, UnaryOp, Validity, VolasError,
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

    let budget = MemoryBudget::tracked_with_quantum(1);
    let cases = DType::ALL.map(|dtype| (dtype, operands(dtype)));
    let mut na_res = budget.try_reserve(0, "na").unwrap();
    let untyped_missing = Column::na_of_funded(DType::F64, 1, &mut na_res).unwrap();
    for (lhs_dtype, (lhs, _)) in &cases {
        let short = MemoryBudget::with_cap_and_quantum(0, 1);
        match lhs_dtype {
            Bool => assert_cells(&lhs.not().unwrap(), Bool, [Some(0), None, Some(1)]),
            I32 | I64 => assert_cells(&lhs.not().unwrap(), *lhs_dtype, [Some(!5), None, Some(!5)]),
            _ => {
                let (result, _, bytes) = allocation::measure(|| lhs.unary_funded(UnaryOp::Not, &short));
                assert!(matches!(result, Err(VolasError::DType(ref text)) if text == "bitwise operands require boolean or integer dtype"), "{result:?}");
                assert!(bytes < ROWS, "a rejected dtype reserved {bytes} bytes");
                assert_eq!(short.report().reserved_bytes, 0);
            }
        }
        if matches!(lhs_dtype, Bool | I32 | I64) {
            let result = lhs.logical_funded(Operand::Cell { cell: &untyped_missing, reflected: true }, BoolOp::Xor, &budget).unwrap();
            assert_cells(&result, *lhs_dtype, [None; 3]);
        }
        for (rhs_dtype, (_, rhs)) in &cases {
            for (op, bools, integer) in [
                (BoolOp::And, [Some(0), None, Some(0)], 4),
                (BoolOp::Or, [Some(1), Some(1), None], 7),
                (BoolOp::Xor, [Some(1), None, None], 3),
            ] {
                match (*lhs_dtype, *rhs_dtype) {
                    (Bool, Bool) => assert_cells(&lhs.logical_funded(rhs.into(), op, &budget).unwrap(), Bool, bools),
                    (I32, I32) => assert_cells(&lhs.logical_funded(rhs.into(), op, &budget).unwrap(), I32, [Some(integer), None, None]),
                    (I32 | I64, I32 | I64) => assert_cells(&lhs.logical_funded(rhs.into(), op, &budget).unwrap(), I64, [Some(integer), None, None]),
                    pair => {
                        let (result, _, bytes) = allocation::measure(|| lhs.logical_funded(rhs.into(), op, &short));
                        let error = match pair {
                            (Bool, I32 | I64) | (I32 | I64, Bool) => "cannot mix boolean and integer bitwise operands.",
                            _ => "bitwise operands require boolean or integer dtype",
                        };
                        assert!(matches!(result, Err(VolasError::DType(ref text)) if text.starts_with(error)), "{pair:?}: {result:?}");
                        assert!(bytes < ROWS, "{pair:?}: refused after allocating {bytes} bytes");
                        assert_eq!(short.report().reserved_bytes, 0);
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
        assert_eq!(index.take_funded(&[1, 2], &MemoryBudget::tracked()).unwrap().label_at(0), index.label_at(1));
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
        let index = SharedIndex::try_new(index).unwrap();
        let series = Series::new(Some("values".into()), data.clone(), index.clone()).unwrap();
        let expected = [index.label_at(0), index.label_at(2)];
        let budget = MemoryBudget::tracked_with_quantum(1);
        let taken = index.take_funded(&[0, 2], &budget).unwrap();
        let frame_taken = frame.take_funded(&[0, 2], &budget).unwrap();
        let series_taken = series.drop_missing_funded(&budget).unwrap();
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
        assert!(matches!(index.take_funded(&[1, 1], &budget), Err(VolasError::Value(message)) if message.contains("duplicate labels")));
        assert!(matches!(frame.take_funded(&[3], &budget), Err(VolasError::Index(message)) if message.contains("out of bounds")));
        if matches!(index.kind(), IndexKind::Datetime(..)) {
            assert!(matches!(index.take_funded(&[2, 0], &budget), Err(VolasError::Value(message)) if message.contains("strictly increasing")));
        } else {
            assert_eq!(index.take_funded(&[2, 0], &budget).unwrap().label_at(0), expected[1]);
        }
        assert_eq!(index.label_at(0), expected[0]);
    }
}

#[test]
fn validated_index_and_bitwise_routes_are_exhaustive() {
    bitwise_routes();
    selection_routes();
}

#[test]
fn bitwise_cell_broadcast_preserves_integer_width_and_missing_truth() {
    let wide = (1_i64 << 60) | 3;
    let integers = Column::i64_from_options([Some(wide), None]);
    let narrow = Column::i32(vec![-2]);
    let flags = Column::bool_from_options([Some(false), Some(true), None]);
    let budget = MemoryBudget::tracked_with_quantum(1);
    let mut na_res = budget.try_reserve(0, "na").unwrap();
    for reflected in [false, true] {
        let out = integers.logical_funded(Operand::Cell { cell: &narrow, reflected }, BoolOp::Xor, &budget).unwrap();
        assert_eq!(out.dtype(), DType::I64);
        assert_eq!(out.as_i64().unwrap()[0], wide ^ -2_i64);
        assert_eq!(out.validity_mask(true).unwrap(), [true, false]);

        for dtype in [DType::F32, DType::F64] {
            let missing = Column::na_of_funded(dtype, 1, &mut na_res).unwrap();
            for (op, expected) in [
                (BoolOp::And, [Some(false), None, None]),
                (BoolOp::Or, [None, Some(true), None]),
                (BoolOp::Xor, [None, None, None]),
            ] {
                let out = flags.logical_funded(Operand::Cell { cell: &missing, reflected }, op, &budget).unwrap();
                assert_eq!(out.dtype(), DType::Bool);
                assert_eq!([out.truth_at(0), out.truth_at(1), out.truth_at(2)], expected);
            }
        }
        for nan in [Column::f32(vec![f32::NAN]), Column::f64(vec![f64::NAN])] {
            assert!(matches!(flags.logical_funded(Operand::Cell { cell: &nan, reflected }, BoolOp::And, &budget), Err(VolasError::DType(_))));
        }
    }
}

#[test]
fn taking_range_labels_preserves_explicit_values_at_integer_limits() {
    let max = i64::MAX;
    let range = Index::new(None, IndexKind::Range { start: max - 2, len: 3 }).unwrap();
    let stepped = Index::integer_range(None, max, -i128::from(max), 3).unwrap();
    let budget = MemoryBudget::tracked_with_quantum(1);
    let mut lbl_res = budget.try_reserve(0, "test").unwrap();
    for (index, expected) in [(range, [max - 2, max - 1, max]), (stepped, [max, 0, -max])] {
        assert_eq!(index.to_i64_labels_funded(&mut lbl_res).unwrap(), &expected);
        let taken = index.take_funded(&[2, 0], &budget).unwrap();
        assert_eq!(taken.len(), 2);
        assert_eq!([taken.label_at(0), taken.label_at(1)], [Label::I64(expected[2]), Label::I64(expected[0])]);
    }
}
