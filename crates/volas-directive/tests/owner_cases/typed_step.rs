//! Stateless expressions must have identical typed semantics in both continuations.
use crate::session_fixtures as session;

use volas_core::{Column, DataFrame, MemoryBudget, Scalar};
use volas_directive::{parse, exec::{execute}};
use session::capture;

fn last<T: Clone>(base: T, edge: T) -> Vec<T> {
    let mut values = vec![base; 12];
    values[11] = edge;
    values
}

fn values() -> Vec<Column> {
    let ints = [0, 1, -1, 1_i64 << 53, -(1_i64 << 53), (1_i64 << 53) + 1,
        -((1_i64 << 53) + 1), i64::MIN, i64::MAX, i32::MIN as i64, i32::MAX as i64];
    let mut out = Vec::new();
    for i in ints {
        out.push(Column::i64(last(1, i)));
        if let Ok(i) = i32::try_from(i) { out.push(Column::i32(last(1, i))); }
    }
    for x in [0., -0., 1., -1., (1_u64 << 53) as f64, -((1_u64 << 53) as f64),
        i64::MIN as f64, i64::MAX as f64, i32::MIN as f64, i32::MAX as f64,
        ((1_u64 << 53) + 1) as f64, -(((1_u64 << 53) + 1) as f64),
        f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        out.push(Column::f64(last(1.0, x)));
        out.push(Column::f32(last(1.0, x as f32)));
    }
    for b in [Some(false), Some(true), None] {
        out.push(Column::bool_from_options(std::iter::repeat_n(Some(true), 11).chain(std::iter::once(b))));
    }
    for mut col in [Column::i64(vec![1; 11]), Column::i32(vec![1; 11])] {
        col.append(&Column::na_of(col.dtype(), 1).unwrap()).unwrap();
        out.push(col);
    }
    out
}

fn check(d: &str, a: &Column, b: &Column) {
    let df = DataFrame::new(vec!["close".into(), "a".into(), "b".into()],
        vec![Column::f64((1..=12).map(f64::from).collect()), a.clone(), b.clone()], None).unwrap();
    let node = parse(d).unwrap();
    let full = execute(&df, &node, Default::default());
    let prev = match capture(&df, &node, 11, Default::default()) {
        Ok(Some(prev)) => prev,
        Ok(None) => {
            assert!(full.is_err(), "no state: {d}");
            return;
        }
        Err(error) => {
            let batch_error = full.expect_err("checkpoint rejected an expression accepted by the batch");
            assert_eq!(std::mem::discriminant(&error), std::mem::discriminant(&batch_error), "{d}");
            return;
        }
    };
    let resumed = {
        let budget = &mut MemoryBudget::host_default();
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(&df, &workspace).with_options(Default::default());
        crate::exec_resume::resume::execute_resume_in(frame, &node, &prev, 11..12, 0, budget)
    };
    match full {
        Ok(full) => {
            let (tail, point) = resumed.unwrap().unwrap_or_else(|| panic!("declined {d}: {a:?}, {b:?}"));
            assert_eq!(point.at, 11);
            assert_eq!(tail.len(), 1);
            assert_eq!(tail.dtype(), full.dtype());
            assert_eq!(tail.is_valid(0), full.is_valid(11));
            let got = tail.numeric_scalar_at(0).unwrap();
            let want = full.numeric_scalar_at(11).unwrap();
            let equal = match (got, want) {
                (Scalar::F64(got), Scalar::F64(want)) => got.to_bits() == want.to_bits(),
                (Scalar::F32(got), Scalar::F32(want)) => got.to_bits() == want.to_bits(),
                _ => got == want,
            };
            assert!(equal, "{d}: {a:?}, {b:?}: {got:?} != {want:?}");
        }
        Err(error) => match resumed {
            Ok(None) => (),
            Err(resume_error) => assert_eq!(std::mem::discriminant(&resume_error), std::mem::discriminant(&error), "{d}"),
            Ok(Some(_)) => panic!("invalid expression accepted: {d}"),
        },
    }
}

#[test]
fn typed_operators_match_full() {
    let values = values();
    for a in &values {
        for unary in ["-", "~"] { check(&format!("ema:2/({unary}a)"), a, a); }
        for b in &values {
            for op in ["+", "-", "*", "/", "<", "<=", "==", "!=", ">=", ">", "&", "|", "^", "//", "\\\\", "><"] {
                let d = if matches!(op, "+" | "-" | "*" | "/") {
                    format!("(a{op}b)/(ema:2)")
                } else { format!("(ema:2>0)&(a{op}b)") };
                check(&d, a, b);
            }
        }
    }
}

#[test]
fn zero_literals_keep_their_integer_or_float_sign_in_continuations() {
    let df = DataFrame::new(vec!["close".into()],
        vec![Column::f64((1..=12).map(f64::from).collect())], None).unwrap();
    for (zero, want) in [("-0.0", f64::NEG_INFINITY), ("-0", f64::INFINITY), ("-(0)", f64::INFINITY)] {
        let node = parse(&format!("ema:2/{zero}")).unwrap();
        let full = execute(&df, &node, Default::default()).unwrap();
        let state = capture(&df, &node, 11, Default::default()).unwrap().unwrap();
        let (tail, _) = {
            let budget = &mut MemoryBudget::host_default();
            let workspace = budget.workspace("directive resume");
            let frame = crate::operands::Frame::new(&df, &workspace).with_options(Default::default());
            crate::exec_resume::resume::execute_resume_in(frame, &node, &state, 11..12, 0, budget)
        }.unwrap().unwrap();
        assert!(full.is_valid(11) && tail.is_valid(0));
        for got in [full.get_f64(11), tail.get_f64(0)] {
            assert_eq!(got.to_bits(), want.to_bits(), "{zero}");
        }
    }
}

#[test]
fn a_single_row_resume_rejects_nonnumeric_columns_even_at_missing_rows() {
    use volas_core::{DType, VolasError};

    let node = parse("ema:2@x").unwrap();
    let data = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![2.0; 12])], None).unwrap();
    let state = capture(&data, &node, 11, Default::default()).unwrap().unwrap();
    for dtype in [DType::Utf8, DType::Datetime] {
        let frame = DataFrame::new(vec!["x".into()], vec![Column::na_of(dtype, 12).unwrap()], None).unwrap();
        assert!(matches!(
            execute(&frame, &node, Default::default()),
            Err(VolasError::DType(message)) if message.contains("directive operand must be a numeric column")
        ), "{dtype}");
        let got = {
            let budget = &mut MemoryBudget::host_default();
            let workspace = budget.workspace("directive resume");
            let frame = crate::operands::Frame::new(&frame, &workspace).with_options(Default::default());
            crate::exec_resume::resume::execute_resume_in(frame, &node, &state, 11..12, 0, budget)
        };
        assert!(matches!(got, Ok(None)), "{dtype}: {got:?}");
    }
}

#[test]
fn negating_a_float_chain_keeps_single_row_resume() {
    let data = Column::f64(vec![1.0; 12]);
    for directive in ["-(ema:2)", "-(ema:2 + ema:3)"] {
        check(directive, &data, &data);
    }
}

#[test]
fn nonnumeric_directive_operands_raise_dtype_error() {
    use volas_core::{DType, VolasError};

    for dtype in [DType::Utf8, DType::Datetime] {
        let frame = DataFrame::new(
            vec!["x".into(), "y".into()],
            vec![Column::na_of(dtype, 4).unwrap(), Column::f64(vec![1.0; 4])],
            None,
        )
        .unwrap();
        for expr in ["ma:2@x", "-x", "x + y", "y + x"] {
            let node = parse(expr).unwrap();
            assert!(
                matches!(
                    execute(&frame, &node, Default::default()),
                    Err(VolasError::DType(message))
                        if message.contains("directive operand must be a numeric column")
                ),
                "{dtype} {expr}"
            );
        }
    }
}

#[test]
fn execution_data_errors_keep_their_domain_variants() {
    use volas_core::{NanPolicy, VolasError};
    use volas_compute::IndicatorOptions;

    let with_nan = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(vec![1.0, f64::NAN, 3.0])],
        None,
    )
    .unwrap();
    let raise_opts = IndicatorOptions { nan_policy: NanPolicy::Raise, ..Default::default() };
    for expr in ["ma:2", "ema:2"] {
        let node = parse(expr).unwrap();
        assert!(
            matches!(
                execute(&with_nan, &node, raise_opts),
                Err(VolasError::Value(message)) if message.contains("NaN")
            ),
            "{expr}"
        );
    }

    let without_close = DataFrame::new(
        vec!["open".into()],
        vec![Column::f64(vec![1.0, 2.0, 3.0])],
        None,
    )
    .unwrap();
    let node = parse("ma:2").unwrap();
    assert!(matches!(
        execute(&without_close, &node, Default::default()),
        Err(VolasError::Directive(message)) if message == "column \"close\" not found"
    ));

    let unknown_bare = parse("not_a_col_or_cmd").unwrap();
    assert!(matches!(
        execute(&without_close, &unknown_bare, Default::default()),
        Err(VolasError::Directive(message)) if message.contains("not_a_col_or_cmd")
    ));

    assert!(matches!(parse("ma:0"), Err(VolasError::Directive(_))));
    assert!(matches!(parse("no_such_indicator:2"), Err(VolasError::Directive(_))));
}
