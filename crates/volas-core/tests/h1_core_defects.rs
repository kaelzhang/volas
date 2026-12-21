//! Regression tests for volas-core production defects G1, G2, and G3.

use volas_core::datetime::EpochUnit;
use volas_core::{
    Buffer, CastTarget, Column, ColumnView, DataFrame, DatetimeParseErrors, FloatNaNMode,
    MemoryBudget, StrBufferBuilder, Tz, Validity, VolasError,
};

fn f64_opt_col(values: &[Option<f64>]) -> Column {
    let raw: Vec<f64> = values.iter().map(|v| v.unwrap_or(0.0)).collect();
    let validity =
        Validity::from_valid_iter(values.len(), values.iter().map(Option::is_some)).unwrap();
    Column::from_f64_buffer(Buffer::from_vec(raw), validity).unwrap()
}

fn str_opt_col(values: &[Option<&str>]) -> Column {
    let mut builder = StrBufferBuilder::with_capacity(values.len());
    for value in values {
        builder.push(value.unwrap_or(""));
    }
    let validity =
        Validity::from_valid_iter(values.len(), values.iter().map(Option::is_some)).unwrap();
    Column::from_str_buffer(builder.finish(), validity).unwrap()
}

#[test]
fn g1_dataframe_replace_multiple_fixed_columns_does_not_exhaust_plan() {
    let df = DataFrame::from_columns(
        vec!["a".into(), "b".into(), "c".into()],
        vec![
            Column::from_i64_buffer(Buffer::from_vec(vec![1, 2, 1, 3, 1]), Validity::dense())
                .unwrap(),
            Column::from_f64_buffer(
                Buffer::from_vec(vec![1.0, 2.0, 1.0, 4.0, 1.0]),
                Validity::dense(),
            )
            .unwrap(),
            Column::from_i32_buffer(Buffer::from_vec(vec![1, 5, 1, 6, 1]), Validity::dense())
                .unwrap(),
        ],
        5,
    )
    .unwrap();

    let mut budget = MemoryBudget::tracked();
    let replaced = df
        .replace_cells_in_budget(
            |_pos, col| match col.view() {
                ColumnView::I64(vals, valid) => {
                    let vals = vals.to_vec();
                    let valid = valid.to_owned();
                    let hit: Box<dyn Fn(usize) -> bool> =
                        Box::new(move |i| valid.is_valid(i) && vals[i] == 1);
                    col.plan_replace(hit, || {
                        Ok::<_, VolasError>(
                            Column::from_i64_buffer(Buffer::from_vec(vec![99]), Validity::dense())
                                .unwrap(),
                        )
                    })
                }
                ColumnView::F64(vals, valid) => {
                    let vals = vals.to_vec();
                    let valid = valid.to_owned();
                    let hit: Box<dyn Fn(usize) -> bool> =
                        Box::new(move |i| valid.is_valid(i) && vals[i] == 1.0);
                    col.plan_replace(hit, || {
                        Ok::<_, VolasError>(
                            Column::from_f64_buffer(
                                Buffer::from_vec(vec![99.5]),
                                Validity::dense(),
                            )
                            .unwrap(),
                        )
                    })
                }
                ColumnView::I32(vals, valid) => {
                    let vals = vals.to_vec();
                    let valid = valid.to_owned();
                    let hit: Box<dyn Fn(usize) -> bool> =
                        Box::new(move |i| valid.is_valid(i) && vals[i] == 1);
                    col.plan_replace(hit, || {
                        Ok::<_, VolasError>(
                            Column::from_i32_buffer(Buffer::from_vec(vec![77]), Validity::dense())
                                .unwrap(),
                        )
                    })
                }
                _ => unreachable!("test frame only has i64/f64/i32"),
            },
            &mut budget,
        )
        .expect("replace_cells_in_budget must not exhaust funded plan")
        .expect("replacement closure succeeds");

    let cols = replaced.as_slice();
    assert_eq!(cols.len(), 3);
    assert_eq!(cols[0].as_i64().unwrap(), &[99, 2, 99, 3, 99]);
    assert_eq!(cols[1].as_f64().unwrap(), &[99.5, 2.0, 99.5, 4.0, 99.5]);
    match cols[2].view() {
        ColumnView::I32(vals, _) => assert_eq!(vals.as_slice(), &[77, 5, 77, 6, 77]),
        other => panic!("expected I32 column, got {other:?}"),
    }
}

#[test]
fn g2_dataframe_interpolate_multi_column_does_not_exhaust_plan() {
    let df = DataFrame::from_columns(
        vec!["a".into(), "b".into(), "c".into()],
        vec![
            f64_opt_col(&[Some(1.0), None, Some(3.0), None]),
            f64_opt_col(&[None, Some(10.0), None, Some(30.0)]),
            f64_opt_col(&[Some(2.0), None, None, Some(5.0)]),
        ],
        4,
    )
    .unwrap();

    let mut budget = MemoryBudget::tracked();
    let out = df
        .interpolate_in_budget(&mut budget)
        .expect("interpolate_in_budget must not exhaust funded plan");

    let a = out.column("a").unwrap();
    assert_eq!(a.as_f64().unwrap()[0], 1.0);
    assert_eq!(a.as_f64().unwrap()[1], 2.0);
    assert_eq!(a.as_f64().unwrap()[2], 3.0);
    assert!(!a.is_valid(3));

    let b = out.column("b").unwrap();
    assert!(!b.is_valid(0));
    assert_eq!(b.as_f64().unwrap()[1], 10.0);
    assert_eq!(b.as_f64().unwrap()[2], 20.0);
    assert_eq!(b.as_f64().unwrap()[3], 30.0);

    let c = out.column("c").unwrap();
    assert_eq!(c.as_f64().unwrap(), &[2.0, 3.0, 4.0, 5.0]);
    assert_eq!(c.null_count(), 0);
}

#[test]
fn g3_to_datetime_defers_invalid_format_on_empty_whitespace_and_missing_batches() {
    // `%#z` is a valid strptime specifier (short numeric offset) and invalid only for strftime.
    let invalid_strptime_formats = ["%", "%Q", "%F %Z", "%Y-%m-%d %H:%M:%S %Z"];
    let batches: Vec<Vec<Option<&str>>> = vec![
        vec![],
        vec![Some("")],
        vec![Some(" "), None],
        vec![None],
        vec![Some("NaT")],
    ];

    for fmt in invalid_strptime_formats {
        let target = CastTarget::Ingest {
            unit: EpochUnit::Nanoseconds,
            format: Some(fmt),
            tz: &Tz::Utc,
            errors: DatetimeParseErrors::Raise,
            nan_to_na: FloatNaNMode::Preserve,
        };
        for batch in &batches {
            let col = str_opt_col(batch);
            let mut budget = MemoryBudget::tracked();
            let out = col
                .astype_in_budget(target, &mut budget)
                .unwrap_or_else(|e| panic!("format {fmt:?} on {batch:?} failed: {e}"));
            assert_eq!(out.len(), batch.len());
            assert_eq!(out.null_count(), batch.len());
        }

        // Once a parseable cell appears, the invalid format must fail with ValueError
        // (even under Coerce).
        let non_empty = str_opt_col(&[Some(""), Some("2024-01-01"), Some("bad")]);
        for errors in [DatetimeParseErrors::Raise, DatetimeParseErrors::Coerce] {
            let target_err = CastTarget::Ingest {
                unit: EpochUnit::Nanoseconds,
                format: Some(fmt),
                tz: &Tz::Utc,
                errors,
                nan_to_na: FloatNaNMode::Preserve,
            };
            let mut budget = MemoryBudget::tracked();
            let err = non_empty
                .astype_in_budget(target_err, &mut budget)
                .expect_err("invalid format must fail once a non-empty cell is parsed");
            assert!(
                matches!(err, VolasError::Value(_)),
                "expected ValueError for {fmt:?} ({errors:?}), got {err:?}"
            );
        }
    }
}
