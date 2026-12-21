//! Pure `DataFrame` derivation tests (`derive_new_series_columns` and tabular derivations).

use std::collections::HashMap;

use volas_core::{
    CastTarget, Column, DType, DataFrame, Index, IndexKind, SliceMode, Tz, VolasError,
};

fn sliced_frame() -> DataFrame {
    let df = DataFrame::new(
        vec!["close".into(), "aux".into()],
        vec![
            Column::f64(vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0]),
            Column::i64(vec![1, 2, 3, 4, 5, 6]),
        ],
        Some(
            Index::new(
                None,
                IndexKind::Datetime(
                    vec![
                        0,
                        3_600_000_000_000,
                        7_200_000_000_000,
                        10_800_000_000_000,
                        14_400_000_000_000,
                        18_000_000_000_000,
                    ]
                    .into(),
                    Tz::Naive,
                ),
            )
            .unwrap(),
        ),
    )
    .unwrap();
    df.slice_rows_funded(2, 6, SliceMode::ReadOnly, &volas_core::MemoryBudget::tracked()).unwrap()
}

#[test]
fn derive_new_series_columns_checks_shape_and_preserves_source_dtypes() {
    let mut base = sliced_frame();
    base.set_column_funded("close", Column::f64(vec![31.0, 40.0, 50.0, 60.0]), &volas_core::MemoryBudget::tracked()).unwrap();

    let cast = base
        .derive_new_series_columns(vec![
            base.column("close").unwrap().astype(CastTarget::DType(DType::F32)).unwrap(),
            base.column("aux").unwrap().clone(),
        ])
        .unwrap();
    assert_eq!(base.names(), cast.names());
    assert_eq!(base.column("close").unwrap().dtype(), DType::F64);
    assert!(matches!(cast.column("close").unwrap().view(), volas_core::ColumnView::F32(values, _) if values.as_slice() == [31.0, 40.0, 50.0, 60.0]));
    assert_eq!(base.index().as_ref(), cast.index().as_ref());
    assert_eq!(cast.column("close").unwrap().dtype(), DType::F32);

    // Shape mismatches are rejected cleanly.
    assert!(matches!(
        base.derive_new_series_columns(vec![Column::f64(vec![1.0; 4])]),
        Err(VolasError::Shape(_))
    ));
    assert!(matches!(
        base.derive_new_series_columns(vec![Column::f64(vec![1.0; 2]), Column::i64(vec![1; 4])]),
        Err(VolasError::Shape(_))
    ));
}

#[test]
fn public_tabular_derivations_preserve_heights_and_reject_duplicate_projections() {
    let tail = sliced_frame();
    assert_eq!(tail.height(), 4);

    let budget = volas_core::MemoryBudget::tracked();
    assert!(matches!(
        tail.project_funded(&["close".into(), "close".into()], 0, 4, &budget),
        Err(VolasError::Value(_))
    ));
    assert_eq!(tail.project_funded(&["close".into()], 1, 3, &budget).unwrap().height(), 2);
    assert_eq!(tail.project_funded(&["close".into()], 0, tail.height(), &budget).unwrap().height(), 4);

    let dropped = tail.drop_columns(&["aux".into()]).unwrap();
    assert_eq!(dropped.names(), &["close".to_string()]);
    assert_eq!(dropped.height(), 4);

    let mut rename_map = HashMap::new();
    rename_map.insert("aux".into(), "k".into());

    for (derived, expected_height) in [
        (tail.rename_funded(&rename_map, &budget).unwrap(), 4),
        (tail.cast_columns_funded(
            &[(tail.require_column_pos("close").unwrap(), CastTarget::DType(DType::F32))],
            &budget,
        ).unwrap(), 4),
        (tail.set_index_funded("aux", &budget).unwrap(), 4),
        (tail.reset_index_funded(Some("t"), &budget).unwrap(), 4),
        (tail.tz_localize_funded(Some(Tz::Utc), &budget).unwrap(), 4),
        (tail.set_index_tz(Tz::Utc).unwrap(), 4),
        (tail.take_funded(&[0, 2], &budget).unwrap(), 2),
    ] {
        assert_eq!(derived.height(), expected_height);
    }
}
