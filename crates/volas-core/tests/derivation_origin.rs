//! Pure `DataFrame` derivation tests (`derive_new_series_columns` and tabular derivations).

use std::collections::HashMap;
use std::sync::Arc;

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
    df.slice_rows(2, 6, SliceMode::ReadOnly).unwrap()
}

#[test]
fn derive_new_series_columns_retires_schema_and_validates_shape() {
    let mut base = sliced_frame();
    base.set_column("close", Column::f64(vec![31.0, 40.0, 50.0, 60.0])).unwrap();

    let cast = base
        .derive_new_series_columns(vec![
            base.column("close").unwrap().astype(CastTarget::DType(DType::F32)).unwrap(),
            base.column("aux").unwrap().clone(),
        ])
        .unwrap();
    assert!(!Arc::ptr_eq(base.names_arc(), cast.names_arc()));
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

    assert!(matches!(
        tail.project(&["close".into(), "close".into()], 0, 4),
        Err(VolasError::Value(_))
    ));
    assert_eq!(tail.project(&["close".into()], 1, 3).unwrap().height(), 2);
    assert_eq!(tail.select(&["close".into()]).unwrap().height(), 4);

    let dropped = tail.drop_columns(&["aux".into()]).unwrap();
    assert_eq!(dropped.names(), &["close".to_string()]);
    assert_eq!(dropped.height(), 4);

    let mut rename_map = HashMap::new();
    rename_map.insert("aux".into(), "k".into());
    let mut astype_map = HashMap::new();
    astype_map.insert("close".into(), DType::F32);

    for (derived, expected_height) in [
        (tail.rename(&rename_map).unwrap(), 4),
        (tail.astype(&astype_map).unwrap(), 4),
        (tail.set_index("aux").unwrap(), 4),
        (tail.reset_index(Some("t")).unwrap(), 4),
        (tail.tz_localize(Some(Tz::Utc), &mut volas_core::MemoryBudget::host_default()).unwrap(), 4),
        (tail.set_index_tz(Tz::Utc).unwrap(), 4),
        (tail.take(&[0, 2]).unwrap(), 2),
    ] {
        assert_eq!(derived.height(), expected_height);
    }
}
