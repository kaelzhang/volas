//! Purpose-built tests for the core `Derivation` owner (`Continue` vs `NewSeries`).

use std::collections::HashMap;
use std::sync::Arc;

use volas_core::{
    Column, DType, DataFrame, Derivation, History, Index, IndexKind, Reach, Replay, Tz, VolasError,
};

struct NoReplay;

impl Replay for NoReplay {
    fn boundary(
        &self,
        _: &DataFrame,
        _: &str,
        _: usize,
    ) -> volas_core::Result<Option<volas_core::Checkpoint>> {
        Ok(None)
    }

    fn continuation(
        &self,
        _: &DataFrame,
        _: &str,
        _: usize,
    ) -> volas_core::Result<Option<volas_core::CarriedStates>> {
        Ok(None)
    }
}

fn sliced_cached_frame() -> DataFrame {
    let mut df = DataFrame::new(
        vec!["close".into(), "aux".into(), "ma".into()],
        vec![
            Column::f64(vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0]),
            Column::i64(vec![1, 2, 3, 4, 5, 6]),
            Column::f64(vec![f64::NAN, 15.0, 25.0, 35.0, 45.0, 55.0]),
        ],
        Some(
            Index::new(
                None,
                IndexKind::Datetime(
                    vec![0, 3_600_000_000_000, 7_200_000_000_000, 10_800_000_000_000, 14_400_000_000_000, 18_000_000_000_000].into(),
                    Tz::Naive,
                ),
            )
            .unwrap(),
        ),
    )
    .unwrap();
    df.set_computed(
        "ma",
        Arc::new(()),
        Reach {
            lookback: 1,
            resume: 1,
            continuation: 1,
            history: History::Window,
        },
    )
    .unwrap();
    // Contiguous tail slice starting at row 2: origin = 2, carries cached "ma" and lead.
    df.rows(2, 6, &NoReplay).unwrap()
}

#[test]
fn derive_slice_and_columns_obey_continue_versus_new_series_coordinates() {
    let mut tail = sliced_cached_frame();
    assert_eq!((tail.origin(), tail.has_computed(), tail.is_stale_by_write()), (2, true, false));
    // Trigger stale_by_write on a plain write to verify Continue preserves it while NewSeries clears it.
    tail.set_column("close", Column::f64(vec![30.0, 40.0, 50.0, 60.0])).unwrap();
    assert!(tail.is_stale_by_write());

    // derive_slice: full-height shares buffers; Continue preserves origin and stale_by_write,
    // NewSeries resets both.
    let full_cont = tail.derive_slice(0, tail.height(), Derivation::Continue).unwrap();
    let full_new = tail.derive_slice(0, tail.height(), Derivation::NewSeries).unwrap();
    assert_eq!((full_cont.origin(), full_cont.has_computed(), full_cont.is_stale_by_write()), (2, false, true));
    assert_eq!((full_new.origin(), full_new.has_computed(), full_new.is_stale_by_write()), (0, false, false));

    let sub_cont = tail.derive_slice(1, 3, Derivation::Continue).unwrap();
    let sub_new = tail.derive_slice(1, 3, Derivation::NewSeries).unwrap();
    assert_eq!((sub_cont.origin(), sub_cont.height()), (3, 2));
    assert_eq!((sub_new.origin(), sub_new.height()), (0, 2));
    assert_eq!(tail.slice_data(1, 3).unwrap().origin(), 3);

    // derive_columns: Continue preserves origin and stale_by_write; NewSeries resets both.
    let names = vec!["close".to_string(), "aux".to_string()];
    let col_cont = tail.derive_columns(&names, 0, tail.height(), Derivation::Continue).unwrap();
    let col_new = tail.derive_columns(&names, 0, tail.height(), Derivation::NewSeries).unwrap();
    assert_eq!((col_cont.origin(), col_cont.is_stale_by_write()), (2, true));
    assert_eq!((col_new.origin(), col_new.is_stale_by_write()), (0, false));
    assert_eq!(tail.select(&names).unwrap().origin(), 2);
    assert_eq!(tail.project(&names, 1, 3).unwrap().origin(), 0);
    assert!(matches!(
        tail.derive_columns(&["close".into(), "close".into()], 0, 4, Derivation::NewSeries),
        Err(VolasError::Value(_))
    ));
}

#[test]
fn derive_data_handles_cached_and_plain_frames_under_both_modes() {
    let cached = sliced_cached_frame();
    let data_new = cached.derive_data(1, 4, Derivation::NewSeries).unwrap();
    assert_eq!(data_new.names(), &["close".to_string(), "aux".to_string()]);
    assert_eq!((data_new.origin(), data_new.height(), data_new.has_computed()), (0, 3, false));

    let data_cont = cached.derive_data(1, 4, Derivation::Continue).unwrap();
    assert_eq!(data_cont.names(), &["close".to_string(), "aux".to_string()]);
    assert_eq!((data_cont.origin(), data_cont.height(), data_cont.has_computed()), (3, 3, false));

    // Plain (no cached columns) takes the shared-schema fast path for both full and sub-range.
    let plain_sliced = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(vec![1.0, 2.0, 3.0, 4.0])],
        None,
    )
    .unwrap()
    .rows(2, 4, &NoReplay)
    .unwrap();
    assert!(!plain_sliced.has_computed());
    let plain_full_new = plain_sliced.derive_data(0, 2, Derivation::NewSeries).unwrap();
    assert_eq!((plain_full_new.origin(), plain_full_new.height()), (0, 2));
    let plain_sub_cont = plain_sliced.derive_data(1, 2, Derivation::Continue).unwrap();
    assert_eq!((plain_sub_cont.origin(), plain_sub_cont.height()), (3, 1));
}

#[test]
fn derive_new_series_columns_resets_coordinates_retires_schema_and_validates_shape() {
    let mut base = sliced_cached_frame().derive_data(0, 4, Derivation::Continue).unwrap();
    base.set_column("close", Column::f64(vec![30.0, 40.0, 50.0, 60.0])).unwrap();
    assert_eq!((base.origin(), base.is_stale_by_write()), (2, true));

    let cast = base
        .derive_new_series_columns(vec![
            base.column("close").unwrap().astype(volas_core::CastTarget::DType(DType::F32)).unwrap(),
            base.column("aux").unwrap().clone(),
        ])
        .unwrap();
    assert_eq!((cast.origin(), cast.is_stale_by_write(), cast.has_computed()), (0, false, false));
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
fn all_public_new_series_core_derivations_reset_origin_while_drop_columns_continues() {
    let tail = sliced_cached_frame();
    assert_eq!(tail.origin(), 2);

    let dropped = tail.drop_columns(&["aux".into()], |_, _| true).unwrap();
    assert_eq!((dropped.origin(), dropped.has_computed()), (2, true));

    let mut rename_map = HashMap::new();
    rename_map.insert("aux".into(), "k".into());
    let mut astype_map = HashMap::new();
    astype_map.insert("close".into(), DType::F32);

    for derived in [
        tail.rename(&rename_map).unwrap(),
        tail.astype(&astype_map).unwrap(),
        tail.set_index("aux").unwrap(),
        tail.reset_index(Some("t")).unwrap(),
        tail.tz_localize(Tz::Utc).unwrap(),
        tail.set_index_tz(Tz::Utc).unwrap(),
        tail.take_data(&[0, 2]).unwrap(),
        tail.take(&[0, 2]).unwrap(),
    ] {
        assert_eq!((derived.origin(), derived.has_computed(), derived.is_stale_by_write()), (0, false, false));
    }
}
