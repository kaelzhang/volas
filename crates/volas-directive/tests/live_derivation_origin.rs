//! Live-frame derivation coordinate tests (`Continue` vs `NewSeries`, `origin()`,
//! `has_computed()`, and `is_stale_by_write()`).

use std::collections::HashMap;

use volas_core::{
    CastTarget, Column, DType, DataFrame, Index, IndexKind, SliceMode, Tz, VolasError,
};
use volas_directive::live::{History, LiveFrame, Reach};
use volas_directive::parse;

fn sliced_cached_frame() -> LiveFrame {
    let df = DataFrame::new(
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
    let mut live = LiveFrame::new(df).unwrap();
    role_fixtures::publish_fixture(&mut live,
        "ma",
        (*parse("close").unwrap()).clone(),
        Reach {
            lookback: 1,
            resume: 1,
            continuation: 1,
            history: History::Window,
        })
    .unwrap();
    // Contiguous tail slice starting at row 2: origin = 2, carries cached "ma" and lead.
    live.slice_rows(2, 6, &mut volas_core::MemoryBudget::host_default()).unwrap()
}

#[test]
fn derive_slice_and_columns_obey_continue_versus_new_series_coordinates() {
    let mut tail = sliced_cached_frame();
    assert_eq!(
        (tail.origin(), tail.has_computed(), tail.is_stale_by_write()),
        (2, true, false)
    );
    // Trigger stale_by_write on a plain write to verify Continue preserves it while NewSeries clears it.
    tail.assign_column_with_tf("close", Column::f64(vec![31.0, 40.0, 50.0, 60.0]), None, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    assert!(tail.is_stale_by_write());

    // Continue slice preserves origin, computed state, and stale_by_write; NewSeries resets all.
    let full_cont = tail.slice_rows(0, tail.height(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    let full_new = LiveFrame::new(
        tail.frame()
            .slice_rows_in_budget(0, tail.height(), SliceMode::ReadOnly, &mut volas_core::MemoryBudget::host_default())
            .unwrap(),
    )
    .unwrap();
    assert_eq!(
        (
            full_cont.origin(),
            full_cont.has_computed(),
            full_cont.is_stale_by_write()
        ),
        (2, true, true)
    );
    assert_eq!(
        (
            full_new.origin(),
            full_new.has_computed(),
            full_new.is_stale_by_write()
        ),
        (0, false, false)
    );

    let sub_cont = tail.slice_rows(1, 3, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let sub_new = LiveFrame::new(tail.data_slice_in_budget(1, 3, &mut volas_core::MemoryBudget::host_default()).unwrap()).unwrap();
    assert_eq!((sub_cont.origin(), sub_cont.height()), (3, 2));
    assert_eq!((sub_new.origin(), sub_new.height()), (0, 2));

    // Column projection returns a fresh NewSeries tabular DataFrame.
    let names = vec!["close".to_string(), "aux".to_string()];
    let projected = LiveFrame::new(tail.project(&names, 1, 3, &mut volas_core::MemoryBudget::host_default()).unwrap()).unwrap();
    assert_eq!(
        (
            projected.origin(),
            projected.height(),
            projected.is_stale_by_write()
        ),
        (0, 2, false)
    );
    assert!(matches!(
        tail.project(&["close".into(), "close".into()], 0, 4, &mut volas_core::MemoryBudget::host_default()),
        Err(VolasError::Value(_))
    ));
}

#[test]
fn derive_data_handles_cached_and_plain_frames_under_both_modes() {
    let cached = sliced_cached_frame();
    let data_new = LiveFrame::new(cached.data_slice_in_budget(1, 4, &mut volas_core::MemoryBudget::host_default()).unwrap()).unwrap();
    assert_eq!(
        data_new.frame().names(),
        &["close".to_string(), "aux".to_string()]
    );
    assert_eq!(
        (
            data_new.origin(),
            data_new.height(),
            data_new.has_computed()
        ),
        (0, 3, false)
    );

    let data_cont = cached.slice_rows(1, 4, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(
        (
            data_cont.origin(),
            data_cont.height(),
            data_cont.has_computed()
        ),
        (3, 3, true)
    );
    assert_eq!(
        data_cont.data_frame_in(&mut volas_core::MemoryBudget::host_default()).unwrap().names(),
        &["close".to_string(), "aux".to_string()]
    );

    // Plain (no cached columns) takes the shared-schema fast path for both full and sub-range.
    let plain_sliced = LiveFrame::new(
        DataFrame::new(
            vec!["close".into()],
            vec![Column::f64(vec![1.0, 2.0, 3.0, 4.0])],
            None,
        )
        .unwrap(),
    )
    .unwrap()
    .slice_rows(2, 4, &mut volas_core::MemoryBudget::host_default())
    .unwrap();
    assert!(!plain_sliced.has_computed());
    let plain_full_new = LiveFrame::new(plain_sliced.data_slice_in_budget(0, 2, &mut volas_core::MemoryBudget::host_default()).unwrap()).unwrap();
    assert_eq!((plain_full_new.origin(), plain_full_new.height()), (0, 2));
    let plain_sub_cont = plain_sliced.slice_rows(1, 2, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!((plain_sub_cont.origin(), plain_sub_cont.height()), (3, 1));
}

#[test]
fn derive_new_series_columns_resets_coordinates_retires_schema_and_validates_shape() {
    let mut base = sliced_cached_frame();
    base.assign_column_with_tf("close", Column::f64(vec![31.0, 40.0, 50.0, 60.0]), None, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    assert_eq!((base.origin(), base.is_stale_by_write()), (2, true));

    let data = base.data_frame_in(&mut volas_core::MemoryBudget::host_default()).unwrap().into_owned();
    let cast = LiveFrame::new(
        data.derive_new_series_columns(vec![
            data.column("close")
                .unwrap()
                .astype(CastTarget::DType(DType::F32))
                .unwrap(),
            data.column("aux").unwrap().clone(),
        ])
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        (cast.origin(), cast.is_stale_by_write(), cast.has_computed()),
        (0, false, false)
    );
    assert!(data.names_owner().identity() != cast.frame().names_owner().identity());
    assert_eq!(cast.frame().column("close").unwrap().dtype(), DType::F32);

    // Shape mismatches are rejected cleanly.
    assert!(matches!(
        data.derive_new_series_columns(vec![Column::f64(vec![1.0; 4])]),
        Err(VolasError::Shape(_))
    ));
    assert!(matches!(
        data.derive_new_series_columns(vec![Column::f64(vec![1.0; 2]), Column::i64(vec![1; 4])]),
        Err(VolasError::Shape(_))
    ));
}

#[test]
fn all_public_new_series_core_derivations_reset_origin_while_drop_columns_continues() {
    let tail = sliced_cached_frame();
    assert_eq!(tail.origin(), 2);

    let dropped = tail.drop_columns(&["aux"], &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!((dropped.origin(), dropped.has_computed()), (2, true));

    let mut rename_map = HashMap::new();
    rename_map.insert("aux".into(), "k".into());

    for derived_df in [
        tail.frame().rename_in_budget(&rename_map, &mut volas_core::MemoryBudget::host_default()).unwrap(),
        tail.frame().cast_columns(
            &[(tail.frame().require_column_pos("close").unwrap(), volas_core::CastTarget::DType(DType::F32))],
            &mut volas_core::MemoryBudget::host_default(),
        ).unwrap(),
        tail.frame().set_index_in_budget("aux", &mut volas_core::MemoryBudget::host_default()).unwrap(),
        tail.frame().reset_index_in_budget(Some("t"), &mut volas_core::MemoryBudget::host_default()).unwrap(),
        tail.frame().tz_localize(Some(Tz::Utc), &mut volas_core::MemoryBudget::host_default()).unwrap(),
        tail.frame().set_index_tz(Tz::Utc).unwrap(),
        tail.take_data_in_budget(&[0, 2], &mut volas_core::MemoryBudget::host_default()).unwrap(),
        tail.frame().take_in_budget(&[0, 2], &mut volas_core::MemoryBudget::host_default()).unwrap(),
    ] {
        let derived = LiveFrame::new(derived_df).unwrap();
        assert_eq!(
            (
                derived.origin(),
                derived.has_computed(),
                derived.is_stale_by_write()
            ),
            (0, false, false)
        );
    }
}

#[path = "support/checkpoints.rs"]
mod role_fixtures;
