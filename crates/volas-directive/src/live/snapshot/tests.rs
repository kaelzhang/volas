use volas_compute::IndicatorOptions;
use volas_core::{Column, DataFrame, MemoryBudget};

use crate::live::{ContinuationError, LiveFrame, ServiceError};
use crate::{bind_live_frame, parse};

#[test]
fn volasct1_roundtrip_and_corruption_rejection() {
    let df = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(vec![1.0, 2.0, 3.0, 4.0, 5.0])],
        None,
    )
    .unwrap();
    let mut live = LiveFrame::new(df).unwrap();
    let mut budget = MemoryBudget::tracked();
    let ast = bind_live_frame(&live, &parse("ema:3").unwrap()).unwrap();
    live.install_computed("ema:3", ast, IndicatorOptions::default(), &mut budget)
        .unwrap();

    let encoded = live.encode_continuation(&mut budget).unwrap();
    assert!(encoded.as_bytes().starts_with(b"VOLASCT1"));

    // Valid restore succeeds and continues identically.
    let restored = LiveFrame::restore(live.frame().clone(), encoded.as_bytes(), &mut budget).unwrap();
    assert_eq!(restored.height(), live.height());
    assert!(restored.is_computed("ema:3"));

    // Wrong magic -> Format error.
    let mut bad_magic = encoded.as_bytes().to_vec();
    bad_magic[0] = b'X';
    assert!(matches!(
        LiveFrame::restore(live.frame().clone(), &bad_magic, &mut budget),
        Err(ServiceError::Continuation(ContinuationError::Format))
    ));

    // Trailing bytes -> Malformed error.
    let mut trailing = encoded.as_bytes().to_vec();
    trailing.push(0);
    assert!(matches!(
        LiveFrame::restore(live.frame().clone(), &trailing, &mut budget),
        Err(ServiceError::Continuation(ContinuationError::Malformed))
    ));

    // Truncated payload -> Malformed error.
    let truncated = &encoded.as_bytes()[..encoded.as_bytes().len() - 3];
    assert!(matches!(
        LiveFrame::restore(live.frame().clone(), truncated, &mut budget),
        Err(ServiceError::Continuation(ContinuationError::Malformed))
    ));

    // Wrong frame schema -> Binding error.
    let wrong_df = DataFrame::new(
        vec!["other".into()],
        vec![Column::f64(vec![1.0, 2.0, 3.0, 4.0, 5.0])],
        None,
    )
    .unwrap();
    assert!(matches!(
        LiveFrame::restore(wrong_df, encoded.as_bytes(), &mut budget),
        Err(ServiceError::Continuation(ContinuationError::Binding { .. }))
    ));
}

#[test]
fn streaming_column_digest_matches_encode_record_for_all_dtypes_and_stays_within_tight_cap() {
    use volas_core::{Column, DataFrame, MemoryBudget, Validity};

    let cols = [
        Column::from_f64_buffer(
            vec![1.5, -0.0, f64::NAN, 0.0].into(),
            Validity::from_valid_iter(4, [true, true, true, false]).unwrap(),
        )
        .unwrap(),
        Column::from_f32_buffer(
            vec![1.25_f32, -0.0_f32, f32::NAN, 0.0_f32].into(),
            Validity::from_valid_iter(4, [true, true, true, false]).unwrap(),
        )
        .unwrap(),
        Column::from_i64_buffer(
            vec![-10, 0, (1_i64 << 53) + 1, 99].into(),
            Validity::from_valid_iter(4, [true, true, true, false]).unwrap(),
        )
        .unwrap(),
        Column::from_i32_buffer(
            vec![-5, 0, 42, 7].into(),
            Validity::from_valid_iter(4, [true, true, true, false]).unwrap(),
        )
        .unwrap(),
        Column::from_bool_buffer(
            vec![true, false, true, true].into(),
            Validity::from_valid_iter(4, [true, true, false, true]).unwrap(),
        )
        .unwrap(),
        Column::from_datetime_buffer(
            vec![0, 1_000_000_000, -1, 5].into(),
            Validity::from_valid_iter(4, [true, true, true, false]).unwrap(),
        )
        .unwrap(),
        Column::str(vec!["alpha".into(), "".into(), "utf8-π".into(), "x".into()]),
    ];

    let mut budget = MemoryBudget::tracked();
    let mut scope = budget.scope();
    {
        let mut sink = scope.sink("digest parity");
        for col in &cols {
            let mut buf = sink.vec::<u8>(0).unwrap();
            col.encode_record(&mut buf, &mut sink).unwrap();
            assert_eq!(
                super::column_digest(col),
                super::envelope_digest(buf.as_slice()),
                "streaming digest mismatch for {:?}",
                col.dtype()
            );
        }
    }
    scope.commit();

    // 8,000-row 1-column frame must encode under a 96 KiB cap without double-charging resident bytes.
    let values: Vec<f64> = (0..8_000).map(|i| i as f64).collect();
    let df = DataFrame::new(vec!["close".into()], vec![Column::f64(values)], None).unwrap();
    let live = LiveFrame::new(df).unwrap();
    let (tight_handle, mut tight) = volas_core::materialization::test_support::capped_budget(98_304);
    let encoded = live.encode_continuation(&mut tight).unwrap();
    assert!(encoded.as_bytes().len() < 1024);
    assert!(tight_handle.committed() < 2048);
}

#[test]
fn encode_continuation_preflights_shared_lead_columns_before_allocation() {
    let cell = "a".repeat(16_384);
    let nrows = 10;
    let shared_str = Column::str(
        (0..nrows - 1)
            .map(|_| cell.clone())
            .chain(std::iter::once(String::new()))
            .collect(),
    );
    let mut names = vec!["close".to_string()];
    let mut cols = vec![Column::f64((1..=nrows).map(|i| i as f64).collect())];
    for i in 0..8 {
        names.push(format!("str_{i}"));
        cols.push(shared_str.clone());
    }
    let df = DataFrame::new(names, cols, None).unwrap();
    let mut live = LiveFrame::new(df).unwrap();
    let mut setup = MemoryBudget::tracked();
    let ast = bind_live_frame(&live, &parse("ma:7").unwrap()).unwrap();
    live.install_computed("ma:7", ast, IndicatorOptions::default(), &mut setup)
        .unwrap();
    // ma:7 retains 6 lead rows (2 * 6 >= 10), so lead shares the 10-row columns zero-copy.
    let sub = live.slice_rows(nrows - 1, nrows, &mut setup).unwrap();
    // 8 shared columns * 6 lead rows * 16 KiB = ~768 KiB > 256 KiB cap, while 1 column alone fits.
    let (tight_handle, mut tight) = volas_core::materialization::test_support::capped_budget(256 * 1024);
    let err = sub
        .encode_continuation(&mut tight)
        .err()
        .expect("shared lead encoding should be refused before allocation");
    assert!(matches!(err, ServiceError::Core(volas_core::VolasError::Memory(_))), "{err:?}");
    assert_eq!(tight_handle.committed(), 0);
}

#[test]
fn decode_empty_lead_with_large_lead_rows_does_not_charge_phantom_f64_bytes() {
    let df = DataFrame::new(vec![], vec![], None).unwrap();
    let mut setup = MemoryBudget::tracked();
    let computed: volas_core::materialization::AdmittedHashSet<String> = setup.scope().sink("test computed").hash_set(0).unwrap();
    // Payload encodes count = 0 lead columns while lead_rows = 1_000_000.
    let payload = 0u64.to_le_bytes();
    let (handle, mut tight) = volas_core::materialization::test_support::capped_budget(1024);
    let lead = super::decode::decode_lead_columns(&df, &computed, 1_000_000, &payload, &mut tight)
        .expect("empty Lead holds no f64 buffers and must not fail under tight cap")
        .expect("lead_rows > 0 produces Some(Lead)");
    assert_eq!(lead.len(), 1_000_000);
    assert_eq!(handle.committed(), 0);
}
