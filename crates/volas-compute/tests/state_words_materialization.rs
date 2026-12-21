//! Indicator state encoding, decoding, fork, and workspace cap materialization contracts.

use volas_compute::metadata::MaStage;
use volas_compute::resume::{CaptureRequest, IndicatorCodec, IndicatorInput, IndicatorKernel, IndicatorStep};
use volas_compute::IndicatorOptions;
use volas_core::test_support::{
    ar7_capped_budget, ar7_capped_budget_with_quantum, assert_ar7_cap_bounded, assert_ar7_reclaimed,
};
use volas_core::{Column, Scalar, VolasError};

#[test]
fn indicator_capture_and_encode_respect_budget_cap_and_roll_back_on_refusal() {
    let codec = IndicatorCodec::new(
        IndicatorKernel::MovingAverage(MaStage::new(5, 0).unwrap()),
        IndicatorOptions::default(),
    )
    .unwrap();
    let prices = Column::f64((0..64).map(|i| 100.0 + i as f64).collect());
    let input = IndicatorInput { columns: &[&prices], origin: volas_core::PhysicalRow(0) };

    // Tiny cap refuses capture and leaves reserved budget at zero.
    let tiny = ar7_capped_budget_with_quantum(64, 1);
    let marks = [volas_core::PhysicalRow(16), volas_core::PhysicalRow(32), volas_core::PhysicalRow(48)];
    let plan = codec
        .prepare_capture(CaptureRequest {
            input,
            rows: volas_core::PhysicalRow(0)..volas_core::PhysicalRow(64),
            marks: &marks,
            initial: None,
        })
        .unwrap();
    {
        let mut tiny_res = tiny.try_reserve(0, "tiny capture").unwrap();
        assert!(matches!(plan.capture(&mut tiny_res), Err(VolasError::Memory(_))));
    }
    assert_eq!(tiny.report().reserved_bytes, 0);
    assert_ar7_cap_bounded(&tiny);
    assert!(tiny.report().refusal_count >= 1);

    // Ample cap succeeds, encodes, decodes, forks, and releases all debits on drop.
    let budget = ar7_capped_budget(1 << 20);
    {
        let mut res = budget.try_reserve(0, "ample capture").unwrap();
        let capture = codec
            .prepare_capture(CaptureRequest {
                input,
                rows: volas_core::PhysicalRow(0)..volas_core::PhysicalRow(64),
                marks: &marks,
                initial: None,
            })
            .unwrap()
            .capture(&mut res)
            .unwrap();
        assert_eq!(capture.values.len(), 64);
        assert_eq!(capture.marks.len(), 3);
        assert_eq!(capture.end.next_row(), 64);

        let mut encoded = Vec::new();
        codec.encode_state_funded(&capture.end, &mut encoded, &mut res).unwrap();
        let decoded = codec.decode_state(encoded.as_slice(), &mut res).unwrap();
        assert_eq!(decoded.next_row(), 64);

        let mut forked = decoded.fork(&mut res).unwrap();
        let extended = Column::f64((0..65).map(|i| 100.0 + i as f64).collect());
        let step = codec
            .step(&mut forked, IndicatorInput { columns: &[&extended], origin: volas_core::PhysicalRow(0) }, volas_core::PhysicalRow(64), &mut res)
            .unwrap();
        assert_eq!(step, IndicatorStep::Value(Scalar::F64(162.0)));
        let cap = encoded.capacity() as u64;
        drop(encoded);
        res.shrink(cap);
    }
    assert_ar7_reclaimed(&budget, 1);
    assert_ar7_cap_bounded(&budget);
}

#[test]
fn decode_state_rejects_corrupted_or_mismatched_records_without_leaking_debit() {
    let sma = IndicatorCodec::new(
        IndicatorKernel::MovingAverage(MaStage::new(4, 0).unwrap()),
        IndicatorOptions::default(),
    )
    .unwrap();
    let ema = IndicatorCodec::new(
        IndicatorKernel::MovingAverage(MaStage::new(4, 1).unwrap()),
        IndicatorOptions::default(),
    )
    .unwrap();
    let prices = Column::f64(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    let budget = ar7_capped_budget(1 << 20);
    {
        let mut res = budget.try_reserve(0, "decode validation").unwrap();
        let cap = sma
            .prepare_capture(CaptureRequest {
                input: IndicatorInput { columns: &[&prices], origin: volas_core::PhysicalRow(0) },
                rows: volas_core::PhysicalRow(0)..volas_core::PhysicalRow(5),
                marks: &[],
                initial: None,
            })
            .unwrap()
            .capture(&mut res)
            .unwrap();
        let mut bytes = Vec::new();
        sma.encode_state_funded(&cap.end, &mut bytes, &mut res).unwrap();

        // Wrong codec binding must fail.
        assert!(matches!(ema.decode_state(bytes.as_slice(), &mut res), Err(VolasError::Value(_))));
        // Truncated record must fail.
        assert!(matches!(sma.decode_state(&bytes.as_slice()[..bytes.len() - 1], &mut res), Err(VolasError::Value(_))));
        // Trailing bytes must fail.
        let mut extended = bytes.as_slice().to_vec();
        extended.push(0);
        assert!(matches!(sma.decode_state(&extended, &mut res), Err(VolasError::Value(_))));
        // Corrupted magic must fail.
        let mut bad_magic = bytes.as_slice().to_vec();
        bad_magic[0] ^= 0xff;
        assert!(matches!(sma.decode_state(&bad_magic, &mut res), Err(VolasError::Value(_))));
        let cap_bytes = bytes.capacity() as u64;
        drop(bytes);
        res.shrink(cap_bytes);
    }
    assert_ar7_reclaimed(&budget, 1);
    assert_ar7_cap_bounded(&budget);
}
