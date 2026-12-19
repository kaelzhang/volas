//! Indicator state encoding, decoding, fork, and workspace cap materialization contracts.

use volas_compute::metadata::MaStage;
use volas_compute::resume::{CaptureRequest, IndicatorCodec, IndicatorInput, IndicatorKernel, IndicatorStep};
use volas_compute::IndicatorOptions;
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

    // Tiny cap refuses capture and leaves committed budget at zero.
    let (tiny_h, mut tiny) = volas_core::test_support::capped_budget(64);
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
        let mut tiny_scope = tiny.scope();
        let mut tiny_sink = tiny_scope.sink("tiny capture");
        assert!(matches!(plan.capture(&mut tiny_sink), Err(VolasError::Memory(_))));
        drop(tiny_sink);
    }
    assert_eq!(tiny_h.committed(), 0);

    // Ample cap succeeds, encodes, decodes, forks, and releases all debits on drop.
    let (budget_h, mut budget) = volas_core::test_support::capped_budget(1 << 20);
    {
        let mut scope = budget.scope();
        let mut sink = scope.sink("ample capture");
        let capture = codec
            .prepare_capture(CaptureRequest {
                input,
                rows: volas_core::PhysicalRow(0)..volas_core::PhysicalRow(64),
                marks: &marks,
                initial: None,
            })
            .unwrap()
            .capture(&mut sink)
            .unwrap();
        assert_eq!(capture.values.len(), 64);
        assert_eq!(capture.marks.len(), 3);
        assert_eq!(capture.end.next_row(), 64);

        let mut encoded = sink.vec(0).unwrap();
        codec.encode_state(&capture.end, &mut encoded, &mut sink).unwrap();
        let decoded = codec.decode_state(encoded.as_slice(), &mut sink).unwrap();
        assert_eq!(decoded.next_row(), 64);

        let mut forked = decoded.fork(&mut sink).unwrap();
        let extended = Column::f64((0..65).map(|i| 100.0 + i as f64).collect());
        let step = codec
            .step(&mut forked, IndicatorInput { columns: &[&extended], origin: volas_core::PhysicalRow(0) }, volas_core::PhysicalRow(64), &mut sink)
            .unwrap();
        assert_eq!(step, IndicatorStep::Value(Scalar::F64(162.0)));
        drop(sink);
        scope.commit();
    }
    assert_eq!(budget_h.committed(), 0);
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
    let (budget_h, mut budget) = volas_core::test_support::capped_budget(1 << 20);
    {
        let mut scope = budget.scope();
        let mut sink = scope.sink("decode validation");
        let cap = sma
            .prepare_capture(CaptureRequest {
                input: IndicatorInput { columns: &[&prices], origin: volas_core::PhysicalRow(0) },
                rows: volas_core::PhysicalRow(0)..volas_core::PhysicalRow(5),
                marks: &[],
                initial: None,
            })
            .unwrap()
            .capture(&mut sink)
            .unwrap();
        let mut bytes = sink.vec(0).unwrap();
        sma.encode_state(&cap.end, &mut bytes, &mut sink).unwrap();

        // Wrong codec binding must fail.
        assert!(matches!(ema.decode_state(bytes.as_slice(), &mut sink), Err(VolasError::Value(_))));
        // Truncated record must fail.
        assert!(matches!(sma.decode_state(&bytes.as_slice()[..bytes.len() - 1], &mut sink), Err(VolasError::Value(_))));
        // Trailing bytes must fail.
        let mut extended = bytes.as_slice().to_vec();
        extended.push(0);
        assert!(matches!(sma.decode_state(&extended, &mut sink), Err(VolasError::Value(_))));
        // Corrupted magic must fail.
        let mut bad_magic = bytes.as_slice().to_vec();
        bad_magic[0] ^= 0xff;
        assert!(matches!(sma.decode_state(&bad_magic, &mut sink), Err(VolasError::Value(_))));
        drop(sink);
        scope.commit();
    }
    assert_eq!(budget_h.committed(), 0);
}
