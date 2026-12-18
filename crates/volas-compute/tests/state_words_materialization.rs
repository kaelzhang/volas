//! Indicator state encoding, decoding, fork, and workspace cap materialization contracts.

use volas_compute::metadata::MaStage;
use volas_compute::resume::{CaptureRequest, IndicatorCodec, IndicatorInput, IndicatorKernel, IndicatorStep};
use volas_compute::IndicatorOptions;
use volas_core::{Column, MemoryBudget, Scalar, VolasError};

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
    let tiny = MemoryBudget::with_cap(Some(64));
    let tiny_ws = tiny.workspace("tiny capture");
    let marks = [volas_core::PhysicalRow(16), volas_core::PhysicalRow(32), volas_core::PhysicalRow(48)];
    let plan = codec
        .prepare_capture(CaptureRequest {
            input,
            rows: volas_core::PhysicalRow(0)..volas_core::PhysicalRow(64),
            marks: &marks,
            initial: None,
        })
        .unwrap();
    assert!(matches!(plan.capture(&tiny_ws), Err(VolasError::Memory(_))));
    assert_eq!(tiny.committed(), 0);

    // Ample cap succeeds, encodes, decodes, forks, and releases all debits on drop.
    let budget = MemoryBudget::with_cap(Some(1 << 20));
    {
        let ws = budget.workspace("ample capture");
        let capture = codec
            .prepare_capture(CaptureRequest {
                input,
                rows: volas_core::PhysicalRow(0)..volas_core::PhysicalRow(64),
                marks: &marks,
                initial: None,
            })
            .unwrap()
            .capture(&ws)
            .unwrap();
        assert_eq!(capture.values.len(), 64);
        assert_eq!(capture.marks.len(), 3);
        assert_eq!(capture.end.next_row(), 64);

        let mut encoded = ws.vec(0).unwrap();
        codec.encode_state(&capture.end, &mut encoded, &ws).unwrap();
        let decoded = codec.decode_state(encoded.as_slice(), &ws).unwrap();
        assert_eq!(decoded.next_row(), 64);

        let mut forked = decoded.fork(&ws).unwrap();
        let extended = Column::f64((0..65).map(|i| 100.0 + i as f64).collect());
        let step = codec
            .step(&mut forked, IndicatorInput { columns: &[&extended], origin: volas_core::PhysicalRow(0) }, volas_core::PhysicalRow(64), &ws)
            .unwrap();
        assert_eq!(step, IndicatorStep::Value(Scalar::F64(162.0)));
    }
    assert_eq!(budget.committed(), 0);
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
    let budget = MemoryBudget::with_cap(Some(1 << 20));
    {
        let ws = budget.workspace("decode validation");
        let cap = sma
            .prepare_capture(CaptureRequest {
                input: IndicatorInput { columns: &[&prices], origin: volas_core::PhysicalRow(0) },
                rows: volas_core::PhysicalRow(0)..volas_core::PhysicalRow(5),
                marks: &[],
                initial: None,
            })
            .unwrap()
            .capture(&ws)
            .unwrap();
        let mut bytes = ws.vec(0).unwrap();
        sma.encode_state(&cap.end, &mut bytes, &ws).unwrap();

        // Wrong codec binding must fail.
        assert!(matches!(ema.decode_state(bytes.as_slice(), &ws), Err(VolasError::Value(_))));
        // Truncated record must fail.
        assert!(matches!(sma.decode_state(&bytes.as_slice()[..bytes.len() - 1], &ws), Err(VolasError::Value(_))));
        // Trailing bytes must fail.
        let mut extended = bytes.as_slice().to_vec();
        extended.push(0);
        assert!(matches!(sma.decode_state(&extended, &ws), Err(VolasError::Value(_))));
        // Corrupted magic must fail.
        let mut bad_magic = bytes.as_slice().to_vec();
        bad_magic[0] ^= 0xff;
        assert!(matches!(sma.decode_state(&bad_magic, &ws), Err(VolasError::Value(_))));
    }
    assert_eq!(budget.committed(), 0);
}
