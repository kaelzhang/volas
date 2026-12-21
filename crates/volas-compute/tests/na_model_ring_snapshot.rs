//! NA vs NaN, negative-zero, and large-period extent preservation across capture, encode, decode, and step.

use volas_compute::metadata::MaStage;
use volas_compute::resume::{CaptureRequest, IndicatorCodec, IndicatorInput, IndicatorKernel, IndicatorStep};
use volas_compute::{Clock, IndicatorOptions};
use volas_core::budget::MemoryBudget;
use volas_core::{Column, DType, Scalar, Validity};

#[test]
fn position_clock_capture_and_step_preserve_na_nan_and_negative_zero() {
    let options = IndicatorOptions { window_clock: Clock::Positions, ..IndicatorOptions::default() };
    let codec = IndicatorCodec::new(
        IndicatorKernel::MovingAverage(MaStage::new(5, 0).unwrap()),
        options,
    )
    .unwrap();
    let nan = f64::from_bits(0x7ff8_0000_0000_0042);
    let prices6 = Column::f64_with(
        vec![-0.0, 99.0, nan, 2.0, 3.0, 3.0],
        Validity::from_valid_iter(6, [true, false, true, true, true, true]).unwrap(),
    )
    .unwrap();
    let budget = MemoryBudget::tracked();
    let mut ws = budget.try_reserve(0, "position clock snapshot").unwrap();

    let full = codec.column(&[&prices6], volas_core::PhysicalRow(0), &mut MemoryBudget::tracked()).unwrap();
    let prefix = codec
        .prepare_capture(CaptureRequest {
            input: IndicatorInput { columns: &[&prices6], origin: volas_core::PhysicalRow(0) },
            rows: volas_core::PhysicalRow(0)..volas_core::PhysicalRow(4),
            marks: &[],
            initial: None,
        })
        .unwrap()
        .capture(&mut ws)
        .unwrap();

    let mut encoded = Vec::new();
    codec.encode_state_funded(&prefix.end, &mut encoded, &mut ws).unwrap();
    let mut state = codec.decode_state(encoded.as_slice(), &mut ws).unwrap();
    let encoded_cap = encoded.capacity() as u64;
    drop(encoded);
    ws.shrink(encoded_cap);

    for row in 4..6 {
        let step = codec
            .step(&mut state, IndicatorInput { columns: &[&prices6], origin: volas_core::PhysicalRow(0) }, volas_core::PhysicalRow(row), &mut ws)
            .unwrap();
        let expected = if full.is_valid(row) {
            Scalar::F64(full.get_f64(row))
        } else {
            Scalar::NA(DType::F64)
        };
        match (step, expected) {
            (IndicatorStep::Value(Scalar::F64(a)), Scalar::F64(b)) => {
                assert!(a.is_nan() && b.is_nan() || a.to_bits() == b.to_bits(), "row {row}");
            }
            (IndicatorStep::Value(a), b) => assert_eq!(a, b, "row {row}"),
            (other, _) => panic!("unexpected step at row {row}: {other:?}"),
        }
    }
    drop(state);
    drop(prefix);
    drop(ws);
    assert_eq!(budget.report().reserved_bytes, 0);
}

#[test]
fn acceleration_bands_and_sma_keep_compact_state_for_large_periods_on_short_prefixes() {
    let period = 2_000_000_001;
    let budget = MemoryBudget::with_cap(1 << 20);
    let mut ws = budget.try_reserve(0, "large period short prefix").unwrap();
    let high = Column::f64((0..13).map(|i| 20.0 + i as f64).collect());
    let low = Column::f64((0..13).map(|i| 18.0 + i as f64).collect());
    for (kernel, inputs) in [
        (IndicatorKernel::MovingAverage(MaStage::new(period, 0).unwrap()), vec![&high]),
        (IndicatorKernel::AccelerationBand { period, upper: true }, vec![&high, &low]),
        (IndicatorKernel::AccelerationBand { period, upper: false }, vec![&high, &low]),
    ] {
        let codec = IndicatorCodec::new(kernel, IndicatorOptions::default()).unwrap();
        let cap = codec
            .prepare_capture(CaptureRequest {
                input: IndicatorInput { columns: &inputs, origin: volas_core::PhysicalRow(0) },
                rows: volas_core::PhysicalRow(0)..volas_core::PhysicalRow(10),
                marks: &[volas_core::PhysicalRow(5)],
                initial: None,
            })
            .unwrap()
            .capture(&mut ws)
            .unwrap();
        assert_eq!(cap.values.null_count(), 10);
        assert_eq!(cap.marks.len(), 1);
        let mut bytes = Vec::new();
        codec.encode_state_funded(&cap.end, &mut bytes, &mut ws).unwrap();
        let mut state = codec.decode_state(bytes.as_slice(), &mut ws).unwrap();
        let bytes_cap = bytes.capacity() as u64;
        drop(bytes);
        ws.shrink(bytes_cap);
        for row in 10..13 {
            let step = codec
                .step(&mut state, IndicatorInput { columns: &inputs, origin: volas_core::PhysicalRow(0) }, volas_core::PhysicalRow(row), &mut ws)
                .unwrap();
            assert_eq!(step, IndicatorStep::Value(Scalar::NA(DType::F64)));
        }
    }
    drop(ws);
    assert_eq!(budget.report().reserved_bytes, 0);
}
