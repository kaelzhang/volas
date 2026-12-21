//! Capture, encode/decode, and step parity against batch across NA, NaN, and both clocks.

use volas_compute::metadata::{MaStage, SmoothingCodec};
use volas_compute::resume::{CaptureRequest, IndicatorCodec, IndicatorInput, IndicatorKernel, IndicatorStep};
use volas_compute::{Clock, IndicatorOptions};
use volas_core::budget::MemoryBudget;
use volas_core::{Column, DType, NanPolicy, Scalar, Validity};

fn assert_same_scalar(got: Scalar, expected: Scalar, label: &str) {
    match (got, expected) {
        (Scalar::F64(a), Scalar::F64(b)) => {
            assert!(a.is_nan() && b.is_nan() || a.to_bits() == b.to_bits(), "{label}: {a} vs {b}");
        }
        (a, b) => assert_eq!(a, b, "{label}"),
    }
}

#[test]
fn encode_decode_and_step_match_batch_across_gaps_nans_and_clocks() {
    let prices = Column::f64_with(
        vec![10.0, 0.0, 12.0, f64::NAN, 14.0, 15.0, 0.0, 18.0, 19.0, 21.0],
        Validity::from_valid_iter(10, [true, false, true, true, true, true, false, true, true, true]).unwrap(),
    )
    .unwrap();
    let budget = MemoryBudget::tracked();
    let mut ws = budget.try_reserve(0, "resume parity").unwrap();
    let kernels = [
        ("ema3", IndicatorKernel::Smoothing(SmoothingCodec::ema(3))),
        ("sma3", IndicatorKernel::MovingAverage(MaStage::new(3, 0).unwrap())),
        ("wma3", IndicatorKernel::MovingAverage(MaStage::new(3, 2).unwrap())),
    ];
    for (name, kernel) in kernels {
        for clock in [Clock::Observations, Clock::Positions] {
            for policy in [NanPolicy::Propagate, NanPolicy::Omit] {
                let options = IndicatorOptions {
                    nan_policy: policy,
                    window_clock: clock,
                    recursive_clock: clock,
                };
                let codec = IndicatorCodec::new(kernel.clone(), options).unwrap();
                let batch = codec.column(&[&prices], volas_core::PhysicalRow(0), &mut MemoryBudget::tracked()).unwrap();
                for cut in [0, 3, 5, 7] {
                    let cap = codec
                        .prepare_capture(CaptureRequest {
                            input: IndicatorInput { columns: &[&prices], origin: volas_core::PhysicalRow(0) },
                            rows: volas_core::PhysicalRow(0)..volas_core::PhysicalRow(cut),
                            marks: &[],
                            initial: None,
                        })
                        .unwrap()
                        .capture(&mut ws)
                        .unwrap();
                    let mut encoded = Vec::new();
                    codec.encode_state_funded(&cap.end, &mut encoded, &mut ws).unwrap();
                    let mut state = codec.decode_state(encoded.as_slice(), &mut ws).unwrap();
                    let encoded_cap = encoded.capacity() as u64;
                    drop(encoded);
                    ws.shrink(encoded_cap);
                    for row in cut..prices.len() {
                        let IndicatorStep::Value(got) = codec
                            .step(&mut state, IndicatorInput { columns: &[&prices], origin: volas_core::PhysicalRow(0) }, volas_core::PhysicalRow(row), &mut ws)
                            .unwrap()
                        else {
                            panic!("unexpected ReplayRequired for {name} at row {row}");
                        };
                        let expected = if batch.is_valid(row) {
                            Scalar::F64(batch.get_f64(row))
                        } else {
                            Scalar::NA(DType::F64)
                        };
                        assert_same_scalar(got, expected, &format!("{name} {clock:?} {policy:?} cut={cut} row={row}"));
                    }
                }
            }
        }
    }
    drop(ws);
    assert_eq!(budget.report().reserved_bytes, 0);
}
