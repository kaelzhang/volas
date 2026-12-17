//! Bound smoothing records through the indicator codec.

use volas_compute::metadata::{MaStage, SmoothingCodec};
use volas_compute::resume::{IndicatorCodec, IndicatorKernel};
use volas_compute::{Clock, IndicatorOptions};
use volas_core::{Column, MemoryBudget, VolasError};

#[test]
fn smoothing_records_require_the_right_configuration_and_full_payload() {
    let mut budget = MemoryBudget::host_default();
    let scope = budget.scope();
    let workspace = scope.workspace("smoothing record");
    let options = IndicatorOptions::default();
    let input = Column::f64(vec![100.0, 101.0, 102.0]);
    for kernel in [
        IndicatorKernel::Smoothing(SmoothingCodec::ema(5)),
        IndicatorKernel::MovingAverage(MaStage::new(5, 1).unwrap()),
    ] {
        let codec = IndicatorCodec::new(kernel.clone(), options).unwrap();
        let state = codec.capture(&[&input], 70, 0..3, &workspace).unwrap();
        let mut record = workspace.vec::<u8>(0).unwrap();
        codec.encode_state(&state, &mut record, &workspace).unwrap();

        let bytes = record.as_slice();
        let restored = codec.decode_state(bytes, &workspace).unwrap();
        assert_eq!(restored.next_row(), 73);
        assert_eq!(restored.fork(&workspace).unwrap().next_row(), 73);

        let changed_clock = match options.recursive_clock {
            Clock::Positions => Clock::Observations,
            Clock::Observations => Clock::Positions,
        };
        let wrong_codec = IndicatorCodec::new(kernel, IndicatorOptions {
            recursive_clock: changed_clock, ..options
        }).unwrap();
        let mut extended = bytes.to_vec();
        extended.push(0);
        assert!(matches!(wrong_codec.decode_state(bytes, &workspace), Err(VolasError::Value(_))));
        assert!(matches!(codec.decode_state(&bytes[..bytes.len() - 1], &workspace), Err(VolasError::Value(_))));
        assert!(matches!(codec.decode_state(&extended, &workspace), Err(VolasError::Value(_))));
    }
}
