//! Public raw entries reject unpaired columns and mis-sized outputs before
//! they write to anything the caller owns.

use crate::raw::codec_test_support::workspace;
use crate::raw::indicators as ind;
use crate::{IndicatorCodec, IndicatorKernel, IndicatorOptions};
use volas_core::Column;

#[test]
fn a_percent_oscillator_rejects_unpaired_columns_without_writing() {
    assert!(ind::RecursivePpo::new(0, 2, 1).is_none());
    assert!(ind::RecursivePpo::new(1, 0, 1).is_none());
    let ppo = ind::RecursivePpo::new(1, 2, 1).unwrap();
    let got = ppo.pass(&[2.0, 6.0], 0, true, &workspace()).unwrap();
    assert!(got[0].is_nan());
    // EMA(1)[1]=6.0, EMA(2)[1]=4.0 -> (6 - 4) / 4 * 100 = 50 %.
    assert_eq!(got[1], 50.0);
}

#[test]
fn moving_average_capture_pass_holds_exactly_the_requested_boundaries() {
    let data: Vec<f64> = (1..=8).map(f64::from).collect();
    let col = Column::f64(data.clone());
    let ws = workspace();
    let stages = [(3, 0), (3, 1), (3, 2), (3, 3), (3, 6), (1, 0), (1, 1)]
        .map(|(period, matype)| (period, matype, ind::MaStage::new(period, matype).unwrap()));
    for (period, matype, stage) in stages {
        let codec = IndicatorCodec::new(IndicatorKernel::MovingAverage(stage), IndicatorOptions::default()).unwrap();
        let pass = codec.capture_pass(&[&col], 0, 0..data.len(), &[4], &ws).unwrap();
        assert!(pass.points.at(4).is_some(), "period {period}, matype {matype}");
        assert!(pass.points.at(5).is_none(), "period {period}, matype {matype}");
        assert!(pass.points.at(0).is_none(), "period {period}, matype {matype}");
        assert!(pass.points.at(9).is_none(), "period {period}, matype {matype}");
        assert!(codec.restore(pass.points.at(4).unwrap(), &ws).is_ok());
        assert!(codec.restore(&pass.before, &ws).is_ok());
        assert!(codec.restore(&pass.after, &ws).is_ok());
    }
}

