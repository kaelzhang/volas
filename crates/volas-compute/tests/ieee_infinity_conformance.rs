use volas_compute::indicators::{self, IchimokuLine, MikeLine, PivotLine};
use volas_compute::metadata::{
    BollLine, CumulativeVolume, DirectionalLine, FiniteComposition, GainLossCodec, HilbertLine,
    KdjLine, LinregLine, MaStage, Momentum, RecursivePpo, SmoothingCodec, VolatilityCodec,
};
use volas_compute::resume::{CaptureRequest, IndicatorCodec, IndicatorInput, IndicatorKernel, IndicatorStep, StepOutcome};
use volas_core::budget::MemoryBudget;
use volas_core::{Column, Reduction};
use volas_compute::IndicatorOptions;

/// Exhaustive compile-time witness: every `IndicatorKernel` variant must be
/// represented in `all_indicator_kernels()`.
fn kernel_variant_name(kernel: &IndicatorKernel) -> &'static str {
    match kernel {
        IndicatorKernel::Smoothing(_) => "Smoothing",
        IndicatorKernel::Volatility(_) => "Volatility",
        IndicatorKernel::MovingAverage(_) => "MovingAverage",
        IndicatorKernel::Bollinger { .. } => "Bollinger",
        IndicatorKernel::WindowReduction { .. } => "WindowReduction",
        IndicatorKernel::FiniteComposition(_) => "FiniteComposition",
        IndicatorKernel::RecursivePpo(_) => "RecursivePpo",
        IndicatorKernel::Mavp { .. } => "Mavp",
        IndicatorKernel::GainLoss(_) => "GainLoss",
        IndicatorKernel::Directional { .. } => "Directional",
        IndicatorKernel::Hilbert { .. } => "Hilbert",
        IndicatorKernel::CumulativeVolume(_) => "CumulativeVolume",
        IndicatorKernel::MovingAverageDifference { .. } => "MovingAverageDifference",
        IndicatorKernel::Rsv { .. } => "Rsv",
        IndicatorKernel::Stochastic { .. } => "Stochastic",
        IndicatorKernel::StochasticMomentum { .. } => "StochasticMomentum",
        IndicatorKernel::Tillson { .. } => "Tillson",
        IndicatorKernel::TrueRange => "TrueRange",
        IndicatorKernel::Macd { .. } => "Macd",
        IndicatorKernel::AveragePrice => "AveragePrice",
        IndicatorKernel::MedianPrice => "MedianPrice",
        IndicatorKernel::TypicalPrice => "TypicalPrice",
        IndicatorKernel::WeightedClosePrice => "WeightedClosePrice",
        IndicatorKernel::BalanceOfPower => "BalanceOfPower",
        IndicatorKernel::Kdj { .. } => "Kdj",
        IndicatorKernel::ConnorsRsi { .. } => "ConnorsRsi",
        IndicatorKernel::ExtremeIndex { .. } => "ExtremeIndex",
        IndicatorKernel::Correlation { .. } => "Correlation",
        IndicatorKernel::StandardDeviation { .. } => "StandardDeviation",
        IndicatorKernel::LaggedMomentum { .. } => "LaggedMomentum",
        IndicatorKernel::Sar { .. } => "Sar",
        IndicatorKernel::SarExt { .. } => "SarExt",
        IndicatorKernel::AccumulativeSwing { .. } => "AccumulativeSwing",
        IndicatorKernel::WilliamsR { .. } => "WilliamsR",
        IndicatorKernel::CenterOfGravity { .. } => "CenterOfGravity",
        IndicatorKernel::HistoricalVolatility { .. } => "HistoricalVolatility",
        IndicatorKernel::LinearRegression { .. } => "LinearRegression",
        IndicatorKernel::ElderForce { .. } => "ElderForce",
        IndicatorKernel::VolumeWeightedAverage { .. } => "VolumeWeightedAverage",
        IndicatorKernel::DetrendedPrice { .. } => "DetrendedPrice",
        IndicatorKernel::CommodityChannel { .. } => "CommodityChannel",
        IndicatorKernel::RelativeVigor { .. } => "RelativeVigor",
        IndicatorKernel::ChaikinMoneyFlow { .. } => "ChaikinMoneyFlow",
        IndicatorKernel::VolumeRatio { .. } => "VolumeRatio",
        IndicatorKernel::Coppock { .. } => "Coppock",
        IndicatorKernel::MoneyFlowIndex { .. } => "MoneyFlowIndex",
        IndicatorKernel::MassIndex { .. } => "MassIndex",
        IndicatorKernel::Kst => "Kst",
        IndicatorKernel::Tsi { .. } => "Tsi",
        IndicatorKernel::Trix { .. } => "Trix",
        IndicatorKernel::AccelerationBand { .. } => "AccelerationBand",
        IndicatorKernel::IntradayMomentum { .. } => "IntradayMomentum",
        IndicatorKernel::EaseOfMovement { .. } => "EaseOfMovement",
        IndicatorKernel::UltimateOscillator { .. } => "UltimateOscillator",
        IndicatorKernel::WilliamsVariableAccumulationDistribution { .. } => "WVAD",
        IndicatorKernel::Beta { .. } => "Beta",
        IndicatorKernel::Increase { .. } => "Increase",
        IndicatorKernel::TtmSqueeze { .. } => "TtmSqueeze",
    }
}

fn all_indicator_kernels() -> Vec<(IndicatorKernel, bool)> {
    // Second bool: true when the documented IEEE formula produces a non-NaN value
    // (specifically ±inf or finite) at the first row containing a single +inf.
    vec![
        (IndicatorKernel::Smoothing(SmoothingCodec::ema(3)), true),
        (IndicatorKernel::Volatility(VolatilityCodec::atr(3)), true),
        (IndicatorKernel::MovingAverage(MaStage::new(3, 0).unwrap()), true),
        (IndicatorKernel::MovingAverage(MaStage::new(3, 2).unwrap()), true),
        (IndicatorKernel::Bollinger { period: 3, times: 2.0, line: BollLine::Upper }, false),
        (IndicatorKernel::WindowReduction { period: 3, reduction: Reduction::Sum }, true),
        (IndicatorKernel::WindowReduction { period: 3, reduction: Reduction::Max }, true),
        (IndicatorKernel::FiniteComposition(FiniteComposition::hma(4).unwrap()), false),
        (IndicatorKernel::RecursivePpo(RecursivePpo::new(2, 3, 1).unwrap()), false),
        (IndicatorKernel::Mavp { min_period: 2, max_period: 3, matype: volas_compute::resume::MaKind::from_matype(0).unwrap() }, true),
        (IndicatorKernel::GainLoss(GainLossCodec::rsi(3)), false),
        (IndicatorKernel::GainLoss(GainLossCodec::cmo(1)), false),
        (IndicatorKernel::Directional { line: DirectionalLine::PlusMovement, period: 3 }, false),
        (IndicatorKernel::Hilbert { line: HilbertLine::TrendLine, second: false }, false),
        (IndicatorKernel::CumulativeVolume(CumulativeVolume::Obv), true),
        (IndicatorKernel::MovingAverageDifference {
            fast: MaStage::new(2, 0).unwrap(),
            slow: MaStage::new(3, 0).unwrap(),
            signal: None,
            histogram: false,
        }, false),
        (IndicatorKernel::Rsv { period: 3 }, false),
        (IndicatorKernel::Stochastic { period: 3, stages: [None, None], rsi_period: None }, false),
        (IndicatorKernel::StochasticMomentum { period: 3, smoothing: 2, signal: None }, false),
        (IndicatorKernel::Tillson { period: 3, vfactor: 0.7 }, false),
        (IndicatorKernel::TrueRange, true),
        (IndicatorKernel::Macd { fast: 2, slow: 3, signal: Some(2), histogram: false }, false),
        (IndicatorKernel::AveragePrice, true),
        (IndicatorKernel::MedianPrice, true),
        (IndicatorKernel::TypicalPrice, true),
        (IndicatorKernel::WeightedClosePrice, true),
        (IndicatorKernel::BalanceOfPower, false),
        (IndicatorKernel::Kdj { period_rsv: 3, period_k: 2, period_d: 2, init: 50.0, line: KdjLine::K }, false),
        (IndicatorKernel::ConnorsRsi { rsi_len: 2, streak_len: 2, rank_len: 3 }, false),
        (IndicatorKernel::ExtremeIndex { period: 3, maximum: true }, true),
        (IndicatorKernel::Correlation { period: 3 }, false),
        (IndicatorKernel::StandardDeviation { period: 3, multiplier: 1.0 }, false),
        (IndicatorKernel::LaggedMomentum { period: 2, metric: Momentum::Mom }, true),
        (IndicatorKernel::Sar { acceleration: 0.02, maximum: 0.2 }, false),
        (IndicatorKernel::SarExt {
            start_value: 0.0,
            offset_on_reverse: 0.0,
            long: [0.02, 0.02, 0.2],
            short: [0.02, 0.02, 0.2],
        }, false),
        (IndicatorKernel::AccumulativeSwing { limit: 1.0 }, false),
        (IndicatorKernel::WilliamsR { period: 3 }, false),
        (IndicatorKernel::CenterOfGravity { period: 3 }, false),
        (IndicatorKernel::HistoricalVolatility { period: 3, annualization: 1.0 }, false),
        (IndicatorKernel::LinearRegression { period: 3, line: LinregLine::Value }, false),
        (IndicatorKernel::ElderForce { period: 2 }, true),
        (IndicatorKernel::VolumeWeightedAverage { period: 3 }, false),
        (IndicatorKernel::DetrendedPrice { period: 3 }, false),
        (IndicatorKernel::CommodityChannel { period: 3 }, false),
        (IndicatorKernel::RelativeVigor { period: 3, signal: false }, false),
        (IndicatorKernel::ChaikinMoneyFlow { period: 3 }, false),
        (IndicatorKernel::VolumeRatio { period: 3 }, false),
        (IndicatorKernel::Coppock { period: 2, long: 3, short: 2 }, false),
        (IndicatorKernel::MoneyFlowIndex { period: 3 }, false),
        (IndicatorKernel::MassIndex { period: 3 }, false),
        (IndicatorKernel::Kst, false),
        (IndicatorKernel::Tsi { long: 3, short: 2 }, false),
        (IndicatorKernel::Trix { period: 2 }, false),
        (IndicatorKernel::AccelerationBand { period: 3, upper: true }, false),
        (IndicatorKernel::IntradayMomentum { period: 3 }, false),
        (IndicatorKernel::EaseOfMovement { period: 3 }, false),
        (IndicatorKernel::UltimateOscillator { periods: [2, 3, 4] }, false),
        (IndicatorKernel::WilliamsVariableAccumulationDistribution { period: 3 }, false),
        (IndicatorKernel::Beta { period: 3 }, false),
        (IndicatorKernel::Increase { repeat: 2, direction: 1 }, true),
        (IndicatorKernel::TtmSqueeze { period: 3, bb_mult: 2.0, kc_mult: 1.5, on: true }, false),
    ]
}

fn kernel_input_count(kernel: &IndicatorKernel) -> usize {
    match kernel {
        IndicatorKernel::Directional { line, .. } => if matches!(line, DirectionalLine::PlusMovement | DirectionalLine::MinusMovement) { 2 } else { 3 },
        IndicatorKernel::Volatility(_)
        | IndicatorKernel::Rsv { .. }
        | IndicatorKernel::Stochastic { rsi_period: None, .. }
        | IndicatorKernel::StochasticMomentum { .. }
        | IndicatorKernel::TrueRange
        | IndicatorKernel::TypicalPrice
        | IndicatorKernel::WeightedClosePrice
        | IndicatorKernel::Kdj { .. }
        | IndicatorKernel::WilliamsR { .. }
        | IndicatorKernel::CommodityChannel { .. }
        | IndicatorKernel::EaseOfMovement { .. }
        | IndicatorKernel::UltimateOscillator { .. }
        | IndicatorKernel::TtmSqueeze { .. } => 3,
        IndicatorKernel::CumulativeVolume(CumulativeVolume::Ad | CumulativeVolume::AdOsc { .. })
        | IndicatorKernel::AveragePrice
        | IndicatorKernel::BalanceOfPower
        | IndicatorKernel::AccumulativeSwing { .. }
        | IndicatorKernel::RelativeVigor { .. }
        | IndicatorKernel::ChaikinMoneyFlow { .. }
        | IndicatorKernel::MoneyFlowIndex { .. } => 4,
        IndicatorKernel::WilliamsVariableAccumulationDistribution { .. } => 5,
        IndicatorKernel::Mavp { .. }
        | IndicatorKernel::CumulativeVolume(CumulativeVolume::Obv)
        | IndicatorKernel::MedianPrice
        | IndicatorKernel::Correlation { .. }
        | IndicatorKernel::Sar { .. }
        | IndicatorKernel::SarExt { .. }
        | IndicatorKernel::ElderForce { .. }
        | IndicatorKernel::VolumeWeightedAverage { .. }
        | IndicatorKernel::VolumeRatio { .. }
        | IndicatorKernel::MassIndex { .. }
        | IndicatorKernel::AccelerationBand { .. }
        | IndicatorKernel::IntradayMomentum { .. }
        | IndicatorKernel::Beta { .. } => 2,
        _ => 1,
    }
}

fn build_inputs(kernel: &IndicatorKernel, len: usize, inf_rows: &[(usize, f64)]) -> Vec<Column> {
    let n_in = kernel_input_count(kernel);
    let is_mavp = matches!(kernel, IndicatorKernel::Mavp { .. });
    let mut cols = Vec::with_capacity(n_in);
    for slot in 0..n_in {
        let mut data = Vec::with_capacity(len);
        for i in 0..len {
            let v = if is_mavp && slot == 1 {
                2.0 + (i % 2) as f64
            } else {
                // Distinct positive values so high > low and variances are nonzero.
                10.0 + (i as f64) * 0.75 + ((i * 7 + slot * 3) % 5) as f64 * 0.25 + (slot as f64) * 2.0
            };
            data.push(v);
        }
        if slot == 0 {
            for &(row, inf_val) in inf_rows {
                if row < len {
                    data[row] = inf_val;
                }
            }
        }
        cols.push(Column::f64(data));
    }
    cols
}

fn assert_bits_equal(a: f64, b: f64, ctx: &str) {
    if a.is_nan() && b.is_nan() {
        return;
    }
    assert_eq!(a.to_bits(), b.to_bits(), "{ctx}: batch={a} (0x{:016x}) vs resume={b} (0x{:016x})", a.to_bits(), b.to_bits());
}

#[test]
fn every_indicator_kernel_matches_batch_and_resume_on_signed_infinities() {
    let kernels = all_indicator_kernels();
    // Ensure we cover all 55+ variants.
    assert!(kernels.len() >= 55);
    let options = IndicatorOptions::default();
    let scenarios: &[(&str, &[(usize, f64)])] = &[
        ("pos_inf", &[(12, f64::INFINITY)]),
        ("neg_inf", &[(12, f64::NEG_INFINITY)]),
        ("both_inf", &[(12, f64::INFINITY), (14, f64::NEG_INFINITY)]),
    ];

    for (kernel, preserves_single_pos_inf) in kernels {
        let name = kernel_variant_name(&kernel);
        let codec = IndicatorCodec::new(kernel.clone(), options).unwrap();
        let len = 48usize;
        let split = 10usize;

        for &(scen_name, inf_rows) in scenarios {
            let cols = build_inputs(&kernel, len, inf_rows);
            let refs: Vec<&Column> = cols.iter().collect();
            let mut budget = MemoryBudget::tracked();
            let batch = codec.column(&refs, volas_core::PhysicalRow(0), &mut budget).unwrap();

            let mut ws = budget.try_reserve(0, "ieee infinity conformance").unwrap();

            if matches!(kernel, IndicatorKernel::TtmSqueeze { .. }) {
                let cap = codec
                    .prepare_capture(CaptureRequest {
                        input: IndicatorInput { columns: &refs, origin: volas_core::PhysicalRow(0) },
                        rows: volas_core::PhysicalRow(0)..volas_core::PhysicalRow(len),
                        marks: &[volas_core::PhysicalRow(split)],
                        initial: None,
                    })
                    .unwrap()
                    .capture(&mut ws)
                    .unwrap();
                assert_eq!(cap.values.len(), batch.len());
                let mut st = cap.marks.as_slice()[0].1.fork(&mut ws).unwrap();
                assert_eq!(
                    codec.step(&mut st, IndicatorInput { columns: &refs, origin: volas_core::PhysicalRow(0) }, volas_core::PhysicalRow(split), &mut ws).unwrap(),
                    IndicatorStep::ReplayRequired
                );
                drop(st);
                drop(cap);
                drop(ws);
                continue;
            }

            let captured = codec.capture(&refs, 0, 0..split, &mut ws).unwrap();
            let mut words = vec![0.0; captured.word_len()];
            codec.write_words(&captured, &mut words).unwrap();
            let mut state = codec.restore(&words, &mut ws).unwrap();

            for i in split..len {
                let row_vals: Vec<Option<f64>> = cols.iter().map(|c| Some(c.get_f64(i))).collect();
                let StepOutcome::Value(got) =
                    codec.advance_row(&mut state, i, &row_vals, codec.clock(), &mut ws).unwrap()
                else {
                    panic!("{name}/{scen_name}: unexpected StepOutcome at row {i}");
                };
                assert_eq!(
                    batch.is_valid(i),
                    got.is_some(),
                    "{name}/{scen_name}: validity mismatch at row {i}"
                );
                if let Some(v) = got {
                    assert_bits_equal(batch.get_f64(i), v, &format!("{name}/{scen_name} row {i}"));
                }
            }
            drop(state);
            drop(captured);
            drop(ws);

            if scen_name == "pos_inf" && preserves_single_pos_inf && batch.is_valid(12) {
                let v = batch.get_f64(12);
                assert!(
                    !v.is_nan(),
                    "{name}/pos_inf: row 12 unexpectedly produced NaN instead of IEEE propagation"
                );
            }
        }
    }
}

#[test]
fn non_kernel_indicator_entries_propagate_signed_infinities() {
    let mut budget = MemoryBudget::tracked();
    let opts = IndicatorOptions::default();
    let pos = Column::f64(vec![1.0, 2.0, 3.0, f64::INFINITY, 5.0, 6.0]);
    let neg = Column::f64(vec![1.0, 2.0, 3.0, f64::NEG_INFINITY, 5.0, 6.0]);
    let fin = Column::f64(vec![1.0, 1.5, 2.0, 2.5, 3.0, 3.5]);

    assert_eq!(indicators::swma(&pos, 0, opts, &mut budget).unwrap().get_f64(3), f64::INFINITY);
    assert_eq!(indicators::swma(&neg, 0, opts, &mut budget).unwrap().get_f64(3), f64::NEG_INFINITY);
    assert_eq!(
        indicators::ichimoku(&pos, &fin, &fin, 2, 3, 4, IchimokuLine::Tenkan, 0, opts, &mut budget)
            .unwrap()
            .get_f64(3),
        f64::INFINITY
    );
    assert_eq!(
        indicators::mike(&pos, &fin, &fin, 2, MikeLine::StrongR, 0, opts, &mut budget)
            .unwrap()
            .get_f64(3),
        f64::INFINITY
    );
    assert!(matches!(
        indicators::ttm_squeeze_momentum(&pos, &fin, &fin, 1, 0, opts, &mut budget),
        Err(volas_core::VolasError::Value(message)) if message == "ttm squeeze momentum period must be >= 2"
    ));
    assert_eq!(
        indicators::cdp(&pos, &fin, &fin, volas_compute::indicators::CdpLine::Cdp, opts, &mut budget)
            .unwrap()
            .get_f64(4),
        f64::INFINITY
    );
    assert_eq!(
        indicators::pivot_points(&pos, &fin, &fin, PivotLine::Pp, opts, &mut budget)
            .unwrap()
            .get_f64(4),
        f64::INFINITY
    );
    assert_eq!(indicators::change(&pos, 2, opts, &mut budget).unwrap().get_f64(3), f64::INFINITY);
    assert_eq!(volas_compute::kernels::diff(&pos, opts, &mut budget).unwrap().get_f64(3), f64::INFINITY);
}

#[test]
fn malformed_ring_snapshots_and_carried_states_return_err_without_panicking() {
    let budget = MemoryBudget::tracked();
    let mut ws = budget.try_reserve(0, "malformed state").unwrap();

    // 1. Table of malformed carried state blobs passed to IndicatorCodec::restore.
    let codecs = [
        IndicatorCodec::new(IndicatorKernel::Smoothing(SmoothingCodec::ema(3)), IndicatorOptions::default()).unwrap(),
        IndicatorCodec::new(IndicatorKernel::GainLoss(GainLossCodec::rsi(1)), IndicatorOptions::default()).unwrap(),
        IndicatorCodec::new(IndicatorKernel::GainLoss(GainLossCodec::rsi(3)), IndicatorOptions::default()).unwrap(),
        IndicatorCodec::new(IndicatorKernel::LinearRegression { period: 3, line: LinregLine::Value }, IndicatorOptions::default()).unwrap(),
        IndicatorCodec::new(IndicatorKernel::Stochastic { period: 1, stages: [None, None], rsi_period: Some(2) }, IndicatorOptions::default()).unwrap(),
    ];
    let bad_blobs: &[&[f64]] = &[
        &[],
        &[0.0; 1],
        &[f64::NAN; 32],
        &[-0.0; 64],
        &[f64::INFINITY; 64],
        &[764_544.0, 0.0, 0.0, 0.0, 9999.0],
    ];
    for codec in &codecs {
        for &blob in bad_blobs {
            assert!(codec.restore(blob, &mut ws).is_err(), "restore must reject malformed blob of len {}", blob.len());
        }
        assert!(codec.decode_state(&[], &mut ws).is_err());
        assert!(codec.decode_state(b"VOLASIS1\x00\x00\x00\x00", &mut ws).is_err());
    }
    drop(ws);
}
