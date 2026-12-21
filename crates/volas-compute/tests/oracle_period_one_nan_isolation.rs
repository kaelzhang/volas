use volas_compute::{kernels, Clock, IndicatorOptions};
use volas_compute::metadata::{
    BollLine, DirectionalLine, FiniteComposition, GainLossCodec, KdjLine, MaStage,
    SmoothingCodec, VolatilityCodec,
};
use volas_compute::resume::{IndicatorCodec, IndicatorKernel as K, StepOutcome};
use volas_core::budget::MemoryBudget;
use volas_core::{Column, Reduction};

fn assert_row_eq(name: &str, mode: &str, row: usize, got: Option<f64>, want: Option<f64>) {
    match (got, want) {
        (None, None) => {}
        (Some(g), Some(w)) => {
            let ok = (g.is_nan() && w.is_nan())
                || (g.is_finite() && w.is_finite() && (g - w).abs() <= 1e-11 * w.abs().max(1.0));
            assert!(ok, "{name} [{mode}] row {row}: got {g:?}, want {w:?}");
        }
        _ => panic!("{name} [{mode}] row {row}: got {got:?}, want {want:?}"),
    }
}

#[test]
fn period_one_nan_affects_only_own_step_all_kernels() {
    let base_c = vec![10.0, 12.0, 11.0, 14.0, 13.0, 16.0, 15.0, 18.0];
    let base_h = vec![12.0, 14.0, 13.0, 16.0, 15.0, 18.0, 17.0, 20.0];
    let base_l = vec![8.0, 10.0, 9.0, 12.0, 11.0, 14.0, 13.0, 16.0];
    let base_v = vec![100.0, 200.0, 150.0, 300.0, 250.0, 400.0, 350.0, 500.0];
    let n = base_c.len();
    let ws_budget = MemoryBudget::with_cap(8 << 20);
    let mut sink = ws_budget.try_reserve(0, "nan isolation workspace").unwrap();
    let opt = IndicatorOptions::default();

    // Each entry: (name, kernel, input_selector, span_of_bad_step)
    // span_of_bad_step = 1 means only row `pos` is affected; 2 means `pos` and `pos + 1`.
    let table: Vec<(&str, K, usize, usize)> = vec![
        ("sma(1)", K::MovingAverage(MaStage::new(1, 0).unwrap()), 1, 1),
        ("ema(1)", K::Smoothing(SmoothingCodec::ema(1)), 1, 1),
        ("smma(1)", K::Smoothing(SmoothingCodec::wilder(1)), 1, 1),
        ("wma(1)", K::MovingAverage(MaStage::new(1, 2).unwrap()), 1, 1),
        ("dema(1)", K::MovingAverage(MaStage::new(1, 3).unwrap()), 1, 1),
        ("tema(1)", K::MovingAverage(MaStage::new(1, 4).unwrap()), 1, 1),
        ("trima(1)", K::MovingAverage(MaStage::new(1, 5).unwrap()), 1, 1),
        ("t3(1)", K::Tillson { period: 1, vfactor: 0.7 }, 1, 1),
        ("hma(1)", K::FiniteComposition(FiniteComposition::hma(1).unwrap()), 1, 1),
        ("bbi(1,1,1,1)", K::FiniteComposition(FiniteComposition::bbi([1, 1, 1, 1]).unwrap()), 1, 1),
        ("vwma(1)", K::VolumeWeightedAverage { period: 1 }, 2, 1),
        ("sum(1)", K::WindowReduction { period: 1, reduction: Reduction::Sum }, 1, 1),
        ("min(1)", K::WindowReduction { period: 1, reduction: Reduction::Min }, 1, 1),
        ("max(1)", K::WindowReduction { period: 1, reduction: Reduction::Max }, 1, 1),
        ("boll_upper(1)", K::Bollinger { period: 1, times: 2.0, line: BollLine::Upper }, 1, 1),
        ("apo_ema(1,1)", K::MovingAverageDifference { fast: MaStage::new(1, 1).unwrap(), slow: MaStage::new(1, 1).unwrap(), signal: None, histogram: false }, 1, 1),
        ("macd(1,1,1)", K::Macd { fast: 1, slow: 1, signal: Some(1), histogram: true }, 1, 1),
        ("kdj_k(1,1)", K::Kdj { period_rsv: 1, period_k: 1, period_d: 1, init: 50.0, line: KdjLine::K }, 3, 1),
        ("kdj_d(1,1,1)", K::Kdj { period_rsv: 1, period_k: 1, period_d: 1, init: 50.0, line: KdjLine::D }, 3, 1),
        ("kdj_j(1,1,1)", K::Kdj { period_rsv: 1, period_k: 1, period_d: 1, init: 50.0, line: KdjLine::J }, 3, 1),
        ("willr(1)", K::WilliamsR { period: 1 }, 3, 1),
        ("rsi(1)", K::GainLoss(GainLossCodec::rsi(1)), 1, 2),
        ("cmo(1)", K::GainLoss(GainLossCodec::cmo(1)), 1, 2),
        ("atr(1)", K::Volatility(VolatilityCodec::atr(1)), 3, 2),
        ("natr(1)", K::Volatility(VolatilityCodec::natr(1)), 3, 2),
        ("efi(1)", K::ElderForce { period: 1 }, 2, 2),
        ("plus_dm(1)", K::Directional { line: DirectionalLine::PlusMovement, period: 1 }, 4, 2),
        ("minus_dm(1)", K::Directional { line: DirectionalLine::MinusMovement, period: 1 }, 4, 2),
    ];

    for (name, kernel, shape, span) in table {
        let codec = IndicatorCodec::new(kernel, opt).unwrap();
        let clean_inputs = match shape {
            1 => vec![base_c.clone()],
            2 => vec![base_c.clone(), base_v.clone()],
            3 => vec![base_h.clone(), base_l.clone(), base_c.clone()],
            4 => vec![base_h.clone(), base_l.clone()],
            _ => unreachable!(),
        };
        let clean_cols: Vec<Column> = clean_inputs.iter().map(|v| Column::f64(v.clone())).collect();
        let clean_refs: Vec<&Column> = clean_cols.iter().collect();
        let clean_pass = codec.prepare_capture(volas_compute::CaptureRequest {
            input: volas_compute::IndicatorInput { columns: &clean_refs, origin: volas_core::PhysicalRow(0) },
            rows: volas_core::PhysicalRow(0)..volas_core::PhysicalRow(n),
            marks: &[],
            initial: None,
        }).unwrap().capture(&mut sink).unwrap();

        for pos in [0, 3, n - 1] {
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut inputs = clean_inputs.clone();
                inputs[0][pos] = bad;
                if shape == 3 {
                    inputs[2][pos] = bad;
                }
                let cols: Vec<Column> = inputs.iter().map(|v| Column::f64(v.clone())).collect();
                let refs: Vec<&Column> = cols.iter().collect();
                let pass = codec.prepare_capture(volas_compute::CaptureRequest {
                    input: volas_compute::IndicatorInput { columns: &refs, origin: volas_core::PhysicalRow(0) },
                    rows: volas_core::PhysicalRow(0)..volas_core::PhysicalRow(n),
                    marks: &[],
                    initial: None,
                }).unwrap().capture(&mut sink).unwrap();

                // Every row strictly outside [pos, pos + span) must equal the clean finite value!
                for row in 0..n {
                    if row >= pos && row < pos + span {
                        if bad.is_nan() && clean_pass.values.is_valid(row) {
                            assert!(
                                pass.values.is_valid(row) && pass.values.get_f64(row).is_nan(),
                                "{name} pos={pos} row={row} should be NaN on NaN input"
                            );
                        }
                        continue;
                    }
                    let want = clean_pass.values.is_valid(row).then(|| clean_pass.values.get_f64(row));
                    let got = pass.values.is_valid(row).then(|| pass.values.get_f64(row));
                    assert_row_eq(&format!("{name}@pos={pos},bad={bad}"), "batch", row, got, want);
                }

                // Resume across the poisoned position must also recover identically!
                for split in [0, pos, (pos + 1).min(n - 1)] {
                    let before = codec.capture(&refs, 0, 0..split, &mut sink).unwrap();
                    let mut words = vec![0.0; before.word_len()];
                    codec.write_words(&before, &mut words).unwrap();
                    let mut state = codec.restore(&words, &mut sink).unwrap();
                    for row in split..n {
                        let row_in: Vec<Option<f64>> = inputs.iter().map(|v| Some(v[row])).collect();
                        let StepOutcome::Value(got) =
                            codec.advance_row(&mut state, row, &row_in, Clock::Observations, &mut sink).unwrap()
                        else {
                            panic!("{name} unexpected resume outcome");
                        };
                        if row >= pos && row < pos + span {
                            if bad.is_nan() && clean_pass.values.is_valid(row) {
                                assert!(got.is_some_and(f64::is_nan), "{name} resume@{split} pos={pos} row={row}");
                            }
                            continue;
                        }
                        let want = clean_pass.values.is_valid(row).then(|| clean_pass.values.get_f64(row));
                        assert_row_eq(&format!("{name}@pos={pos},bad={bad}"), &format!("resume@{split}"), row, got, want);
                    }
                }
            }
        }
    }
    drop(sink);
    assert_eq!(ws_budget.report().reserved_bytes, 0);

    // ewma_with_init(1) on both dense and non-dense inputs
    let mut budget = MemoryBudget::with_cap(16 << 20);
    for pos in [0, 3, n - 1] {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut c = base_c.clone();
            c[pos] = bad;
            let col = Column::f64(c.clone());
            let out = kernels::ewma_with_init(&col, 1, 50.0, opt, &mut budget).unwrap();
            for (row, &base) in base_c.iter().enumerate().take(n) {
                if row == pos {
                    if bad.is_nan() { assert!(out.get_f64(row).is_nan()); }
                    else { assert_eq!(out.get_f64(row).to_bits(), bad.to_bits()); }
                } else {
                    assert_eq!(out.get_f64(row), base);
                }
            }
        }
    }
}
