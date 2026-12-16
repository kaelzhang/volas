//! IndicatorCodec capture-and-resume parity tests across window and recursive indicator families.

use volas_compute::metadata::{BollLine, LinregLine, SmoothingCodec, VolatilityCodec};
use volas_compute::resume::StepOutcome;
use volas_compute::{IndicatorCodec, IndicatorKernel};
use volas_core::materialization::{MaterializationPlan, MemoryBudget};
use volas_core::Column;
use volas_compute::{Clock, IndicatorOptions};

fn series(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let t = i as f64;
            100.0 + 0.05 * t + 6.0 * (t * 0.30).sin() + 2.0 * (t * 0.11).cos()
        })
        .collect()
}

fn ohlcv(n: usize) -> (Column, Column, Column, Column, Column) {
    let close = series(n);
    let open: Vec<f64> = close.iter().enumerate().map(|(i, &c)| c - 0.3 + ((i % 3) as f64) * 0.25).collect();
    let high: Vec<f64> = open.iter().zip(&close).enumerate().map(|(i, (&o, &c))| o.max(c) + 1.2 + ((i % 5) as f64) * 0.2).collect();
    let low: Vec<f64> = open.iter().zip(&close).enumerate().map(|(i, (&o, &c))| o.min(c) - 1.1 - ((i % 4) as f64) * 0.2).collect();
    let volume: Vec<f64> = (0..n).map(|i| 1000.0 + 250.0 * ((i as f64) * 0.21).cos() + (i as f64) * 5.0).collect();
    (
        Column::f64(open),
        Column::f64(high),
        Column::f64(low),
        Column::f64(close),
        Column::f64(volume),
    )
}

fn assert_codec_resume_parity(name: &str, kernel: IndicatorKernel, inputs: &[&Column], split: usize) {
    let options = IndicatorOptions::default();
    let codec = IndicatorCodec::new(kernel, options).expect("valid codec");
    let mut budget = MemoryBudget::with_cap(None);
    let full = codec.column(inputs, 0, &mut budget).expect("full batch");

    let mut plan = MaterializationPlan::new("resume workspace", inputs[0].len());
    let slot = plan.push_workspace(0, 1 << 20);
    let mut _s = budget.scope();
    let mut admitted = plan.admit(&mut _s).expect("admit workspace");
    let workspace = admitted.workspace(slot).expect("workspace");
    admitted.finish(); _s.commit();

    let head_cols: Vec<Column> = inputs
        .iter()
        .map(|col| col.slice(0, split).expect("head slice"))
        .collect();
    let head_refs: Vec<&Column> = head_cols.iter().collect();
    let captured = codec
        .capture(&head_refs, 0, 0..split, &workspace)
        .expect("capture head");
    let mut after = vec![0.0; captured.word_len()];
    codec.write_words(&captured, &mut after).expect("write words");

    let mut state = codec
        .restore(&after, &budget.workspace("indicator checkpoint"))
        .expect("decode captured state");

    for row in split..inputs[0].len() {
        let row_vals: Vec<Option<f64>> = inputs
            .iter()
            .map(|col| col.is_valid(row).then(|| col.get_f64(row)))
            .collect();
        let outcome = codec
            .advance_row(&mut state, row, &row_vals, Clock::Observations, &workspace)
            .expect("advance row");
        let StepOutcome::Value(got) = outcome else {
            panic!("{name}: unexpected rescale decline at row {row}");
        };
        let want = full.is_valid(row).then(|| full.get_f64(row));
        match (got, want) {
            (None, None) => {}
            (Some(g), Some(w)) => {
                assert!(
                    (g.is_nan() && w.is_nan()) || g.to_bits() == w.to_bits(),
                    "{name} mismatch at row {row}: got {g:?} vs want {w:?}",
                );
            }
            (g, w) => panic!("{name} validity mismatch at row {row}: got {g:?} vs want {w:?}"),
        }
    }
}

#[test]
fn window_and_recursive_codecs_resume_bit_identically() {
    let (_open, high, low, close, volume) = ohlcv(120);
    let split = 60;

    assert_codec_resume_parity(
        "ema",
        IndicatorKernel::Smoothing(SmoothingCodec::ema(10)),
        &[&close],
        split,
    );
    assert_codec_resume_parity(
        "atr",
        IndicatorKernel::Volatility(VolatilityCodec::atr(14)),
        &[&high, &low, &close],
        split,
    );
    assert_codec_resume_parity(
        "boll_upper",
        IndicatorKernel::Bollinger { period: 12, times: 2.0, line: BollLine::Upper },
        &[&close],
        split,
    );
    assert_codec_resume_parity(
        "linreg_slope",
        IndicatorKernel::LinearRegression { period: 10, line: LinregLine::Slope },
        &[&close],
        split,
    );
    assert_codec_resume_parity(
        "mfi",
        IndicatorKernel::MoneyFlowIndex { period: 14 },
        &[&high, &low, &close, &volume],
        split,
    );
    assert_codec_resume_parity(
        "dpo",
        IndicatorKernel::DetrendedPrice { period: 10 },
        &[&close],
        split,
    );
    assert_codec_resume_parity(
        "vr",
        IndicatorKernel::VolumeRatio { period: 12 },
        &[&close, &volume],
        split,
    );
}

struct Bars {
    open: Column,
    high: Column,
    low: Column,
    close: Column,
    volume: Column,
}

fn bars(gappy: bool) -> Bars {
    const N: usize = 96;
    let mut open = Vec::with_capacity(N);
    let mut high = Vec::with_capacity(N);
    let mut low = Vec::with_capacity(N);
    let mut close = Vec::with_capacity(N);
    let mut volume = Vec::with_capacity(N);
    for i in 0..N {
        let t = i as f64;
        let c = 100.0 + 0.1 * t + 7.0 * (t * 0.29).sin() + 2.5 * (t * 0.13).cos();
        let o = c - 0.4 + ((i % 3) as f64) * 0.35;
        let h = o.max(c) + 1.3 + ((i % 5) as f64) * 0.25;
        let l = o.min(c) - 1.2 - ((i % 4) as f64) * 0.20;
        let v = 1000.0 + 300.0 * (t * 0.19).cos() + 8.0 * t;
        if gappy && (i == 17 || i == 43 || i == 71) {
            open.push(f64::NAN);
            high.push(f64::NAN);
            low.push(f64::NAN);
            close.push(f64::NAN);
            volume.push(f64::NAN);
        } else {
            open.push(o);
            high.push(h);
            low.push(l);
            close.push(c);
            volume.push(v);
        }
    }
    Bars {
        open: Column::f64(open),
        high: Column::f64(high),
        low: Column::f64(low),
        close: Column::f64(close),
        volume: Column::f64(volume),
    }
}

fn wide_bars() -> Bars {
    const N: usize = 96;
    let mut open = Vec::with_capacity(N);
    let mut high = Vec::with_capacity(N);
    let mut low = Vec::with_capacity(N);
    let mut close = Vec::with_capacity(N);
    let mut volume = Vec::with_capacity(N);
    for i in 0..N {
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        let mag = if i % 3 == 0 {
            2.0_f64.powi(600)
        } else {
            100.0 + i as f64
        };
        let c = sign * mag;
        let o = c * 0.99;
        let h = c.abs() * 1.01;
        let l = -c.abs() * 1.01;
        let v = if i % 4 == 0 {
            2.0_f64.powi(600)
        } else {
            500.0 + i as f64
        };
        open.push(o);
        high.push(h);
        low.push(l);
        close.push(c);
        volume.push(v);
    }
    Bars {
        open: Column::f64(open),
        high: Column::f64(high),
        low: Column::f64(low),
        close: Column::f64(close),
        volume: Column::f64(volume),
    }
}

fn check_codec_splits(name: &str, kernel: IndicatorKernel, inputs: &[&Column], origin: usize) {
    let options = IndicatorOptions::default();
    let codec = IndicatorCodec::new(kernel, options).expect(name);
    let mut budget = MemoryBudget::with_cap(None);
    let full = codec.column(inputs, origin, &mut budget).expect(name);

    let mut plan = MaterializationPlan::new("window resume", inputs[0].len());
    let slot = plan.push_workspace(0, 1 << 22);
    let mut _s = budget.scope();
    let mut admitted = plan.admit(&mut _s).expect("admit");
    let ws = admitted.workspace(slot).expect("ws");
    admitted.finish(); _s.commit();

    for split in [1usize, 15, 48, inputs[0].len() - 1] {
        let head_cols: Vec<Column> = inputs
            .iter()
            .map(|col| col.slice(0, split).unwrap())
            .collect();
        let head_refs: Vec<&Column> = head_cols.iter().collect();
        let captured = codec
            .capture(&head_refs, origin, 0..split, &ws)
            .expect(name);
        let mut words = vec![0.0; captured.word_len()];
        codec.write_words(&captured, &mut words).expect(name);
        let mut state = codec.restore(&words, &budget.workspace("indicator checkpoint")).expect(name);

        for row in split..inputs[0].len() {
            let row_vals: Vec<Option<f64>> = inputs
                .iter()
                .map(|col| col.is_valid(row).then(|| col.get_f64(row)))
                .collect();
            let StepOutcome::Value(got) = codec
                .advance_row(
                    &mut state,
                    origin + row,
                    &row_vals,
                    Clock::Observations,
                    &ws,
                )
                .expect(name)
            else {
                panic!("{name}: unexpected rescale decline at row {row}");
            };
            let want = full.is_valid(row).then(|| full.get_f64(row));
            match (got, want) {
                (None, None) => {}
                (Some(g), Some(w)) => {
                    assert!(
                        (g.is_nan() && w.is_nan()) || g.to_bits() == w.to_bits(),
                        "{name} split={split} row={row}: got {g:?} ({:#x}) vs want {w:?} ({:#x})",
                        g.to_bits(),
                        w.to_bits(),
                    );
                }
                (g, w) => panic!("{name} split={split} row={row}: validity {g:?} vs {w:?}"),
            }
        }
    }
}

#[test]
fn every_accumulating_kernel_resumes_bit_exactly() {
    use volas_compute::metadata::{FiniteComposition, MaStage};
    use volas_core::Reduction;

    for (kind, b) in [
        ("clean", bars(false)),
        ("gappy", bars(true)),
        ("wide", wide_bars()),
    ] {
        for origin in [0usize, 1, 7] {
            let (o, h, l, c, v) = (&b.open, &b.high, &b.low, &b.close, &b.volume);
            let tag = |s: &str| format!("{s} {kind} origin={origin}");

            for (mt, p) in [(0, 5), (2, 5), (5, 6), (5, 7), (5, 8)] {
                let stage = MaStage::new(p, mt).unwrap();
                check_codec_splits(
                    &tag(&format!("ma mt={mt} p={p}")),
                    IndicatorKernel::MovingAverage(stage),
                    &[c],
                    origin,
                );
            }
            check_codec_splits(
                &tag("vwma"),
                IndicatorKernel::VolumeWeightedAverage { period: 6 },
                &[c, v],
                origin,
            );
            check_codec_splits(
                &tag("hma"),
                IndicatorKernel::FiniteComposition(FiniteComposition::hma(9).unwrap()),
                &[c],
                origin,
            );
            check_codec_splits(
                &tag("bbi"),
                IndicatorKernel::FiniteComposition(FiniteComposition::bbi([3, 6, 12, 24]).unwrap()),
                &[c],
                origin,
            );
            for line in [BollLine::Upper, BollLine::Lower, BollLine::Width] {
                check_codec_splits(
                    &tag(&format!("boll {line:?}")),
                    IndicatorKernel::Bollinger {
                        period: 20,
                        times: 2.0,
                        line,
                    },
                    &[c],
                    origin,
                );
            }
            check_codec_splits(
                &tag("hv"),
                IndicatorKernel::HistoricalVolatility {
                    period: 10,
                    annualization: (252.0f64 * 24.0).sqrt(),
                },
                &[c],
                origin,
            );
            for upper in [true, false] {
                check_codec_splits(
                    &tag(&format!("accbands upper={upper}")),
                    IndicatorKernel::AccelerationBand { period: 20, upper },
                    &[h, l],
                    origin,
                );
            }
            check_codec_splits(
                &tag("var"),
                IndicatorKernel::WindowReduction {
                    period: 7,
                    reduction: Reduction::Var { ddof: 0 },
                },
                &[c],
                origin,
            );
            check_codec_splits(
                &tag("stddev"),
                IndicatorKernel::StandardDeviation {
                    period: 7,
                    multiplier: 1.5,
                },
                &[c],
                origin,
            );
            check_codec_splits(
                &tag("sum"),
                IndicatorKernel::WindowReduction {
                    period: 9,
                    reduction: Reduction::Sum,
                },
                &[c],
                origin,
            );
            for line in [
                LinregLine::Value,
                LinregLine::Slope,
                LinregLine::Intercept,
                LinregLine::Angle,
                LinregLine::Forecast,
            ] {
                check_codec_splits(
                    &tag(&format!("linreg {line:?}")),
                    IndicatorKernel::LinearRegression { period: 9, line },
                    &[c],
                    origin,
                );
            }
            check_codec_splits(
                &tag("correl"),
                IndicatorKernel::Correlation { period: 11 },
                &[c, v],
                origin,
            );
            check_codec_splits(
                &tag("beta"),
                IndicatorKernel::Beta { period: 11 },
                &[c, o],
                origin,
            );
            check_codec_splits(
                &tag("cci"),
                IndicatorKernel::CommodityChannel { period: 14 },
                &[h, l, c],
                origin,
            );
            check_codec_splits(
                &tag("mfi"),
                IndicatorKernel::MoneyFlowIndex { period: 14 },
                &[h, l, c, v],
                origin,
            );
            check_codec_splits(
                &tag("cog"),
                IndicatorKernel::CenterOfGravity { period: 10 },
                &[c],
                origin,
            );
            check_codec_splits(
                &tag("imi"),
                IndicatorKernel::IntradayMomentum { period: 9 },
                &[o, c],
                origin,
            );
            check_codec_splits(
                &tag("ultosc"),
                IndicatorKernel::UltimateOscillator {
                    periods: [4, 7, 11],
                },
                &[h, l, c],
                origin,
            );
            check_codec_splits(
                &tag("cmf"),
                IndicatorKernel::ChaikinMoneyFlow { period: 20 },
                &[h, l, c, v],
                origin,
            );
            check_codec_splits(
                &tag("dpo"),
                IndicatorKernel::DetrendedPrice { period: 20 },
                &[c],
                origin,
            );
            check_codec_splits(
                &tag("emv"),
                IndicatorKernel::EaseOfMovement { period: 14 },
                &[h, l, v],
                origin,
            );
            check_codec_splits(&tag("kst"), IndicatorKernel::Kst, &[c], origin);
            check_codec_splits(
                &tag("coppock"),
                IndicatorKernel::Coppock {
                    period: 10,
                    long: 14,
                    short: 11,
                },
                &[c],
                origin,
            );
            for signal in [false, true] {
                check_codec_splits(
                    &tag(&format!("rvi signal={signal}")),
                    IndicatorKernel::RelativeVigor { period: 10, signal },
                    &[o, h, l, c],
                    origin,
                );
            }
            for ma in [None, Some(10)] {
                check_codec_splits(
                    &tag(&format!("dkx ma={ma:?}")),
                    IndicatorKernel::FiniteComposition(FiniteComposition::dkx(ma).unwrap()),
                    &[o, h, l, c],
                    origin,
                );
            }
            check_codec_splits(
                &tag("wvad"),
                IndicatorKernel::WilliamsVariableAccumulationDistribution { period: 24 },
                &[o, h, l, c, v],
                origin,
            );
            check_codec_splits(
                &tag("vr"),
                IndicatorKernel::VolumeRatio { period: 26 },
                &[c, v],
                origin,
            );
            for stages in [
                [MaStage::new(3, 0), None],
                [MaStage::new(3, 0), MaStage::new(3, 0)],
                [MaStage::new(4, 2), MaStage::new(6, 5)],
            ] {
                check_codec_splits(
                    &tag("stoch"),
                    IndicatorKernel::Stochastic {
                        period: 5,
                        stages,
                        rsi_period: None,
                    },
                    &[h, l, c],
                    origin,
                );
            }
        }
    }
}

#[test]
fn a_malformed_state_or_argument_declines() {
    use volas_compute::metadata::{FiniteComposition, MaStage};
    use volas_core::Reduction;

    let options = IndicatorOptions::default();
    let mut budget = MemoryBudget::with_cap(None);
    let mut plan = MaterializationPlan::new("malformed", 64);
    let slot = plan.push_workspace(0, 1 << 20);
    let mut _s = budget.scope();
    let mut admitted = plan.admit(&mut _s).expect("admit");
    let ws = admitted.workspace(slot).expect("ws");
    admitted.finish(); _s.commit();

    // Zero periods and invalid parameters decline at codec construction.
    assert!(IndicatorCodec::new(
        IndicatorKernel::UltimateOscillator {
            periods: [0, 7, 11]
        },
        options
    )
    .is_err());
    assert!(IndicatorCodec::new(IndicatorKernel::IntradayMomentum { period: 0 }, options).is_err());
    assert!(IndicatorCodec::new(
        IndicatorKernel::VolumeWeightedAverage { period: 0 },
        options
    )
    .is_err());
    assert!(FiniteComposition::hma(0).is_none());
    assert!(IndicatorCodec::new(
        IndicatorKernel::Bollinger {
            period: 0,
            times: 2.0,
            line: BollLine::Upper
        },
        options
    )
    .is_err());
    assert!(IndicatorCodec::new(
        IndicatorKernel::HistoricalVolatility {
            period: 0,
            annualization: 1.0
        },
        options
    )
    .is_err());
    assert!(IndicatorCodec::new(
        IndicatorKernel::WindowReduction {
            period: 0,
            reduction: Reduction::Var { ddof: 0 }
        },
        options
    )
    .is_err());
    assert!(IndicatorCodec::new(
        IndicatorKernel::WindowReduction {
            period: 0,
            reduction: Reduction::Sum
        },
        options
    )
    .is_err());
    assert!(IndicatorCodec::new(
        IndicatorKernel::LinearRegression {
            period: 0,
            line: LinregLine::Value
        },
        options
    )
    .is_err());
    assert!(IndicatorCodec::new(IndicatorKernel::Correlation { period: 0 }, options).is_err());
    assert!(IndicatorCodec::new(IndicatorKernel::Beta { period: 0 }, options).is_err());
    assert!(IndicatorCodec::new(IndicatorKernel::CommodityChannel { period: 0 }, options).is_err());
    assert!(IndicatorCodec::new(IndicatorKernel::MoneyFlowIndex { period: 0 }, options).is_err());
    assert!(IndicatorCodec::new(IndicatorKernel::CenterOfGravity { period: 0 }, options).is_err());
    assert!(MaStage::new(0, 0).is_none());
    assert!(MaStage::new(5, 1).is_some());

    // Wrong-length state or candidate declines cleanly without mutating candidate.
    let short = [0.0; 1];
    let mut big = [42.0; 64];
    for (name, kernel, vals) in [
        (
            "ultosc",
            IndicatorKernel::UltimateOscillator {
                periods: [4, 7, 11],
            },
            vec![Some(10.0), Some(8.0), Some(9.0)],
        ),
        (
            "imi",
            IndicatorKernel::IntradayMomentum { period: 9 },
            vec![Some(9.0), Some(10.0)],
        ),
        (
            "linreg",
            IndicatorKernel::LinearRegression {
                period: 9,
                line: LinregLine::Slope,
            },
            vec![Some(10.0)],
        ),
        (
            "cog",
            IndicatorKernel::CenterOfGravity { period: 5 },
            vec![Some(10.0)],
        ),
        (
            "ema_missing",
            IndicatorKernel::Smoothing(SmoothingCodec::ema(3)),
            vec![None],
        ),
    ] {
        let codec = IndicatorCodec::new(kernel, options).expect(name);
        assert!(
            codec.restore(&short, &budget.workspace("indicator checkpoint")).is_err(),
            "{name}: short decode"
        );
        assert!(
            codec
                .advance_scalar_words(&short, &mut big[..1], 5, &vals.iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), Clock::Observations, &ws)
                .is_err(),
            "{name}: short advance_words"
        );
        assert_eq!(big[0], 42.0, "{name}: candidate untouched");
    }

    // HMA(1) preserves identity bits including -0.0 and +inf.
    let identity = Column::f64(vec![-0.0_f64, f64::INFINITY, 2.5]);
    let hma1 = IndicatorCodec::new(
        IndicatorKernel::FiniteComposition(FiniteComposition::hma(1).unwrap()),
        options,
    )
    .expect("hma1");
    let full = hma1.column(&[&identity], 0, &mut budget).expect("hma1 col");
    assert_eq!(full.get_f64(0).to_bits(), (-0.0_f64).to_bits());
    assert_eq!(full.get_f64(1), f64::INFINITY);
    let mut state = hma1.start(0, &ws).expect("hma1 start");
    let StepOutcome::Value(Some(v0)) = hma1
        .advance_row(&mut state, 0, &[Some(-0.0)], Clock::Observations, &ws)
        .unwrap()
    else {
        panic!("hma1 row 0");
    };
    assert_eq!(v0.to_bits(), (-0.0_f64).to_bits());
    let StepOutcome::Value(Some(v1)) = hma1
        .advance_row(
            &mut state,
            1,
            &[Some(f64::INFINITY)],
            Clock::Observations,
            &ws,
        )
        .unwrap()
    else {
        panic!("hma1 row 1");
    };
    assert_eq!(v1, f64::INFINITY);

    // A flat window's standard deviation is zero on resume.
    let flat = Column::f64(vec![5.0; 8]);
    let flat_head = flat.slice(0, 7).unwrap();
    let sd = IndicatorCodec::new(
        IndicatorKernel::StandardDeviation {
            period: 3,
            multiplier: 2.0,
        },
        options,
    )
    .unwrap();
    let cap = sd.capture(&[&flat_head], 0, 0..7, &ws).unwrap();
    let mut words = vec![0.0; cap.word_len()];
    sd.write_words(&cap, &mut words).unwrap();
    let mut sd_state = sd.restore(&words, &budget.workspace("indicator checkpoint")).unwrap();
    assert_eq!(
        sd.advance_row(&mut sd_state, 7, &[Some(5.0)], Clock::Observations, &ws)
            .unwrap(),
        StepOutcome::Value(Some(0.0)),
    );
}

#[test]
fn a_state_reading_rows_before_the_frame_declines() {
    use volas_compute::metadata::MaStage;

    let b = bars(false);
    let head = b.close.slice(0, 40).unwrap();
    let options = IndicatorOptions::default();
    let mut budget = MemoryBudget::with_cap(None);
    let mut plan = MaterializationPlan::new("before frame", 64);
    let slot = plan.push_workspace(0, 1 << 20);
    let mut _s = budget.scope();
    let mut admitted = plan.admit(&mut _s).expect("admit");
    let ws = admitted.workspace(slot).expect("ws");
    admitted.finish(); _s.commit();

    for (name, kernel) in [
        (
            "wma",
            IndicatorKernel::MovingAverage(MaStage::new(5, 2).unwrap()),
        ),
        (
            "linreg",
            IndicatorKernel::LinearRegression {
                period: 5,
                line: LinregLine::Value,
            },
        ),
        ("cog", IndicatorKernel::CenterOfGravity { period: 5 }),
    ] {
        let codec = IndicatorCodec::new(kernel, options).expect(name);
        let cap = codec.capture(&[&head], 0, 0..40, &ws).expect(name);
        let mut words = vec![0.0; cap.word_len()];
        codec.write_words(&cap, &mut words).expect(name);
        // Stepping at row 40 succeeds; stepping at an earlier row (before the carried cursor) declines.
        let mut state_ok = codec.restore(&words, &budget.workspace("indicator checkpoint")).expect(name);
        assert!(
            codec
                .advance_row(
                    &mut state_ok,
                    40,
                    &[Some(b.close.get_f64(40))],
                    Clock::Observations,
                    &ws
                )
                .is_ok(),
            "{name}: valid step at row 40"
        );
        let mut state_bad = codec.restore(&words, &budget.workspace("indicator checkpoint")).expect(name);
        assert!(
            codec
                .advance_row(
                    &mut state_bad,
                    4,
                    &[Some(b.close.get_f64(4))],
                    Clock::Observations,
                    &ws
                )
                .is_err(),
            "{name}: row before carried frame must decline"
        );
    }
}

#[test]
fn an_extreme_before_the_frame_is_rebuilt() {
    let data = Column::f64(vec![0.0, 0.0, 100.0, 1.0, 2.0, 0.0, 5.0]);
    let low = Column::f64(vec![100.0, 100.0, 0.0, 3.0, 2.0, 4.0, 1.0]);
    let options = IndicatorOptions::default();
    let mut budget = MemoryBudget::with_cap(None);
    let mut plan = MaterializationPlan::new("extreme rebuild", 64);
    let slot = plan.push_workspace(0, 1 << 20);
    let mut _s = budget.scope();
    let mut admitted = plan.admit(&mut _s).expect("admit");
    let ws = admitted.workspace(slot).expect("ws");
    admitted.finish(); _s.commit();

    for (name, col, maximum) in [("maxindex", &data, true), ("minindex", &low, false)] {
        let codec = IndicatorCodec::new(
            IndicatorKernel::ExtremeIndex { period: 3, maximum },
            options,
        )
        .unwrap();
        let full = codec.column(&[col], 0, &mut budget).unwrap();
        let head = col.slice(0, 5).unwrap();
        let cap = codec.capture(&[&head], 0, 0..5, &ws).unwrap();
        let mut words = vec![0.0; cap.word_len()];
        codec.write_words(&cap, &mut words).unwrap();
        let mut state = codec.restore(&words, &budget.workspace("indicator checkpoint")).unwrap();
        for row in 5..col.len() {
            let StepOutcome::Value(Some(got)) = codec
                .advance_row(
                    &mut state,
                    row,
                    &[Some(col.get_f64(row))],
                    Clock::Observations,
                    &ws,
                )
                .unwrap()
            else {
                panic!("{name}: expected value at row {row}");
            };
            assert_eq!(
                got.to_bits(),
                full.get_f64(row).to_bits(),
                "{name} row {row}"
            );
        }
    }
}

#[test]
fn stage_selector_boundary_preserves_identity_values_and_state() {
    use volas_compute::metadata::MaStage;

    let data = [3.0, 1.5, -0.0, f64::NAN, f64::INFINITY, 4.25];
    let options = IndicatorOptions::default();
    let mut budget = MemoryBudget::with_cap(None);
    let mut plan = MaterializationPlan::new("stage selector", 64);
    let slot = plan.push_workspace(0, 1 << 20);
    let mut _s = budget.scope();
    let mut admitted = plan.admit(&mut _s).expect("admit");
    let ws = admitted.workspace(slot).expect("ws");
    admitted.finish(); _s.commit();

    let sma = IndicatorCodec::new(
        IndicatorKernel::MovingAverage(MaStage::new(1, 0).unwrap()),
        options,
    )
    .unwrap();
    let bits = |s: &[f64]| s.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for selector in 0..=9 {
        let stage = MaStage::new(1, selector).unwrap();
        let codec = IndicatorCodec::new(IndicatorKernel::MovingAverage(stage), options).unwrap();
        let mut state = codec.start(0, &ws).unwrap();
        let mut reference = sma.start(0, &ws).unwrap();
        for (row, &val) in data.iter().enumerate() {
            let input = (!val.is_nan()).then_some(val);
            let StepOutcome::Value(got) = codec
                .advance_row(&mut state, row, &[input], Clock::Observations, &ws)
                .unwrap()
            else {
                panic!("selector {selector} row {row}");
            };
            let StepOutcome::Value(expected) = sma
                .advance_row(&mut reference, row, &[input], Clock::Observations, &ws)
                .unwrap()
            else {
                panic!("sma row {row}");
            };
            assert_eq!(
                got.map(f64::to_bits),
                expected.map(f64::to_bits),
                "selector {selector}, row {row}"
            );
            let mut got_w = vec![0.0; state.word_len()];
            let mut want_w = vec![0.0; reference.word_len()];
            codec.write_words(&state, &mut got_w).unwrap();
            sma.write_words(&reference, &mut want_w).unwrap();
            assert_eq!(
                bits(&got_w),
                bits(&want_w),
                "selector {selector}, state at {row}"
            );
        }
    }
    assert!(MaStage::new(2, 9).is_none());
    assert!(MaStage::new(5, usize::MAX).is_none());
}
