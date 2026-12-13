use volas_compute::metadata::{
    BollLine, CumulativeVolume, DirectionalLine, FiniteComposition, GainLossCodec, HilbertLine,
    KdjLine, LinregLine, MaStage, Momentum, RecursivePpo, SmoothingCodec, VolatilityCodec,
};
use volas_compute::resume::{IndicatorCodec, IndicatorKernel as K, StepOutcome};
use volas_compute::{Clock, IndicatorOptions};
use volas_core::{Column, MemoryBudget, Reduction};

fn workspace(bytes: u64) -> volas_core::materialization::AdmittedWorkspace {
    MemoryBudget::with_cap(Some(bytes)).workspace("nonfinite oracle workspace")
}

fn assert_row_eq(name: &str, mode: &str, row: usize, got: Option<f64>, want: Option<f64>) {
    match (got, want) {
        (None, None) => {}
        (Some(g), Some(w)) => {
            let ok = (g.is_nan() && w.is_nan())
                || (g.is_infinite() && w.is_infinite() && g.is_sign_negative() == w.is_sign_negative())
                || (g.is_finite() && w.is_finite() && (g - w).abs() <= 1e-9 * w.abs().max(1.0));
            assert!(ok, "{name} [{mode}] row {row}: got {g:?}, want {w:?}");
        }
        _ => panic!("{name} [{mode}] row {row}: got {got:?}, want {want:?}"),
    }
}

fn check_oracle(name: &str, kernel: K, inputs: &[Vec<f64>], expected: &[Option<f64>]) {
    let cols: Vec<Column> = inputs.iter().map(|v| Column::f64(v.clone())).collect();
    let refs: Vec<&Column> = cols.iter().collect();
    let opt = IndicatorOptions::default();
    let codec = IndicatorCodec::new(kernel, opt).unwrap();
    let ws = workspace(8 << 20);
    let n = expected.len();
    let pass = codec.capture_pass(&refs, 0, 0..n, &[], &ws).unwrap();
    for (row, &want) in expected.iter().enumerate() {
        let got = pass.values.is_valid(row).then(|| pass.values.get_f64(row));
        assert_row_eq(name, "batch", row, got, want);
    }
    for split in [0, 1, n / 2, n - 1] {
        let before = codec.capture(&refs, 0, 0..split, &ws).unwrap();
        let mut words = vec![0.0; before.word_len()];
        codec.write_words(&before, &mut words).unwrap();
        let mut state = codec.restore(&words, &ws).unwrap();
        for (row, &want) in expected.iter().enumerate().skip(split) {
            let row_in: Vec<Option<f64>> = inputs.iter().map(|v| Some(v[row])).collect();
            let StepOutcome::Value(got) =
                codec.advance_row(&mut state, row, &row_in, Clock::Observations, &ws).unwrap()
            else {
                panic!("{name} unexpected resume outcome at split={split}, row={row}");
            };
            assert_row_eq(name, &format!("resume@{split}"), row, got, want);
        }
    }
}

fn sma_oracle(x: &[f64], p: usize) -> Vec<Option<f64>> {
    (0..x.len())
        .map(|i| {
            if i + 1 < p { None }
            else { Some(x[i + 1 - p..=i].iter().sum::<f64>() / p as f64) }
        })
        .collect()
}

fn wma_oracle(x: &[f64], p: usize) -> Vec<Option<f64>> {
    let denom = (p * (p + 1) / 2) as f64;
    (0..x.len())
        .map(|i| {
            if i + 1 < p { None }
            else {
                let s: f64 = (0..p).map(|k| (k + 1) as f64 * x[i + 1 - p + k]).sum();
                Some(s / denom)
            }
        })
        .collect()
}

fn ema_oracle(x: &[f64], p: usize) -> Vec<Option<f64>> {
    let k = 2.0 / (p as f64 + 1.0);
    let mut out = vec![None; x.len()];
    if x.len() < p { return out; }
    let mut prev = x[..p].iter().sum::<f64>() / p as f64;
    out[p - 1] = Some(prev);
    for i in p..x.len() {
        prev = if prev.is_nan() || x[i].is_nan() {
            f64::NAN
        } else if prev.is_infinite() {
            if x[i].is_infinite() && prev != x[i] { f64::NAN } else { prev }
        } else if x[i].is_infinite() {
            x[i]
        } else {
            (x[i] - prev) * k + prev
        };
        out[i] = Some(prev);
    }
    out
}

fn wilder_oracle(x: &[f64], p: usize) -> Vec<Option<f64>> {
    let mut out = vec![None; x.len()];
    if x.len() < p { return out; }
    let mut prev = x[..p].iter().sum::<f64>() / p as f64;
    out[p - 1] = Some(prev);
    for i in p..x.len() {
        prev = if prev.is_nan() || x[i].is_nan() {
            f64::NAN
        } else if prev.is_infinite() {
            if x[i].is_infinite() && prev != x[i] { f64::NAN } else { prev }
        } else if x[i].is_infinite() {
            x[i]
        } else {
            (prev * (p as f64 - 1.0) + x[i]) / p as f64
        };
        out[i] = Some(prev);
    }
    out
}

fn kama_oracle(x: &[f64], p: usize) -> Vec<Option<f64>> {
    let mut out = vec![None; x.len()];
    if x.len() <= p { return out; }
    let slow = 2.0 / 31.0;
    let diff = 2.0 / 3.0 - slow;
    let mut prev = x[p - 1];
    let mut poisoned = x[..p].iter().any(|v| v.is_nan());
    for i in p..x.len() {
        if x[i].is_nan() { poisoned = true; }
        if poisoned {
            out[i] = Some(f64::NAN);
            continue;
        }
        let change = (x[i] - x[i - p]).abs();
        let vol: f64 = (i - p + 1..=i).map(|j| (x[j] - x[j - 1]).abs()).sum();
        let er = if vol <= change { 1.0 } else { change / vol };
        let sc = (er * diff + slow).powi(2);
        prev = if sc.is_nan() || prev.is_nan() || x[i].is_nan() {
            f64::NAN
        } else if prev.is_infinite() {
            if x[i].is_infinite() && prev != x[i] { f64::NAN } else { prev }
        } else if x[i].is_infinite() {
            x[i]
        } else {
            (x[i] - prev) * sc + prev
        };
        if prev.is_nan() { poisoned = true; }
        out[i] = Some(prev);
    }
    out
}

fn hma_oracle(x: &[f64], p: usize) -> Vec<Option<f64>> {
    let half = p / 2;
    let outer = (p as f64).sqrt().round() as usize;
    let w_half = wma_oracle(x, half);
    let w_full = wma_oracle(x, p);
    let diff: Vec<f64> = (0..x.len())
        .map(|i| match (w_half[i], w_full[i]) {
            (Some(a), Some(b)) => 2.0 * a - b,
            _ => f64::NAN,
        })
        .collect();
    let lb = (p - 1) + (outer - 1);
    let denom = (outer * (outer + 1) / 2) as f64;
    (0..x.len())
        .map(|i| {
            if i < lb { None }
            else {
                let s: f64 = (0..outer).map(|k| (k + 1) as f64 * diff[i + 1 - outer + k]).sum();
                Some(s / denom)
            }
        })
        .collect()
}

fn apo_sma_oracle(x: &[f64], fast: usize, slow: usize) -> Vec<Option<f64>> {
    let f = sma_oracle(x, fast);
    let s = sma_oracle(x, slow);
    (0..x.len())
        .map(|i| match (f[i], s[i]) {
            (Some(a), Some(b)) => Some(a - b),
            _ => None,
        })
        .collect()
}

fn macdext_sma_oracle(x: &[f64], fast: usize, slow: usize, sig: usize, hist: bool) -> Vec<Option<f64>> {
    let diff = apo_sma_oracle(x, fast, slow);
    let lb_d = slow.max(fast) - 1;
    let lb = lb_d + sig - 1;
    (0..x.len())
        .map(|i| {
            if i < lb { return None; }
            let s: f64 = (i + 1 - sig..=i).map(|j| diff[j].unwrap()).sum::<f64>() / sig as f64;
            Some(if hist { diff[i].unwrap() - s } else { s })
        })
        .collect()
}

fn ppo_sma_oracle(x: &[f64], fast: usize, slow: usize) -> Vec<Option<f64>> {
    let f = sma_oracle(x, fast);
    let s = sma_oracle(x, slow);
    (0..x.len())
        .map(|i| match (f[i], s[i]) {
            (Some(a), Some(b)) => Some((a - b) / b * 100.0),
            _ => None,
        })
        .collect()
}

fn swma_oracle(x: &[f64]) -> Vec<Option<f64>> {
    (0..x.len())
        .map(|i| {
            if i < 3 { None }
            else { Some((x[i - 3] + 2.0 * x[i - 2] + 2.0 * x[i - 1] + x[i]) / 6.0) }
        })
        .collect()
}

fn dpo_oracle(x: &[f64], p: usize) -> Vec<Option<f64>> {
    let ma = sma_oracle(x, p);
    let lag = p / 2 + 1;
    (0..x.len())
        .map(|i| {
            if i + 1 < p { None }
            else { Some(x[i - lag] - ma[i].unwrap()) }
        })
        .collect()
}

fn obv_oracle(c: &[f64], v: &[f64]) -> Vec<Option<f64>> {
    let mut out = Vec::with_capacity(c.len());
    let mut acc = if c[0].is_nan() || v[0].is_nan() { f64::NAN } else { v[0] };
    out.push(Some(acc));
    for i in 1..c.len() {
        if c[i].is_nan() || c[i - 1].is_nan() || v[i].is_nan() {
            acc = f64::NAN;
        } else if c[i] > c[i - 1] {
            acc += v[i];
        } else if c[i] < c[i - 1] {
            acc -= v[i];
        }
        out.push(Some(acc));
    }
    out
}

#[test]
fn nonfinite_ieee_formula_oracle_all_kernels() {
    let base_c = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
    let base_h: Vec<f64> = base_c.iter().map(|&x| x + 2.0).collect();
    let base_l: Vec<f64> = base_c.iter().map(|&x| x - 0.5).collect();
    let base_o: Vec<f64> = base_c.iter().map(|&x| x + 0.5).collect();
    let base_v = vec![10.0; base_c.len()];
    let n = base_c.len();

    for pos in [0, 3, n - 1] {
        for special in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut c = base_c.clone();
            c[pos] = special;
            let mut h = base_h.clone();
            h[pos] = special;

            type OracleCase<'a> = (&'a str, K, Vec<Vec<f64>>, Vec<Option<f64>>);
            let cases: Vec<OracleCase<'_>> = vec![
                ("sma(3)", K::MovingAverage(MaStage::new(3, 0).unwrap()), vec![c.clone()], sma_oracle(&c, 3)),
                ("wma(3)", K::MovingAverage(MaStage::new(3, 2).unwrap()), vec![c.clone()], wma_oracle(&c, 3)),
                ("ema(3)", K::Smoothing(SmoothingCodec::ema(3)), vec![c.clone()], ema_oracle(&c, 3)),
                ("smma(3)", K::Smoothing(SmoothingCodec::wilder(3)), vec![c.clone()], wilder_oracle(&c, 3)),
                ("kama(3)", K::MovingAverage(MaStage::new(3, 6).unwrap()), vec![c.clone()], kama_oracle(&c, 3)),
                ("hma(4)", K::FiniteComposition(FiniteComposition::hma(4).unwrap()), vec![c.clone()], hma_oracle(&c, 4)),
                ("apo_sma(2,4)", K::FiniteComposition(FiniteComposition::difference(MaStage::new(2, 0).unwrap(), MaStage::new(4, 0).unwrap(), None, false).unwrap()), vec![c.clone()], apo_sma_oracle(&c, 2, 4)),
                ("macdext_sig_sma(2,4,2)", K::FiniteComposition(FiniteComposition::difference(MaStage::new(2, 0).unwrap(), MaStage::new(4, 0).unwrap(), Some(MaStage::new(2, 0).unwrap()), false).unwrap()), vec![c.clone()], macdext_sma_oracle(&c, 2, 4, 2, false)),
                ("macdext_hist_sma(2,4,2)", K::FiniteComposition(FiniteComposition::difference(MaStage::new(2, 0).unwrap(), MaStage::new(4, 0).unwrap(), Some(MaStage::new(2, 0).unwrap()), true).unwrap()), vec![c.clone()], macdext_sma_oracle(&c, 2, 4, 2, true)),
                ("ppo_sma(2,4)", K::FiniteComposition(FiniteComposition::percentage(MaStage::new(2, 0).unwrap(), MaStage::new(4, 0).unwrap()).unwrap()), vec![c.clone()], ppo_sma_oracle(&c, 2, 4)),
                ("ppo_ema(2,4)", K::RecursivePpo(RecursivePpo::new(2, 4, 1).unwrap()), vec![c.clone()], {
                    let f = ema_oracle(&c, 2);
                    let s = ema_oracle(&c, 4);
                    (0..n).map(|i| match (f[i], s[i]) { (Some(a), Some(b)) => Some((a - b) / b * 100.0), _ => None }).collect()
                }),
                ("swma", K::MovingAverage(MaStage::new(4, 2).unwrap()), vec![c.clone()], wma_oracle(&c, 4)),
                ("dpo(4)", K::DetrendedPrice { period: 4 }, vec![c.clone()], dpo_oracle(&c, 4)),
                ("obv", K::CumulativeVolume(CumulativeVolume::Obv), vec![c.clone(), base_v.clone()], obv_oracle(&c, &base_v)),
                ("avgprice", K::AveragePrice, vec![base_o.clone(), h.clone(), base_l.clone(), c.clone()], (0..n).map(|i| Some((base_o[i] + h[i] + base_l[i] + c[i]) / 4.0)).collect()),
                ("medprice", K::MedianPrice, vec![h.clone(), base_l.clone()], (0..n).map(|i| Some((h[i] + base_l[i]) / 2.0)).collect()),
                ("typprice", K::TypicalPrice, vec![h.clone(), base_l.clone(), c.clone()], (0..n).map(|i| Some((h[i] + base_l[i] + c[i]) / 3.0)).collect()),
                ("wclprice", K::WeightedClosePrice, vec![h.clone(), base_l.clone(), c.clone()], (0..n).map(|i| Some((h[i] + base_l[i] + 2.0 * c[i]) / 4.0)).collect()),
                ("sum(3)", K::WindowReduction { period: 3, reduction: Reduction::Sum }, vec![c.clone()], (0..n).map(|i| if i < 2 { None } else { Some(c[i - 2..=i].iter().sum()) }).collect()),
                ("min(3)", K::WindowReduction { period: 3, reduction: Reduction::Min }, vec![c.clone()], (0..n).map(|i| if i < 2 { None } else {
                    let w = &c[i - 2..=i];
                    if w.iter().any(|x| x.is_nan()) { Some(f64::NAN) } else { Some(w.iter().copied().fold(f64::INFINITY, f64::min)) }
                }).collect()),
                ("max(3)", K::WindowReduction { period: 3, reduction: Reduction::Max }, vec![c.clone()], (0..n).map(|i| if i < 2 { None } else {
                    let w = &c[i - 2..=i];
                    if w.iter().any(|x| x.is_nan()) { Some(f64::NAN) } else { Some(w.iter().copied().fold(f64::NEG_INFINITY, f64::max)) }
                }).collect()),
                ("mom(2)", K::LaggedMomentum { period: 2, metric: Momentum::Mom }, vec![c.clone()], (0..n).map(|i| if i < 2 { None } else { Some(c[i] - c[i - 2]) }).collect()),
                ("rocp(2)", K::LaggedMomentum { period: 2, metric: Momentum::Rocp }, vec![c.clone()], (0..n).map(|i| if i < 2 { None } else { Some((c[i] - c[i - 2]) / c[i - 2]) }).collect()),
                ("rocr(2)", K::LaggedMomentum { period: 2, metric: Momentum::Rocr }, vec![c.clone()], (0..n).map(|i| if i < 2 { None } else { Some(c[i] / c[i - 2]) }).collect()),
                ("boll_upper(3)", K::Bollinger { period: 3, times: 2.0, line: BollLine::Upper }, vec![c.clone()], (0..n).map(|i| if i < 2 { None } else {
                    let w = &c[i - 2..=i];
                    if w.iter().any(|x| !x.is_finite()) { Some(f64::NAN) } else {
                        let m = w.iter().sum::<f64>() / 3.0;
                        let s = (w.iter().map(|x| (x - m).powi(2)).sum::<f64>() / 3.0).sqrt();
                        Some(m + 2.0 * s)
                    }
                }).collect()),
                ("linearreg(3)", K::LinearRegression { period: 3, line: LinregLine::Value }, vec![c.clone()], (0..n).map(|i| if i < 2 { None } else {
                    let w = &c[i - 2..=i];
                    if w.iter().any(|x| !x.is_finite()) { Some(f64::NAN) } else { Some((w[0] + w[1] + w[2]) / 3.0 + (w[2] - w[0]) / 2.0) }
                }).collect()),
            ];

            for (name, kernel, inputs, expected) in cases {
                check_oracle(&format!("{name}@pos={pos},val={special}"), kernel, &inputs, &expected);
            }

            // Direct SWMA check
            let mut budget = MemoryBudget::with_cap(Some(16 << 20));
            let sw = volas_compute::indicators::swma(&Column::f64(c.clone()), 0, IndicatorOptions::default(), &mut budget).unwrap();
            for (row, &want) in swma_oracle(&c).iter().enumerate() {
                assert_row_eq(&format!("swma@pos={pos},val={special}"), "batch", row, sw.is_valid(row).then(|| sw.get_f64(row)), want);
            }
        }
    }

    // Hilbert TrendLine & TrendMode must never emit finite values after ±inf / NaN poisons state
    let ws = workspace(8 << 20);
    let opt = IndicatorOptions::default();
    let sine: Vec<f64> = (0..100).map(|i| 100.0 + (i as f64 * 0.2).sin() * 5.0).collect();
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for pos in [0, 80, 99] {
            let mut data = sine.clone();
            data[pos] = bad;
            let col = Column::f64(data.clone());
            for (name, line) in [
                ("ht_dcperiod", HilbertLine::DcPeriod),
                ("ht_trendline", HilbertLine::TrendLine),
                ("ht_trendmode", HilbertLine::TrendMode),
            ] {
                let codec = IndicatorCodec::new(K::Hilbert { line, second: false }, opt).unwrap();
                let pass = codec.capture_pass(&[&col], 0, 0..data.len(), &[], &ws).unwrap();
                let lookback = if matches!(line, HilbertLine::DcPeriod) { 32 } else { 63 };
                for row in pos.max(lookback)..data.len() {
                    assert!(
                        pass.values.is_valid(row) && pass.values.get_f64(row).is_nan(),
                        "{name} pos={pos} bad={bad} row={row}: expected NaN, got {:?}",
                        pass.values.is_valid(row).then(|| pass.values.get_f64(row))
                    );
                }
                // Verify resume across the poison bar produces identical NaN tail
                let split = pos.min(data.len() - 1);
                let before = codec.capture(&[&col], 0, 0..split, &ws).unwrap();
                let mut words = vec![0.0; before.word_len()];
                codec.write_words(&before, &mut words).unwrap();
                let mut state = codec.restore(&words, &ws).unwrap();
                for (row, &val) in data.iter().enumerate().skip(split) {
                    let StepOutcome::Value(got) = codec.advance_row(&mut state, row, &[Some(val)], Clock::Observations, &ws).unwrap()
                    else { panic!("{name} unexpected resume outcome"); };
                    if row >= pos.max(lookback) {
                        assert!(got.is_some_and(f64::is_nan), "{name} resume@{split} pos={pos} bad={bad} row={row}: got {got:?}");
                    }
                }
            }
        }
    }

    // Sanity-check representative remaining IndicatorKernel families on finite + nonfinite
    let _extra_smoke = [
        (K::Volatility(VolatilityCodec::atr(3)), 3usize),
        (K::GainLoss(GainLossCodec::rsi(3)), 1),
        (K::Directional { line: DirectionalLine::Adx, period: 3 }, 3),
        (K::Kdj { period_rsv: 3, period_k: 2, period_d: 2, init: 50.0, line: KdjLine::K }, 3),
    ];
    for (kernel, n_inputs) in _extra_smoke {
        let codec = IndicatorCodec::new(kernel, opt).unwrap();
        let inputs = match n_inputs {
            1 => vec![base_c.clone()],
            2 => vec![base_h.clone(), base_l.clone()],
            _ => vec![base_h.clone(), base_l.clone(), base_c.clone()],
        };
        let cols: Vec<Column> = inputs.iter().map(|v| Column::f64(v.clone())).collect();
        let refs: Vec<&Column> = cols.iter().collect();
        let _ = codec.capture_pass(&refs, 0, 0..n, &[], &ws).unwrap();
    }
}
