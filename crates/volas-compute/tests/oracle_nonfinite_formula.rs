use volas_compute::metadata::{
    BollLine, CumulativeVolume, DirectionalLine, FiniteComposition, GainLossCodec, HilbertLine,
    KdjLine, LinregLine, MaStage, Momentum, RecursivePpo, SmoothingCodec, VolatilityCodec,
};
use volas_compute::resume::{IndicatorCodec, IndicatorKernel as K, StepOutcome};
use volas_compute::{Clock, IndicatorOptions};
use volas_core::budget::MemoryBudget;
use volas_core::{Column, Reduction};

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
    let budget = MemoryBudget::with_cap(8 << 20);
    let mut sink = budget.try_reserve(0, "nonfinite oracle workspace").unwrap();
    let n = expected.len();
    let pass = codec.prepare_capture(volas_compute::CaptureRequest {
        input: volas_compute::IndicatorInput { columns: &refs, origin: volas_core::PhysicalRow(0) },
        rows: volas_core::PhysicalRow(0)..volas_core::PhysicalRow(n),
        marks: &[],
        initial: None,
    }).unwrap().capture(&mut sink).unwrap();
    for (row, &want) in expected.iter().enumerate() {
        let got = pass.values.is_valid(row).then(|| pass.values.get_f64(row));
        assert_row_eq(name, "batch", row, got, want);
    }
    for split in [0, 1, n / 2, n - 1] {
        let before = codec.capture(&refs, 0, 0..split, &mut sink).unwrap();
        let mut words = vec![0.0; before.word_len()];
        codec.write_words(&before, &mut words).unwrap();
        let mut state = codec.restore(&words, &mut sink).unwrap();
        for (row, &want) in expected.iter().enumerate().skip(split) {
            let row_in: Vec<Option<f64>> = inputs.iter().map(|v| Some(v[row])).collect();
            let StepOutcome::Value(got) =
                codec.advance_row(&mut state, row, &row_in, Clock::Observations, &mut sink).unwrap()
            else {
                panic!("{name} unexpected resume outcome at split={split}, row={row}");
            };
            assert_row_eq(name, &format!("resume@{split}"), row, got, want);
        }
    }
    drop(pass);
    drop(sink);
    assert_eq!(budget.report().reserved_bytes, 0);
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
            let mut budget = MemoryBudget::with_cap(16 << 20);
            let sw = volas_compute::indicators::swma(&Column::f64(c.clone()), 0, IndicatorOptions::default(), &mut budget).unwrap();
            for (row, &want) in swma_oracle(&c).iter().enumerate() {
                assert_row_eq(&format!("swma@pos={pos},val={special}"), "batch", row, sw.is_valid(row).then(|| sw.get_f64(row)), want);
            }
        }
    }

    // Hilbert TrendLine & TrendMode must never emit finite values after ±inf / NaN poisons state
    let hilbert_budget = MemoryBudget::with_cap(8 << 20);
    let mut sink = hilbert_budget.try_reserve(0, "nonfinite oracle workspace").unwrap();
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
                let pass = codec.prepare_capture(volas_compute::CaptureRequest {
                    input: volas_compute::IndicatorInput { columns: &[&col], origin: volas_core::PhysicalRow(0) },
                    rows: volas_core::PhysicalRow(0)..volas_core::PhysicalRow(data.len()),
                    marks: &[],
                    initial: None,
                }).unwrap().capture(&mut sink).unwrap();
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
                let before = codec.capture(&[&col], 0, 0..split, &mut sink).unwrap();
                let mut words = vec![0.0; before.word_len()];
                codec.write_words(&before, &mut words).unwrap();
                let mut state = codec.restore(&words, &mut sink).unwrap();
                for (row, &val) in data.iter().enumerate().skip(split) {
                    let StepOutcome::Value(got) = codec.advance_row(&mut state, row, &[Some(val)], Clock::Observations, &mut sink).unwrap()
                    else { panic!("{name} unexpected resume outcome"); };
                    if row >= pos.max(lookback) {
                        assert!(got.is_some_and(f64::is_nan), "{name} resume@{split} pos={pos} bad={bad} row={row}: got {got:?}");
                    }
                }
            }
        }
    }
    drop(sink);
    assert_eq!(hilbert_budget.report().reserved_bytes, 0);

    // Window-sum-ratio and additional kernel families with independent IEEE ±inf / NaN oracles
    let wsr_o = vec![10.0, 12.0, 11.0, 14.0, 13.0, 15.0, 14.0, 16.0, 15.0, 17.0];
    let wsr_h = vec![12.0, 14.0, 13.0, 16.0, 15.0, 17.0, 16.0, 18.0, 17.0, 19.0];
    let wsr_l = vec![9.0, 10.0, 10.0, 12.0, 11.0, 13.0, 12.0, 14.0, 13.0, 15.0];
    let wsr_c = vec![11.0, 13.0, 10.5, 15.0, 12.0, 16.0, 13.0, 17.0, 14.0, 18.0];
    let wsr_v = vec![100.0, 120.0, 110.0, 130.0, 125.0, 140.0, 135.0, 150.0, 145.0, 160.0];

    let ultosc_oracle = |h: &[f64], l: &[f64], c: &[f64], periods: [usize; 3]| -> Vec<Option<f64>> {
        let len = c.len();
        let lookback = periods[0].max(periods[1]).max(periods[2]);
        let mut bp = vec![f64::NAN; len];
        let mut tr = vec![f64::NAN; len];
        for i in 1..len {
            if h[i].is_nan() || l[i].is_nan() || c[i].is_nan() || c[i - 1].is_nan() {
                bp[i] = f64::NAN;
                tr[i] = f64::NAN;
            } else {
                let lo = l[i].min(c[i - 1]);
                bp[i] = c[i] - lo;
                let mut r = h[i] - l[i];
                let hg = (c[i - 1] - h[i]).abs();
                if hg > r { r = hg; }
                let lg = (c[i - 1] - l[i]).abs();
                if lg > r { r = lg; }
                tr[i] = r;
            }
        }
        (0..len)
            .map(|i| {
                if i < lookback {
                    return None;
                }
                let ratio = |p: usize| {
                    let s_bp: f64 = bp[i + 1 - p..=i].iter().sum();
                    let s_tr: f64 = tr[i + 1 - p..=i].iter().sum();
                    if s_tr == 0.0 && s_bp.is_finite() { 0.0 } else { s_bp / s_tr }
                };
                Some(100.0 * (4.0 * ratio(periods[0]) + 2.0 * ratio(periods[1]) + ratio(periods[2])) / 7.0)
            })
            .collect()
    };

    let imi_oracle = |o: &[f64], c: &[f64], p: usize| -> Vec<Option<f64>> {
        let len = c.len();
        let mut up = vec![0.0; len];
        let mut down = vec![0.0; len];
        for i in 0..len {
            if o[i].is_nan() || c[i].is_nan() {
                up[i] = f64::NAN;
                down[i] = f64::NAN;
            } else if c[i] > o[i] {
                up[i] = c[i] - o[i];
            } else {
                down[i] = o[i] - c[i];
            }
        }
        (0..len)
            .map(|i| {
                if i + 1 < p {
                    None
                } else {
                    let su: f64 = up[i + 1 - p..=i].iter().sum();
                    let sd: f64 = down[i + 1 - p..=i].iter().sum();
                    Some(100.0 * (su / (su + sd)))
                }
            })
            .collect()
    };

    let mfi_oracle = |h: &[f64], l: &[f64], c: &[f64], v: &[f64], p: usize| -> Vec<Option<f64>> {
        let len = c.len();
        let tp: Vec<f64> = (0..len).map(|i| (h[i] + l[i] + c[i]) / 3.0).collect();
        let mut pos_f = vec![0.0; len];
        let mut neg_f = vec![0.0; len];
        for i in 1..len {
            if tp[i].is_nan() || tp[i - 1].is_nan() || v[i].is_nan() {
                pos_f[i] = f64::NAN;
                neg_f[i] = f64::NAN;
            } else if tp[i] > tp[i - 1] {
                pos_f[i] = tp[i] * v[i];
            } else if tp[i] < tp[i - 1] {
                neg_f[i] = tp[i] * v[i];
            }
        }
        (0..len)
            .map(|i| {
                if i < p {
                    None
                } else {
                    let sp: f64 = pos_f[i + 1 - p..=i].iter().sum();
                    let sn: f64 = neg_f[i + 1 - p..=i].iter().sum();
                    let tot = sp + sn;
                    Some(if tot == 0.0 { 0.0 } else { 100.0 * (sp / tot) })
                }
            })
            .collect()
    };

    let vr_oracle = |c: &[f64], v: &[f64], p: usize| -> Vec<Option<f64>> {
        let len = c.len();
        let mut up = vec![0.0; len];
        let mut down = vec![0.0; len];
        let mut flat = vec![0.0; len];
        for i in 1..len {
            if c[i].is_nan() || c[i - 1].is_nan() || v[i].is_nan() {
                up[i] = f64::NAN;
                down[i] = f64::NAN;
                flat[i] = f64::NAN;
            } else if c[i] > c[i - 1] {
                up[i] = v[i];
            } else if c[i] < c[i - 1] {
                down[i] = v[i];
            } else {
                flat[i] = v[i];
            }
        }
        (0..len)
            .map(|i| {
                if i < p {
                    None
                } else {
                    let su: f64 = up[i + 1 - p..=i].iter().sum();
                    let sd: f64 = down[i + 1 - p..=i].iter().sum();
                    let sf: f64 = flat[i + 1 - p..=i].iter().sum();
                    Some(100.0 * ((su + 0.5 * sf) / (sd + 0.5 * sf)))
                }
            })
            .collect()
    };

    for pos in [2, 4, 9] {
        for special in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            // ULTOSC with high[pos] = special (TR = +inf, BP finite -> ratio 0.0)
            let mut h_mod = wsr_h.clone();
            h_mod[pos] = special;
            check_oracle(
                &format!("ultosc_h@pos={pos},val={special}"),
                K::UltimateOscillator { periods: [2, 3, 4] },
                &[h_mod.clone(), wsr_l.clone(), wsr_c.clone()],
                &ultosc_oracle(&h_mod, &wsr_l, &wsr_c, [2, 3, 4]),
            );

            // ULTOSC with close[pos] = special (BP = ±inf on pos == 9 -> ±inf)
            let mut c_mod = wsr_c.clone();
            c_mod[pos] = special;
            check_oracle(
                &format!("ultosc_c@pos={pos},val={special}"),
                K::UltimateOscillator { periods: [2, 3, 4] },
                &[wsr_h.clone(), wsr_l.clone(), c_mod.clone()],
                &ultosc_oracle(&wsr_h, &wsr_l, &c_mod, [2, 3, 4]),
            );

            // IMI with open[pos] = special and close[pos] = special
            let mut o_mod = wsr_o.clone();
            o_mod[pos] = special;
            check_oracle(
                &format!("imi_o@pos={pos},val={special}"),
                K::IntradayMomentum { period: 3 },
                &[o_mod.clone(), wsr_c.clone()],
                &imi_oracle(&o_mod, &wsr_c, 3),
            );
            check_oracle(
                &format!("imi_c@pos={pos},val={special}"),
                K::IntradayMomentum { period: 3 },
                &[wsr_o.clone(), c_mod.clone()],
                &imi_oracle(&wsr_o, &c_mod, 3),
            );

            // MFI with volume[pos] = special (down bar pos=2/4 -> 0.0 on +inf; up bar pos=9 -> NaN)
            let mut v_mod = wsr_v.clone();
            v_mod[pos] = special;
            check_oracle(
                &format!("mfi_v@pos={pos},val={special}"),
                K::MoneyFlowIndex { period: 3 },
                &[wsr_h.clone(), wsr_l.clone(), wsr_c.clone(), v_mod.clone()],
                &mfi_oracle(&wsr_h, &wsr_l, &wsr_c, &v_mod, 3),
            );

            // VR with volume[pos] = special
            check_oracle(
                &format!("vr_v@pos={pos},val={special}"),
                K::VolumeRatio { period: 3 },
                &[wsr_c.clone(), v_mod.clone()],
                &vr_oracle(&wsr_c, &v_mod, 3),
            );

            // CCI, Correlation, StandardDeviation: any non-finite in window yields NaN
            let cci_expected: Vec<Option<f64>> = (0..n)
                .map(|i| {
                    if i + 1 < 3 {
                        None
                    } else if (i - 2..=i).any(|j| !h_mod[j].is_finite() || !wsr_l[j].is_finite() || !wsr_c[j].is_finite()) {
                        Some(f64::NAN)
                    } else {
                        let tps: Vec<f64> = (i - 2..=i).map(|j| (h_mod[j] + wsr_l[j] + wsr_c[j]) / 3.0).collect();
                        let mean = tps.iter().sum::<f64>() / 3.0;
                        let md = tps.iter().map(|x| (x - mean).abs()).sum::<f64>() / 3.0;
                        Some(if md == 0.0 { 0.0 } else { (tps[2] - mean) / (0.015 * md) })
                    }
                })
                .collect();
            check_oracle(
                &format!("cci@pos={pos},val={special}"),
                K::CommodityChannel { period: 3 },
                &[h_mod.clone(), wsr_l.clone(), wsr_c.clone()],
                &cci_expected,
            );

            let corr_expected: Vec<Option<f64>> = (0..n)
                .map(|i| {
                    if i + 1 < 3 {
                        None
                    } else if (i - 2..=i).any(|j| !c_mod[j].is_finite() || !wsr_o[j].is_finite()) {
                        Some(f64::NAN)
                    } else {
                        let xs = &c_mod[i - 2..=i];
                        let ys = &wsr_o[i - 2..=i];
                        let mx = xs.iter().sum::<f64>() / 3.0;
                        let my = ys.iter().sum::<f64>() / 3.0;
                        let sxx: f64 = xs.iter().map(|x| (x - mx).powi(2)).sum();
                        let syy: f64 = ys.iter().map(|y| (y - my).powi(2)).sum();
                        let sxy: f64 = xs.iter().zip(ys).map(|(x, y)| (x - mx) * (y - my)).sum();
                        Some(if sxx == 0.0 || syy == 0.0 { 0.0 } else { sxy / (sxx * syy).sqrt() })
                    }
                })
                .collect();
            check_oracle(
                &format!("correl@pos={pos},val={special}"),
                K::Correlation { period: 3 },
                &[c_mod.clone(), wsr_o.clone()],
                &corr_expected,
            );
        }
    }

    // Independent IEEE 754 row-by-row formula oracles for ATR, RSI, ADX, KDJ, SAR,
    // Vortex, CHOP, CMF, Stochastic, and Beta under NaN / +inf / -inf.
    let tr_row = |h: f64, l: f64, pc: f64| -> f64 {
        let a = h - l;
        let b = (h - pc).abs();
        let c = (l - pc).abs();
        if a.is_nan() || b.is_nan() || c.is_nan() {
            f64::NAN
        } else {
            a.max(b).max(c)
        }
    };
    let wilder_step = |prev: f64, x: f64, p: f64| -> f64 {
        if prev.is_nan() || x.is_nan() {
            f64::NAN
        } else if prev.is_infinite() {
            if x.is_infinite() && prev != x { f64::NAN } else { prev }
        } else if x.is_infinite() {
            x
        } else {
            (prev * (p - 1.0) + x) / p
        }
    };

    for special in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut h_bad = wsr_h.clone();
        h_bad[3] = special;
        let mut c_bad = wsr_c.clone();
        c_bad[3] = special;

        // 1. ATR(3): Wilder smoothing of True Range
        {
            let mut expected = vec![None; n];
            let trs: Vec<f64> = (1..n).map(|i| tr_row(h_bad[i], wsr_l[i], wsr_c[i - 1])).collect();
            let mut atr = (trs[0] + trs[1] + trs[2]) / 3.0;
            expected[3] = Some(atr);
            for i in 4..n {
                atr = wilder_step(atr, trs[i - 1], 3.0);
                expected[i] = Some(atr);
            }
            check_oracle(
                &format!("atr(3)@high[3]={special}"),
                K::Volatility(VolatilityCodec::atr(3)),
                &[h_bad.clone(), wsr_l.clone(), wsr_c.clone()],
                &expected,
            );
            // Also verify close[3] injection: ATR's seed row reads close[0..=2], not close[3].
            let mut expected_c = vec![None; n];
            let trs_c: Vec<f64> = (1..n).map(|i| tr_row(wsr_h[i], wsr_l[i], c_bad[i - 1])).collect();
            let mut atr_c = (trs_c[0] + trs_c[1] + trs_c[2]) / 3.0;
            expected_c[3] = Some(atr_c);
            for i in 4..n {
                atr_c = wilder_step(atr_c, trs_c[i - 1], 3.0);
                expected_c[i] = Some(atr_c);
            }
            check_oracle(
                &format!("atr(3)@close[3]={special}"),
                K::Volatility(VolatilityCodec::atr(3)),
                &[wsr_h.clone(), wsr_l.clone(), c_bad.clone()],
                &expected_c,
            );
        }

        // 2. RSI(3): 100 * avg_gain / (avg_gain + avg_loss)
        {
            let mut expected = vec![None; n];
            let mut gains = vec![0.0; n];
            let mut losses = vec![0.0; n];
            for i in 1..n {
                let d = c_bad[i] - c_bad[i - 1];
                if d.is_nan() {
                    gains[i] = f64::NAN;
                    losses[i] = f64::NAN;
                } else if d > 0.0 {
                    gains[i] = d;
                } else if d < 0.0 {
                    losses[i] = -d;
                }
            }
            let mut avg_g = (gains[1] + gains[2] + gains[3]) / 3.0;
            let mut avg_l = (losses[1] + losses[2] + losses[3]) / 3.0;
            let rsi_val = |g: f64, l: f64| {
                let total = g + l;
                if total == 0.0 { 0.0 } else { 100.0 * g / total }
            };
            expected[3] = Some(rsi_val(avg_g, avg_l));
            for i in 4..n {
                avg_g = wilder_step(avg_g, gains[i], 3.0);
                avg_l = wilder_step(avg_l, losses[i], 3.0);
                expected[i] = Some(rsi_val(avg_g, avg_l));
            }
            check_oracle(
                &format!("rsi(3)@val={special}"),
                K::GainLoss(GainLossCodec::rsi(3)),
                &[c_bad.clone()],
                &expected,
            );
        }

        // 3. ADX(3): Wilder DM/TR -> DX -> Wilder ADX (place special at row 6 so row 5 is finite)
        {
            let mut h_adx = wsr_h.clone();
            h_adx[6] = special;
            let mut expected = vec![None; n];
            let mut pdm = vec![0.0; n];
            let mut mdm = vec![0.0; n];
            let mut tr = vec![0.0; n];
            for i in 1..n {
                let up = h_adx[i] - h_adx[i - 1];
                let dn = wsr_l[i - 1] - wsr_l[i];
                if up.is_nan() || dn.is_nan() {
                    pdm[i] = f64::NAN;
                    mdm[i] = f64::NAN;
                } else {
                    if up > dn && up > 0.0 { pdm[i] = up; }
                    if dn > up && dn > 0.0 { mdm[i] = dn; }
                }
                tr[i] = tr_row(h_adx[i], wsr_l[i], wsr_c[i - 1]);
            }
            let mut s_tr = tr[1] + tr[2];
            let mut s_p = pdm[1] + pdm[2];
            let mut s_m = mdm[1] + mdm[2];
            let dx_of = |st: f64, sp: f64, sm: f64| -> Option<f64> {
                let pdi = 100.0 * sp / st;
                let mdi = 100.0 * sm / st;
                let sum = pdi + mdi;
                if sum == 0.0 { None } else { Some(100.0 * (pdi - mdi).abs() / sum) }
            };
            let mut dxs = vec![None; n];
            for i in 3..n {
                s_tr = s_tr - s_tr / 3.0 + tr[i];
                s_p = s_p - s_p / 3.0 + pdm[i];
                s_m = s_m - s_m / 3.0 + mdm[i];
                dxs[i] = dx_of(s_tr, s_p, s_m);
            }
            let mut adx = (dxs[3].unwrap() + dxs[4].unwrap() + dxs[5].unwrap()) / 3.0;
            expected[5] = Some(adx);
            for i in 6..n {
                if let Some(dx) = dxs[i] {
                    adx = wilder_step(adx, dx, 3.0);
                }
                expected[i] = Some(adx);
            }
            check_oracle(
                &format!("adx(3)@val={special}"),
                K::Directional { line: DirectionalLine::Adx, period: 3 },
                &[h_adx, wsr_l.clone(), wsr_c.clone()],
                &expected,
            );
        }

        // 4. KDJ K(3, 2, 2, init=50.0): RSV with IEEE min/max + recursive K smoothing
        {
            let mut expected = vec![None; n];
            let mut k_val = 50.0;
            for i in 0..n {
                let hs = &h_bad[i.saturating_sub(2)..=i];
                let ls = &wsr_l[i.saturating_sub(2)..=i];
                let rsv = if hs.iter().any(|v| v.is_nan()) || ls.iter().any(|v| v.is_nan()) || wsr_c[i].is_nan() {
                    f64::NAN
                } else {
                    let hh = hs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let ll = ls.iter().copied().fold(f64::INFINITY, f64::min);
                    if hh == ll { 50.0 } else { 100.0 * (wsr_c[i] - ll) / (hh - ll) }
                };
                k_val = wilder_step(k_val, rsv, 2.0);
                expected[i] = Some(k_val);
            }
            check_oracle(
                &format!("kdj_k@val={special}"),
                K::Kdj { period_rsv: 3, period_k: 2, period_d: 2, init: 50.0, line: KdjLine::K },
                &[h_bad.clone(), wsr_l.clone(), wsr_c.clone()],
                &expected,
            );
        }

        // 5. Stochastic fast %K(3): 100 * (c - ll) / (hh - ll)
        {
            let mut expected = vec![None; n];
            for i in 2..n {
                let hs = &h_bad[i - 2..=i];
                let ls = &wsr_l[i - 2..=i];
                let k = if hs.iter().any(|v| v.is_nan()) || ls.iter().any(|v| v.is_nan()) || wsr_c[i].is_nan() {
                    f64::NAN
                } else {
                    let hh = hs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let ll = ls.iter().copied().fold(f64::INFINITY, f64::min);
                    let span = hh - ll;
                    if span == 0.0 { 0.0 } else { 100.0 * (wsr_c[i] - ll) / span }
                };
                expected[i] = Some(k);
            }
            check_oracle(
                &format!("stoch_fastk(3)@val={special}"),
                K::Stochastic { period: 3, stages: [None, None], rsi_period: None },
                &[h_bad.clone(), wsr_l.clone(), wsr_c.clone()],
                &expected,
            );
        }

        // 6. CMF(3): sum(mfm * v) / sum(v)
        {
            let mut expected = vec![None; n];
            let mfv: Vec<f64> = (0..n)
                .map(|i| {
                    let span = h_bad[i] - wsr_l[i];
                    let mfm = if h_bad[i] <= wsr_l[i] || span == 0.0 {
                        0.0
                    } else {
                        ((wsr_c[i] - wsr_l[i]) - (h_bad[i] - wsr_c[i])) / span
                    };
                    mfm * wsr_v[i]
                })
                .collect();
            for i in 2..n {
                let num: f64 = mfv[i - 2..=i].iter().sum();
                let den: f64 = wsr_v[i - 2..=i].iter().sum();
                expected[i] = Some(num / den);
            }
            check_oracle(
                &format!("cmf(3)@val={special}"),
                K::ChaikinMoneyFlow { period: 3 },
                &[h_bad.clone(), wsr_l.clone(), wsr_c.clone(), wsr_v.clone()],
                &expected,
            );
        }

        // 7. Beta(3): cov(rx, ry) / var(rx) over 1-bar returns
        {
            let mut expected = vec![None; n];
            let rx: Vec<f64> = (1..n).map(|i| (c_bad[i] - c_bad[i - 1]) / c_bad[i - 1]).collect();
            let ry: Vec<f64> = (1..n).map(|i| (wsr_o[i] - wsr_o[i - 1]) / wsr_o[i - 1]).collect();
            for i in 3..n {
                let xs = &rx[i - 3..i];
                let ys = &ry[i - 3..i];
                if xs.iter().chain(ys.iter()).any(|v| !v.is_finite()) {
                    expected[i] = Some(f64::NAN);
                } else {
                    let mx = xs.iter().sum::<f64>() / 3.0;
                    let my = ys.iter().sum::<f64>() / 3.0;
                    let sxx: f64 = xs.iter().map(|x| (x - mx).powi(2)).sum();
                    let sxy: f64 = xs.iter().zip(ys).map(|(x, y)| (x - mx) * (y - my)).sum();
                    expected[i] = Some(if sxx == 0.0 { 0.0 } else { sxy / sxx });
                }
            }
            check_oracle(
                &format!("beta(3)@val={special}"),
                K::Beta { period: 3 },
                &[c_bad.clone(), wsr_o.clone()],
                &expected,
            );
        }

        // 8 & 9. Vortex(3) (+VI and -VI) and CHOP(3) via batch indicator entries
        {
            let mut budget = MemoryBudget::tracked();
            let ch = Column::f64(h_bad.clone());
            let cl = Column::f64(wsr_l.clone());
            let cc = Column::f64(wsr_c.clone());
            let vi_pos = volas_compute::indicators::vortex(&ch, &cl, &cc, 3, true, 0, opt, &mut budget).unwrap();
            let vi_neg = volas_compute::indicators::vortex(&ch, &cl, &cc, 3, false, 0, opt, &mut budget).unwrap();
            let chop = volas_compute::indicators::chop(&ch, &cl, &cc, 3, 0, opt, &mut budget).unwrap();

            for i in 0..n {
                if i < 3 {
                    assert!(!vi_pos.is_valid(i), "vortex+ warmup row {i}");
                    assert!(!vi_neg.is_valid(i), "vortex- warmup row {i}");
                    assert!(!chop.is_valid(i), "chop warmup row {i}");
                    continue;
                }
                let sum_tr: f64 = (i - 2..=i).map(|j| tr_row(h_bad[j], wsr_l[j], wsr_c[j - 1])).sum();
                let sum_vmp: f64 = (i - 2..=i).map(|j| (h_bad[j] - wsr_l[j - 1]).abs()).sum();
                let sum_vmm: f64 = (i - 2..=i).map(|j| (wsr_l[j] - h_bad[j - 1]).abs()).sum();
                assert_row_eq(&format!("vortex+(3)@val={special}"), "batch", i, Some(vi_pos.get_f64(i)), Some(sum_vmp / sum_tr));
                assert_row_eq(&format!("vortex-(3)@val={special}"), "batch", i, Some(vi_neg.get_f64(i)), Some(sum_vmm / sum_tr));

                let hs = &h_bad[i - 2..=i];
                let ls = &wsr_l[i - 2..=i];
                let chop_want = if hs.iter().any(|v| v.is_nan()) || ls.iter().any(|v| v.is_nan()) || sum_tr.is_nan() {
                    f64::NAN
                } else {
                    let hh = hs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let ll = ls.iter().copied().fold(f64::INFINITY, f64::min);
                    100.0 * (sum_tr / (hh - ll)).log10() / (3.0_f64).log10()
                };
                assert_row_eq(&format!("chop(3)@val={special}"), "batch", i, Some(chop.get_f64(i)), Some(chop_want));
            }
        }
    }

    // 10. SAR(0.02, 0.2): independent textbook parabolic SAR oracle on an uptrend with +inf high
    {
        let h_sar = vec![10.0, 11.0, 12.0, 13.0, 14.0, f64::INFINITY, 16.0, 17.0, 18.0];
        let l_sar = vec![9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0];
        let m = h_sar.len();
        let mut expected = vec![None; m];
        let mut sar = l_sar[0];
        let mut ep = h_sar[1];
        let mut af = 0.02_f64;
        for i in 1..m {
            expected[i] = Some(sar);
            if h_sar[i] > ep {
                ep = h_sar[i];
                af = (af + 0.02).min(0.2);
            }
            let mut next = sar + af * (ep - sar);
            if i >= 2 && next > l_sar[i - 1] { next = l_sar[i - 1]; }
            if next > l_sar[i] { next = l_sar[i]; }
            sar = next;
        }
        check_oracle(
            "sar(0.02,0.2)@pos_inf_uptrend",
            K::Sar { acceleration: 0.02, maximum: 0.2 },
            &[h_sar, l_sar],
            &expected,
        );
    }
}
