use volas_compute::metadata::{
    BollLine, DirectionalLine, FiniteComposition, GainLossCodec, KdjLine, MaStage,
    Momentum, SmoothingCodec, VolatilityCodec,
};
use volas_compute::resume::{IndicatorCodec, IndicatorKernel as K, StepOutcome};
use volas_compute::{kernels, Clock, IndicatorOptions};
use volas_core::budget::MemoryBudget;
use volas_core::{Column, Reduction};

fn assert_row_eq(name: &str, mode: &str, row: usize, got: Option<f64>, want: Option<f64>) {
    match (got, want) {
        (None, None) => {}
        (Some(g), Some(w)) => {
            let ok = (g.is_nan() && w.is_nan())
                || (g.is_infinite() && w.is_infinite() && g.is_sign_negative() == w.is_sign_negative())
                || (g.is_finite() && w.is_finite() && (g - w).abs() <= 1e-11 * w.abs().max(1.0));
            assert!(ok, "{name} [{mode}] row {row}: got {g:?}, want {w:?}");
        }
        _ => panic!("{name} [{mode}] row {row}: got {got:?}, want {want:?}"),
    }
}

fn check_codec_vs_oracle(
    name: &str,
    kernel: K,
    inputs: &[Vec<f64>],
    expected: &[Option<f64>],
) {
    let cols: Vec<Column> = inputs.iter().map(|v| Column::f64(v.clone())).collect();
    let refs: Vec<&Column> = cols.iter().collect();
    let opt = IndicatorOptions::default();
    let codec = IndicatorCodec::new(kernel, opt).unwrap();
    let budget = MemoryBudget::with_cap(8 << 20);
    let mut sink = budget.try_reserve(0, "oracle workspace").unwrap();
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

fn tr_oracle(h: &[f64], l: &[f64], c: &[f64]) -> Vec<Option<f64>> {
    let mut out = vec![None];
    for i in 1..c.len() {
        let mut r = h[i] - l[i];
        let a = (c[i - 1] - h[i]).abs();
        if a > r { r = a; }
        let b = (c[i - 1] - l[i]).abs();
        if b > r { r = b; }
        if h[i].is_nan() || l[i].is_nan() || c[i - 1].is_nan() { r = f64::NAN; }
        out.push(Some(r));
    }
    out
}

fn rsv_oracle(h: &[f64], l: &[f64], c: &[f64]) -> Vec<Option<f64>> {
    (0..c.len())
        .map(|i| {
            let (hi, lo, cl) = (h[i], l[i], c[i]);
            if hi.is_nan() || lo.is_nan() || cl.is_nan() {
                Some(f64::NAN)
            } else if hi == lo {
                Some(0.0)
            } else {
                Some((cl - lo) / (hi - lo) * 100.0)
            }
        })
        .collect()
}

fn rsi_one_oracle(c: &[f64]) -> Vec<Option<f64>> {
    let mut out = vec![None];
    for i in 1..c.len() {
        let d = c[i] - c[i - 1];
        let v = if d.is_nan() {
            f64::NAN
        } else {
            let (gain, loss) = if d < 0.0 { (0.0, -d) } else { (d, 0.0) };
            let total = gain + loss;
            if total == 0.0 { 0.0 } else { gain / total * 100.0 }
        };
        out.push(Some(v));
    }
    out
}

fn cmo_one_oracle(c: &[f64]) -> Vec<Option<f64>> {
    let mut out = vec![None];
    for i in 1..c.len() {
        let d = c[i] - c[i - 1];
        let v = if d.is_nan() {
            f64::NAN
        } else {
            let (gain, loss) = if d < 0.0 { (0.0, -d) } else { (d, 0.0) };
            let total = gain + loss;
            if total == 0.0 { 0.0 } else { (gain - loss) / total * 100.0 }
        };
        out.push(Some(v));
    }
    out
}

#[test]
fn period_one_identity_oracle_all_kernels() {
    let base_c = vec![10.0, 12.0, 11.0, 14.0, 13.0, 16.0, 15.0];
    let base_h = vec![12.0, 14.0, 13.0, 16.0, 15.0, 18.0, 17.0];
    let base_l = vec![8.0, 10.0, 9.0, 12.0, 11.0, 14.0, 13.0];
    let base_v = vec![100.0, 200.0, 150.0, 300.0, 250.0, 400.0, 350.0];
    let n = base_c.len();

    for pos in [0, n / 2, n - 1] {
        for special in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut c = base_c.clone();
            let mut h = base_h.clone();
            let l = base_l.clone();
            let v = base_v.clone();
            c[pos] = special;
            h[pos] = special;

            let id_c: Vec<Option<f64>> = c.iter().map(|&x| Some(x + 0.0)).collect();
            let boll_c: Vec<Option<f64>> = c
                .iter()
                .map(|&x| Some(if x.is_finite() { x + 0.0 } else { f64::NAN }))
                .collect();
            let diff_self: Vec<Option<f64>> = c.iter().map(|&x| Some(x - x)).collect();
            let t3_one: Vec<Option<f64>> = c
                .iter()
                .map(|&x| {
                    let a = 0.7_f64;
                    let c1 = -a * a * a;
                    let c2 = 3.0 * a * a + 3.0 * a * a * a;
                    let c3 = -6.0 * a * a - 3.0 * a - 3.0 * a * a * a;
                    let c4 = 1.0 + 3.0 * a + a * a * a + 3.0 * a * a;
                    Some(c1 * x + c2 * x + c3 * x + c4 * x)
                })
                .collect();
            let tr = tr_oracle(&h, &l, &c);
            let natr: Vec<Option<f64>> = tr
                .iter()
                .enumerate()
                .map(|(i, t)| t.map(|tv| if c[i] == 0.0 { 0.0 } else { tv / c[i] * 100.0 }))
                .collect();
            let efi: Vec<Option<f64>> = std::iter::once(None)
                .chain((1..n).map(|i| Some((c[i] - c[i - 1]) * v[i])))
                .collect();
            let rsv = rsv_oracle(&h, &l, &c);
            let willr: Vec<Option<f64>> = (0..n)
                .map(|i| {
                    let (hi, lo, cl) = (h[i], l[i], c[i]);
                    if hi.is_nan() || lo.is_nan() || cl.is_nan() {
                        Some(f64::NAN)
                    } else if hi == lo {
                        Some(0.0)
                    } else {
                        Some(-100.0 * (hi - cl) / (hi - lo))
                    }
                })
                .collect();
            let rsi = rsi_one_oracle(&c);
            let cmo = cmo_one_oracle(&c);
            let mom: Vec<Option<f64>> = std::iter::once(None)
                .chain((1..n).map(|i| Some(c[i] - c[i - 1])))
                .collect();
            let rocr: Vec<Option<f64>> = std::iter::once(None)
                .chain((1..n).map(|i| Some(c[i] / c[i - 1])))
                .collect();
            let idx_c: Vec<Option<f64>> = (0..n).map(|i| Some(if c[i].is_nan() { f64::NAN } else { i as f64 })).collect();

            type OracleCase<'a> = (&'a str, K, Vec<Vec<f64>>, Vec<Option<f64>>);
            let cases: Vec<OracleCase<'_>> = vec![
                ("sma(1)", K::MovingAverage(MaStage::new(1, 0).unwrap()), vec![c.clone()], id_c.clone()),
                ("ema(1)", K::Smoothing(SmoothingCodec::ema(1)), vec![c.clone()], id_c.clone()),
                ("smma(1)", K::Smoothing(SmoothingCodec::wilder(1)), vec![c.clone()], id_c.clone()),
                ("wma(1)", K::MovingAverage(MaStage::new(1, 2).unwrap()), vec![c.clone()], id_c.clone()),
                ("dema(1)", K::MovingAverage(MaStage::new(1, 3).unwrap()), vec![c.clone()], id_c.clone()),
                ("tema(1)", K::MovingAverage(MaStage::new(1, 4).unwrap()), vec![c.clone()], id_c.clone()),
                ("trima(1)", K::MovingAverage(MaStage::new(1, 5).unwrap()), vec![c.clone()], id_c.clone()),
                ("t3(1)", K::Tillson { period: 1, vfactor: 0.7 }, vec![c.clone()], t3_one),
                ("hma(1)", K::FiniteComposition(FiniteComposition::hma(1).unwrap()), vec![c.clone()], id_c.clone()),
                ("bbi(1,1,1,1)", K::FiniteComposition(FiniteComposition::bbi([1, 1, 1, 1]).unwrap()), vec![c.clone()], id_c.clone()),
                ("vwma(1)", K::VolumeWeightedAverage { period: 1 }, vec![c.clone(), v.clone()], id_c.clone()),
                ("sum(1)", K::WindowReduction { period: 1, reduction: Reduction::Sum }, vec![c.clone()], id_c.clone()),
                ("min(1)", K::WindowReduction { period: 1, reduction: Reduction::Min }, vec![c.clone()], id_c.clone()),
                ("max(1)", K::WindowReduction { period: 1, reduction: Reduction::Max }, vec![c.clone()], id_c.clone()),
                ("maxindex(1)", K::ExtremeIndex { period: 1, maximum: true }, vec![c.clone()], idx_c.clone()),
                ("minindex(1)", K::ExtremeIndex { period: 1, maximum: false }, vec![c.clone()], idx_c),
                ("boll_upper(1)", K::Bollinger { period: 1, times: 2.0, line: BollLine::Upper }, vec![c.clone()], boll_c.clone()),
                ("boll_lower(1)", K::Bollinger { period: 1, times: 2.0, line: BollLine::Lower }, vec![c.clone()], boll_c),
                ("apo_sma(1,1)", K::FiniteComposition(FiniteComposition::difference(MaStage::new(1, 0).unwrap(), MaStage::new(1, 0).unwrap(), None, false).unwrap()), vec![c.clone()], diff_self.clone()),
                ("apo_ema(1,1)", K::MovingAverageDifference { fast: MaStage::new(1, 1).unwrap(), slow: MaStage::new(1, 1).unwrap(), signal: None, histogram: false }, vec![c.clone()], diff_self.clone()),
                ("macd(1,1,1)", K::Macd { fast: 1, slow: 1, signal: None, histogram: false }, vec![c.clone()], diff_self),
                ("atr(1)", K::Volatility(VolatilityCodec::atr(1)), vec![h.clone(), l.clone(), c.clone()], tr),
                ("natr(1)", K::Volatility(VolatilityCodec::natr(1)), vec![h.clone(), l.clone(), c.clone()], natr),
                ("efi(1)", K::ElderForce { period: 1 }, vec![c.clone(), v.clone()], efi),
                ("kdj_k(1,1)", K::Kdj { period_rsv: 1, period_k: 1, period_d: 1, init: 50.0, line: KdjLine::K }, vec![h.clone(), l.clone(), c.clone()], rsv.clone()),
                ("kdj_d(1,1,1)", K::Kdj { period_rsv: 1, period_k: 1, period_d: 1, init: 50.0, line: KdjLine::D }, vec![h.clone(), l.clone(), c.clone()], rsv.clone()),
                ("kdj_j(1,1,1)", K::Kdj { period_rsv: 1, period_k: 1, period_d: 1, init: 50.0, line: KdjLine::J }, vec![h.clone(), l.clone(), c.clone()], rsv.clone()),
                ("willr(1)", K::WilliamsR { period: 1 }, vec![h.clone(), l.clone(), c.clone()], willr),
                ("rsi(1)", K::GainLoss(GainLossCodec::rsi(1)), vec![c.clone()], rsi),
                ("cmo(1)", K::GainLoss(GainLossCodec::cmo(1)), vec![c.clone()], cmo),
                ("mom(1)", K::LaggedMomentum { period: 1, metric: Momentum::Mom }, vec![c.clone()], mom),
                ("rocr(1)", K::LaggedMomentum { period: 1, metric: Momentum::Rocr }, vec![c.clone()], rocr),
                ("plus_dm(1)", K::Directional { line: DirectionalLine::PlusMovement, period: 1 }, vec![h.clone(), l.clone()], {
                    let mut out = vec![None];
                    for i in 1..n {
                        let up = h[i] - h[i - 1];
                        let dn = l[i - 1] - l[i];
                        let dm = if up.is_nan() || dn.is_nan() { f64::NAN } else if up > 0.0 && up > dn { up } else { 0.0 };
                        out.push(Some(dm));
                    }
                    out
                }),
            ];

            for (name, kernel, inputs, expected) in cases {
                check_codec_vs_oracle(&format!("{name}@pos={pos},val={special}"), kernel, &inputs, &expected);
            }

            // Compare initialized EWM and RSV to their period-one identities.
            let col_c = Column::f64(c.clone());
            let col_h = Column::f64(h.clone());
            let col_l = Column::f64(l.clone());
            let mut budget = MemoryBudget::with_cap(16 << 20);
            for init in [50.0, f64::NAN, f64::INFINITY] {
                let got = kernels::ewma_with_init(&col_c, 1, init, IndicatorOptions::default(), &mut budget).unwrap();
                for (row, &want) in id_c.iter().enumerate() {
                    assert_row_eq(&format!("ewma_with_init(1,{init})"), "batch", row, got.is_valid(row).then(|| got.get_f64(row)), want);
                }
            }
            let rsv_col = IndicatorCodec::new(K::Rsv { period: 1 }, IndicatorOptions::default()).unwrap()
                .column(&[&col_h, &col_l, &col_c], volas_core::PhysicalRow(0), &mut budget).unwrap();
            for (row, &want) in rsv.iter().enumerate() {
                assert_row_eq("rsv(1)", "batch", row, rsv_col.is_valid(row).then(|| rsv_col.get_f64(row)), want);
            }
        }
    }
}
