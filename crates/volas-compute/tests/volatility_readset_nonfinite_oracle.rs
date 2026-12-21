//! Single-row non-finite injection tests for ATR, NATR, and Supertrend against
//! independent IEEE 754 oracles, verifying row-0, warmup, seed-row, and post-seed
//! read sets across batch, capture_pass, advance_row, and advance_scalar_words.

use volas_compute::metadata::VolatilityCodec;
use volas_compute::resume::{IndicatorCodec, IndicatorKernel as K, StepOutcome};
use volas_compute::{Clock, IndicatorOptions};
use volas_core::budget::MemoryBudget;
use volas_core::Column;

fn sample_ohlc(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut high = Vec::with_capacity(n);
    let mut low = Vec::with_capacity(n);
    let mut close = Vec::with_capacity(n);
    for i in 0..n {
        let c = 100.0 + 7.5 * (i as f64 * 0.41).sin() + (i % 5) as f64;
        let h = c + 2.0 + (i % 3) as f64;
        let l = c - 1.5 - (i % 2) as f64;
        high.push(h);
        low.push(l);
        close.push(c);
    }
    (high, low, close)
}

fn tr_ieee(high: f64, low: f64, prev_close: f64) -> f64 {
    if high.is_nan() || low.is_nan() || prev_close.is_nan() {
        return f64::NAN;
    }
    let mut tr = high - low;
    for gap in [(prev_close - high).abs(), (prev_close - low).abs()] {
        if gap > tr {
            tr = gap;
        }
    }
    tr
}

fn wilder_ieee(prev: f64, x: f64, period: f64) -> f64 {
    if prev.is_nan() || x.is_nan() {
        f64::NAN
    } else if prev.is_infinite() {
        if x.is_infinite() && prev != x {
            f64::NAN
        } else {
            prev
        }
    } else if x.is_infinite() {
        x
    } else {
        (prev * (period - 1.0) + x) / period
    }
}

fn atr_series_ieee(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Vec<Option<f64>> {
    let n = close.len();
    let mut out = vec![None; n];
    if period == 0 || n <= period {
        return out;
    }
    let tr: Vec<f64> = (0..n)
        .map(|i| if i == 0 { f64::NAN } else { tr_ieee(high[i], low[i], close[i - 1]) })
        .collect();
    if period == 1 {
        for i in 1..n {
            out[i] = Some(tr[i]);
        }
        return out;
    }
    let mut sum = 0.0;
    for &t in &tr[1..=period] {
        sum += t;
    }
    let mut atr = sum / period as f64;
    out[period] = Some(atr);
    for i in (period + 1)..n {
        atr = wilder_ieee(atr, tr[i], period as f64);
        out[i] = Some(atr);
    }
    out
}

fn natr_series_ieee(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Vec<Option<f64>> {
    atr_series_ieee(high, low, close, period)
        .into_iter()
        .enumerate()
        .map(|(i, v)| {
            v.map(|atr| {
                if close[i] == 0.0 && !atr.is_nan() {
                    0.0
                } else {
                    (atr / close[i]) * 100.0
                }
            })
        })
        .collect()
}

fn supertrend_series_ieee(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    period: usize,
    mult: f64,
    direction_line: bool,
) -> Vec<Option<f64>> {
    let n = close.len();
    let atr = atr_series_ieee(high, low, close, period);
    let mut out = vec![None; n];
    let mut state: Option<(f64, f64, f64)> = None;
    for i in 0..n {
        let Some(a) = atr[i] else { continue };
        let mid = high[i] * 0.5 + low[i] * 0.5;
        let raw_upper = mid + mult * a;
        let raw_lower = mid - mult * a;
        let next = match state {
            None => {
                let dir = if a.is_nan() || high[i].is_nan() || low[i].is_nan() {
                    f64::NAN
                } else {
                    -1.0
                };
                (dir, raw_upper, raw_lower)
            }
            Some((prev_dir, prev_upper, prev_lower)) => {
                let prior = close[i - 1];
                let upper = if prior.is_nan() || raw_upper.is_nan() || prev_upper.is_nan() {
                    f64::NAN
                } else if raw_upper < prev_upper || prior > prev_upper {
                    raw_upper
                } else {
                    prev_upper
                };
                let lower = if prior.is_nan() || raw_lower.is_nan() || prev_lower.is_nan() {
                    f64::NAN
                } else if raw_lower > prev_lower || prior < prev_lower {
                    raw_lower
                } else {
                    prev_lower
                };
                let dir = if prev_dir.is_nan() || close[i].is_nan() {
                    f64::NAN
                } else if prev_dir < 0.0 {
                    if upper.is_nan() {
                        f64::NAN
                    } else if close[i] > upper {
                        1.0
                    } else {
                        -1.0
                    }
                } else if lower.is_nan() {
                    f64::NAN
                } else if close[i] < lower {
                    -1.0
                } else {
                    1.0
                };
                (dir, upper, lower)
            }
        };
        state = Some(next);
        let (dir, upper, lower) = next;
        let val = if dir.is_nan() {
            f64::NAN
        } else if direction_line {
            dir
        } else if dir > 0.0 {
            lower
        } else {
            upper
        };
        out[i] = Some(val);
    }
    out
}

fn col_values(col: &Column) -> Vec<Option<f64>> {
    (0..col.len())
        .map(|r| col.is_valid(r).then(|| col.get_f64(r)))
        .collect()
}

fn same_bits(a: Option<f64>, b: Option<f64>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()),
        _ => false,
    }
}

fn assert_matches_oracle(tag: &str, got: &[Option<f64>], want: &[Option<f64>]) {
    assert_eq!(got.len(), want.len(), "{tag}: length mismatch");
    for (row, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        match (g, w) {
            (None, None) => {}
            (Some(a), Some(b)) if a.is_nan() && b.is_nan() => {}
            (Some(a), Some(b)) if a.is_infinite() && b.is_infinite() => {
                assert_eq!(a.is_sign_positive(), b.is_sign_positive(), "{tag} row {row}: inf sign");
            }
            (Some(a), Some(b)) if a.is_finite() && b.is_finite() => {
                let tol = 1e-11 * b.abs().max(1.0);
                assert!(
                    (a - b).abs() <= tol,
                    "{tag} row {row}: got {a:?}, oracle {b:?}"
                );
            }
            _ => panic!("{tag} row {row}: got {g:?}, oracle {w:?}"),
        }
    }
}

fn assert_batch_resume_and_words_agree(
    tag: &str,
    codec: &IndicatorCodec,
    high: &[f64],
    low: &[f64],
    close: &[f64],
    oracle: &[Option<f64>],
) {
    let n = close.len();
    let cols = [
        Column::f64(high.to_vec()),
        Column::f64(low.to_vec()),
        Column::f64(close.to_vec()),
    ];
    let refs: Vec<&Column> = cols.iter().collect();
    let mut budget = MemoryBudget::tracked();
    let ws_budget = MemoryBudget::with_cap(64 << 20);
    let mut res = ws_budget.try_reserve(0, "volatility-readset-oracle").unwrap();

    let batch = col_values(&codec.column(&refs, volas_core::PhysicalRow(0), &mut budget).unwrap());
    assert_matches_oracle(tag, &batch, oracle);

    let pass = col_values(
        &codec
            .prepare_capture(volas_compute::CaptureRequest {
                input: volas_compute::IndicatorInput {
                    columns: &refs,
                    origin: volas_core::PhysicalRow(0),
                },
                rows: volas_core::PhysicalRow(0)..volas_core::PhysicalRow(n),
                marks: &[],
                initial: None,
            })
            .unwrap()
            .capture(&mut res)
            .unwrap()
            .values,
    );
    for row in 0..n {
        assert!(
            same_bits(batch[row], pass[row]),
            "{tag} capture_pass row {row}: batch {:?} vs pass {:?}",
            batch[row],
            pass[row]
        );
    }

    for split in 0..n {
        let before = codec.capture(&refs, 0, 0..split, &mut res).unwrap();
        let mut words = vec![0.0; before.word_len()];
        codec.write_words(&before, &mut words).unwrap();
        let mut state = codec.restore(&words, &mut res).unwrap();
        let mut cur = words;
        for row in split..n {
            let rin = [Some(high[row]), Some(low[row]), Some(close[row])];
            let StepOutcome::Value(got) = codec
                .advance_row(&mut state, row, &rin, Clock::Observations, &mut res)
                .unwrap()
            else {
                panic!("{tag} split {split} row {row}: unexpected non-value outcome");
            };
            assert!(
                same_bits(got, batch[row]),
                "{tag} advance_row split {split} row {row}: got {got:?} vs batch {:?}",
                batch[row]
            );

            let wl = codec.state_words_for_prefix(row + 1).unwrap();
            let mut cand = vec![0.0; wl];
            let mut s_cur = codec.restore(&cur, &mut res).unwrap();
            let StepOutcome::Value(got_words) = codec
                .advance_row(&mut s_cur, row, &rin, Clock::Observations, &mut res)
                .unwrap()
            else {
                panic!("{tag} words split {split} row {row}: unexpected non-value outcome");
            };
            codec.write_words(&s_cur, &mut cand).unwrap();
            assert!(
                same_bits(got_words, batch[row]),
                "{tag} advance_scalar_words split {split} row {row}: got {got_words:?} vs batch {:?}",
                batch[row]
            );
            cur = cand;
        }
    }
    drop(res);
    assert_eq!(ws_budget.report().reserved_bytes, 0);
}

#[test]
fn single_row_nonfinite_injection_at_every_row_matches_ieee_oracle_across_paths() {
    let n = 10;
    let (base_h, base_l, base_c) = sample_ohlc(n);
    type VolatilityOracle = Box<dyn Fn(&[f64], &[f64], &[f64]) -> Vec<Option<f64>>>;
    let specs: Vec<(&str, VolatilityCodec, VolatilityOracle)> = vec![
        ("atr(3)", VolatilityCodec::atr(3), Box::new(|h, l, c| atr_series_ieee(h, l, c, 3))),
        ("atr(1)", VolatilityCodec::atr(1), Box::new(|h, l, c| atr_series_ieee(h, l, c, 1))),
        ("natr(3)", VolatilityCodec::natr(3), Box::new(|h, l, c| natr_series_ieee(h, l, c, 3))),
        ("natr(1)", VolatilityCodec::natr(1), Box::new(|h, l, c| natr_series_ieee(h, l, c, 1))),
        (
            "supertrend(3)",
            VolatilityCodec::supertrend(3, 3.0, false),
            Box::new(|h, l, c| supertrend_series_ieee(h, l, c, 3, 3.0, false)),
        ),
        (
            "supertrend_dir(3)",
            VolatilityCodec::supertrend(3, 3.0, true),
            Box::new(|h, l, c| supertrend_series_ieee(h, l, c, 3, 3.0, true)),
        ),
        (
            "supertrend(1)",
            VolatilityCodec::supertrend(1, 3.0, false),
            Box::new(|h, l, c| supertrend_series_ieee(h, l, c, 1, 3.0, false)),
        ),
    ];

    for (name, vcodec, oracle_fn) in &specs {
        let codec = IndicatorCodec::new(K::Volatility(*vcodec), IndicatorOptions::default()).unwrap();
        for slot in 0..3 {
            for row in 0..n {
                for special in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                    let mut h = base_h.clone();
                    let mut l = base_l.clone();
                    let mut c = base_c.clone();
                    match slot {
                        0 => h[row] = special,
                        1 => l[row] = special,
                        _ => c[row] = special,
                    }
                    let oracle = oracle_fn(&h, &l, &c);
                    let tag = format!("{name} slot={slot} row={row} val={special}");
                    assert_batch_resume_and_words_agree(&tag, &codec, &h, &l, &c, &oracle);
                }
            }
        }
    }
}

#[test]
fn natr_zero_over_zero_row_does_not_poison_subsequent_finite_rows() {
    let h = [0.0, 0.0, 0.0, 0.0, 12.0, 14.0, 15.0];
    let l = [0.0, 0.0, 0.0, 0.0, 8.0, 10.0, 11.0];
    let c = [0.0, 0.0, 0.0, 0.0, 10.0, 12.0, 13.0];
    let codec = IndicatorCodec::new(
        K::Volatility(VolatilityCodec::natr(3)),
        IndicatorOptions::default(),
    )
    .unwrap();
    let oracle = natr_series_ieee(&h, &l, &c, 3);
    assert_eq!(oracle[3], Some(0.0));
    assert!(oracle[4].unwrap().is_finite() && oracle[4].unwrap() > 0.0);
    assert_batch_resume_and_words_agree("natr(3) 0/0 recovery", &codec, &h, &l, &c, &oracle);
}
