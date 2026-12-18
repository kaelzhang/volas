//! Decoder-boundary tests for scale and seed-residual encodings (`IndicatorCodec::decode_state`).
//!
//! Covers all 8 malformed scale encodings across 10 ratio directives, adaptive
//! KAMA/MAMA PPO dual & pre-seed decay scale refusals, all 7 malformed
//! seed-residual triples on `ema:5` and `trix:5`, plus the positive maximum-scale
//! (`2^62 + 4096`) decode-and-step exactness tests for `natr:2`, `kcw:3,2,1`,
//! `ppo:3,4,1`, and `trix:3`.

mod support;

use support::{
    assert_invalid_state, capture_record, price_walk, with_budget, HILBERT_CORE, KAMA_ACTIVITY,
    MASS_CASCADE_CURSOR, SMOOTH_SCALE, SMOOTH_SEED_RESIDUAL, SMOOTH_STAGE, WINDOW_SUMMARY,
};
use volas_compute::metadata::{RecursivePpo, SmoothingCodec, VolatilityCodec};
use volas_compute::resume::{IndicatorCodec, IndicatorInput, IndicatorKernel, IndicatorStep};
use volas_compute::IndicatorOptions;
use volas_core::{Column, Scalar};

fn codec(kernel: IndicatorKernel) -> IndicatorCodec {
    IndicatorCodec::new(kernel, IndicatorOptions::default()).expect("valid codec")
}

#[derive(Clone, Copy)]
enum Inputs {
    Close,
    Hl,
    Hlc,
}

fn build_hlc(close_vals: &[f64]) -> (Column, Column, Column) {
    let high = Column::f64(close_vals.iter().map(|v| v + 1.0).collect());
    let low = Column::f64(close_vals.iter().map(|v| v - 1.0).collect());
    let close = Column::f64(close_vals.to_vec());
    (high, low, close)
}

#[test]
fn recursive_ratio_refuses_all_eight_malformed_checkpoint_scales() {
    let n = 60;
    let close_vals = price_walk(n, 11);
    let (high, low, close) = build_hlc(&close_vals);
    let pow32 = (1_u64 << 32) as f64;
    let pow30 = (1_u64 << 30) as f64;

    let invalid_scales: [[f64; 2]; 8] = [
        [f64::NAN, 0.0],
        [f64::INFINITY, 0.0],
        [-512.0, 0.0],
        [1.5, 0.0],
        [513.0, 0.0],
        [pow32, 0.0],
        [pow32 - 512.0, pow32 - 1.0], // Canonically encoded exponent -512
        [4608.0, pow30],              // First 512-bit block above 2^62 + 4096
    ];

    let cases: Vec<(&str, IndicatorKernel, Inputs, Vec<isize>)> = vec![
        (
            "stoch_momentum:1,3",
            IndicatorKernel::StochasticMomentum { period: 1, smoothing: 3, signal: None },
            Inputs::Hlc,
            vec![-2],
        ),
        (
            "stoch_momentum.signal:1,3,2",
            IndicatorKernel::StochasticMomentum { period: 1, smoothing: 3, signal: Some(2) },
            Inputs::Hlc,
            vec![-3 - (SMOOTH_STAGE as isize) - 2, (SMOOTH_SCALE as isize) - (SMOOTH_STAGE as isize)],
        ),
        (
            "tsi:3,3",
            IndicatorKernel::Tsi { long: 3, short: 3 },
            Inputs::Close,
            (0..4).map(|stage| (1 + stage * SMOOTH_STAGE + SMOOTH_SCALE) as isize).collect(),
        ),
        (
            "trix:3",
            IndicatorKernel::Trix { period: 3 },
            Inputs::Close,
            (0..3).map(|stage| (stage * SMOOTH_STAGE + SMOOTH_SCALE) as isize).collect(),
        ),
        (
            "mass_index:25",
            IndicatorKernel::MassIndex { period: 25 },
            Inputs::Hl,
            (0..2).map(|stage| (MASS_CASCADE_CURSOR + stage * SMOOTH_STAGE + SMOOTH_SCALE) as isize).collect(),
        ),
        (
            "kcw:3,2,1",
            IndicatorKernel::Volatility(VolatilityCodec::width(3, 2, 1.0)),
            Inputs::Hlc,
            vec![(SMOOTH_STAGE + 10) as isize, SMOOTH_SCALE as isize],
        ),
        (
            "natr:2",
            IndicatorKernel::Volatility(VolatilityCodec::natr(2)),
            Inputs::Hlc,
            vec![4],
        ),
        (
            "ppo:3,4,1",
            IndicatorKernel::RecursivePpo(RecursivePpo::new(3, 4, 1).expect("ppo ema")),
            Inputs::Close,
            vec![SMOOTH_SCALE as isize, (SMOOTH_STAGE + SMOOTH_SCALE) as isize],
        ),
        (
            "ppo:2,3,6",
            IndicatorKernel::RecursivePpo(RecursivePpo::new(2, 3, 6).expect("ppo kama")),
            Inputs::Close,
            vec![
                (WINDOW_SUMMARY + 2) as isize,
                (KAMA_ACTIVITY + 2 * WINDOW_SUMMARY + 2 * 3 + 1 + 2) as isize,
            ],
        ),
        (
            "ppo:1,5,7",
            IndicatorKernel::RecursivePpo(RecursivePpo::new(1, 5, 7).expect("ppo mama")),
            Inputs::Close,
            vec![(41 + HILBERT_CORE - 2) as isize, -2],
        ),
    ];

    assert_eq!(cases.len(), 10);

    with_budget(Some(8 << 20), |ws| {
        for (label, kernel, inputs, scale_offsets) in cases {
            let c = codec(kernel);
            let cols: Vec<&Column> = match inputs {
                Inputs::Close => vec![&close],
                Inputs::Hl => vec![&high, &low],
                Inputs::Hlc => vec![&high, &low, &close],
            };
            let base = capture_record(&c, &cols, 0, 0..n, ws);
            let body_len = base.body().len() as isize;
            let body_start = base.body_offset();

            for offset in scale_offsets {
                let rel = if offset >= 0 { offset as usize } else { (body_len + offset) as usize };
                let pos = body_start + rel;
                assert_eq!(
                    base.words[pos], 0.0,
                    "{label}: expected zero scale low word at body[{rel}]"
                );
                let tag = base.words[pos + 1];

                for (idx, invalid) in invalid_scales.iter().enumerate() {
                    let mut forged = base.clone();
                    forged.words[pos] = invalid[0];
                    forged.words[pos + 1] = invalid[1] + tag;
                    assert_invalid_state(
                        c.decode_state(&forged.pack(), ws),
                        &format!("{label} scale_offset={offset} invalid_case={idx}"),
                    );
                }
            }
        }
    });
}

#[test]
fn adaptive_ppo_refuses_dual_or_pre_seed_decay_scale() {
    let n = 60;
    let close = Column::f64(price_walk(n, 11));
    let pow32 = (1_u64 << 32) as f64;

    with_budget(Some(4 << 20), |ws| {
        // 1. KAMA PPO (ppo:2,3,6): no live average + nonzero decay scale.
        let kama_codec = codec(IndicatorKernel::RecursivePpo(
            RecursivePpo::new(2, 3, 6).expect("ppo kama"),
        ));
        let mut kama_rec = capture_record(&kama_codec, &[&close], 0, 0..n, ws);
        let slow = WINDOW_SUMMARY + KAMA_ACTIVITY + 2 * 3 + 1;
        let decay = slow + WINDOW_SUMMARY + 2;
        assert_eq!(kama_rec.body()[slow], 4.0);
        assert_eq!(kama_rec.body()[decay], 0.0);
        kama_rec.body_mut()[slow + WINDOW_SUMMARY] = 0.0; // no live average
        kama_rec.body_mut()[decay] = 512.0;
        assert_invalid_state(
            kama_codec.decode_state(&kama_rec.pack(), ws),
            "ppo:2,3,6 KAMA no-live-avg + nonzero decay",
        );

        // 2. MAMA PPO (ppo:1,5,7): dual scale and pre-seed scale.
        let mama_codec = codec(IndicatorKernel::RecursivePpo(
            RecursivePpo::new(1, 5, 7).expect("ppo mama"),
        ));
        let mama_base = capture_record(&mama_codec, &[&close], 0, 0..n, ws);
        let slow_start = WINDOW_SUMMARY + 3;
        let body_len = mama_base.body().len();
        assert_eq!(mama_base.body()[slow_start], 33.0);
        assert_eq!(mama_base.body()[body_len - 2], 0.0);

        let mut dual = mama_base.clone();
        dual.words.extend_from_slice(&[512.0, 0.0]);
        let dual_len = dual.body().len();
        dual.body_mut()[dual_len - 4] = pow32 - 64.0;
        dual.body_mut()[dual_len - 3] = pow32 - 1.0;
        assert_invalid_state(
            mama_codec.decode_state(&dual.pack(), ws),
            "ppo:1,5,7 MAMA dual scale",
        );

        let mut pre_seed = mama_base.clone();
        let ps_body = pre_seed.body_mut();
        let ps_len = ps_body.len();
        ps_body[slow_start] = 5.0;
        ps_body[ps_len - 2] = 512.0;
        assert_invalid_state(
            mama_codec.decode_state(&pre_seed.pack(), ws),
            "ppo:1,5,7 MAMA pre-seed scale",
        );
    });
}

#[test]
fn seeding_stage_refuses_all_seven_malformed_seed_residuals() {
    let close = Column::f64(price_walk(3, 11));
    let pow32 = (1_u64 << 32) as f64;

    let cases: [(&str, IndicatorKernel, usize, i32, i32, bool); 2] = [
        (
            "ema:5",
            IndicatorKernel::Smoothing(SmoothingCodec::ema(5)),
            SMOOTH_SEED_RESIDUAL - 4,
            1088,
            -1127,
            true,
        ),
        (
            "trix:5",
            IndicatorKernel::Trix { period: 5 },
            SMOOTH_SEED_RESIDUAL,
            2115,
            -2253,
            false,
        ),
    ];

    with_budget(Some(4 << 20), |ws| {
        for (label, kernel, residual_offset, max_exp, min_exp, is_compact) in cases {
            let c = codec(kernel);
            let base = capture_record(&c, &[&close], 0, 0..3, ws);
            if is_compact {
                assert_eq!(&base.body()[..2], &[2.0, 0.0]);
            } else {
                assert_eq!(base.body()[0], 0.0);
                assert_eq!(&base.body()[4..6], &[2.0, 0.0]);
            }
            assert_eq!(
                &base.body()[residual_offset..residual_offset + 3],
                &[0.0, 0.0, 0.0]
            );
            // Untampered record decodes cleanly.
            c.decode_state(&base.pack(), ws).expect("valid seeding stage decodes");

            let invalid_triples: [[f64; 3]; 7] = [
                [f64::NAN, 0.0, 0.0],
                [f64::INFINITY, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.5, 0.0, 0.0],
                [1.0, 1.5, 0.0],
                [1.0, (max_exp + 1) as f64, 0.0],
                [1.0, pow32 + (min_exp - 1) as f64, pow32 - 1.0],
            ];
            for (idx, triple) in invalid_triples.iter().enumerate() {
                let mut forged = base.clone();
                forged.body_mut()[residual_offset..residual_offset + 3].copy_from_slice(triple);
                assert_invalid_state(
                    c.decode_state(&forged.pack(), ws),
                    &format!("{label} malformed seed residual case={idx}"),
                );
            }
        }
    });
}

#[test]
fn maximum_scale_recursive_ratio_decodes_and_steps_exact_values() {
    let n = 60;
    let tail_rows = 16;
    let close_vals = price_walk(n, 11);
    let (high, low, close) = build_hlc(&close_vals);
    let pow30 = (1_u64 << 30) as f64;
    let pow32 = (1_u64 << 32) as f64;

    let cases: [(&str, IndicatorKernel, Inputs, usize, bool, f64); 3] = [
        ("natr:2", IndicatorKernel::Volatility(VolatilityCodec::natr(2)), Inputs::Hlc, 4, false, 0.0),
        ("kcw:3,2,1", IndicatorKernel::Volatility(VolatilityCodec::width(3, 2, 1.0)), Inputs::Hlc, SMOOTH_STAGE + 10, false, 0.0),
        ("ppo:3,4,1", IndicatorKernel::RecursivePpo(RecursivePpo::new(3, 4, 1).expect("ppo")), Inputs::Close, SMOOTH_STAGE + SMOOTH_SCALE, true, f64::INFINITY),
    ];

    with_budget(Some(4 << 20), |ws| {
        for (label, kernel, inputs, scale_slot, is_ppo, expected) in cases {
            let c = codec(kernel);
            let cols: Vec<&Column> = match inputs {
                Inputs::Close => vec![&close],
                Inputs::Hl => vec![&high, &low],
                Inputs::Hlc => vec![&high, &low, &close],
            };
            let mut record = capture_record(&c, &cols, 0, 0..n, ws);
            let body = record.body_mut();
            let tag = if is_ppo {
                assert_eq!(&body[scale_slot..scale_slot + 2], &[0.0, pow32]);
                body[scale_slot - 1] = 2.0_f64.powi(-512);
                pow32
            } else {
                assert_eq!(&body[scale_slot..scale_slot + 2], &[0.0, 0.0]);
                0.0
            };
            body[scale_slot] = 4096.0;
            body[scale_slot + 1] = pow30 + tag;

            let mut restored = c
                .decode_state(&record.pack(), ws)
                .unwrap_or_else(|e| panic!("{label}: max-scale record must be admitted, got {e:?}"));

            let tail_val = if is_ppo { 0.0 } else { close_vals[n - 1] };
            let tail_col = Column::f64(vec![tail_val; tail_rows]);
            let step_cols: Vec<&Column> = match inputs {
                Inputs::Close => vec![&tail_col],
                Inputs::Hl => vec![&tail_col, &tail_col],
                Inputs::Hlc => vec![&tail_col, &tail_col, &tail_col],
            };
            for offset in 0..tail_rows {
                let step = c
                    .step(
                        &mut restored,
                        IndicatorInput { columns: &step_cols, origin: volas_core::PhysicalRow(n) },
                        volas_core::PhysicalRow(n + offset),
                        ws,
                    )
                    .unwrap_or_else(|e| panic!("{label} step {offset} failed: {e:?}"));
                assert_eq!(
                    step,
                    IndicatorStep::Value(Scalar::F64(expected)),
                    "{label} step {offset} expected {expected}"
                );
            }
        }
    });
}

#[test]
fn maximum_scale_trix_scale_switch_row_decodes_and_steps_exact_inf() {
    let n = 60;
    let close_vals = price_walk(n, 11);
    let close = Column::f64(close_vals.clone());
    let c = codec(IndicatorKernel::Trix { period: 3 });
    let pow30 = (1_u64 << 30) as f64;
    let pow32 = (1_u64 << 32) as f64;

    with_budget(Some(4 << 20), |ws| {
        let mut record = capture_record(&c, &[&close], 0, 0..n, ws);
        let pos = 2 * SMOOTH_STAGE + SMOOTH_SCALE;
        let body = record.body_mut();
        assert_eq!(&body[pos..pos + 2], &[0.0, pow32]);
        body[pos - 1] = 2.0_f64.powi(-512);
        body[pos] = 4096.0;
        body[pos + 1] = pow30 + pow32;

        let mut restored = c
            .decode_state(&record.pack(), ws)
            .expect("max-scale trix:3 must be admitted");
        let next_col = Column::f64(vec![close_vals[n - 1] + 0.5]);
        let step = c
            .step(&mut restored, IndicatorInput { columns: &[&next_col], origin: volas_core::PhysicalRow(n) }, volas_core::PhysicalRow(n), ws)
            .expect("step max-scale trix:3");
        assert_eq!(step, IndicatorStep::Value(Scalar::F64(f64::INFINITY)));
    });
}
