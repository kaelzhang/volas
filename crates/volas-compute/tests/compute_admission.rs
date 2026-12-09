use volas_core::Column;
use volas_compute::pass::{KernelPass, StateSink, States};
use volas_compute::raw::{indicators as ind, kernels};

fn bits(values: &[f64]) -> Vec<u64> {
    values
        .iter()
        .map(|x| {
            if x.is_nan() {
                f64::NAN.to_bits()
            } else {
                x.to_bits()
            }
        })
        .collect()
}

#[test]
fn cascade_seeds_at_its_first_complete_row() {
    let data = [10.0, f64::NAN, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0];
    let first = kernels::ema_seeded(&[10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0], 3);
    let second = kernels::ema_seeded(&first, 3);
    let mut expected = vec![f64::NAN];
    expected.extend(second);
    assert_eq!(bits(&kernels::ema_cascade::<2>(&data, 3)), bits(&expected));
    assert!(kernels::ema_cascade_final::<2>(&data[..5], 3).is_none());
    assert_eq!(
        kernels::ema_cascade_final::<2>(&data[..6], 3),
        Some([16.0, 14.0])
    );
}

#[test]
fn cascaded_indicators_do_not_emit_from_unseeded_stages() {
    let data = [
        10.0,
        f64::NAN,
        12.0,
        14.0,
        16.0,
        18.0,
        20.0,
        22.0,
        24.0,
        26.0,
        28.0,
        30.0,
        32.0,
        34.0,
        36.0,
        38.0,
    ];
    for (name, values, first) in [
        ("DEMA", ind::dema(&data, 3), 5),
        ("TEMA", ind::tema(&data, 3), 7),
        ("T3", ind::t3(&data, 3, 0.7), 13),
        ("TRIX", ind::trix(&data, 3), 8),
    ] {
        assert_eq!(
            values.iter().position(|x| x.is_finite()),
            Some(first),
            "{name}"
        );
    }
    for (name, state) in [
        ("DEMA", ind::dema_final_state(&data[..5], 3)),
        ("TEMA", ind::tema_final_state(&data[..7], 3)),
        ("T3", ind::t3_final_state(&data[..13], 3)),
        ("TRIX", ind::trix_final_state(&data[..7], 3)),
    ] {
        assert!(state.is_none(), "{name}");
    }
}

#[test]
fn candle_input_shape_is_checked_in_both_directions() {
    let prices = [3.0; 40];
    let short = [2.0];
    assert!(ind::cdl_doji(&prices, &prices, &prices, &short, 0).is_empty());
    assert!(ind::cdl_doji(&short, &prices, &prices, &prices, 0).is_empty());
}

#[test]
fn batch_resume_rejects_impossible_offsets() {
    let prices: Vec<_> = (0..80).map(|i| 40.0 + f64::from(i % 17)).collect();
    let p = prices.as_slice();
    let i = p.len() + 1;
    let mut out = vec![123.0];
    let adosc = ind::adosc_final_state(p, p, p, p, 2, 4).unwrap();
    let sar = ind::sar_final_state(p, p, 0.02, 0.2).unwrap();
    let sarext = ind::sarext_final_state(p, p, 0.0, 0.0, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2).unwrap();
    let core = ind::ht_core_state(p).unwrap();
    let phase = ind::ht_dcphase_state(p).unwrap();
    let line = ind::ht_trendline_state(p).unwrap();
    let mode = ind::ht_trendmode_state(p).unwrap();
    let mama = ind::mama_state(p, 0.5, 0.05).unwrap();
    let cases = [
        (
            "adosc, zero",
            ind::adosc_resume(p, p, p, p, 2, 4, 0, &adosc, &mut out),
        ),
        (
            "adosc, past end",
            ind::adosc_resume(p, p, p, p, 2, 4, i, &adosc, &mut out),
        ),
        ("sar", ind::sar_resume(p, p, 0.02, 0.2, i, &sar, &mut out)),
        (
            "sarext",
            ind::sarext_resume(
                p, p, 0.0, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2, i, &sarext, &mut out,
            ),
        ),
        (
            "ht_dcperiod",
            ind::ht_dcperiod_resume(p, i, &core, &mut out),
        ),
        (
            "ht_phasor",
            ind::ht_phasor_resume(p, false, i, &core, &mut out),
        ),
        ("ht_dcphase", ind::ht_dcphase_resume(p, i, &phase, &mut out)),
        (
            "ht_sine",
            ind::ht_sine_resume(p, false, i, &phase, &mut out),
        ),
        (
            "ht_trendline",
            ind::ht_trendline_resume(p, i, &line, &mut out),
        ),
        (
            "ht_trendmode",
            ind::ht_trendmode_resume(p, i, &mode, &mut out),
        ),
        (
            "mama",
            ind::mama_resume(p, 0.5, 0.05, false, i, &mama, &mut out),
        ),
    ];
    let accepted: Vec<_> = cases
        .into_iter()
        .filter_map(|(name, state)| state.map(|_| name))
        .collect();
    assert_eq!((accepted, out), (vec![], vec![123.0]));
}

#[test]
fn state_entries_check_lengths_even_without_rows() {
    for (name, state) in [
        ("imi", ind::imi_state(&[1.0], &[], 3, 0)),
        ("correl", ind::correl_state(&[], &[1.0], 3, 0)),
        ("beta", ind::beta_state(&[], &[1.0], 3, 0)),
    ] {
        assert!(state.is_none(), "{name}");
    }
}

#[test]
fn sar_steps_reject_mismatched_columns_before_writing() {
    let high = [2.0; 4];
    let low = [1.0; 3];
    let mut sar = [123.0; 6];
    let mut sarext = [123.0; 7];
    let a = ind::sar_resume_one(&high, &low, 0.02, 0.2, 2, &[0.0; 6], &mut sar);
    let b = ind::sarext_resume_one(
        &high,
        &low,
        0.0,
        0.02,
        0.02,
        0.2,
        0.02,
        0.02,
        0.2,
        2,
        &[0.0; 7],
        &mut sarext,
    );
    assert_eq!((a, sar, b, sarext), (None, [123.0; 6], None, [123.0; 7]));
}

#[test]
fn empty_stochrsi_resume_admits_its_ma_state() {
    let prices: Vec<_> = (0..90).map(|i| 40.0 + f64::from(i % 17)).collect();
    for matype in 0..=8 {
        let mut state = ind::stochrsi_final_state(&prices, 3, 1, true, 4, matype, 0).unwrap();
        let mut accepted = vec![123.0];
        let empty = ind::stochrsi_resume(
            &prices,
            3,
            1,
            true,
            4,
            matype,
            prices.len(),
            &state,
            &mut accepted,
        )
        .unwrap();
        assert_eq!(bits(&state), bits(&empty), "MA {matype}");
        assert_eq!(accepted, [123.0]);
        let ma = ind::MaStage::new(4, matype).unwrap();
        let start = state.len() - ma.chained_len();
        for word in &mut state[start..start + ma.state_len()] {
            *word = -1.0;
        }
        let mut out = vec![123.0];
        assert!(
            ind::stochrsi_resume(
                &prices,
                3,
                1,
                true,
                4,
                matype,
                prices.len(),
                &state,
                &mut out
            )
            .is_none(),
            "MA {matype}"
        );
        assert_eq!(out, [123.0]);
    }
}

#[test]
fn smi_normalizes_marks_at_the_pass_boundary() {
    let prices: Vec<_> = (0..32).map(|i| 40.0 + f64::from(i % 17)).collect();
    let highs: Vec<_> = prices.iter().map(|x| x + 1.0).collect();
    let lows: Vec<_> = prices.iter().map(|x| x - 1.0).collect();
    let run =
        |states: &mut _| Column::f64(ind::stoch_momentum_pass(&highs, &lows, &prices, 3, 2, Some(2), states));
    let canonical = KernelPass::run_marked(&[10, 15], run).unwrap();
    let actual = KernelPass::run_marked(&[15, 10, 15, usize::MAX, 0], run).unwrap();
    assert_eq!(bits(actual.values.as_f64().unwrap()), bits(canonical.values.as_f64().unwrap()));
    assert_eq!(bits(&actual.before), bits(&canonical.before));
    assert_eq!(bits(&actual.after), bits(&canonical.after));
    assert_eq!(
        actual
            .points
            .iter()
            .map(|(end, words)| (end, bits(words)))
            .collect::<Vec<_>>(),
        canonical
            .points
            .iter()
            .map(|(end, words)| (end, bits(words)))
            .collect::<Vec<_>>()
    );
}

#[test]
fn shifted_mark_schedules_keep_each_remaining_row_once() {
    let parent = States::with_marks(vec![8, 6, 0, 4, 6, usize::MAX]);
    let mut child = parent.shifted(4);
    assert_eq!(child.marks(), [2, 4, usize::MAX - 4]);
    for row in 0..6 {
        child.record(row, 6, |words| words.push(row as f64));
    }
    child.restore_offset(4);
    assert_eq!(
        child.points.iter().map(|(end, _)| end).collect::<Vec<_>>(),
        [6, 8]
    );
    assert_eq!(parent.marks(), [4, 6, 8, usize::MAX]);
}

type Capture = (
    Option<KernelPass>,
    Option<Vec<f64>>,
    Option<Vec<f64>>,
    Option<Vec<f64>>,
);

fn assert_warmup_capture(name: &str, (pass, first, before, after): Capture) {
    let pass = pass.unwrap_or_else(|| panic!("{name}: missing terminal states"));
    assert_eq!(
        bits(pass.points.at(1).unwrap()),
        bits(&first.unwrap()),
        "{name}: first mark"
    );
    assert_eq!(bits(&pass.before), bits(&before.unwrap()), "{name}: before");
    assert_eq!(bits(&pass.after), bits(&after.unwrap()), "{name}: after");
}

#[test]
fn first_complete_window_keeps_early_checkpoints() {
    let x = [2.0, 4.0, 3.0, 5.0];
    let y = [3.0, 5.0, 4.0, 6.0];
    let marks = [1];
    let origin = 17;
    for (name, result) in [
        (
            "sum",
            (
                KernelPass::run_marked(&marks, |s| Column::f64(ind::sum_pass(&x[..3], 3, origin, s))),
                ind::sum_state(&x[..1], 3, origin).unwrap(),
                ind::sum_state(&x[..2], 3, origin).unwrap(),
                ind::sum_state(&x[..3], 3, origin).unwrap(),
            ),
        ),
        (
            "var",
            (
                KernelPass::run_marked(&marks, |s| Column::f64(ind::var_pass(&x[..3], 3, origin, s))),
                ind::var_state(&x[..1], 3, origin),
                ind::var_state(&x[..2], 3, origin),
                ind::var_state(&x[..3], 3, origin),
            ),
        ),
        (
            "beta",
            (
                KernelPass::run_marked(&marks, |s| Column::f64(ind::beta_pass(&x, &y, 3, origin, s))),
                ind::beta_state(&x[..1], &y[..1], 3, origin),
                ind::beta_state(&x[..3], &y[..3], 3, origin),
                ind::beta_state(&x, &y, 3, origin),
            ),
        ),
        (
            "imi",
            (
                KernelPass::run_marked(&marks, |s| Column::f64(ind::imi_pass(&x[..3], &y[..3], 3, origin, s))),
                ind::imi_state(&x[..1], &y[..1], 3, origin),
                ind::imi_state(&x[..2], &y[..2], 3, origin),
                ind::imi_state(&x[..3], &y[..3], 3, origin),
            ),
        ),
        (
            "cci",
            (
                KernelPass::run_marked(&marks, |s| {
                    Column::f64(ind::cci_pass(&x[..3], &y[..3], &x[..3], 3, origin, s))
                }),
                ind::cci_state(&x[..1], &y[..1], &x[..1], 3, origin).unwrap(),
                ind::cci_state(&x[..2], &y[..2], &x[..2], 3, origin).unwrap(),
                ind::cci_state(&x[..3], &y[..3], &x[..3], 3, origin).unwrap(),
            ),
        ),
        (
            "mfi",
            (
                KernelPass::run_marked(&marks, |s| Column::f64(ind::mfi_pass(&x, &y, &x, &y, 3, origin, s))),
                ind::mfi_state(&x[..1], &y[..1], &x[..1], &y[..1], 3, origin),
                ind::mfi_state(&x[..3], &y[..3], &x[..3], &y[..3], 3, origin),
                ind::mfi_state(&x, &y, &x, &y, 3, origin),
            ),
        ),
    ] {
        assert_warmup_capture(name, result);
    }
}

#[test]
fn empty_history_does_not_admit_zero_period() {
    for (name, state) in [
        ("mass_index", ind::mass_index_final_state(&[], &[], 0, 0)),
        ("sum", ind::sum_state(&[], 0, 0).unwrap()),
        ("var", ind::var_state(&[], 0, 0)),
        ("beta", ind::beta_state(&[], &[], 0, 0)),
        ("imi", ind::imi_state(&[], &[], 0, 0)),
        ("correl", ind::correl_state(&[], &[], 0, 0)),
        ("mfi", ind::mfi_state(&[], &[], &[], &[], 0, 0)),
    ] {
        assert!(state.is_none(), "{name}");
    }
}

#[test]
fn position_bounds_are_checked_before_state_capture() {
    let prices = [1.0, 2.0, 3.0];
    assert!(ind::var_state(&prices, 2, usize::MAX - 1).is_none());
    assert!(KernelPass::run(|s| Column::f64(ind::sum_pass(&prices, 2, usize::MAX - 1, s))).is_none());
}

#[test]
fn missing_first_flow_preserves_the_cold_beta_and_mfi_checkpoints() {
    let x = [2.0, f64::NAN, 3.0, 5.0];
    let y = [3.0, 5.0, 4.0, 6.0];
    let origin = 17;
    assert_warmup_capture(
        "beta",
        (
            KernelPass::run_marked(&[1], |s| Column::f64(ind::beta_pass(&x, &y, 3, origin, s))),
            ind::beta_state(&x[..1], &y[..1], 3, origin),
            ind::beta_state(&x[..3], &y[..3], 3, origin),
            ind::beta_state(&x, &y, 3, origin),
        ),
    );
    assert_warmup_capture(
        "mfi",
        (
            KernelPass::run_marked(&[1], |s| Column::f64(ind::mfi_pass(&x, &y, &x, &y, 3, origin, s))),
            ind::mfi_state(&x[..1], &y[..1], &x[..1], &y[..1], 3, origin),
            ind::mfi_state(&x[..3], &y[..3], &x[..3], &y[..3], 3, origin),
            ind::mfi_state(&x, &y, &x, &y, 3, origin),
        ),
    );
}

#[test]
fn sma_values_need_no_absolute_position() {
    let value_only_origin = usize::MAX - 1;
    for data in [[2.0, 4.0, 6.0, 8.0], [2.0, f64::NAN, 6.0, 8.0]] {
        assert_eq!(
            bits(&kernels::sma(&data, 2, value_only_origin)),
            bits(&kernels::sma(&data, 2, 0))
        );
        assert!(
            KernelPass::run(|states| Column::f64(kernels::sma_pass(&data, 2, value_only_origin, states)))
                .is_none()
        );
    }
}

#[test]
fn dpo_values_need_no_absolute_position() {
    let single = ind::dpo(&[1.0], 1, usize::MAX);
    assert_eq!(bits(&single), bits(&ind::dpo(&[1.0], 1, 0)));

    let value_only_origin = usize::MAX - 1;
    for data in [[2.0, 4.0, 6.0, 8.0], [2.0, f64::NAN, 6.0, 8.0]] {
        assert_eq!(
            bits(&ind::dpo(&data, 2, value_only_origin)),
            bits(&ind::dpo(&data, 2, 0))
        );
        assert_eq!(
            bits(&ind::dpo_pass(&data, 2, value_only_origin, &mut ())),
            bits(&ind::dpo(&data, 2, 0))
        );
        let mut sink = volas_compute::pass::States::default();
        let captured = ind::dpo_pass(&data, 2, value_only_origin, &mut sink);
        assert!(captured.iter().all(|x| x.is_nan()));
        assert!(sink.after.is_none() && sink.before.is_none());

        let mut valid_sink = volas_compute::pass::States::default();
        let valid_captured = ind::dpo_pass(&data, 2, 17, &mut valid_sink);
        assert_eq!(bits(&valid_captured), bits(&ind::dpo(&data, 2, 0)));
        assert_eq!(valid_sink.after, ind::dpo_state(&data, 2, 17));
    }
}

#[test]
fn shifting_a_value_only_sink_keeps_publication_disabled() {
    ().shifted(4);
    ().restore_offset(4);
    assert!(().marks().is_empty());
    assert_eq!(().next_end(5, 8), 8);
}

#[test]
fn accbands_zero_period_stays_missing_after_an_overflowing_edge() {
    // High = 2·low, so the upper edge is 7/3 times high and overflows.
    let out = ind::accbands_band_pass(&[f64::MAX], &[f64::MAX / 2.0], 0, 0, true, false, &mut ());
    assert_eq!(bits(&out), [f64::NAN.to_bits()]);
}

#[test]
fn trima_rebuilds_the_outer_sum_of_three_separated_inner_means() {
    // The inner means round to 2^119, 2^59 and 1. Their sum needs three words.
    let hi = 2.0_f64.powi(120);
    let values = ind::trima(&[hi, 2.0_f64.powi(60), 1.0, 1.0], 4, 0);
    assert_eq!(bits(&values[..3]), [f64::NAN.to_bits(); 3]);
    assert_eq!(values[3].to_bits(), (hi / 6.0).to_bits());
}

#[test]
fn rsi_seed_does_not_raise_the_large_gain_to_retain_a_tiny_loss() {
    let tiny = f64::from_bits(1);
    // The loss (one subnormal bit) rounds to zero after division by three.
    // The gain is already too large to raise.
    let values = ind::rsi(&[0.0, tiny, 0.0, 2.0_f64.powi(900)], 3);
    assert_eq!(bits(&values), [f64::NAN.to_bits(), f64::NAN.to_bits(), f64::NAN.to_bits(), 100.0_f64.to_bits()]);
}

#[test]
fn trima_repairs_an_outer_sum_that_overflows_before_the_old_mean_leaves() {
    // Two inner observations and even the temporary sum of three fit.
    // The fourth outer term takes the temporary sum to 2^1024.
    let quarter = 2.0_f64.powi(1022);
    let values = ind::trima(&[quarter; 5], 4, 0);
    assert_eq!(bits(&values), [
        f64::NAN.to_bits(), f64::NAN.to_bits(), f64::NAN.to_bits(),
        quarter.to_bits(), quarter.to_bits(),
    ]);
}

#[test]
fn finite_sum_reserves_its_result_without_a_recovery_workspace() {
    use volas_compute::{IndicatorCodec, IndicatorKernel};
    use volas_core::{BufferKind, IndicatorOptions, MemoryBudget, Reduction, VolasError};

    let prices = Column::f64(vec![1.0, 2.0, 4.0, 8.0, 16.0, 32.0]);
    let codec = IndicatorCodec::new(
        IndicatorKernel::WindowReduction { period: 3, reduction: Reduction::Sum },
        IndicatorOptions::default(),
    ).unwrap();
    let bytes = BufferKind::f64_with_missing_prefix(prices.len()).bytes() as u64;
    let mut exact = MemoryBudget::with_cap(Some(bytes));
    let result = codec.column(&[&prices], 0, &mut exact).unwrap();
    assert_eq!(exact.committed(), u128::from(bytes));
    assert!(!result.is_valid(0) && !result.is_valid(1));
    assert_eq!(&result.as_f64().unwrap()[2..], &[7.0, 14.0, 28.0, 56.0]);
    let mut short = MemoryBudget::with_cap(Some(bytes - 1));
    assert!(matches!(codec.column(&[&prices], 0, &mut short), Err(VolasError::Memory(_))));
    assert_eq!(short.committed(), 0);

    let wide = [2.0_f64.powi(200), 2.0_f64.powi(100), 1.0, -2.0_f64.powi(100), 2.0, 3.0];
    let prices = Column::f64(wide.to_vec());
    let mut no_recovery = MemoryBudget::with_cap(Some(bytes));
    assert!(matches!(codec.column(&[&prices], 0, &mut no_recovery), Err(VolasError::Memory(_))));
    assert_eq!(no_recovery.committed(), 0);
    let result = codec.column(&[&prices], 0, &mut MemoryBudget::host_default()).unwrap();
    assert!(!result.is_valid(0) && !result.is_valid(1));
    assert_eq!(bits(&result.as_f64().unwrap()[2..]), bits(&ind::sum(&wide, 3, 0)[2..]));
}
