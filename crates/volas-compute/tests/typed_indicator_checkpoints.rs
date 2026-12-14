use volas_compute::indicators;
use volas_compute::resume::{IndicatorCodec, IndicatorKernel, StepOutcome};
use volas_compute::ring::RingSeed;
use volas_core::materialization::AdmittedWorkspace;
use volas_core::{Column, MaterializationPlan, MemoryBudget, NanPolicy, Validity, VolasError};
use volas_compute::{Clock, IndicatorOptions};

fn workspace(bytes: u128) -> AdmittedWorkspace {
    let mut plan = MaterializationPlan::new("typed indicator checkpoint test", 1);
    let slot = plan.push_workspace(0, bytes);
    let mut _b = MemoryBudget::host_default(); let mut _s = _b.scope();
    let mut admitted = plan.admit(&mut _s).unwrap();
    let storage = admitted.workspace(slot).unwrap();
    admitted.finish(); _s.commit();
    storage
}

fn bits(value: Option<f64>) -> Option<u64> {
    value.map(|x| if x.is_nan() { f64::NAN.to_bits() } else { x.to_bits() })
}

fn unwrap_value(outcome: StepOutcome) -> Option<f64> {
    match outcome {
        StepOutcome::Value(v) => v,
        StepOutcome::RescaleDeclined => panic!("unexpected rescale decline"),
    }
}

fn col_to_f64(col: Column) -> Vec<f64> {
    (0..col.len())
        .map(|i| if col.is_valid(i) { col.get_f64(i) } else { f64::NAN })
        .collect()
}

fn assert_checkpoints(name: &str, codec: &IndicatorCodec, inputs: &[&Column], expected: &[f64]) {
    const ORIGIN: usize = 17;
    let rows = expected.len();
    let storage = workspace(1 << 20);
    let marks = [1, 3, 12, 29, 44, 45, 58];
    let pass = codec.capture_pass(inputs, ORIGIN, 0..rows, &marks, &storage).unwrap();
    assert_eq!(pass.points.len(), marks.len());
    for (row, &expected) in expected.iter().enumerate() {
        if expected.is_nan() {
            assert!(!pass.values.is_valid(row) || pass.values.get_f64(row).is_nan(), "{name} row {row}");
        } else {
            assert!(pass.values.is_valid(row), "{name} row {row}");
            assert_eq!(pass.values.get_f64(row).to_bits(), expected.to_bits(), "{name} row {row}");
        }
    }
    for ((absolute, words), mark) in pass.points.iter().zip(marks) {
        assert_eq!(absolute, ORIGIN + mark);
        let cap = codec.peak_state_bytes_for_prefix(mark).unwrap();
        assert_eq!(words.len(), codec.state_words_for_prefix(mark).unwrap());
        if cap > 0 {
            assert!(matches!(codec.restore(words, &workspace(cap - 1)), Err(VolasError::Memory(_))));
        }
        let mut live = codec.restore(words, &workspace(cap)).unwrap();
        assert_eq!(live.cursor().next_row, absolute);
        assert_eq!(live.cursor().history_start, ORIGIN);
        let ring_nodes = codec.ring_node_count().unwrap();
        if ring_nodes == 0 {
            let values: Vec<_> = inputs.iter().map(|col| col.is_valid(mark).then(|| col.get_f64(mark))).collect();
            let mut next = vec![0.0; words.len()];
            let value = unwrap_value(
                codec.advance_scalar_words(words, &mut next, absolute, &values.iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), codec.clock(), &workspace(0)).unwrap(),
            );
            let fresh = codec.capture(inputs, ORIGIN, 0..mark + 1, &storage).unwrap();
            let mut expected = vec![0.0; fresh.word_len()];
            codec.write_words(&fresh, &mut expected).unwrap();
            assert!(next.iter().zip(&expected).all(|(a, b)| a.to_bits() == b.to_bits()));
            assert_eq!(bits(value), bits(pass.values.is_valid(mark).then(|| pass.values.get_f64(mark))));
        } else {
            let mut seeds = vec![RingSeed::default(); ring_nodes];
            let seedable = name != "KST" || codec.ring_state_words().unwrap() == words.len();
            assert_eq!(codec.seed_ring(words, &mut seeds).is_ok(), seedable, "{name} at {mark}");
        }
        for row in mark..rows {
            let values: Vec<_> = inputs.iter().map(|col| col.is_valid(row).then(|| col.get_f64(row))).collect();
            let value = unwrap_value(
                codec.advance_row(&mut live, ORIGIN + row, &values, codec.clock(), &storage).unwrap(),
            );
            assert_eq!(bits(value), bits(pass.values.is_valid(row).then(|| pass.values.get_f64(row))), "{name} row {row}");
        }
        let mut after = vec![0.0; live.word_len()];
        codec.write_words(&live, &mut after).unwrap();
        assert!(after.iter().zip(&pass.after).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert!(codec.restore(&words[..words.len() - 1], &storage).is_err());
        let mut corrupted = words.to_vec();
        corrupted[4] = f64::NAN;
        assert!(codec.restore(&corrupted, &storage).is_err());
    }
}

#[test]
fn missing_indicator_codecs_match_batch_and_restore_every_anchor() {
    let rows = 75;
    let close: Vec<_> = (0..rows).map(|i| 20.0 + (i * 13 % 17) as f64 * 0.125).collect();
    let high: Vec<_> = close.iter().enumerate().map(|(i, x)| x + 1.0 + (i % 3) as f64 * 0.25).collect();
    let low: Vec<_> = close.iter().map(|x| x - 0.75).collect();
    let open: Vec<_> = close.iter().enumerate().map(|(i, x)| x + (i % 7) as f64 * 0.25 - 0.75).collect();
    let volume: Vec<_> = (0..rows).map(|i| (i * 3 % 19) as f64 + 100.0).collect();
    let [c, h, l, o, v] = [&close, &high, &low, &open, &volume].map(|x| Column::f64(x.clone()));
    let period = 5;
    let options = IndicatorOptions::default();
    let mut b = MemoryBudget::host_default();
    let cases = [
        (IndicatorKernel::Kst, vec![&c], col_to_f64(indicators::kst(&c, 17, options, &mut b).unwrap())),
        (IndicatorKernel::Tsi { long: 6, short: 3 }, vec![&c], col_to_f64(indicators::tsi(&c, 6, 3, options, &mut b).unwrap())),
        (IndicatorKernel::Trix { period }, vec![&c], col_to_f64(indicators::trix(&c, period, options, &mut b).unwrap())),
        (IndicatorKernel::AccelerationBand { period, upper: true }, vec![&h, &l], col_to_f64(indicators::accbands_upper(&h, &l, period, 17, options, &mut b).unwrap())),
        (IndicatorKernel::AccelerationBand { period, upper: false }, vec![&h, &l], col_to_f64(indicators::accbands_lower(&h, &l, period, 17, options, &mut b).unwrap())),
        (IndicatorKernel::IntradayMomentum { period }, vec![&o, &c], col_to_f64(indicators::imi(&o, &c, period, 17, options, &mut b).unwrap())),
        (IndicatorKernel::EaseOfMovement { period }, vec![&h, &l, &v], col_to_f64(indicators::emv(&h, &l, &v, period, 17, options, &mut b).unwrap())),
        (IndicatorKernel::UltimateOscillator { periods: [3, 5, 7] }, vec![&h, &l, &c], col_to_f64(indicators::ultosc(&h, &l, &c, 3, 5, 7, 17, options, &mut b).unwrap())),
        (IndicatorKernel::WilliamsVariableAccumulationDistribution { period }, vec![&o, &h, &l, &c, &v], col_to_f64(indicators::wvad(&o, &h, &l, &c, &v, period, 17, options, &mut b).unwrap())),
        (IndicatorKernel::Beta { period }, vec![&c, &o], col_to_f64(indicators::beta(&c, &o, period, 17, options, &mut b).unwrap())),
    ];
    let names = ["KST", "TSI", "TRIX", "acceleration upper", "acceleration lower", "IMI", "EMV", "ultimate oscillator", "WVAD", "beta"];
    for ((kernel, inputs, expected), name) in cases.into_iter().zip(names) {
        assert_checkpoints(name, &IndicatorCodec::new(kernel, options).unwrap(), &inputs, &expected);
    }
}

#[test]
fn ema_oscillators_keep_a_fixed_record_while_unseeded() {
    let column = Column::f64(vec![1.0; 8]);
    for kernel in [
        IndicatorKernel::Tsi { long: 100_000_000, short: 100_000_000 },
        IndicatorKernel::Trix { period: 100_000_000 },
    ] {
        let codec = IndicatorCodec::new(kernel, Default::default()).unwrap();
        assert_eq!(codec.peak_state_bytes_for_prefix(8).unwrap(), 0);
        assert_eq!(codec.state_words_for_prefix(0).unwrap(), codec.state_words_for_prefix(8).unwrap());
        let pass = codec.capture_pass(&[&column], 19, 0..8, &[1, 4, 7], &workspace(8192)).unwrap();
        assert_eq!(pass.values.null_count(), 8);
        let mut live = codec.restore(&pass.after, &workspace(0)).unwrap();
        assert_eq!(
            codec.advance_row(&mut live, 27, &[Some(2.0)], Clock::Observations, &workspace(0)).unwrap(),
            StepOutcome::Value(None),
        );
        let mut corrupted = pass.after;
        *corrupted.last_mut().unwrap() = f64::INFINITY;
        assert!(codec.restore(&corrupted, &workspace(0)).is_err());
    }
}

#[test]
fn recursive_oscillator_state_distinguishes_na_and_valid_nan() {
    let data = vec![1.0, 2.0, 4.0, 5.0, f64::NAN, 7.0, 8.0, f64::NAN, 10.0];
    let validity = Validity::from_valid_iter(data.len(), (0..data.len()).map(|row| row != 4)).unwrap();
    let column = Column::f64_with(data, validity).unwrap();
    for kernel in [IndicatorKernel::Tsi { long: 2, short: 2 }, IndicatorKernel::Trix { period: 1 }] {
        for (policy, participates) in [(NanPolicy::Propagate, true), (NanPolicy::Omit, false)] {
            let codec = IndicatorCodec::new(kernel.clone(), IndicatorOptions { nan_policy: policy, ..Default::default() }).unwrap();
            let pass = codec.capture_pass(&[&column], 5, 0..9, &[5, 7, 8], &workspace(10000)).unwrap();
            assert!(!pass.values.is_valid(4));
            assert_eq!(pass.values.is_valid(7), participates);
            if participates { assert!(pass.values.get_f64(7).is_nan()); }
            assert!(pass.values.is_valid(8));
            for (_, words) in pass.points.iter() { codec.restore(words, &workspace(0)).unwrap(); }
        }
    }
}

#[test]
fn ema_oscillators_resume_decay_and_scale_changes_with_their_batch_bits() {
    let mut impulse = vec![0.0; 1600];
    impulse[0] = 1.0;
    impulse[1599] = 1.0;
    let subnormal = [vec![2.0_f64.powi(-1022); 7], vec![0.0; 60], vec![2.0_f64.powi(-600)]].concat();
    let mut momentum = vec![1.0; 1200];
    momentum[..2].copy_from_slice(&[0.0, 10.0]);
    let opts = IndicatorOptions::default();
    let mut b = MemoryBudget::host_default();
    let imp_col = Column::f64(impulse.clone());
    let sub_col = Column::f64(subnormal.clone());
    let mom_col = Column::f64(momentum.clone());
    for (kernel, input, expected, from) in [
        (IndicatorKernel::Trix { period: 2 }, &impulse, col_to_f64(indicators::trix(&imp_col, 2, opts, &mut b).unwrap()), 1597),
        (IndicatorKernel::Trix { period: 3 }, &subnormal, col_to_f64(indicators::trix(&sub_col, 3, opts, &mut b).unwrap()), 66),
        (IndicatorKernel::Tsi { long: 3, short: 3 }, &momentum, col_to_f64(indicators::tsi(&mom_col, 3, 3, opts, &mut b).unwrap()), 1197),
    ] {
        let codec = IndicatorCodec::new(kernel, Default::default()).unwrap();
        let column = Column::f64(input.clone());
        let mut live = codec.capture(&[&column], 0, 0..from, &workspace(0)).unwrap();
        let mut words = vec![0.0; live.word_len()];
        codec.write_words(&live, &mut words).unwrap();
        live = codec.restore(&words, &workspace(0)).unwrap();
        for row in from..input.len() {
            let value = unwrap_value(
                codec.advance_row(&mut live, row, &[Some(input[row])], Clock::Observations, &workspace(0)).unwrap(),
            );
            assert_eq!(bits(value), bits(Some(expected[row])), "row {row}");
        }
    }
}

#[test]
fn trix_uses_the_carried_denominator_at_the_maximum_decay_scale() {
    use volas_numeric::scale::ScalePower;

    let input = Column::f64((1..=90).map(f64::from).collect());
    let codec = IndicatorCodec::new(IndicatorKernel::Trix { period: 3 }, Default::default()).unwrap();
    let storage = workspace(0);
    let current = codec.capture(&[&input], 0, 0..90, &storage).unwrap();
    let mut words = vec![0.0; current.word_len()];
    codec.write_words(&current, &mut words).unwrap();
    let [lo, hi] = ScalePower::from_exponent(ScalePower::MAX_EXPONENT).encode();
    let stage_words = (words.len() - 31) / 3;
    let body = words.len() - 3 * stage_words;
    for stage in words[body..].chunks_exact_mut(stage_words) {
        assert_eq!(stage[0], 1.0);
        assert_eq!(stage[5], 0.0);
        stage[4] = 2.0_f64.powi(-500);
        stage[5] = lo;
        stage[6] += hi;
    }
    let mut restored = codec.restore(&words, &storage).unwrap();
    let value = codec.advance_row(&mut restored, 90, &[Some(91.0)], Clock::Observations, &storage).unwrap();
    assert_eq!(value, StepOutcome::Value(Some(f64::INFINITY)));
    words[body + 5] += f64::from(ScalePower::BLOCK);
    assert!(codec.restore(&words, &storage).is_err());
}
