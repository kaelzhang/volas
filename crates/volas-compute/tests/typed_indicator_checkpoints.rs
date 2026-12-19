use volas_compute::indicators;
use volas_compute::resume::{IndicatorCodec, IndicatorKernel, StepOutcome};
use volas_core::materialization::AllocSink;
use volas_core::{Column, MemoryBudget, NanPolicy, Validity, VolasError};
use volas_compute::{Clock, IndicatorOptions};

fn with_sink<R>(bytes: u128, f: impl FnOnce(&mut AllocSink<'_, '_>) -> R) -> R {
    let mut budget = MemoryBudget::with_cap(bytes as u64);
    let mut scope = budget.scope();
    let mut sink = scope.sink("typed indicator checkpoint test");
    let out = f(&mut sink);
    drop(sink);
    scope.commit();
    out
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
    let mut storage_budget = MemoryBudget::with_cap(1 << 20);
    let mut storage_scope = storage_budget.scope();
    let mut storage = storage_scope.sink("typed indicator checkpoint test");
    let marks = [1, 3, 12, 29, 44, 45, 58];
    let phys_marks: Vec<_> = marks.iter().map(|&m| volas_core::PhysicalRow(ORIGIN + m)).collect();
    let pass = codec.prepare_capture(volas_compute::CaptureRequest {
        input: volas_compute::IndicatorInput { columns: inputs, origin: volas_core::PhysicalRow(ORIGIN) },
        rows: volas_core::PhysicalRow(ORIGIN)..volas_core::PhysicalRow(ORIGIN + rows),
        marks: &phys_marks,
        initial: None,
    }).unwrap().capture(&mut storage).unwrap();
    let mut pass_after = vec![0.0; pass.end.word_len()];
    codec.write_words(&pass.end, &mut pass_after).unwrap();
    let points: Vec<(usize, Vec<f64>)> = pass.marks.into_parts().0.into_iter().map(|(abs, st)| {
        let mut w = vec![0.0; st.word_len()];
        codec.write_words(&st, &mut w).unwrap();
        (abs, w)
    }).collect();
    assert_eq!(points.len(), marks.len());
    for (row, &expected) in expected.iter().enumerate() {
        if expected.is_nan() {
            assert!(!pass.values.is_valid(row) || pass.values.get_f64(row).is_nan(), "{name} row {row}");
        } else {
            assert!(pass.values.is_valid(row), "{name} row {row}");
            assert_eq!(pass.values.get_f64(row).to_bits(), expected.to_bits(), "{name} row {row}");
        }
    }
    for ((absolute, words), mark) in points.iter().zip(marks) {
        let absolute = *absolute;
        assert_eq!(absolute, ORIGIN + mark);
        let cap = codec.peak_state_bytes_for_prefix(mark).unwrap();
        assert_eq!(words.len(), codec.state_words_for_prefix(mark).unwrap());
        if cap > 0 {
            assert!(matches!(with_sink(cap - 1, |s| codec.restore(words, s)), Err(VolasError::Memory(_))));
        }
        let mut live = with_sink(cap, |s| codec.restore(words, s)).unwrap();
        assert_eq!(live.cursor().next_row, absolute);
        assert_eq!(live.cursor().history_start, ORIGIN);
        {
            let mut step_budget = MemoryBudget::with_cap(if cap == 0 { 0 } else { 1 << 20 });
            let mut step_scope = step_budget.scope();
            let mut step_sink = step_scope.sink("typed indicator checkpoint test");
            let mut single = codec.restore(words, &mut step_sink).unwrap();
            let values: Vec<_> = inputs.iter().map(|col| col.is_valid(mark).then(|| col.get_f64(mark))).collect();
            let value = unwrap_value(
                codec.advance_row(&mut single, absolute, &values, codec.clock(), &mut step_sink).unwrap(),
            );
            drop(step_sink);
            step_scope.commit();
            let mut next = vec![0.0; single.word_len()];
            codec.write_words(&single, &mut next).unwrap();
            let fresh = codec.capture(inputs, ORIGIN, 0..mark + 1, &mut storage).unwrap();
            let mut fresh_words = vec![0.0; fresh.word_len()];
            codec.write_words(&fresh, &mut fresh_words).unwrap();
            assert_eq!(next.len(), fresh_words.len(), "{name} at {mark}");
            assert!(next.iter().zip(&fresh_words).all(|(a, b)| a.to_bits() == b.to_bits()), "{name} at {mark}");
            assert_eq!(bits(value), bits(pass.values.is_valid(mark).then(|| pass.values.get_f64(mark))), "{name} at {mark}");
        }
        {
            let mut record = storage.vec::<u8>(0).unwrap();
            codec.encode_state(&live, &mut record, &mut storage).unwrap();
            let decoded = codec.decode_state(record.as_slice(), &mut storage).unwrap();
            assert_eq!(decoded.cursor().next_row, absolute, "{name} at {mark}");
        }
        for row in mark..rows {
            let values: Vec<_> = inputs.iter().map(|col| col.is_valid(row).then(|| col.get_f64(row))).collect();
            let value = unwrap_value(
                codec.advance_row(&mut live, ORIGIN + row, &values, codec.clock(), &mut storage).unwrap(),
            );
            assert_eq!(bits(value), bits(pass.values.is_valid(row).then(|| pass.values.get_f64(row))), "{name} row {row}");
        }
        let mut after = vec![0.0; live.word_len()];
        codec.write_words(&live, &mut after).unwrap();
        assert!(after.iter().zip(&pass_after).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert!(codec.restore(&words[..words.len() - 1], &mut storage).is_err());
        let mut corrupted = words.to_vec();
        corrupted[4] = f64::NAN;
        assert!(codec.restore(&corrupted, &mut storage).is_err());
    }
    drop(storage);
    storage_scope.commit();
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
    let mut b = MemoryBudget::unbounded();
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
        let marks = [volas_core::PhysicalRow(20), volas_core::PhysicalRow(23), volas_core::PhysicalRow(26)];
        let pass = with_sink(8192, |s| codec.prepare_capture(volas_compute::CaptureRequest {
            input: volas_compute::IndicatorInput { columns: &[&column], origin: volas_core::PhysicalRow(19) },
            rows: volas_core::PhysicalRow(19)..volas_core::PhysicalRow(27),
            marks: &marks,
            initial: None,
        }).unwrap().capture(s)).unwrap();
        assert_eq!(pass.values.null_count(), 8);
        let mut pass_after = vec![0.0; pass.end.word_len()];
        codec.write_words(&pass.end, &mut pass_after).unwrap();
        let mut zero_budget = MemoryBudget::with_cap(0);
        let mut zero_scope = zero_budget.scope();
        let mut zero_sink = zero_scope.sink("typed indicator checkpoint test");
        let mut live = codec.restore(&pass_after, &mut zero_sink).unwrap();
        assert_eq!(
            codec.advance_row(&mut live, 27, &[Some(2.0)], Clock::Observations, &mut zero_sink).unwrap(),
            StepOutcome::Value(None),
        );
        let mut corrupted = pass_after;
        *corrupted.last_mut().unwrap() = f64::INFINITY;
        assert!(codec.restore(&corrupted, &mut zero_sink).is_err());
        drop(zero_sink);
        zero_scope.commit();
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
            let marks = [volas_core::PhysicalRow(10), volas_core::PhysicalRow(12), volas_core::PhysicalRow(13)];
            let pass = with_sink(10000, |s| codec.prepare_capture(volas_compute::CaptureRequest {
                input: volas_compute::IndicatorInput { columns: &[&column], origin: volas_core::PhysicalRow(5) },
                rows: volas_core::PhysicalRow(5)..volas_core::PhysicalRow(14),
                marks: &marks,
                initial: None,
            }).unwrap().capture(s)).unwrap();
            assert!(!pass.values.is_valid(4));
            assert_eq!(pass.values.is_valid(7), participates);
            if participates { assert!(pass.values.get_f64(7).is_nan()); }
            assert!(pass.values.is_valid(8));
            for (_, st) in pass.marks.into_parts().0 {
                let mut words = vec![0.0; st.word_len()];
                codec.write_words(&st, &mut words).unwrap();
                with_sink(0, |s| codec.restore(&words, s)).unwrap();
            }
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
    let mut b = MemoryBudget::unbounded();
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
        let mut zero_budget = MemoryBudget::with_cap(0);
        let mut zero_scope = zero_budget.scope();
        let mut zero_sink = zero_scope.sink("typed indicator checkpoint test");
        let mut live = codec.capture(&[&column], 0, 0..from, &mut zero_sink).unwrap();
        let mut words = vec![0.0; live.word_len()];
        codec.write_words(&live, &mut words).unwrap();
        live = codec.restore(&words, &mut zero_sink).unwrap();
        for row in from..input.len() {
            let value = unwrap_value(
                codec.advance_row(&mut live, row, &[Some(input[row])], Clock::Observations, &mut zero_sink).unwrap(),
            );
            assert_eq!(bits(value), bits(Some(expected[row])), "row {row}");
        }
        drop(zero_sink);
        zero_scope.commit();
    }
}

#[test]
fn trix_uses_the_carried_denominator_at_the_maximum_decay_scale() {
    use volas_numeric::scale::ScalePower;

    let input = Column::f64((1..=90).map(f64::from).collect());
    let codec = IndicatorCodec::new(IndicatorKernel::Trix { period: 3 }, Default::default()).unwrap();
    let mut zero_budget = MemoryBudget::with_cap(0);
    let mut zero_scope = zero_budget.scope();
    let mut storage = zero_scope.sink("typed indicator checkpoint test");
    let current = codec.capture(&[&input], 0, 0..90, &mut storage).unwrap();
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
    let mut restored = codec.restore(&words, &mut storage).unwrap();
    let value = codec.advance_row(&mut restored, 90, &[Some(91.0)], Clock::Observations, &mut storage).unwrap();
    assert_eq!(value, StepOutcome::Value(Some(f64::INFINITY)));
    words[body + 5] += f64::from(ScalePower::BLOCK);
    assert!(codec.restore(&words, &mut storage).is_err());
    drop(storage);
    zero_scope.commit();
}
