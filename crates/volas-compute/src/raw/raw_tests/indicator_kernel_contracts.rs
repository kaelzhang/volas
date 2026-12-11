use volas_core::{Column, IndicatorOptions, MemoryBudget, VolasError};
use crate::{pass::KernelPoints, raw::indicators as ind};
use volas_numeric::ieee::{mean_of_ordinary_words, mean_of_words};

#[test]
fn ordinary_and_settled_means_share_the_quotient() {
    let words = (1.0, f64::EPSILON);
    assert_eq!(mean_of_ordinary_words(words, 3.0).to_bits(), 0x3fd5_5555_5555_5557);
    assert_eq!(mean_of_words(words, 3.0).to_bits(), mean_of_ordinary_words(words, 3.0).to_bits());
    let q = f64::from_bits(1);
    assert_eq!(mean_of_words((q, 0.0), 2.0).to_bits(), 0);
    assert_eq!(mean_of_words((3.0 * q, 0.0), 2.0).to_bits(), 2);
}

#[test]
fn uniform_capture_does_not_reallocate_each_mark() {
    let source = include_str!("../../pass.rs");
    assert!(source.contains("try_with_uniform_workspace"), "fixed-width capture needs its own reservation");

    for count in [32, 64, 256] {
        let width = 120;
        let (retained, peak) = KernelPoints::uniform_capture_bytes(count, width);
        let mut points = KernelPoints::try_with_uniform_workspace(count, width, None).unwrap();
        let mut allocated = points.allocated_bytes();
        let mut copied = 0;
        let mut previous = allocated;
        let mut observed = previous;
        for end in 1..=count {
            points.try_capture(end, width, |words| words.extend([end as f64; 120])).unwrap();
            let bytes = points.allocated_bytes();
            if bytes != previous {
                allocated += bytes;
                copied += previous;
                observed = observed.max(bytes + previous);
            }
            previous = bytes;
        }
        assert_eq!(allocated, retained);
        assert_eq!(copied, 0);
        assert!(observed <= peak);
        for (index, (end, words)) in points.iter().enumerate() {
            assert_eq!(end, index + 1);
            assert_eq!(words, &[end as f64; 120]);
        }

        let mut rejected = KernelPoints::try_with_uniform_workspace(count, width, None).unwrap();
        let mut called = false;
        assert!(rejected.try_capture(1, width + 1, |_| called = true).is_err());
        assert!(!called && rejected.is_empty());

        // The variable arena has a geometric bound on total requested capacity
        // and copied words, regardless of the number of marks.
        let mut variable = KernelPoints::try_with_workspace(count, count * width, None).unwrap();
        let mut previous = variable.allocated_bytes();
        let metadata = previous - count as u128 * 4 * 8;
        let mut allocated_words = (previous - metadata) / 8;
        let mut copied_words = 0;
        for end in 1..=count {
            variable.try_capture(end, width, |words| words.extend([1.0; 120])).unwrap();
            let bytes = variable.allocated_bytes();
            if bytes != previous {
                allocated_words += (bytes - metadata) / 8;
                copied_words += (previous - metadata) / 8;
                assert!(bytes + previous - metadata <= (count * (width + 64) * 8) as u128 + metadata);
            }
            previous = bytes;
        }
        assert!(allocated_words <= 3 * (count * width) as u128);
        assert!(copied_words < 2 * (count * width) as u128);
    }
}

#[test]
fn one_cascade_seed_drives_ordinary_and_wide_states() {
    use crate::raw::codec_test_support::{capture_words, resume_batch};
    use crate::IndicatorKernel;

    let ordinary = [2.0; 8];
    let values = ind::trix(&ordinary, 2);
    assert!(values[..4].iter().all(|x| x.is_nan()));
    assert_eq!(values[4], 0.0);

    let trix2 = IndicatorKernel::Trix { period: 2 };
    let q = f64::from_bits(1);
    let tiny = [q, 0.0, 0.0, 0.0, q, 2.0 * q, 3.0 * q];
    let seed = capture_words(trix2.clone(), &[&tiny[..4]], 0).unwrap();
    let (tail, last) = resume_batch(trix2.clone(), &[&tiny], 0, 4, &seed).unwrap();
    assert_eq!(last, capture_words(trix2, &[&tiny], 0).unwrap());
    assert_eq!(tail, ind::trix(&tiny, 2)[4..]);

    let mixed = [f64::MAX, q, -f64::MAX, 0.0, 0.0, 0.0, 0.0, 0.0];
    let mixed_batch = ind::trix(&mixed, 3);
    assert_eq!(mixed_batch[7].to_bits(), (-34.31818181818181_f64).to_bits());
    let trix3 = IndicatorKernel::Trix { period: 3 };
    let mixed_codec = crate::raw::codec_test_support::column_values_with(
        trix3.clone(), volas_core::IndicatorOptions::default(), &[&mixed], 0,
    ).unwrap();
    assert_eq!(mixed_codec[7].to_bits(), mixed_batch[7].to_bits());
    let mixed_mid = capture_words(trix3.clone(), &[&mixed[..2]], 0).unwrap();
    let (mixed_tail, mixed_last) = resume_batch(trix3.clone(), &[&mixed], 0, 2, &mixed_mid).unwrap();
    assert_eq!(mixed_tail[5].to_bits(), mixed_batch[7].to_bits());
    assert_eq!(mixed_last, capture_words(trix3, &[&mixed], 0).unwrap());

    let missing = [f64::NAN, 2.0, 2.0, 2.0, 2.0, 2.0];
    let trix = ind::trix(&missing, 2);
    assert!(trix[..5].iter().all(|x| x.is_nan()));
    assert_eq!(trix[5], 0.0);
    let tsi_k = IndicatorKernel::Tsi { long: 2, short: 2 };
    for unit in [1.0, q] {
        let close = [0.0, unit, 2.0 * unit, 3.0 * unit, 4.0 * unit, 5.0 * unit];
        let full = ind::tsi(&close, 2, 2);
        assert!(full[..3].iter().all(|x| x.is_nan()));
        assert_eq!(full[3], 100.0);
        let seed = capture_words(tsi_k.clone(), &[&close[..4]], 0).unwrap();
        let (tail, last) = resume_batch(tsi_k.clone(), &[&close], 0, 4, &seed).unwrap();
        assert_eq!(last, capture_words(tsi_k.clone(), &[&close], 0).unwrap());
        assert_eq!(tail, full[4..]);
    }
}

#[test]
fn missing_shape_does_not_depend_on_indicators() {
    let long = Column::f64(vec![1.0, 2.0]);
    for short in [&[1.0][..], &[f64::NAN][..], &[][..]] {
        let column = Column::f64(short.to_vec());
        let mut budget = MemoryBudget::host_default();
        assert!(matches!(crate::indicators::obv(&long, &column,
            IndicatorOptions::default(), &mut budget), Err(VolasError::Shape(_))));
        assert_eq!(budget.committed(), 0);
        assert!(ind::cdp(&[1.0, 2.0], short, &[1.0, 2.0], ind::CdpLine::Cdp).is_empty());
    }
    let empty = Column::f64(vec![]);
    let result = crate::indicators::obv(&empty, &empty, IndicatorOptions::default(), &mut MemoryBudget::host_default()).unwrap();
    assert!(result.is_empty());
    assert!(!include_str!("../../missing.rs").contains("raw::indicators"));
    assert!(!include_str!("../../raw/indicators/mod.rs").contains("fn same_len"));
}

#[test]
fn kernel_parameters_and_state_words_carry_meaning() {
    let engine = include_str!("../../raw/indicators/hilbert/engine.rs");
    assert!(!engine.contains("CAREFUL"));
    let price: Vec<_> = (0..100).map(|row| 10.0 + (row as f64 * 0.13).sin()).collect();
    let from = 80;
    let dc_k = crate::IndicatorKernel::Hilbert { line: ind::HilbertLine::DcPeriod, second: false };
    let st = crate::raw::codec_test_support::capture_words(dc_k.clone(), &[&price[..from]], 0).unwrap();
    let core = &st[31 + 55..];
    let old_width = 61;
    let mut redundant = core.to_vec();
    if redundant.len() < old_width {
        let scale_words = 2 * volas_numeric::scale::ScalePower::WORDS;
        redundant.insert(core.len() - scale_words, 0.0);
    }
    assert_eq!(redundant.len(), old_width);
    assert!(!ind::ht_core_state_admits(&redundant));
    assert!(ind::ht_core_state_admits(core));
    let (resumed, terminal) = crate::raw::codec_test_support::resume_batch(dc_k.clone(), &[&price], 0, from, &st).unwrap();
    assert_eq!(terminal, crate::raw::codec_test_support::capture_words(dc_k, &[&price], 0).unwrap());
    assert_eq!(resumed, ind::ht_dcperiod(&price)[from..]);

    let volume = include_str!("../../raw/indicators/volume.rs");
    let cmf = include_str!("../indicators/group_a.rs");
    assert!(!volume.contains("pub fn iii_with("));
    assert!(!cmf.contains("pub fn cmf_pass_with"));

    let high = [3.0; 4];
    let low = [1.0; 4];
    let close = [2.5; 4];
    let volume = [10.0; 4];
    assert_eq!(ind::iii(&high, &low, &close, &volume), [5.0; 4]);
    let pass = crate::pass::KernelPass::run(|sink| {
        Column::f64(ind::cmf_pass(&high, &low, &close, &volume, 2, 0, sink))
    }).unwrap();
    assert!(ind::cmf_state_admits(2, &pass.before));
    let mut next = pass.before.clone();
    assert_eq!(ind::cmf_step_in(&high, &low, &close, &volume, 2, 3, &pass.before, &mut next, None, 0).unwrap(), Some(0.5));
    assert_eq!(next, pass.after);
}

#[test]
fn ordinary_rows_avoid_wide_recovery() {
    let source = include_str!("../../raw/indicators/trend/volatility/codec.rs");
    let threshold = source.split_once("impl Threshold {").unwrap().1;
    let ordinary = threshold.find("ordinary_threshold(").expect("ordinary threshold proof");
    let recovery = threshold.find("Self::wide(").expect("wide threshold recovery");
    assert!(ordinary < recovery);

    // Compare the emitted band and carried decisions across batch and
    // continuation at an ordinary magnitude and near binary64 overflow.
    for base in [64.0, 2.0_f64.powi(1000)] {
        let high = [base * 1.125; 12];
        let low = [base * 0.875; 12];
        let close = [base; 12];
        let codec = ind::VolatilityCodec::supertrend(3, 0.5, false);
        let batch = codec.pass([&high, &low, &close], false, &mut ());
        let mut state = codec.capture([&high[..8], &low[..8], &close[..8]]).unwrap();
        let mut words = vec![0.0; codec.bound_words()];
        codec.write_bound(state, &mut words).unwrap();
        state = codec.restore_bound(&words).unwrap();
        for row in 8..12 {
            let got = codec.advance(&mut state, [high[row], low[row], close[row]]).unwrap();
            assert_eq!(got.to_bits(), batch[row].to_bits());
        }
    }
}

#[test]
fn exact_windows_take_constant_row_work() {
    let cmf = include_str!("../indicators/group_a.rs");
    let step = cmf.split_once("pub fn cmf_step_in(").unwrap().1.split_once("pub fn dpo_state(").unwrap().0;
    assert!(!step.contains("(row + 1 - n..=row).any("), "a continuation must carry the recovery horizon");
    for period in [16, 2000] {
        for level in [0.0, 12.0] {
            let prices = vec![level; period + 3];
            let row = prices.len() - 1;
            let ws = super::test_ws(1 << 20);
            let col = Column::f64(prices.clone());
            for line in [ind::BollLine::Upper, ind::BollLine::Lower, ind::BollLine::Width] {
                let codec = crate::IndicatorCodec::new(
                    crate::IndicatorKernel::Bollinger { period, times: 2.0, line },
                    volas_core::IndicatorOptions::default(),
                )
                .unwrap();
                let mut state = codec.capture(&[&col], 0, 0..row, &ws).unwrap();
                let value = super::unwrap_step(
                    codec.advance_row(&mut state, row, &[Some(prices[row])], volas_core::Clock::Observations, &ws).unwrap(),
                )
                .unwrap_or(f64::NAN);
                if level == 0.0 && line == ind::BollLine::Width {
                    assert!(value.is_nan());
                } else {
                    assert_eq!(value, if line == ind::BollLine::Width { 0.0 } else { level });
                }
            }
            let state = ind::linreg_state(&prices[..row], period, 0).unwrap();
            assert!(ind::linreg_state_admits(period, &state));
            for line in [ind::LinregLine::Slope, ind::LinregLine::Angle] {
                let mut next = state.clone();
                assert_eq!(ind::linreg_step(&prices, period, line, row, &state, &mut next).unwrap().to_bits(), 0);
                assert_eq!(next, ind::linreg_state(&prices, period, 0).unwrap());
            }
        }
        let (high, low, volume) = (vec![2.0; period + 3], vec![0.0; period + 3], vec![1.0; period + 3]);
        let mut close = vec![1.0; period + 3];
        let row = close.len() - 1;
        let pass = crate::pass::KernelPass::run(|sink| {
            Column::f64(ind::cmf_pass(&high[..row], &low[..row], &close[..row], &volume[..row], period, 0, sink))
        }).unwrap();
        let state = pass.after;
        assert!(ind::cmf_state_admits(period, &state));
        for value in [1.0, 1.0_f64.next_up()] {
            close[row] = value;
            let mut next = state.clone();
            let got = ind::cmf_step_in(&high, &low, &close, &volume, period, row, &state, &mut next, None, 0).unwrap().unwrap();
            assert_eq!(got.to_bits(), ((value - 1.0) / period as f64).to_bits());
            assert_eq!(next, ind::cmf_state(&high, &low, &close, &volume, period, 0).unwrap().unwrap());
        }

        let rows = row + period + 1;
        let mut high = high;
        let mut low = low;
        let mut volume = volume;
        high.resize(rows, 2.0);
        low.resize(rows, 0.0);
        close.resize(rows, 1.0);
        volume.resize(rows, 1.0);
        let batch = ind::cmf(&high, &low, &close, &volume, period, 0);
        let mut previous = state;
        let mut next = previous.clone();
        for (i, expected) in batch.iter().enumerate().skip(row) {
            let got = ind::cmf_step_in(&high, &low, &close, &volume, period, i, &previous, &mut next, None, 0).unwrap().unwrap();
            assert_eq!(got.to_bits(), expected.to_bits());
            std::mem::swap(&mut previous, &mut next);
        }
        assert_eq!(batch[rows - 1].to_bits(), 0);
        *previous.last_mut().unwrap() = (period + 1) as f64;
        assert!(!ind::cmf_state_admits(period, &previous));
    }
}
