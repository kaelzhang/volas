//! Exact reduction values, compact restore, and steady-state work.

use volas_compute::metadata::BollLine;
use volas_compute::resume::StepOutcome;
use volas_compute::{IndicatorCodec, IndicatorKernel};
use volas_core::budget::MemoryBudget;
#[cfg(volas_test_work)]
use volas_core::test_support::ar7_capped_budget;
use volas_core::test_support::{
    ar7_capped_budget_with_quantum, assert_ar7_cap_bounded, assert_ar7_reclaimed,
};
use volas_core::{Reduction, VolasError};

#[test]
fn bollinger_restore_authenticates_the_narrow_square_sum() {
    let budget = MemoryBudget::with_cap(1 << 20);
    let mut storage = budget.try_reserve(0, "Bollinger checkpoint").unwrap();
    let codec = IndicatorCodec::new(
        IndicatorKernel::Bollinger { period: 3, times: 2.0, line: BollLine::Upper },
        Default::default(),
    ).unwrap();
    let mut state = codec.start(0, &mut storage).unwrap();
    for row in 0..3 {
        codec.advance_row(&mut state, row, &[Some((row + 1) as f64)], codec.clock(), &mut storage).unwrap();
    }

    let mut words = vec![0.0; state.word_len()];
    codec.write_words(&state, &mut words).unwrap();
    // The checkpoint carries a 31-word cursor/binding, 14 count words and
    // three first-sum words before the independently known 1² + 2² + 3².
    let offset = 31 + 14 + 3;
    assert_eq!(&words[offset..offset + 3], &[14.0, 0.0, 1.0]);
    let mut altered = words.clone();
    altered[offset] = 100.0;
    assert!(matches!(codec.inspect_words(altered.len(), |i| altered[i]), Err(VolasError::Value(_))));
    assert!(matches!(codec.restore(&altered, &mut storage), Err(VolasError::Value(_))));
    let mut restored = codec.restore(&words, &mut storage).unwrap();
    // [2,3,4] has mean 3 and population variance 2/3.
    let upper = 3.0 + 2.0 * (2.0_f64 / 3.0).sqrt();
    assert_eq!(
        codec.advance_row(&mut restored, 3, &[Some(4.0)], codec.clock(), &mut storage).unwrap(),
        StepOutcome::Value(Some(upper))
    );
}

#[test]
fn extreme_variance_reads_fixed_moments_at_the_resident_tail_budget() {
    let codec = IndicatorCodec::new(
        IndicatorKernel::WindowReduction { period: 33, reduction: Reduction::Var { ddof: 0 } },
        Default::default(),
    ).unwrap();
    let ample_budget = MemoryBudget::with_cap(1 << 20);
    let mut ample = ample_budget.try_reserve(0, "seed variance").unwrap();
    let mut state = codec.start(0, &mut ample).unwrap();
    for i in 0..33 {
        let price = 2.0_f64.powi(1000 - 60 * i as i32);
        codec.advance_row(&mut state, i, &[Some(price)], codec.clock(), &mut ample).unwrap();
    }
    let resident = 33 * size_of::<usize>() + 33 * size_of::<Option<f64>>();
    let bound = ar7_capped_budget_with_quantum(resident as u64, 1);
    let maximum = 2.0_f64.powi(1000);
    // One term is of order 2^1000, and the remaining terms do not affect
    // whether the variance is beyond the finite binary64 range.
    {
        let mut bound_res = bound.try_reserve(0, "variance tail").unwrap();
        assert_eq!(
            codec.advance_row(&mut state, 33, &[Some(maximum)], codec.clock(), &mut bound_res).unwrap(),
            StepOutcome::Value(Some(f64::INFINITY))
        );
    }
    assert_ar7_reclaimed(&bound, 0);
    assert_ar7_cap_bounded(&bound);
}

#[cfg(volas_test_work)]
#[test]
fn wide_owned_variance_and_covariance_visit_only_entering_and_expiring_pairs() {
    const ROWS: usize = 1_024;
    let high = 2.0_f64.powi(512);
    let variance = 2.0_f64.powi(1022);
    let budget = ar7_capped_budget(1 << 20);
    for period in [32, 256] {
        let reduction = |reduction| IndicatorKernel::WindowReduction { period, reduction };
        for (kernel, expected, paired) in [
            (reduction(Reduction::Var { ddof: 0 }), variance, false),
            (reduction(Reduction::Cov { ddof: 0 }), -variance, true),
            (reduction(Reduction::Corr), -1.0, true),
            (IndicatorKernel::Correlation { period }, -1.0, true),
        ] {
            let codec = IndicatorCodec::new(kernel, Default::default()).unwrap();
            let mut workspace = budget.try_reserve(0, "removable moments").unwrap();
            let mut state = codec.start(0, &mut workspace).unwrap();
            for row in 0..ROWS {
                let prices = if row % 2 == 0 { [Some(high), Some(1.0)] } else { [Some(1.0), Some(high)] };
                let actual = codec.advance_row(&mut state, row, &prices[..1+usize::from(paired)], codec.clock(), &mut workspace).unwrap();
                // Each full window has equal numbers of both values. After
                // rounding its variance is (2^511)^2 and y is its reflection.
                assert_eq!(actual, StepOutcome::Value((row + 1 >= period).then_some(expected)));
            }
            drop(state);
            drop(workspace);
            assert_eq!(budget.report().reserved_bytes, 0);
        }
    }
}

#[test]
fn extreme_reductions_preserve_validity_and_exact_successor_values() {
    use volas_compute::resume::{CaptureRequest, IndicatorInput, IndicatorStep};
    use volas_core::{Column, Scalar};

    const PERIOD: usize = 32;
    let big = 2.0_f64.powi(512);
    let half_square = 2.0_f64.powi(1022);
    let price = |row| if row % 2 == 0 { big } else { 1.0 };
    let opposite = |row| if row % 2 == 0 { 1.0 } else { big };
    let budget = MemoryBudget::with_cap(1 << 20);
    let mut storage = budget.try_reserve(0, "extreme reductions").unwrap();
    let prices = Column::f64((0..2 * PERIOD).map(price).collect());
    let reflected = Column::f64((0..2 * PERIOD).map(opposite).collect());
    let reduction = |reduction| IndicatorKernel::WindowReduction { period: PERIOD, reduction };
    for (kernel, expected, paired) in [
        (reduction(Reduction::Var { ddof: 0 }), half_square, false),
        (reduction(Reduction::Std { ddof: 0 }), 2.0_f64.powi(511), false),
        (reduction(Reduction::Sem { ddof: 0 }), 2.0_f64.powi(508) * std::f64::consts::SQRT_2, false),
        (reduction(Reduction::Cov { ddof: 0 }), -half_square, true),
        (reduction(Reduction::Corr), -1.0, true),
        (IndicatorKernel::Correlation { period: PERIOD }, -1.0, true),
    ] {
        let codec = IndicatorCodec::new(kernel, Default::default()).unwrap();
        let cols = [&prices, &reflected];
        let input = IndicatorInput { columns: &cols[..1 + usize::from(paired)], origin: volas_core::PhysicalRow(0) };
        let cap = codec
            .prepare_capture(CaptureRequest { input, rows: volas_core::PhysicalRow(0)..volas_core::PhysicalRow(PERIOD - 1), marks: &[], initial: None })
            .unwrap()
            .capture(&mut storage)
            .unwrap();
        assert!(!cap.values.is_valid(PERIOD - 2));
        let mut encoded = Vec::new();
        codec.encode_state_funded(&cap.end, &mut encoded, &mut storage).unwrap();
        let mut state = codec.decode_state(encoded.as_slice(), &mut storage).unwrap();
        let enc_cap = encoded.capacity() as u64;
        drop(encoded);
        storage.shrink(enc_cap);
        for row in PERIOD - 1..2 * PERIOD {
            let actual = codec.step(&mut state, input, volas_core::PhysicalRow(row), &mut storage).unwrap();
            assert_eq!(actual, IndicatorStep::Value(Scalar::F64(expected)));
            assert_eq!(state.next_row(), row + 1);
        }
    }
}

#[cfg(volas_test_work)]
#[test]
fn owned_exponent_staircases_expire_without_reading_the_retained_window() {
    const PERIOD: usize = 16;
    let budget = ar7_capped_budget(1 << 20);
    for (reduction, paired) in [
        (Reduction::Var { ddof: 0 }, false),
        (Reduction::Cov { ddof: 0 }, true),
        (Reduction::Corr, true),
    ] {
        let codec = IndicatorCodec::new(IndicatorKernel::WindowReduction { period: PERIOD, reduction }, Default::default()).unwrap();
        let mut workspace = budget.try_reserve(0, "owned moment work").unwrap();
        let mut state = codec.start(0, &mut workspace).unwrap();
        for row in 0..24 {
            let price = 2.0_f64.powi(470 - 60 * row as i32);
            let pair = [Some(price); 2];
            let value = codec.advance_row(&mut state, row, &pair[..1 + usize::from(paired)], codec.clock(), &mut workspace);
            let expected = (row + 1 >= PERIOD).then(|| {
                if reduction == Reduction::Corr { return 1.0; }
                // Every successive value is 2^-60 of the leading power.
                // At binary64 precision the variance rounds to the variance
                // of one leading power and fifteen zeros.
                let leading = 470 - 60 * (row + 1 - PERIOD) as i32;
                (15.0 / 256.0) * 2.0_f64.powi(2 * leading)
            });
            assert_eq!(value.unwrap(), StepOutcome::Value(expected));
        }
        drop(state);
        drop(workspace);
        assert_eq!(budget.report().reserved_bytes, 0);
    }
}

#[cfg(volas_test_work)]
#[test]
fn overflow_expiry_and_block_anchors_read_only_the_ring_edges() {
    use volas_compute::resume::{CaptureRequest, IndicatorInput, IndicatorStep};
    use volas_core::{Column, PhysicalRow, Scalar};

    let budget = ar7_capped_budget(1 << 20);
    for period in [32, 256] {
        let price = |i| if i == 1 { 2.0_f64.powi(512) } else { 1.0 + (i % 3) as f64 };
        let input_col = Column::f64((0..=2 * period).map(price).collect());
        for (reduction, paired) in [(Reduction::Var { ddof: 0 }, false), (Reduction::Cov { ddof: 0 }, true)] {
            let codec = IndicatorCodec::new(IndicatorKernel::WindowReduction { period, reduction }, Default::default()).unwrap();
            let cols = [&input_col, &input_col];
            let input = IndicatorInput { columns: &cols[..1 + usize::from(paired)], origin: PhysicalRow(0) };
            let mut workspace = budget.try_reserve(0, "moment work").unwrap();
            let cap = codec
                .prepare_capture(CaptureRequest {
                    input,
                    rows: PhysicalRow(0)..PhysicalRow(period + 1),
                    marks: &[],
                    initial: None,
                })
                .unwrap()
                .capture(&mut workspace)
                .unwrap();
            let mut state = cap.end;
            for row in period + 1..=2 * period {
                let value = codec.step(&mut state, input, PhysicalRow(row), &mut workspace);
                let range = row + 1 - period..=row;
                let sum: f64 = range.clone().map(price).sum();
                let square: f64 = range.map(|i| price(i) * price(i)).sum();
                let n = period as f64;
                let expected = (n * square - sum * sum) / (n * n);
                assert_eq!(value.unwrap(), IndicatorStep::Value(Scalar::F64(expected)));
            }
            drop(state);
            drop(cap.values);
            drop(cap.marks);
            drop(workspace);
            assert_eq!(budget.report().reserved_bytes, 0);
        }
    }
}
