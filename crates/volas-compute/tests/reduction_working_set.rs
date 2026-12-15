//! Exact reduction values, compact restore, and steady-state work.

use volas_compute::metadata::BollLine;
use volas_compute::resume::StepOutcome;
use volas_compute::{IndicatorCodec, IndicatorKernel};
use volas_core::{MemoryBudget, Reduction, VolasError};

#[path = "../../volas-core/tests/support/allocation.rs"]
mod allocation;

#[test]
fn bollinger_restore_authenticates_the_narrow_square_sum() {
    let storage = MemoryBudget::with_cap(Some(1 << 20)).workspace("Bollinger checkpoint");
    let codec = IndicatorCodec::new(
        IndicatorKernel::Bollinger { period: 3, times: 2.0, line: BollLine::Upper },
        Default::default(),
    ).unwrap();
    let mut state = codec.start(0, &storage).unwrap();
    for row in 0..3 {
        codec.advance_row(&mut state, row, &[Some((row + 1) as f64)], codec.clock(), &storage).unwrap();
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
    assert!(matches!(codec.restore(&altered, &storage), Err(VolasError::Value(_))));
    let mut restored = codec.restore(&words, &storage).unwrap();
    // [2,3,4] has mean 3 and population variance 2/3.
    let upper = 3.0 + 2.0 * (2.0_f64 / 3.0).sqrt();
    assert_eq!(
        codec.advance_row(&mut restored, 3, &[Some(4.0)], codec.clock(), &storage).unwrap(),
        StepOutcome::Value(Some(upper))
    );
}

#[test]
fn extreme_variance_reads_fixed_moments_at_the_resident_tail_budget() {
    let codec = IndicatorCodec::new(
        IndicatorKernel::WindowReduction { period: 33, reduction: Reduction::Var { ddof: 0 } },
        Default::default(),
    ).unwrap();
    let ample = MemoryBudget::with_cap(Some(1 << 20)).workspace("seed variance");
    let mut state = codec.start(0, &ample).unwrap();
    for i in 0..33 {
        let price = 2.0_f64.powi(1000 - 60 * i as i32);
        codec.advance_row(&mut state, i, &[Some(price)], codec.clock(), &ample).unwrap();
    }
    let resident = 33 * (size_of::<usize>() + size_of::<Option<f64>>());
    let bound = MemoryBudget::with_cap(Some(resident as u64));
    let maximum = 2.0_f64.powi(1000);
    // One term is of order 2^1000, and the remaining terms do not affect
    // whether the variance is beyond the finite binary64 range.
    assert_eq!(
        codec.advance_row(&mut state, 33, &[Some(maximum)], codec.clock(), &bound.workspace("variance tail")).unwrap(),
        StepOutcome::Value(Some(f64::INFINITY))
    );
    assert_eq!(bound.committed(), 0);
}

#[cfg(volas_test_work)]
#[test]
fn wide_owned_variance_and_covariance_visit_only_entering_and_expiring_pairs() {
    use volas_numeric::exact::work::measure_work;

    const ROWS: usize = 1_024;
    let high = 2.0_f64.powi(512);
    let variance = 2.0_f64.powi(1022);
    let workspace = MemoryBudget::with_cap(Some(1 << 20)).workspace("removable moments");
    for period in [32, 256] {
        let reduction = |reduction| IndicatorKernel::WindowReduction { period, reduction };
        for (kernel, expected, paired) in [
            (reduction(Reduction::Var { ddof: 0 }), variance, false),
            (reduction(Reduction::Cov { ddof: 0 }), -variance, true),
            (reduction(Reduction::Corr), -1.0, true),
            (IndicatorKernel::Correlation { period }, -1.0, true),
        ] {
            let codec = IndicatorCodec::new(kernel, Default::default()).unwrap();
            let mut state = codec.start(0, &workspace).unwrap();
            let ((), visits) = measure_work(3 * ROWS, || {
                for row in 0..ROWS {
                    let prices = if row % 2 == 0 { [Some(high), Some(1.0)] } else { [Some(1.0), Some(high)] };
                    let actual = codec.advance_row(&mut state, row, &prices[..1+usize::from(paired)], codec.clock(), &workspace).unwrap();
                    // Each full window has equal numbers of both values. After
                    // rounding its variance is (2^511)^2 and y is its reflection.
                    assert_eq!(actual, StepOutcome::Value((row + 1 >= period).then_some(expected)));
                }
            });
            assert_eq!(visits, 2 * ROWS - period);
        }
    }
}

#[test]
fn borrowed_extreme_reductions_preserve_validity_and_exact_successor_values() {
    use volas_compute::ring::{RingBuffer, RingLayout, RingRow, RingSeed, RingSnapshot};
    use volas_compute::Clock;
    use volas_core::materialization::StateWorkspace;
    use volas_core::{Column, Scalar};

    const PERIOD: usize = 32;
    let big = 2.0_f64.powi(512);
    let half_square = 2.0_f64.powi(1022);
    let price = |row| if row % 2 == 0 { big } else { 1.0 };
    let opposite = |row| if row % 2 == 0 { 1.0 } else { big };
    let storage = MemoryBudget::with_cap(Some(1 << 20)).workspace("borrowed extreme reductions");
    let prices = Column::f64((0..PERIOD).map(price).collect());
    let reflected = Column::f64((0..PERIOD).map(opposite).collect());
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
        let pass = codec.capture_pass(&[&prices, &reflected][..1+usize::from(paired)], 0, 0..PERIOD - 1, &[], &storage).unwrap();
        assert!(!pass.values.is_valid(PERIOD - 2));
        let mut layouts = [RingLayout::default()];
        codec.ring_layouts_for_prefix(PERIOD, &mut layouts).unwrap();
        let mut seeds = [RingSeed::default()];
        codec.seed_ring(&pass.after, &mut seeds).unwrap();
        // Binding/cursor and the seven count and eight three-word sum fields
        // precede the derived moments. Each limb uses two u32-valued words.
        const BASE_WORDS: usize = 31 + 2 * 7 + 3 * 8;
        const FIRST_WORDS: usize = 2 * (2098 + usize::BITS as usize + 1).div_ceil(64);
        const SECOND_WORDS: usize = 2 * (4196 + usize::BITS as usize + 1).div_ceil(64);
        let added = if paired { 2 * FIRST_WORDS + 3 * SECOND_WORDS } else { FIRST_WORDS + SECOND_WORDS };
        assert_eq!(layouts[0].kernel_words, BASE_WORDS + added);
        let legacy = [RingLayout { kernel_words: BASE_WORDS, ..layouts[0] }];
        let old_bytes = RingBuffer::required_bytes(&legacy).unwrap();
        let bytes = RingBuffer::required_bytes(&layouts).unwrap();
        // Three float64 kernel copies plus three u32 journal index lists.
        assert_eq!(bytes - old_bytes, added as u128 * 36);
        let mut owner = StateWorkspace::admit_host("borrowed extreme reductions", 0, bytes).unwrap();
        let mut allocation = owner.claim(1, bytes).unwrap();
        let encode = |snapshot: RingSnapshot<'_>, output: &mut [f64]| {
            volas_compute::write_ring_state(snapshot, 0..1, output)
        };
        let (mut ring, heap) = allocation::measure_retained(|| {
            RingBuffer::open(&layouts, &seeds, pass.after.len(), encode, &mut allocation).unwrap().unwrap()
        });
        assert_eq!(bytes, heap as u128 + size_of::<RingBuffer>() as u128);
        assert_eq!(ring.allocated_bytes(), bytes);
        let mut short = StateWorkspace::admit_host("legacy ring capacity", 0, old_bytes).unwrap();
        let mut short = short.claim(1, old_bytes).unwrap();
        assert!(matches!(
            RingBuffer::open(&layouts, &seeds, pass.after.len(), encode, &mut short),
            Err(VolasError::Memory(_))
        ));
        for row in PERIOD - 1..2 * PERIOD {
            let resident = ring.allocated_bytes();
            let mut step = ring.step(RingRow::Last, codec.ring_state_words().unwrap());
            let terms = [Scalar::F64(price(row)), Scalar::F64(opposite(row))];
            let actual = codec.advance_scalar_ring(
                &mut step, 0, row, &terms[..1+usize::from(paired)], Clock::Observations, &storage, resident,
            ).unwrap();
            // Every retained set has 16 of each level. Its exact population
            // variance is (2^512 - 1)^2 / 4, which rounds to 2^1022.
            assert_eq!(actual, StepOutcome::Value(Some(expected)));
            assert!(step.prepare());
            assert!(ring.commit_staged());
            let mut record = vec![0.0; codec.ring_state_words().unwrap()];
            assert_eq!(record.len(), ring.snapshot_len(RingRow::Last));
            encode(ring.snapshot(RingRow::Last), &mut record).unwrap();
            let cursor = codec.inspect_words(record.len(), |i| record[i]).unwrap();
            assert_eq!(cursor.next_row, row + 1);
        }
    }
}
