use std::cell::Cell;
use volas_compute::{pass::States, raw::{indicators as ind, kernels}};

#[cfg(any(debug_assertions, feature = "test-work"))]
use ind::measure_finite_composition_work;

fn same_bits(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "row {i}");
    }
}

#[test]
fn ordinary_finite_compositions_do_constant_boundary_work() {
    for width in [16, 125, 2_000] {
        let prices: Vec<_> = (0..3 * width + 32).map(|i| (11 * i % 17) as f64 - 8.0).collect();
        let total = prices.len();
        let fast = ind::MaStage::new(1, 0).unwrap();
        let slow = ind::MaStage::new(width, 2).unwrap();
        let smooth = ind::MaStage::new(7, 5).unwrap();
        let signal = ind::FiniteComposition::difference(fast, slow, Some(smooth), false).unwrap();
        let reads = Cell::new(0);
        let at = |slot, row| {
            assert_eq!(slot, 0);
            reads.set(reads.get() + 1);
            prices.get(row).copied()
        };
        let mut previous = vec![0.0; signal.state_words()];
        let mut next = previous.clone();
        for (row, _) in prices.iter().enumerate() {
            reads.set(0);
            let value = signal.step(row, at, &previous, &mut next).unwrap().unwrap();
            assert!(reads.get() <= 64, "period {width}, row {row}: {} reads", reads.get());
            if row < width + 5 {
                assert!(value.is_nan());
            } else if row == width + 5 || row == total - 1 {
                let denominator = (width * (width + 1) / 2) as i64;
                let numerator: i64 = [1, 2, 3, 4, 3, 2, 1].into_iter()
                    .zip(row - 6..=row)
                    .map(|(w, end)| {
                        let weighted: i64 = prices[end + 1 - width..=end].iter()
                            .enumerate().map(|(i, &x)| (i + 1) as i64 * x as i64).sum();
                        w * (denominator * prices[end] as i64 - weighted)
                    })
                    .sum();
                assert_eq!(value.to_bits(), (numerator as f64 / (16 * denominator) as f64).to_bits());
            }
            std::mem::swap(&mut previous, &mut next);
        }

        let mut states = States::with_marks(vec![width, 2 * width]);
        let captured = ind::hma_pass(&prices, width, 0, &mut states);
        same_bits(&captured, &ind::hma(&prices, width, 0));

        #[cfg(any(debug_assertions, feature = "test-work"))]
        {
            let spans = [width, 2 * width];
            for capture in [false, true] {
                let mut states = States::with_marks(spans.to_vec());
                let (_, [reads, promotions, copied]) = measure_finite_composition_work(|| {
                    if capture {
                        ind::hma_pass(&prices, width, 0, &mut states)
                    } else {
                        ind::hma(&prices, width, 0)
                    }
                });
                assert!((total..=64 * total).contains(&reads), "HMA period {width}");
                assert_eq!(promotions, 0);
                if capture {
                    assert!(copied <= (spans.len() + 2) * ind::hma_state_len(width));
                } else {
                    assert_eq!(copied, 0);
                }
            }
            let (_, [reads, promotions, copied]) = measure_finite_composition_work(|| {
                ind::bbi(&prices, 3, 6, width, width + 1, 0)
            });
            assert!((total..=64 * total).contains(&reads), "BBI period {width}");
            assert_eq!((promotions, copied), (0, 0));
        }
    }

    let fast = ind::MaStage::new(1, 0).unwrap();
    let slow = ind::MaStage::new(3, 0).unwrap();
    let histogram = ind::FiniteComposition::difference(fast, slow, Some(fast), true).unwrap();
    let prices = [f64::NEG_INFINITY, 1.0, 3.0, 5.0];
    let mut previous = vec![0.0; histogram.state_words()];
    let mut next = previous.clone();
    for row in 0..prices.len() {
        let value = histogram.step(row, |_, i| prices.get(i).copied(), &previous, &mut next).unwrap().unwrap();
        if row < 3 {
            assert!(value.is_nan(), "all original legs are required at row {row}");
        } else {
            assert_eq!(value.to_bits(), 0);
        }
        std::mem::swap(&mut previous, &mut next);
    }

    let [close, mut low, open, high] = [8.0, 2.0, 4.0, 6.0].map(|x| [x; 27]);
    low[3] = f64::INFINITY;
    let dkx = || ind::dkx_ma(&open, &high, &low, &close, 4, 0);
    #[cfg(any(debug_assertions, feature = "test-work"))]
    let value = {
        let (value, [reads, promotions, copied]) = measure_finite_composition_work(dkx);
        assert!((4 * 27..=64 * 27).contains(&reads));
        assert_eq!((promotions, copied), (0, 0));
        value
    };
    #[cfg(not(any(debug_assertions, feature = "test-work")))]
    let value = dkx();
    assert!(value[..26].iter().all(|x| x.is_nan()));
    assert_eq!(value[26].to_bits(), 6.0_f64.to_bits());
}

#[test]
fn wide_finite_compositions_stay_incremental_after_promotion() {
    let prices: Vec<_> = (0..5_000).map(|i| {
        if i % 2 == 0 { f64::MAX } else { -f64::MAX }
    }).collect();
    let stage = |period, kind| ind::MaStage::new(period, kind).unwrap();
    let signal = ind::FiniteComposition::difference(stage(1, 0), stage(3, 0), Some(stage(500, 5)), false).unwrap();
    let mut previous = vec![0.0; signal.state_words()];
    let mut next = previous.clone();
    let reads = Cell::new(0);
    let at = |_, row: usize| {
        reads.set(reads.get() + 1);
        prices.get(row).copied()
    };
    let exercise = || {
        for row in 0..prices.len() {
            let value = signal.step(row, at, &previous, &mut next).unwrap().unwrap();
            if row >= signal.lookback() {
                assert_eq!(value.to_bits(), 0, "row {row}");
            } else {
                assert!(value.is_nan(), "row {row}");
            }
            std::mem::swap(&mut previous, &mut next);
        }
    };
    #[cfg(any(debug_assertions, feature = "test-work"))]
    {
        let (_, [_, promotions, copied]) = measure_finite_composition_work(exercise);
        assert_eq!(promotions, 1);
        assert_eq!(copied, prices.len() * signal.state_words());
    }
    #[cfg(not(any(debug_assertions, feature = "test-work")))]
    {
        let mut exercise = exercise;
        exercise();
    }
    assert!(reads.get() <= 40_000, "{} raw reads", reads.get());

    let row = 3_000;
    let start = row - 1 - signal.lookback();
    reads.set(0);
    let value = signal.seed(row - 1, |slot, i| (i >= start).then(|| at(slot, i)).flatten(), &mut previous).unwrap();
    assert_eq!(value.unwrap().to_bits(), 0);
    assert_eq!(reads.get(), signal.lookback() + 1);
    next.fill(123.0);
    assert_eq!(signal.step(row, |slot, i| (i > start).then(|| at(slot, i)).flatten(), &previous, &mut next).unwrap(), None);
    assert!(next.iter().all(|&word| word == 123.0));
    assert_eq!(signal.step(row + 1, at, &previous, &mut next).unwrap(), None);
    assert!(next.iter().all(|&word| word == 123.0));
    assert_eq!(signal.step(row, at, &previous, &mut next).unwrap().unwrap().to_bits(), 0);
    let replaced = signal.step(row, |slot, i| if i == row { Some(-f64::MAX) } else { at(slot, i) }, &previous, &mut next)
        .unwrap().unwrap();
    assert!(replaced.is_finite() && replaced < 0.0);

    let line = ind::FiniteComposition::difference(stage(1, 0), stage(3, 0), None, false).unwrap();
    let mut checkpoint = vec![0.0; line.state_words()];
    for sign in [-1.0, 1.0] {
        let extreme = [-sign * f64::MAX, -sign * f64::MAX, sign * f64::MAX];
        let value = line.seed(2, |_, i| extreme.get(i).copied(), &mut checkpoint).unwrap().unwrap();
        assert_eq!(value, sign * f64::INFINITY);
    }

    let line = ind::FiniteComposition::difference(stage(1, 0), stage(4, 0), None, false).unwrap();
    let mut checkpoint = vec![0.0; line.state_words()];
    let q = f64::from_bits(1);
    let half = f64::MAX / 2.0;
    let prices = [4.0 * q, half, f64::MAX, half];
    let value = line.seed(3, |_, i| prices.get(i).copied(), &mut checkpoint).unwrap().unwrap();
    assert_eq!(value.to_bits(), (-q).to_bits());
}

#[test]
fn sma_writes_the_prevalidated_output_extent() {
    for (input, period, expected) in [
        (vec![f64::NAN; 6], 3, vec![f64::NAN; 6]),
        (vec![f64::NAN, f64::NAN, 2.0, 4.0, 6.0], 3, vec![f64::NAN, f64::NAN, f64::NAN, f64::NAN, 4.0]),
        (vec![f64::NAN, 1.0, 3.0, 5.0, 7.0], 2, vec![f64::NAN, f64::NAN, 2.0, 4.0, 6.0]),
    ] {
        let mut states = States::with_marks((1..input.len()).collect());
        assert_eq!(kernels::sma(&input, period, 7).len(), input.len());
        same_bits(&kernels::sma(&input, period, 7), &expected);
        same_bits(&kernels::sma_pass(&input, period, 7, &mut states), &expected);
    }
    let baseline = include_str!("../../../scripts/asm_baseline.txt");
    for probe in ["probe_ma exact 244", "probe_ema exact 149"] {
        assert!(baseline.lines().any(|line| line == probe), "missing assembly gate {probe}");
    }
}
