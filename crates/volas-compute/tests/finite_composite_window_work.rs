use std::cell::Cell;
use volas_compute::{pass::{States, ValueSink}, raw::{indicators as ind, kernels}};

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
fn trima_near_zero_uses_only_window_boundary_reads() {
    let tiny = f64::from_bits(1);
    for width in [16_usize, 2_000] {
        let stage = ind::MaStage::new(width, 5).unwrap();
        for term in [0.0, tiny, 3.0 * tiny, -3.0 * tiny] {
            let mut values: Vec<_> = (0..2 * width + 96)
                .map(|i| if i % 2 == 0 { 0.0 } else { term })
                .collect();
            values[..3].fill(f64::NAN);
            let extra = 2 * width + 32;
            if term == tiny { values[extra] = tiny; }
            let mut states = States::with_marks(vec![width + 8]);
            let capture = || ind::trima_pass(&values, width, 7, &mut states);
            #[cfg(any(debug_assertions, feature = "test-work"))]
            let batch = {
                let (output, [reads, _, _]) = measure_finite_composition_work(capture);
                assert!(reads <= 4 * values.len(), "width {width}: {reads} capture reads");
                output
            };
            #[cfg(not(any(debug_assertions, feature = "test-work")))]
            let batch = {
                let mut capture = capture;
                capture()
            };
            same_bits(&batch, &ind::trima(&values, width, 7));
            let mut previous = stage.initial(values.len(), 7).unwrap();
            let mut next = previous.clone();
            let mut resumed = states.points.at(width + 8).unwrap().to_vec();
            let mut resumed_next = resumed.clone();
            let reads = Cell::new(0);
            for (row, &expected) in batch.iter().enumerate() {
                reads.set(0);
                let got = stage.step(row, |j| { reads.set(reads.get() + 1); values[j] }, &previous, &mut next).unwrap();
                assert!(reads.get() <= 8, "width {width}, row {row}: {} reads", reads.get());
                assert_eq!(got.to_bits(), expected.to_bits(), "width {width}, row {row}");
                if row >= width + 8 {
                    assert_eq!(ind::trima_step(&values, width, row, &resumed, &mut resumed_next).unwrap().to_bits(), expected.to_bits());
                    std::mem::swap(&mut resumed, &mut resumed_next);
                }
                if row >= width + 2 {
                    // The inner width is even, so the two parities have equal
                    // weight. One extra unit makes the midpoint round up.
                    let units = if term.abs() == 3.0 * tiny { 2 }
                        else { u64::from(term == tiny && (extra..extra + width).contains(&row)) };
                    assert_eq!(expected.to_bits(), (term.to_bits() & (1 << 63)) | units);
                }
                std::mem::swap(&mut previous, &mut next);
            }
            assert_eq!(previous, resumed);
            assert_eq!(Some(previous), states.after);
        }
    }
}

#[cfg(any(debug_assertions, feature = "test-work"))]
#[test]
fn a_finite_composition_demotes_after_an_extreme_leaves() {
    let width = 32;
    let sma = |period| ind::MaStage::new(period, 0).unwrap();
    let composition = ind::FiniteComposition::difference(sma(1), sma(width), None, false).unwrap();
    let mut prices = vec![1.0; 3 * width];
    prices[width - 1] = f64::MAX;
    let mut state = vec![0.0; composition.state_words()];
    let mut next = state.clone();
    let mut saw_wide = false;
    for row in 0..prices.len() {
        let (out, [reads, _, copied]) = measure_finite_composition_work(|| {
            composition.step(row, |_, j| prices.get(j).copied(), &state, &mut next).unwrap().unwrap()
        });
        assert!(reads <= 4);
        saw_wide |= next[0] == 2.0;
        if row >= 2 * width {
            assert_eq!(out.to_bits(), 0);
            assert_eq!(next[0], 1.0);
            assert!(copied < composition.state_words());
        }
        std::mem::swap(&mut state, &mut next);
    }
    assert!(saw_wide);
}

#[test]
fn sma_writes_the_prevalidated_output_extent() {
    for (input, period, expected) in [
        (vec![f64::NAN; 6], 3, vec![f64::NAN; 6]),
        (vec![f64::NAN, f64::NAN, 2.0, 4.0, 6.0], 3, vec![f64::NAN, f64::NAN, f64::NAN, f64::NAN, 4.0]),
        (vec![f64::NAN, 1.0, 3.0, 5.0, 7.0], 2, vec![f64::NAN, f64::NAN, 2.0, 4.0, 6.0]),
        (vec![1.0, f64::from_bits(0x7ff8_0000_dead_beef), 3.0, 5.0], 2, vec![f64::NAN, f64::NAN, f64::NAN, 4.0]),
    ] {
        let mut states = States::with_marks((1..input.len()).collect());
        assert_eq!(kernels::sma(&input, period, 7).len(), input.len());
        same_bits(&kernels::sma(&input, period, 7), &expected);
        same_bits(&kernels::sma_pass(&input, period, 7, &mut states), &expected);
        let sink = ValueSink::run(None, |sink| Ok(kernels::sma_pass(&input, period, 7, sink))).unwrap();
        same_bits(&sink, &expected);
    }
    let baseline = include_str!("../../../scripts/asm_baseline.txt");
    for probe in ["probe_ma", "probe_ema"] {
        assert!(baseline.lines().any(|line| {
            let mut fields = line.split_whitespace();
            fields.next() == Some(probe) && fields.next() == Some("exact")
                && fields.next().and_then(|count| count.parse::<usize>().ok()).is_some_and(|count| count > 0)
                && fields.next().is_none()
        }), "missing assembly gate {probe}");
    }
}

#[test]
fn sma_value_sink_has_a_production_assembly_gate() {
    let inventory = include_str!("../../../scripts/hot_asm_inventory.txt");
    assert!(inventory.lines().any(|line| {
        let mut fields = line.split('|');
        fields.next() == Some("volas-compute") && fields.next() == Some("sma_value_kernel")
            && fields.next() == Some("max")
    }));
}
