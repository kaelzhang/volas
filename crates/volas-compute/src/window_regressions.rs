use crate::raw::indicators as ind;
use volas_numeric::exact::work::measure_work;
use volas_numeric::ieee::shift;

#[test]
fn dispersion_threshold_crossings_keep_linear_work_and_step_bits() {
    const N: usize = 384;
    const W: usize = 256;
    // Each complete window alternates between 299 and 301 exponent bits.
    // All shifted squares overflow in the original units.
    let data: Vec<_> = (0..N)
        .map(|i| shift(1.0, (500 + 300 * i / (W - 1) + i % 2) as i32))
        .collect();
    let (batch, used) = measure_work(48 * N, || ind::stddev(&data, W, 1.0, 0));
    assert!(used >= W);
    for (row, value) in batch.iter().enumerate().skip(W - 1) {
        let anchor = data[row / W * W];
        let reference = volas_numeric::window::window_shifted_var_stat(
            data[row + 1 - W..=row].iter().copied(), anchor, W, Some(1.0),
        );
        assert_eq!(value.to_bits(), reference.to_bits(), "row {row}");
    }
}

#[test]
fn flat_brar_ar_keeps_linear_work() {
    const W: usize = 64;
    const N: usize = 3 * W;
    let flat = [1.0; N];
    let (values, _) = measure_work(16 * N, || ind::brar_ar(&flat, &flat, &flat, W, 0));
    assert!(values.iter().all(|x| x.is_nan()));
}

#[test]
fn flat_brar_br_keeps_linear_work() {
    const W: usize = 64;
    const N: usize = 3 * W;
    let flat = [1.0; N];
    let (values, _) = measure_work(16 * N, || ind::brar_br(&flat, &flat, &flat, W, 0));
    assert!(values.iter().all(|x| x.is_nan()));
}

#[test]
fn one_sided_vr_keeps_linear_work() {
    const W: usize = 64;
    const N: usize = 3 * W;
    let close: Vec<_> = (1..=N).map(|i| i as f64).collect();
    let (values, _) = measure_work(16 * N, || ind::vr(&close, &[1.0; N], W, 0));
    assert!(values[..W].iter().all(|x| x.is_nan()));
    assert!(values[W..].iter().all(|&x| x == f64::INFINITY));
}

#[test]
fn flat_chop_keeps_linear_work() {
    const W: usize = 64;
    const N: usize = 3 * W;
    let flat = [1.0; N];
    let (values, _) = measure_work(16 * N, || ind::chop(&flat, &flat, &flat, W, 0));
    assert!(values.iter().all(|x| x.is_nan()));
}

#[test]
fn dpo_near_mean_keeps_linear_work() {
    const W: usize = 63;
    const N: usize = 3 * W;
    // The average is 1 + one third of an ULP at 1. The two repeated
    // 1.0 prices therefore cancel the upper word of the mean exactly.
    let close: Vec<_> = (0..N).map(|i| if i % 3 == 2 { 1.0_f64.next_up() } else { 1.0 }).collect();
    let (values, _) = measure_work(16 * N, || ind::dpo(&close, W, 0));
    for (row, &value) in values.iter().enumerate().skip(W - 1) {
        let want = if (row - W / 2 - 1) % 3 == 2 { 2.0 } else { -1.0 } * f64::EPSILON / 3.0;
        assert_eq!(value.to_bits(), want.to_bits(), "row {row}");
    }
}

#[test]
fn squeeze_overflowing_delta_keeps_linear_work() {
    const W: usize = 15;
    const N: usize = 4 * W;
    let close: Vec<_> = (0..N).map(|i| if i % 3 == 2 { f64::MAX } else { -f64::MAX }).collect();
    let (values, _) = measure_work(24 * N, || ind::ttm_squeeze_momentum(&close, &close, &close, W, 0));
    assert!(values[..2 * (W - 1)].iter().all(|x| x.is_nan()));
    assert!(values[2 * (W - 1)..].iter().all(|x| x.is_finite()));
}

#[test]
fn adxr_batch_resume_moves_a_single_window() {
    const W: usize = 32;
    const START: usize = 3 * W;
    const N: usize = START + 2 * W;
    let close: Vec<_> = (1..=N).map(|i| i as f64).collect();
    let seed = &close[..START];
    let initial = ind::adxr_final_state_with(seed, seed, seed, W, false).unwrap();
    let mut batch = Vec::new();
    let (state, _) = measure_work(4 * (N - START + W), || {
        ind::adxr_resume(&close, &close, &close, W, START, &initial, &mut batch).unwrap()
    });
    let mut previous = initial;
    for (row, got) in (START..N).zip(batch) {
        let mut next = vec![0.0; previous.len()];
        let expected = ind::adxr_resume_one(&close, &close, &close, W, row, &previous, &mut next).unwrap();
        assert_eq!(got.to_bits(), expected.to_bits(), "row {row}");
        previous = next;
    }
    assert_eq!(state, previous);
}

#[test]
fn squeeze_near_midpoint_keeps_linear_work() {
    const W: usize = 63;
    const N: usize = 3 * W;
    // The exact close mean differs from both extrema by less than one ULP.
    let close: Vec<_> = (0..N).map(|i| if i % 3 == 2 { 1.0_f64.next_up() } else { 1.0 }).collect();
    let extrema = [1.0; N];
    let (values, _) = measure_work(16 * N, || ind::ttm_squeeze_momentum(&extrema, &extrema, &close, W, 0));
    assert!(values[..2 * (W - 1)].iter().all(|x| x.is_nan()));
    assert!(values[2 * (W - 1)..].iter().all(|x| x.is_finite()));
}

#[test]
fn correl_sparse_recovery_keeps_linear_work() {
    use volas_numeric::window::SlidingCorrel;
    const W: usize = 64;
    const N: usize = 3 * W;
    let data: Vec<_> = (0..N).map(|i| if i.is_multiple_of(2) { 1.0 } else { shift(1.0, 520) }).collect();
    let mut recovery = SlidingCorrel::default();
    measure_work(16 * N, || {
        for i in (W - 1..N).step_by(2) {
            assert_eq!(recovery.step(i, W, &data, &data, (data[i], data[i])), 1.0);
        }
    });
}

#[test]
fn beta_sparse_recovery_keeps_linear_work() {
    use volas_numeric::window::SlidingBeta;
    use volas_numeric::quotient::Quotient;
    
    const W: usize = 64;
    const N: usize = 3 * W;
    let value = |i: usize| if i.is_multiple_of(2) { 1.0 } else { 2.0 };
    let plain = |i| (value(i), value(i), true);
    let exact = |i| {
        let q = || Quotient::of(value(i));
        (q(), q())
    };
    for overflow in [false, true] {
        let mut recovery = SlidingBeta::default();
        let returns = |i| if overflow { (f64::INFINITY, f64::INFINITY, true) } else { plain(i) };
        measure_work(16 * N, || {
            for i in (W - 1..N).step_by(2) {
                assert_eq!(recovery.step(i, W, N, &returns, &exact), 1.0);
            }
        });
    }
}

#[test]
fn trima_overflow_recovery_reads_each_window_row_once() {
    use ind::MaStage;
    const W: usize = 48;
    let stage = MaStage::new(W, 5).unwrap();
    let ring = [f64::INFINITY; W];
    let overflowed = [2.0; W];
    let (value, _) = measure_work(4 * W, || stage.wide_finite_mean_in(&ring, &overflowed, 1023, None, 0).unwrap());
    assert_eq!(value.unwrap().at(1023), 2.0);
}

#[test]
fn accbands_overflowing_edges_keep_linear_work() {
    const W: usize = 63;
    const N: usize = 3 * W;
    let high: Vec<_> = (0..N).map(|i| if i.is_multiple_of(2) { -f64::MAX } else { f64::MAX }).collect();
    let low: Vec<_> = high.iter().map(|&x| 0.5 * x).collect();
    let (out, _) = measure_work(16 * N, || ind::accbands_upper(&high, &low, W, 0));
    assert!(out[..W - 1].iter().all(|x| x.is_nan()));
    for (i, &value) in out.iter().enumerate().skip(W - 1) {
        let single = ind::accbands_upper(&high[i + 1 - W..=i], &low[i + 1 - W..=i], W, 0);
        assert_eq!(value.to_bits(), single[W - 1].to_bits(), "row {i}");
    }
}

#[test]
fn correl_threshold_crossings_keep_linear_work() {
    use volas_numeric::window::SlidingCorrel;
    const N: usize = 384;
    const W: usize = 256;
    let data: Vec<_> = (0..N)
        .map(|i| shift(1.0, (500 + 300 * i / (W - 1) + i % 2) as i32))
        .collect();
    let mut recovery = SlidingCorrel::default();
    let (values, _) = measure_work(48 * N, || {
        (W - 1..N).map(|i| {
            let anchor = data[i / W * W];
            recovery.step(i, W, &data, &data, (anchor, anchor))
        }).collect::<Vec<_>>()
    });
    for (i, value) in (W - 1..N).zip(values) {
        let anchor = data[i / W * W];
        let rows = &data[i + 1 - W..=i];
        let expected = volas_numeric::window::correl_window_recover(rows, rows, (anchor, anchor));
        assert_eq!(value.to_bits(), expected.to_bits(), "row {i}");
    }
}

#[test]
fn vortex_overflowing_ranges_keep_linear_work() {
    const W: usize = 64;
    const N: usize = 3 * W;
    let high = [f64::MAX; N];
    let low = [-f64::MAX; N];
    let close = [0.0; N];
    // Both movement and true range equal twice MAX on each complete row.
    let (out, _) = measure_work(16 * N, || ind::vortex(&high, &low, &close, W, true, 0));
    assert!(out[..W].iter().all(|x| x.is_nan()));
    assert!(out[W..].iter().all(|&x| x.to_bits() == 1.0_f64.to_bits()));
}

#[test]
fn squeeze_keeps_the_unscaled_fit_before_the_first_overflowing_delta() {
    const W: usize = 5;
    const PREFIX: usize = 2 * W + 4;
    let mut close = vec![1.0; PREFIX];
    close.extend((0..3 * W).map(|i| if i % 3 == 2 { f64::MAX } else { -f64::MAX }));
    let values = ind::ttm_squeeze_momentum(&close, &close, &close, W, 0);
    assert!(values[..2 * (W - 1)].iter().all(|x| x.is_nan()));
    assert!(values[2 * (W - 1)..PREFIX].iter().all(|x| x.to_bits() == 0));
    assert!(values.last().unwrap().is_finite());
}
