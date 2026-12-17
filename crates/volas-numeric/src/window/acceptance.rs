use super::*;
use crate::moments::Dispersion;
use crate::exact::work::{measure_statistic_work, measure_work};
use crate::quotient::{Quotient, QuotientSum};

fn work<T>(name: &str, n: usize, run: impl FnOnce() -> T) -> T {
    let (values, count) = measure_work(8 * n, run);
    eprintln!("{name} N={n}: {count} / {}", 8 * n);
    values
}

fn scalar_windows(
    data: &[f64],
    period: usize,
    read: bool,
    emit: &mut impl FnMut(usize, &str, Vec<u64>),
) {
    let n = data.len();
    let row = |i| data[i];
    let budget = SpillBudget::new(1 << 20);
    work("sum", n, || {
        let spill = SpillBudget::new(1 << 20);
        let mut sum = SlidingSumState::with_budget(&spill);
        for i in period - 1..n {
            sum.try_step(i, period, n, &row).unwrap();
            if read {
                emit(
                    i,
                    "sum",
                    vec![
                        sum.try_sum_value().unwrap().to_bits(),
                        sum.try_mean_value(period as f64).unwrap().to_bits(),
                    ],
                );
            }
        }
    });
    work("wide sum", n, || {
        let compact = SlidingWideSum::compact_storage(period).unwrap();
        let mut sum = SlidingWideSum::try_new(period, compact).unwrap();
        let mut peak = 0;
        for i in 0..n {
            sum.try_step(i, |j| Wide::of(data[j])).unwrap();
            peak = peak.max(sum.finite_expansion().expect("compact input domain").len());
            if read {
                emit(
                    i,
                    "wide sum",
                    vec![sum.mean().value().to_bits(), sum.total().value().to_bits()],
                );
            }
        }
        assert!(peak <= 64, "wide sum grew to {peak} partials");
        eprintln!("wide sum N={n}: {peak} / 64 partials");
    });
    work("wide sums", n, || {
        let budget = SpillBudget::new(1 << 20);
        let mut sums = SlidingWideSums::with_budget(period, &budget);
        for i in 0..n {
            sums.try_step_values(i, |j| [data[j], data[j].abs()]).unwrap();
            for k in 0..2 {
                assert!(sums.sum(k).unwrap().word_count() <= 64);
            }
            if read {
                emit(i, "wide sums", sums.try_values().unwrap().map(f64::to_bits).to_vec());
            }
        }
    });
    for weighted in [false, true] {
        work("quotient sum", n, || {
            if weighted {
                quotient_windows::<true>(data, period, read, emit);
            } else {
                quotient_windows::<false>(data, period, read, emit);
            }
        });
    }
    work("shifted sums", n, || {
        let spill = SpillBudget::new(1 << 20);
        let mut sums = SlidingShiftedSums::with_budget(&spill);
        let term = |i| Some([data[i]]);
        for i in 0..n {
            let start = (i + 1).saturating_sub(period);
            sums.try_step(
                i % period == 0,
                i + 1 >= period,
                start..=i,
                i.checked_sub(period).and_then(term),
                term(i),
                term,
            )
            .unwrap();
            if read {
                emit(
                    i,
                    "shifted sums",
                    vec![sums.state_sums()[0].value().to_bits()],
                );
            }
        }
    });
    work("variance", n, || {
        let mut variance = UnanchoredVariance::with_budget(&budget);
        for i in period - 1..n {
            variance.try_advance(i, period, n, &row).unwrap();
            if read {
                let certified = variance.try_certified().unwrap().unwrap();
                let mean = certified.mean_wide();
                let wide = certified.variance_wide(0).unwrap_or(Wide::NAN);
                emit(i, "variance", wide_bits([mean, wide]));
                let sample_std = certified.project(1, Dispersion::StandardDeviation).unwrap_or(f64::NAN);
                let population_std = certified.project(0, Dispersion::StandardDeviation).unwrap_or(f64::NAN);
                emit(i, "variance readout", vec![mean.value().to_bits(), sample_std.to_bits(), population_std.to_bits()]);
            }
        }
    });
    work("weighted mean", n, || {
        let spill = SpillBudget::new(1 << 20);
        let mut sum = SlidingWmaState::with_budget(&spill);
        for i in period - 1..n {
            sum.try_step(i, period, data).unwrap();
            if read {
                emit(i, "weighted mean", vec![sum.try_mean(1.0).unwrap().to_bits()]);
            }
        }
    });
    work("linear sums", n, || {
        let spill = SpillBudget::new(1 << 20);
        let mut sum = SlidingLinearState::with_budget(&spill);
        for i in period - 1..n {
            sum.try_step(i, period, data).unwrap();
            if read {
                emit(
                    i,
                    "linear sums",
                    wide_bits(sum.rounded_wide_sums().unwrap()),
                );
            }
        }
    });
}

fn quotient_windows<const WEIGHTED: bool>(
    data: &[f64],
    period: usize,
    read: bool,
    emit: &mut impl FnMut(usize, &str, Vec<u64>),
) {
    let unit = WideSum::of(1.0);
    let budget = crate::SpillBudget::new(1 << 20);
    let mut sum = SlidingQuotientSum::<WEIGHTED, _>::new(period, &budget);
    for i in 0..data.len() {
        sum.try_step_in(i, |j, budget| {
            let mut term = QuotientSum::default();
            term.try_add_weighted_ratio_in(
                Wide::of(data[j]), Wide::of([3.0, -5.0, 7.0][j % 3]), Wide::of(1.0), budget,
            )?;
            Ok(Some(term))
        }).unwrap();
        let label = if WEIGHTED {
            "weighted quotient sum"
        } else {
            "unweighted quotient sum"
        };
        if read {
            emit(i, label, vec![sum.try_divided_by_in(&unit).unwrap().unwrap().to_bits()]);
        }
    }
}

fn wide_bits<const K: usize>(values: [Wide; K]) -> Vec<u64> {
    values
        .into_iter()
        .flat_map(|v| {
            let (sig, exp) = v.parts();
            [sig.to_bits(), exp as u64]
        })
        .collect()
}

fn paired_windows(data: &[f64], period: usize, emit: &mut impl FnMut(usize, &str, Vec<u64>)) {
    let n = data.len();
    let budget = SpillBudget::new(1 << 20);
    let mut correlation = SlidingPairState::with_budget(&budget);
    for (i, &value) in data.iter().enumerate() {
        let ((), updates) = measure_statistic_work(2, || {
            if let Some(old) = i.checked_sub(period) {
                correlation.try_update((data[old], -data[old]), false, true).unwrap();
            }
            correlation.try_update((value, -value), true, true).unwrap();
        });
        assert_eq!(updates, 1 + usize::from(i >= period));
        if i + 1 >= period {
            let value = correlation.try_read(PairStatistic::Correlation).unwrap();
            emit(i, "correlation", vec![value.to_bits()]);
        }
    }
    work("beta", n, || {
        let spill = crate::SpillBudget::new(1 << 20);
        let mut beta = SlidingBetaState::with_budget(&spill);
        let plain = |i: usize| (data[i], -data[i], true);
        let wide = |i: usize| (Quotient::of(data[i]), Quotient::of(-data[i]));
        for i in period - 1..n {
            beta.try_advance_passthrough(i, period, n, &plain, &wide).unwrap();
            emit(
                i,
                "beta",
                vec![beta.try_step(i, period, n, &plain, &wide).unwrap().to_bits()],
            );
        }
    });
    let ((), visits) = measure_statistic_work(8 * n, || {
        let spill = SpillBudget::new(1 << 20);
        let mut pair = SlidingPairState::with_budget(&spill);
        let mut powers = SlidingPowerState::with_budget(&spill);
        for (i, &value) in data.iter().enumerate() {
            if let Some(old) = i.checked_sub(period) {
                pair.try_update((data[old], -data[old]), false, true).unwrap();
                powers.try_update::<true>(data[old], false).unwrap();
            }
            pair.try_update((value, -value), true, true).unwrap();
            powers.try_update::<true>(value, true).unwrap();
        }
    });
    eprintln!(
        "paired and power sums N={n}: {visits} / {} row updates",
        8 * n
    );
}

#[test]
fn sliding_owners_bound_work_across_threshold_oscillations() {
    const N: usize = 20_000;
    const W: usize = 2_000;
    let mut data = vec![2.0_f64.powi(200); N];
    // Each entering high and leaving low sets one window's span. Peaks
    // rise by 4 and 0 bits alternately, while the minimum rises by 2 bits.
    for rows in data.chunks_mut(W + 63).filter(|rows| rows.len() >= W + 63) {
        for i in 0..64 {
            rows[i] = 2.0_f64.powi(2 * i as i32);
            rows[W - 1 + i] = 2.0_f64.powi(2 * i as i32 + if i % 2 == 0 { 299 } else { 301 });
        }
    }
    let budget = SpillBudget::new(1 << 20);
    let mut variance = UnanchoredVariance::with_budget(&budget);
    for i in 0..64 {
        assert_eq!(
            unbiased_exponent(data[W - 1 + i]).unwrap() - unbiased_exponent(data[i]).unwrap(),
            if i % 2 == 0 { 299 } else { 301 }
        );
        let end = W - 1 + i;
        variance.try_advance(end, W, N, &|j| data[j]).unwrap();
        let mut sum = WideExpansion::with_budget(&budget);
        let mut squares = WideExpansion::with_budget(&budget);
        for &value in &data[i..=end] {
            let value = Wide::of(value);
            sum.try_add_bounded(value).unwrap();
            squares.try_add_float_product_bounded(value, value).unwrap();
        }
        sum.compress();
        squares.compress();
        let numerator = squares.try_comoment_numerator(&sum, &sum, W as f64).unwrap();
        let expected = numerator.try_divided_by(Wide::of((W * W) as f64)).unwrap();
        let got = variance.try_certified().unwrap().unwrap().project(0, Dispersion::Variance).unwrap();
        assert_eq!(
            got.to_bits(),
            expected.to_bits(),
            "span at row {end}"
        );
    }
    scalar_windows(&data, W, false, &mut |_, _, _| {});
    paired_windows(&data, W, &mut |_, _, _| {});
}

#[test]
fn sliding_owners_bound_work_across_extreme_cancellation() {
    const N: usize = 10_000;
    const W: usize = 1_000;
    let data: Vec<_> = (0..N)
        .map(|i| [1.0, 1e308, -1e308, 1e-308][i % 4])
        .collect();
    scalar_windows(&data, W, false, &mut |_, _, _| {});
    paired_windows(&data, W, &mut |_, _, _| {});
}

#[test]
fn every_sliding_read_matches_every_prefix_bit_for_bit() {
    let data = [
        1.0,
        3.0,
        -8.0,
        1e308,
        1e-308,
        -1e308,
        3.0,
        5.0,
        2.0,
        f64::MAX,
        -3.0,
        0.0,
        7.0,
    ];
    const W: usize = 4;
    let mut full = vec![std::collections::BTreeMap::new(); data.len()];
    scalar_windows(&data, W, true, &mut |i, name, bits| {
        full[i].insert(name.to_owned(), bits);
    });
    paired_windows(&data, W, &mut |i, name, bits| {
        full[i].insert(name.to_owned(), bits);
    });
    for end in 1..=data.len() {
        let prefix = &data[..end];
        let mut check = |i: usize, name: &str, bits| {
            if i == end - 1 {
                assert_eq!(bits, full[i][name], "{name} prefix {end}");
            }
        };
        scalar_windows(prefix, W, true, &mut check);
        if end < W {
            continue;
        }
        paired_windows(prefix, W, &mut check);
        let read = |data: &[f64]| {
            let spill = SpillBudget::new(1 << 20);
            let mut pair = SlidingPairState::with_budget(&spill);
            let mut powers = SlidingPowerState::with_budget(&spill);
            for (i, &value) in data.iter().enumerate() {
                if let Some(old) = i.checked_sub(W) {
                    pair.try_update((data[old], -data[old]), false, true).unwrap();
                    powers.try_update::<true>(data[old], false).unwrap();
                }
                pair.try_update((value, -value), true, true).unwrap();
                powers.try_update::<true>(value, true).unwrap();
            }
            [
                pair.try_read(PairStatistic::Correlation).unwrap(),
                powers.try_read::<true>().unwrap(),
            ]
            .map(f64::to_bits)
        };
        assert_eq!(
            read(prefix),
            read(&prefix[end - W..]),
            "pair/power prefix {end}"
        );
    }
}

#[test]
fn variance_replays_skipped_rows_and_supports_both_reads() {
    let data = [0.0, 2.0, 4.0, 6.0, 8.0];
    let row = |i| data[i];
    let budget = SpillBudget::new(1 << 20);
    let mut variance = UnanchoredVariance::with_budget(&budget);
    variance.try_advance(2, 3, data.len(), &row).unwrap();
    variance.try_advance(4, 3, data.len(), &row).unwrap();
    let certified = variance.try_certified().unwrap().unwrap();
    assert_eq!(certified.mean_wide().value(), 6.0);
    assert_eq!(certified.project(1, Dispersion::StandardDeviation), Some(2.0));
    assert_eq!(certified.project(0, Dispersion::Variance), Some(8.0 / 3.0));

    let mut direct = UnanchoredVariance::with_budget(&budget);
    direct.try_advance(4, 3, data.len(), &row).unwrap();
    let certified = direct.try_certified().unwrap().unwrap();
    assert_eq!(certified.mean_wide(), Wide::of(6.0));
    assert_eq!(certified.variance_wide(0), Some(Wide::of(8.0 / 3.0)));
}

#[test]
fn wide_channels_retire_missing_rows_independently() {
    let data = [[f64::NAN, 1.0], [2.0, 3.0], [4.0, 5.0]];
    let budget = SpillBudget::new(1 << 20);
    let mut wide = SlidingWideSums::with_budget(2, &budget);
    wide.try_step_values(1, |i| data[i]).unwrap();
    assert!(wide.try_values().unwrap()[0].is_nan());
    assert_eq!(wide.try_values().unwrap()[1], 4.0);
    wide.try_step_values(2, |i| data[i]).unwrap();
    assert_eq!(wide.try_values().unwrap(), [6.0, 8.0]);
}
