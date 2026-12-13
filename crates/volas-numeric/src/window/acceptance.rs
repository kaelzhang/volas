use super::*;
use crate::exact::shift_row;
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
    work("sum", n, || {
        let mut sum = SlidingSumState::with_budget(None);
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
        let mut sum = SlidingWideSum::new(period);
        let mut peak = 0;
        for i in 0..n {
            sum.try_step(i, |j| Wide::of(data[j])).unwrap();
            peak = peak.max(sum.finite_expansion().expect("compact input domain").word_count());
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
        let mut sums = SlidingWideSums::new(period);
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
        let mut sums = SlidingShiftedSums::default();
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
        let mut variance = SlidingVariance::new(n);
        for i in period - 1..n {
            variance.try_step(i, period, &row).unwrap();
            if read {
                let (mean, moment) = variance.try_mean_and_moment().unwrap();
                emit(i, "variance", wide_bits([mean, moment]));
            }
        }
    });
    work("anchored variance", n, || {
        let mut variance = SlidingVariance::anchored(0, None);
        for i in period - 1..n {
            variance.try_step(i, period, &row).unwrap();
            if read {
                let (mean, std) = variance.try_read_mean_std(0).unwrap();
                emit(
                    i,
                    "anchored variance",
                    vec![
                        mean.to_bits(),
                        std.to_bits(),
                        variance.try_read_var_stat(Some(1.0)).unwrap().to_bits(),
                    ],
                );
            }
        }
    });
    work("weighted mean", n, || {
        let mut sum = SlidingWmaState::with_budget(None);
        for i in period - 1..n {
            sum.try_step(i, period, data).unwrap();
            if read {
                emit(i, "weighted mean", vec![sum.try_mean(1.0).unwrap().to_bits()]);
            }
        }
    });
    work("linear sums", n, || {
        let mut sum = SlidingLinearState::default();
        for i in period - 1..n {
            sum.try_step(i, period, data).unwrap();
            if read {
                emit(
                    i,
                    "linear sums",
                    sum.with_sums(|a, b| wide_bits([a.rounded_wide(), b.rounded_wide()])),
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
    let mut sum = SlidingQuotientSum::<WEIGHTED>::new(period);
    let unit = WideSum::of(1.0);
    let budget = crate::SpillBudget::new(1 << 20);
    for i in 0..data.len() {
        sum.try_step_in(i, &budget, |j| {
            let mut term = QuotientSum::default();
            term.try_add_weighted_ratio_in(
                Wide::of(data[j]),
                Wide::of([3.0, -5.0, 7.0][j % 3]),
                Wide::of(1.0),
                &budget,
            )?;
            Ok(Some(term))
        }).unwrap();
        let label = if WEIGHTED {
            "weighted quotient sum"
        } else {
            "unweighted quotient sum"
        };
        if read {
            emit(i, label, vec![sum.try_divided_by_in(&unit, &budget).unwrap().unwrap().to_bits()]);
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
    work("correlation", n, || {
        let mut correlation = SlidingCorrel::default();
        let other: Vec<_> = data.iter().map(|&x| -x).collect();
        for i in period - 1..n {
            let anchor = shift_row(i, i, period);
            let k = (data[anchor], other[anchor]);
            correlation.try_advance_passthrough(i, period, data, &other, k).unwrap();
            emit(
                i,
                "correlation",
                vec![correlation.try_step(i, period, data, &other, k).unwrap().to_bits()],
            );
        }
    });
    work("beta", n, || {
        let mut beta = SlidingBetaState::default();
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
        let mut pair = SlidingPairState::with_budget(None);
        let mut powers = SlidingPowerState::with_budget(None);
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
    let mut variance = SlidingVariance::anchored(0, None);
    for i in 0..64 {
        assert_eq!(
            unbiased_exponent(data[W - 1 + i]).unwrap() - unbiased_exponent(data[i]).unwrap(),
            if i % 2 == 0 { 299 } else { 301 }
        );
        let end = W - 1 + i;
        let anchor = data[shift_row(end, end, W)];
        variance.try_step(end, W, &|j| data[j]).unwrap();
        let budget = crate::SpillBudget::new(1 << 20);
        let direct = try_window_shifted_var_stat_in(data[i..=end].iter().copied(), anchor, W, Some(1.0), &budget).unwrap();
        assert_eq!(
            variance.try_read_var_stat(Some(1.0)).unwrap().to_bits(),
            direct.to_bits(),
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
            let mut pair = SlidingPairState::with_budget(None);
            let mut powers = SlidingPowerState::with_budget(None);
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
    let mut ordinary = SlidingVariance::new(data.len());
    ordinary.try_step(2, 3, &row).unwrap();
    ordinary.try_step(4, 3, &row).unwrap();
    assert_eq!(ordinary.try_read_mean_std(1).unwrap(), (6.0, 2.0));
    assert_eq!(
        ordinary.try_read_var_stat(None).unwrap().to_bits(),
        (8.0_f64 / 3.0).to_bits()
    );

    let mut anchored = SlidingVariance::anchored(0, None);
    anchored.try_step(4, 3, &row).unwrap();
    let (mean, moment) = anchored.try_mean_and_moment().unwrap();
    assert_eq!((mean, moment), (Wide::of(6.0), Wide::of(24.0)));
}

#[test]
fn wide_channels_retire_missing_rows_independently() {
    let data = [[f64::NAN, 1.0], [2.0, 3.0], [4.0, 5.0]];
    let mut wide = SlidingWideSums::new(2);
    wide.try_step_values(1, |i| data[i]).unwrap();
    assert!(wide.try_values().unwrap()[0].is_nan());
    assert_eq!(wide.try_values().unwrap()[1], 4.0);
    wide.try_step_values(2, |i| data[i]).unwrap();
    assert_eq!(wide.try_values().unwrap(), [6.0, 8.0]);
    assert!(SlidingWideSums::<'static, 1>::try_from_finite_checkpoint(2, 3, &[], None).unwrap().is_none());
}
