//! Finite moving-average PPO and BIAS recovery for cancellation into
//! subnormals and near-`MIN_POSITIVE` boundaries, amortized O(n) in batch.

use crate::range::amortized::{AmortizedSum, AmortizedWma};
use super::{FiniteKind, MaKind, MaStage};
use super::super::cascade::trima_windows;
use super::super::ma::wma_weight_sum;
use super::super::{percent_oscillator, percent_oscillator_in_place};
use volas_numeric::wide::{Wide, WideSum};

/// Below `2^-960`, a finite moving average or its `mean_of_words` remainder can
/// enter subnormal arithmetic and lose precision or round to zero / `MIN_POSITIVE`.
const TINY_FLOOR: f64 = f64::from_bits((1023 - 960) << 52);

#[inline(always)]
fn needs_wide_ppo(fast: f64, slow: f64) -> bool {
    !fast.is_nan() && !slow.is_nan() && (fast.abs() < TINY_FLOOR || slow.abs() < TINY_FLOOR)
}

/// Percentage oscillator `100 * (fast - slow) / slow` in wide arithmetic,
/// preserving exact power-of-two scaling invariance and TA-Lib's zero-base rule.
#[inline]
fn percent_oscillator_wide(fast: Wide, slow: Wide) -> f64 {
    if slow.is_zero() {
        return 0.0;
    }
    ((fast.combine(slow, |a, b| a - b) / slow) * Wide::of(100.0)).value()
}

/// Amortized O(n) exact 53-bit `Wide` moving-average evaluator for batch repair.
enum FiniteWideMa {
    Identity,
    Sma { period: usize, sum: AmortizedSum },
    Wma { period: usize, denom: f64, wma: AmortizedWma },
    Trima {
        period: usize,
        a: usize,
        b: usize,
        inner: AmortizedSum,
        outer: Box<WideSum>,
        ring: Vec<Wide>,
        cursor: usize,
        next_row: usize,
    },
}

impl FiniteWideMa {
    fn new(stage: MaStage) -> Option<Self> {
        let MaKind::Finite(kind) = stage.kind else {
            return None;
        };
        if stage.period == 1 {
            return Some(Self::Identity);
        }
        Some(match kind {
            FiniteKind::Sma => Self::Sma { period: stage.period, sum: AmortizedSum::default() },
            FiniteKind::Wma => Self::Wma {
                period: stage.period,
                denom: wma_weight_sum(stage.period),
                wma: AmortizedWma::default(),
            },
            FiniteKind::Trima => {
                let (a, b) = trima_windows(stage.period);
                Self::Trima {
                    period: stage.period,
                    a,
                    b,
                    inner: AmortizedSum::default(),
                    outer: Box::default(),
                    ring: Vec::with_capacity(b),
                    cursor: 0,
                    next_row: usize::MAX,
                }
            }
        })
    }

    fn step(&mut self, row: usize, data: &[f64]) -> Wide {
        volas_numeric::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn wide_ma_step(this: &mut FiniteWideMa, row: usize, data: &[f64]) -> Wide {
            match this {
                FiniteWideMa::Identity => Wide::of(data[row]),
                FiniteWideMa::Sma { period, sum } => {
                    let at = |j: usize| data[j];
                    sum.advance(row, *period, data.len(), &at);
                    sum.wide_mean(*period as f64)
                }
                FiniteWideMa::Wma { period, denom, wma } => {
                    wma.advance(row, *period, data);
                    wma.wide_mean(*denom)
                }
                FiniteWideMa::Trima { period, a, b, inner, outer, ring, cursor, next_row } => {
                    let at = |j: usize| data[j];
                    let af = *a as f64;
                    if *next_row <= row && row - *next_row < *period {
                        for k in *next_row..=row {
                            inner.step(k, *a, data.len(), &at);
                            let entered = inner.wide_mean(af);
                            let leaving = ring[*cursor];
                            ring[*cursor] = entered;
                            *cursor += 1;
                            if *cursor == *b {
                                *cursor = 0;
                            }
                            outer.add_bounded(entered);
                            outer.add_bounded(-leaving);
                        }
                    } else {
                        **outer = WideSum::default();
                        ring.clear();
                        for j in row + 1 - *b..=row {
                            inner.step(j, *a, data.len(), &at);
                            let m = inner.wide_mean(af);
                            ring.push(m);
                            outer.add_bounded(m);
                        }
                        *cursor = 0;
                    }
                    *next_row = row + 1;
                    outer.mean_by(*b as f64)
                }
            }
        }
        }
        wide_ma_step(self, row, data)
    }
}

volas_numeric::fma_dispatch! {
/// Single-row exact 53-bit `Wide` moving average over `data[..=row]`, O(period).
fn finite_wide_ma_row(data: &[f64], row: usize, stage: MaStage) -> Option<Wide> {
    let MaKind::Finite(kind) = stage.kind else {
        return None;
    };
    let period = stage.period;
    if period == 1 {
        return Some(Wide::of(data[row]));
    }
    Some(match kind {
        FiniteKind::Sma => {
            let mut sum = WideSum::default();
            for &x in &data[row + 1 - period..=row] {
                sum.add_bounded(Wide::of(x));
            }
            sum.mean_by(period as f64)
        }
        FiniteKind::Wma => {
            let mut wsum = WideSum::default();
            for (offset, &x) in data[row + 1 - period..=row].iter().enumerate() {
                wsum.add_float_product_bounded(Wide::of(x), Wide::of((offset + 1) as f64));
            }
            wsum.mean_by(wma_weight_sum(period))
        }
        FiniteKind::Trima => {
            let (a, b) = trima_windows(period);
            let af = a as f64;
            let at = |j: usize| data[j];
            let mut inner = AmortizedSum::default();
            let mut outer = WideSum::default();
            for j in row + 1 - b..=row {
                inner.step(j, a, data.len(), &at);
                outer.add_bounded(inner.wide_mean(af));
            }
            outer.mean_by(b as f64)
        }
    })
}
}

/// Replace `fast` with `100 * (fast - slow) / slow` for two finite MA stages.
/// Inputs proven inside the magnitude band run the plain loop directly; other
/// inputs repair rows whose means drop below `2^-960` in amortized O(n).
#[doc(hidden)]
pub fn finite_ppo_in_place(
    data: &[f64],
    fast: &mut [f64],
    slow: &[f64],
    fast_stage: MaStage,
    slow_stage: MaStage,
    bounded: bool,
    within_band: bool,
) {
    if within_band {
        percent_oscillator_in_place(fast, slow, bounded);
        return;
    }
    let tiny = fast.iter().zip(slow).any(|(&f, &s)| needs_wide_ppo(f, s));
    if !tiny {
        percent_oscillator_in_place(fast, slow, bounded);
        return;
    }
    finite_ppo_repair(data, fast, slow, fast_stage, slow_stage);
}

#[cold]
#[inline(never)]
fn finite_ppo_repair(
    data: &[f64],
    fast: &mut [f64],
    slow: &[f64],
    fast_stage: MaStage,
    slow_stage: MaStage,
) {
    let (Some(mut fast_wide), Some(mut slow_wide)) = (
        FiniteWideMa::new(fast_stage),
        FiniteWideMa::new(slow_stage),
    ) else {
        percent_oscillator_in_place(fast, slow, false);
        return;
    };
    let min_row = fast_stage.lookback().max(slow_stage.lookback());
    for (row, (f, &s)) in fast.iter_mut().zip(slow).enumerate() {
        let fv = *f;
        *f = if needs_wide_ppo(fv, s) && row < data.len() && row >= min_row {
            let wf = fast_wide.step(row, data);
            let ws = slow_wide.step(row, data);
            percent_oscillator_wide(wf, ws)
        } else {
            percent_oscillator::<false>(fv, s)
        };
    }
}

/// One row of finite-MA PPO/BIAS, recovering precision whenever either mean
/// falls below `2^-960`.
#[doc(hidden)]
#[inline(always)]
pub fn finite_ppo_row(
    data: &[f64],
    row: usize,
    fast_stage: MaStage,
    slow_stage: MaStage,
    f: f64,
    s: f64,
) -> f64 {
    if needs_wide_ppo(f, s) {
        finite_ppo_wide_row(data, row, fast_stage, slow_stage, f, s)
    } else {
        percent_oscillator::<false>(f, s)
    }
}

#[cold]
#[inline(never)]
fn finite_ppo_wide_row(
    data: &[f64],
    row: usize,
    fast_stage: MaStage,
    slow_stage: MaStage,
    f: f64,
    s: f64,
) -> f64 {
    if row >= data.len() || row < fast_stage.lookback().max(slow_stage.lookback()) {
        return percent_oscillator::<false>(f, s);
    }
    let (Some(wf), Some(ws)) = (
        finite_wide_ma_row(data, row, fast_stage),
        finite_wide_ma_row(data, row, slow_stage),
    ) else {
        return percent_oscillator::<false>(f, s);
    };
    percent_oscillator_wide(wf, ws)
}

#[cfg(test)]
mod tests {
    use super::*;
    use volas_numeric::exact::work::measure_work;

    #[test]
    fn finite_ppo_repair_stays_amortized_linear_for_contiguous_and_sparse_triggers() {
        const N: usize = 1024;
        const W_FAST: usize = 64;
        const W_SLOW: usize = 256;
        const BUDGET: usize = 48 * N;
        let u = f64::from_bits(1);

        // Contiguous subnormal series (every row >= W_SLOW - 1 triggers repair).
        let sub_data: Vec<f64> = (0..N).map(|i| (1 + (i % 7)) as f64 * u).collect();
        // Sparse alternating triggers: even rows in subnormals, odd rows ordinary.
        let mut alt_fast = vec![f64::NAN; N];
        let mut alt_slow = vec![f64::NAN; N];
        for i in W_SLOW - 1..N {
            let v = if i % 2 == 0 { u } else { 1.0 };
            alt_fast[i] = v;
            alt_slow[i] = v;
        }

        for matype in [0usize, 2, 5] {
            let fs = MaStage::new(W_FAST, matype).unwrap();
            let ss = MaStage::new(W_SLOW, matype).unwrap();
            let f_init = fs.pass(&sub_data, 0, &mut ()).unwrap();
            let s_init = ss.pass(&sub_data, 0, &mut ()).unwrap();

            let mut f_contig = f_init.clone();
            let (_, used) = measure_work(BUDGET, || {
                finite_ppo_in_place(&sub_data, &mut f_contig, &s_init, fs, ss, false, false);
            });
            assert!(f_contig[N - 1].is_finite(), "matype={matype} contiguous used={used}");

            let mut f_sparse = alt_fast.clone();
            let (_, used) = measure_work(BUDGET, || {
                finite_ppo_in_place(&sub_data, &mut f_sparse, &alt_slow, fs, ss, false, false);
            });
            assert!(f_sparse[N - 2].is_finite(), "matype={matype} sparse used={used}");
        }
    }

    #[test]
    fn finite_ppo_guards_reject_recursive_stages_and_out_of_bounds_rows() {
        let ema = MaStage::new(3, 1).unwrap();
        let sma = MaStage::new(3, 0).unwrap();
        let data = [1.0, 2.0, 3.0];

        // Non-finite stages fall back cleanly without panicking.
        let mut f = [0.0, 0.0, 0.0];
        let s = [0.0, 0.0, 0.0];
        finite_ppo_in_place(&data, &mut f, &s, ema, sma, false, false);
        assert_eq!(f, [0.0, 0.0, 0.0]);
        assert_eq!(finite_ppo_row(&data, 2, ema, sma, 0.0, 0.0), 0.0);

        // Out-of-bounds or pre-lookback row falls back to plain percent_oscillator.
        assert_eq!(finite_ppo_row(&data, 1, sma, sma, 0.0, 0.0), 0.0);
        assert_eq!(finite_ppo_row(&data, 99, sma, sma, 0.0, 0.0), 0.0);

        // Empty-window exact zero and ordinary (non-tiny) rows.
        assert_eq!(finite_ppo_row(&data, 2, sma, sma, 2.0, 1.0), 100.0);
        let mut f_ord = [2.0, 2.0, 2.0];
        let s_ord = [1.0, 1.0, 1.0];
        finite_ppo_in_place(&data, &mut f_ord, &s_ord, sma, sma, false, false);
        assert_eq!(f_ord, [100.0, 100.0, 100.0]);
    }
}
