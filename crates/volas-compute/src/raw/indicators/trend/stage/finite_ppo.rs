//! Finite moving-average PPO and BIAS recovery for cancellation into
//! subnormals and near-`MIN_POSITIVE` boundaries, amortized O(n) in batch.

#[cfg(test)]
use volas_numeric::ieee::MOMENT_LOWEST;
#[cfg(test)]
use volas_numeric::window::{SlidingSum, SlidingWmaState};
#[cfg(test)]
use super::{FiniteKind, FiniteMeanRecovery, MaKind, MaStage};
#[cfg(test)]
use volas_core::Result;
#[cfg(test)]
use super::super::ma::wma_weight_sum;
#[cfg(test)]
use super::super::generic::percent_oscillator_rows;
#[cfg(test)]
use super::super::percent_oscillator;
#[cfg(test)]
use volas_numeric::wide::{Wide, WideSum};
#[cfg(test)]
use super::super::generic::paired_averages;

#[inline(always)]
#[cfg(test)]
fn needs_wide_ppo(fast: f64, slow: f64) -> bool {
    !fast.is_nan() && !slow.is_nan() && (fast.abs() < MOMENT_LOWEST || slow.abs() < MOMENT_LOWEST)
}

/// Percentage oscillator `100 * (fast - slow) / slow` in wide arithmetic,
/// preserving exact power-of-two scaling invariance and TA-Lib's zero-base rule.
#[inline]
#[cfg(test)]
fn percent_oscillator_wide(fast: Wide, slow: Wide) -> f64 {
    if slow.is_zero() {
        return 0.0;
    }
    ((fast.combine(slow, |a, b| a - b) / slow) * Wide::of(100.0)).value()
}

/// Amortized O(n) exact 53-bit `Wide` moving-average evaluator for batch repair.
// Keep the cold recovery state inline so it needs no additional allocation.
#[allow(clippy::large_enum_variant)]
#[cfg(test)]
enum FiniteWideMa {
    Identity,
    Sma { period: usize, sum: SlidingSum },
    Wma { period: usize, denom: f64, wma: SlidingWmaState<'static> },
    Trima { period: usize, mean: FiniteMeanRecovery, next: Option<usize> },
}

#[cfg(test)]
impl FiniteWideMa {
    #[cfg(test)]
    fn storage(stage: MaStage) -> u128 {
        if matches!(stage.kind, MaKind::Finite(FiniteKind::Trima)) && stage.period > 1 {
            FiniteMeanRecovery::storage_bytes(stage).unwrap_or(u128::MAX)
        } else {
            0
        }
    }

    #[cfg(test)]
    fn new(stage: MaStage, live: u128) -> Result<Option<Self>> {
        let MaKind::Finite(kind) = stage.kind else {
            return Ok(None);
        };
        if stage.period == 1 {
            return Ok(Some(Self::Identity));
        }
        Ok(Some(match kind {
            FiniteKind::Sma => Self::Sma { period: stage.period, sum: SlidingSum::default() },
            FiniteKind::Wma => Self::Wma {
                period: stage.period,
                denom: wma_weight_sum(stage.period),
                wma: SlidingWmaState::default(),
            },
            FiniteKind::Trima => {
                let Some(mean) = FiniteMeanRecovery::try_new_in(stage, None, live)? else { return Ok(None); };
                Self::Trima { period: stage.period, mean, next: None }
            }
        }))
    }

    #[cfg(test)]
    fn step(&mut self, row: usize, data: &[f64]) -> Result<Wide> {
        volas_numeric::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn wide_ma_step(this: &mut FiniteWideMa, row: usize, data: &[f64]) -> Result<Wide> {
            Ok(match this {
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
                FiniteWideMa::Trima { period, mean, next } => {
                    let first = row + 1 - *period;
                    let from = match *next {
                        Some(next) if (first..=row).contains(&next) => next,
                        _ => {
                            mean.reset_trima();
                            first
                        }
                    };
                    let mut result = None;
                    for &value in &data[from..=row] {
                        result = mean.try_push(value, f64::NAN, 0)?;
                    }
                    *next = Some(row + 1);
                    result.unwrap_or_else(|| Wide::of(f64::NAN))
                }
            })
        }
        }
        wide_ma_step(self, row, data)
    }
}

volas_numeric::fma_dispatch! {
/// Single-row exact 53-bit `Wide` moving average over `data[..=row]`, O(period).
#[cfg(test)]
fn finite_wide_ma_row(data: &[f64], row: usize, stage: MaStage) -> Result<Option<Wide>> {
    let MaKind::Finite(kind) = stage.kind else {
        return Ok(None);
    };
    let period = stage.period;
    if period == 1 {
        return Ok(Some(Wide::of(data[row])));
    }
    Ok(Some(match kind {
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
            let Some(mut recovery) = FiniteWideMa::new(stage, 0)? else { return Ok(None); };
            recovery.step(row, data)?
        }
    }))
}
}

/// Replace `fast` with `100 * (fast - slow) / slow` for two finite MA stages
/// over `data`. Inputs proven inside the magnitude band run the plain loop
/// directly; other inputs repair rows whose means drop below `2^-960` in
/// amortized O(n) from `data`. Averages of different lengths, or data of
/// another length than the averages computed from it, are rejected before any
/// row is replaced.
#[cfg(test)]
pub fn finite_ppo_in_place(
    data: &[f64],
    fast: &mut [f64],
    slow: &[f64],
    fast_stage: MaStage,
    slow_stage: MaStage,
    bounded: bool,
    within_band: bool,
) -> volas_core::Result<()> {
    paired_averages(fast, slow)?;
    if data.len() != fast.len() {
        return Err(volas_core::VolasError::Shape(format!(
            "{} data rows do not pair with averages of {} rows", data.len(), fast.len()
        )));
    }
    if within_band || !fast.iter().zip(slow).any(|(&f, &s)| needs_wide_ppo(f, s)) {
        percent_oscillator_rows(fast, slow, bounded);
    } else {
        finite_ppo_repair(data, fast, slow, fast_stage, slow_stage)?;
    }
    Ok(())
}

#[cold]
#[inline(never)]
#[cfg(test)]
fn finite_ppo_repair(
    data: &[f64],
    fast: &mut [f64],
    slow: &[f64],
    fast_stage: MaStage,
    slow_stage: MaStage,
) -> Result<()> {
    let live = (fast.len() as u128 + slow.len() as u128) * size_of::<f64>() as u128;
    // Both recovery states can be live during the same row.
    let (Some(mut fast_wide), Some(mut slow_wide)) = (
        FiniteWideMa::new(fast_stage, live + FiniteWideMa::storage(slow_stage))?,
        FiniteWideMa::new(slow_stage, live + FiniteWideMa::storage(fast_stage))?,
    ) else {
        percent_oscillator_rows(fast, slow, false);
        return Ok(());
    };
    let min_row = fast_stage.lookback().max(slow_stage.lookback());
    for (row, (f, &s)) in fast.iter_mut().zip(slow).enumerate() {
        let fv = *f;
        *f = if needs_wide_ppo(fv, s) && row >= min_row {
            let wf = fast_wide.step(row, data)?;
            let ws = slow_wide.step(row, data)?;
            percent_oscillator_wide(wf, ws)
        } else {
            percent_oscillator::<false>(fv, s)
        };
    }
    Ok(())
}

/// One row of finite-MA PPO/BIAS over `data`, recovering precision whenever
/// either mean falls below `2^-960`. A row outside `data` is rejected.
#[inline(always)]
#[cfg(test)]
pub fn finite_ppo_row(
    data: &[f64],
    row: usize,
    fast_stage: MaStage,
    slow_stage: MaStage,
    f: f64,
    s: f64,
) -> volas_core::Result<f64> {
    if row >= data.len() {
        return Err(outside_data(row, data.len()));
    }
    Ok(if needs_wide_ppo(f, s) {
        finite_ppo_wide_row(data, row, fast_stage, slow_stage, f, s)?
    } else {
        percent_oscillator::<false>(f, s)
    })
}

#[cold]
#[cfg(test)]
fn outside_data(row: usize, rows: usize) -> volas_core::VolasError {
    volas_core::VolasError::Index(format!("row {row} lies outside {rows} data rows"))
}

#[cold]
#[inline(never)]
#[cfg(test)]
fn finite_ppo_wide_row(
    data: &[f64],
    row: usize,
    fast_stage: MaStage,
    slow_stage: MaStage,
    f: f64,
    s: f64,
) -> Result<f64> {
    if row < fast_stage.lookback().max(slow_stage.lookback()) {
        return Ok(percent_oscillator::<false>(f, s));
    }
    let (Some(wf), Some(ws)) = (
        finite_wide_ma_row(data, row, fast_stage)?,
        finite_wide_ma_row(data, row, slow_stage)?,
    ) else {
        return Ok(percent_oscillator::<false>(f, s));
    };
    Ok(percent_oscillator_wide(wf, ws))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(volas_test_work)]
    use volas_numeric::exact::work::measure_work;

    #[cfg(volas_test_work)]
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
                finite_ppo_in_place(&sub_data, &mut f_contig, &s_init, fs, ss, false, false).unwrap();
            });
            assert!(f_contig[N - 1].is_finite(), "matype={matype} contiguous used={used}");

            let mut f_sparse = alt_fast.clone();
            let (_, used) = measure_work(BUDGET, || {
                finite_ppo_in_place(&sub_data, &mut f_sparse, &alt_slow, fs, ss, false, false).unwrap();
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
        finite_ppo_in_place(&data, &mut f, &s, ema, sma, false, false).unwrap();
        assert_eq!(f, [0.0, 0.0, 0.0]);
        assert_eq!(finite_ppo_row(&data, 2, ema, sma, 0.0, 0.0).unwrap(), 0.0);

        // A pre-lookback row falls back to plain percent_oscillator; a row
        // outside the data is rejected.
        assert_eq!(finite_ppo_row(&data, 1, sma, sma, 0.0, 0.0).unwrap(), 0.0);
        assert!(matches!(finite_ppo_row(&data, 99, sma, sma, 0.0, 0.0), Err(volas_core::VolasError::Index(_))));

        // Empty-window exact zero and ordinary (non-tiny) rows.
        assert_eq!(finite_ppo_row(&data, 2, sma, sma, 2.0, 1.0).unwrap(), 100.0);
        let mut f_ord = [2.0, 2.0, 2.0];
        let s_ord = [1.0, 1.0, 1.0];
        finite_ppo_in_place(&data, &mut f_ord, &s_ord, sma, sma, false, false).unwrap();
        assert_eq!(f_ord, [100.0, 100.0, 100.0]);
    }
}
