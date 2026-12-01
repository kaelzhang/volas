//! State-only capture of a bank of recursive moving averages over one series.

use super::{MaKind, MaStage, RecursiveKind};
use crate::raw::smoothing::{self, Weighted};

impl MaStage {
    /// Advance the kernel words of all periods from `lo` through this stage's period.
    /// Words are period-major, without counts or input tails. `cursor` is the first
    /// new row in complete `data` when already seeded. Otherwise the words
    /// start at zero and each period starts at
    /// `self.lookback() - stage.lookback()`, from the start of the complete history.
    /// For a continuation, KAMA and MAMA also read their prior inputs from `data`.
    /// MAMA has one period-independent state.
    #[doc(hidden)]
    pub fn advance_periods(
        self, lo: usize, data: &[f64], cursor: Option<usize>, states: &mut [f64],
    ) -> Option<()> {
        let MaKind::Recursive(kind) = self.kind else { return None };
        let hi = self.period;
        let n = hi.checked_sub(lo)? + 1;
        let width = kind.kernel_len();
        let lookback = self.lookback();
        let from = cursor.unwrap_or(0);
        if lo < 2 || n.checked_mul(width) != Some(states.len()) || from > data.len()
            || (cursor.is_none() && data.len() <= lookback)
            || (kind == RecursiveKind::Kama && cursor.is_some_and(|from| from <= hi))
        {
            return None;
        }
        if kind == RecursiveKind::Mama {
            if n != 1 { return None; }
            let state = match cursor {
                None => crate::raw::indicators::mama_state(data, 0.5, 0.05),
                Some(from) => crate::raw::indicators::hilbert::mama_continue_state(data, 0.5, 0.05, from, states),
            }?;
            states.copy_from_slice(&state);
            return Some(());
        }

        let bound = f64::MAX / (4.0 * hi as f64);
        let bounded = data.iter().chain(states.iter()).all(|x| x.abs() <= bound);
        let advance = |lo, states| {
            match kind {
                RecursiveKind::Ema => cascade::<1, false>(lo, lookback, data, cursor, bounded, states),
                RecursiveKind::Dema => cascade::<2, false>(lo, lookback, data, cursor, bounded, states),
                RecursiveKind::Tema => cascade::<3, false>(lo, lookback, data, cursor, bounded, states),
                RecursiveKind::T3 => cascade::<6, true>(lo, lookback, data, cursor, bounded, states),
                RecursiveKind::Kama => super::super::kama::advance_periods(lo, lookback, data, cursor, bounded, states),
                RecursiveKind::Mama => unreachable!(),
            }
        };
        // Give each scoped worker a contiguous bank; below the work threshold
        // run on the calling thread. The caller works on one bank as well.
        const ROW_PERIODS_PER_WORKER: usize = 4_000_000;
        let work = (data.len() - from).saturating_mul(n);
        let workers = (work / ROW_PERIODS_PER_WORKER).min(n);
        if workers < 2 {
            advance(lo, states);
        } else {
            let cores = std::thread::available_parallelism().map_or(1, usize::from);
            let chunk = n.div_ceil(workers.min(cores)) * width;
            std::thread::scope(|scope| {
                let mut banks = states.chunks_mut(chunk).enumerate();
                let (_, first) = banks.next().expect("nonempty bank");
                for (i, bank) in banks {
                    scope.spawn(move || advance(lo + i * (chunk / width), bank));
                }
                advance(lo, first);
            });
        }
        Some(())
    }
}

fn cascade<const S: usize, const WEIGHTED: bool>(
    lo: usize, lookback: usize, data: &[f64], cursor: Option<usize>, bounded: bool,
    states: &mut [f64],
) {
    if bounded {
        cascade_as::<S, WEIGHTED, false>(lo, lookback, data, cursor, states);
    } else {
        cascade_as::<S, WEIGHTED, true>(lo, lookback, data, cursor, states);
    }
}

#[inline(never)]
fn cascade_as<const S: usize, const WEIGHTED: bool, const WIDE: bool>(
    lo: usize, lookback: usize, data: &[f64], cursor: Option<usize>, states: &mut [f64],
) {
    let n = states.len() / S;
    let factors: Vec<_> = (lo..lo + n).map(smoothing::ema_k).collect();
    let mut stages: [Vec<f64>; S] = std::array::from_fn(|s| {
        states.chunks_exact(S).map(|entry| entry[s]).collect()
    });
    let from = cursor.unwrap_or_else(|| {
        if WIDE {
            warmup_wide::<S, WEIGHTED>(lo, lookback, data, &factors, &mut stages);
        } else {
            warmup::<S, WEIGHTED>(lo, lookback, data, &factors, &mut stages);
        }
        lookback + 1
    });
    for &x in &data[from..] {
        for s in 0..S {
            let (parents, stage) = stages.split_at_mut(s);
            if let Some(prev) = parents.last() {
                advance_row::<WEIGHTED, WIDE>(&mut stage[0], &factors, prev.iter().copied());
            } else {
                advance_row::<WEIGHTED, WIDE>(&mut stage[0], &factors, std::iter::repeat(x));
            }
        }
    }
    for (i, entry) in states.chunks_exact_mut(S).enumerate() {
        for (slot, stage) in entry.iter_mut().zip(&stages) { *slot = stage[i]; }
    }
}

#[inline(always)]
fn advance_row<const WEIGHTED: bool, const WIDE: bool>(
    stage: &mut [f64], factors: &[f64], input: impl Iterator<Item = f64>,
) {
    for ((prev, &k), x) in stage.iter_mut().zip(factors).zip(input) {
        *prev = ema::<WEIGHTED, WIDE>(*prev, x, k);
    }
}

#[inline(always)]
fn ema<const WEIGHTED: bool, const WIDE: bool>(prev: f64, x: f64, k: f64) -> f64 {
    if WEIGHTED {
        let ema = Weighted::new(k);
        if WIDE { ema.step(prev, x) } else { ema.plain(prev, x) }
    } else if WIDE {
        smoothing::ema(prev, x, k)
    } else {
        smoothing::ema_plain(prev, x, k)
    }
}

// At row r, stage s of period p (zero-based s) starts at L-(S-s)*(p-1)
// and finishes its seed at L-(S-s-1)*(p-1). In each stage this divides
// the bank into contiguous inactive, accumulating and seeded ranges.
fn warmup<const S: usize, const WEIGHTED: bool>(
    lo: usize, lookback: usize, data: &[f64], factors: &[f64], stages: &mut [Vec<f64>; S],
) {
    let n = factors.len();
    let first = lookback - S * (lo + n - 2);
    let lane = |p: usize| p.saturating_sub(lo).min(n);
    for (row, &x) in data[..=lookback].iter().enumerate().skip(first) {
        let left = lookback - row;
        for s in 0..S {
            let after = S - s - 1;
            let start = lane(left.div_ceil(after + 1) + 1);
            let ready = left.checked_div(after).map_or(n, |p| lane(p + 2));
            let (parents, stage) = stages.split_at_mut(s);
            let stage = &mut stage[0];
            if let Some(prev) = parents.last() {
                advance_row::<WEIGHTED, false>(&mut stage[ready..], &factors[ready..], prev[ready..].iter().copied());
                for (sum, &term) in stage[start..ready].iter_mut().zip(&prev[start..ready]) {
                    *sum += term;
                }
            } else {
                advance_row::<WEIGHTED, false>(&mut stage[ready..], &factors[ready..], std::iter::repeat(x));
                for sum in &mut stage[start..ready] { *sum += x; }
            }
            if after == 0 {
                if left == 0 {
                    for (i, sum) in stage.iter_mut().enumerate() { *sum /= (lo + i) as f64; }
                }
            } else if left.is_multiple_of(after) {
                let p = left / after + 1;
                if let Some(i) = p.checked_sub(lo).filter(|&i| i < n) {
                    stage[i] /= p as f64;
                }
            }
        }
    }
}

// The same row-first warm-up for rare inputs that may overflow a seed sum.
// Like cascade_warmup, accumulate a scaled sum and skip internal NaNs while
// seeding; keep the ordinary state arrays and vector loops free of those checks.
#[cold]
#[inline(never)]
fn warmup_wide<const S: usize, const WEIGHTED: bool>(
    lo: usize, lookback: usize, data: &[f64], factors: &[f64], stages: &mut [Vec<f64>; S],
) {
    let n = factors.len();
    let mut sums = vec![[0.0; S]; n];
    let mut low = vec![[0.0; S]; n];
    let mut counts = vec![[0; S]; n];
    for (row, &raw) in data[..=lookback].iter().enumerate() {
        let start = (lookback - row).div_ceil(S) + 1;
        for i in start.saturating_sub(lo)..n {
            let p = lo + i;
            let mut term = raw;
            for s in 0..S {
                let slot = &mut stages[s][i];
                let count = &mut counts[i][s];
                if *count == p {
                    *slot = ema::<WEIGHTED, true>(*slot, term, factors[i]);
                    term = *slot;
                } else if !term.is_nan() {
                    sums[i][s] += term;
                    low[i][s] += crate::range::lower(term);
                    *count += 1;
                    if *count == p {
                        *slot = crate::raw::kernels::cascade_seed_mean(sums[i][s], low[i][s], p);
                        term = *slot;
                    } else {
                        term = f64::NAN;
                    }
                }
            }
        }
    }
}
