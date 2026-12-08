//! State-only capture of a bank of recursive moving averages over one series.

use super::{MaKind, MaStage, RecursiveKind};
use crate::raw::indicators::SmoothingCodec;
use crate::raw::kernels;
use crate::raw::smoothing::{self, Smoothed, Weighted};

impl MaStage {
    /// Advance the kernel words of all periods from `lo` through this stage's period.
    /// Words are period-major, without counts or input tails. `cursor` is the first
    /// new row in complete `data` when already seeded. Otherwise the words
    /// start at zero and each period starts at
    /// `self.lookback() - stage.lookback()`, from the start of the complete history.
    /// For a continuation, KAMA and MAMA also read their prior inputs from `data`.
    /// MAMA has one period-independent state. `None` for arguments outside this, `data`
    /// holding a missing (non-finite) value among them.
    #[doc(hidden)]
    pub fn advance_periods(
        self, lo: usize, data: &[f64], cursor: Option<usize>, states: &mut [f64],
    ) -> Option<()> {
        let MaKind::Recursive(kind) = self.kind else { return None };
        if lo < 2 { return None; }
        let hi = self.period;
        let n = hi.checked_sub(lo)?.checked_add(1)?;
        let width = kind.kernel_len();
        let lookback = self.lookback();
        let from = cursor.unwrap_or(0);
        if n.checked_mul(width) != Some(states.len()) || from > data.len()
            || (cursor.is_none() && data.len() <= lookback)
            || (kind == RecursiveKind::Kama && cursor.is_some_and(|from| from <= hi))
        {
            return None;
        }
        let bound = f64::MAX / (4.0 * hi as f64);
        let in_range = data.iter().chain(states.iter()).all(|x| x.abs() <= bound);
        // `data` is complete rows: a missing one is input outside the bank's domain (a
        // seed could not complete over it), declined here for every recursive kind.
        if !in_range && crate::missing::holds_missing(data) {
            return None;
        }
        let advance = match kind {
            RecursiveKind::Ema => ema_bank as fn(_, _, &[_], _, _, &mut [_]),
            RecursiveKind::Dema => cascade::<2, false>,
            RecursiveKind::Tema => cascade::<3, false>,
            RecursiveKind::T3 => cascade::<6, true>,
            RecursiveKind::Kama => super::super::kama::advance_periods,
            RecursiveKind::Mama => {
                if n != 1 { return None; }
                let state = match cursor {
                    None => crate::raw::indicators::mama_state(data, 0.5, 0.05),
                    Some(from) => crate::raw::indicators::hilbert::mama_continue_state(data, 0.5, 0.05, from, states),
                }?;
                states.copy_from_slice(&state);
                return Some(());
            }
        };
        let bounded = in_range && (kind != RecursiveKind::T3 || {
            let seeds = states.iter().copied().filter(|_| cursor.is_some());
            smoothing::weighted_prices_in_range(data.iter().copied().chain(seeds))
        });
        let advance = |lo, states| advance(lo, lookback, data, cursor, bounded, states);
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

fn ema_bank(
    lo: usize, lookback: usize, data: &[f64], cursor: Option<usize>, bounded: bool, states: &mut [f64],
) {
    let lanes = || states.chunks_exact(SmoothingCodec::WORDS);
    if bounded && (cursor.is_none() || lanes().all(|snapshot| snapshot[1..] == [0.0, 0.0]))
        && smoothing::weighted_prices_in_range(
        data.iter().copied().chain(lanes().filter_map(|snapshot| {
            cursor.and_then(|_| SmoothingCodec::ema(lo).restore::<true>(snapshot).map(Smoothed::value))
        })),
    ) {
        let mut values: Vec<_> = lanes().map(|state| state[0]).collect();
        cascade::<1, false>(lo, lookback, data, cursor, true, &mut values);
        for (snapshot, value) in states.chunks_exact_mut(SmoothingCodec::WORDS).zip(values) {
            Smoothed::plain(value).write_snapshot(snapshot);
        }
        return;
    }
    for (offset, snapshot) in states.chunks_exact_mut(SmoothingCodec::WORDS).enumerate() {
        let period = lo + offset;
        let codec = SmoothingCodec::ema(period);
        let live = if let Some(from) = cursor {
            let Some(mut live) = codec.restore::<true>(snapshot) else { continue; };
            for &price in &data[from..] {
                codec.step(&mut live, price);
            }
            Some(live)
        } else {
            codec.capture(&data[lookback + 1 - period..]).map(|state| state.live)
        };
        if let Some(live) = live {
            live.write_snapshot(snapshot);
        }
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
    let factors: Vec<_> = (0..n).map(|offset| smoothing::ema_k(lo + offset)).collect();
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

// For inputs that can overflow a seed or step, use each kernel's own warm-up
// on the aligned input ending at the common seed row.
#[cold]
#[inline(never)]
fn warmup_wide<const S: usize, const WEIGHTED: bool>(
    lo: usize, lookback: usize, data: &[f64], factors: &[f64], stages: &mut [Vec<f64>; S],
) {
    for (i, &k) in factors.iter().enumerate() {
        let period = lo + i;
        let input = &data[lookback - S * (period - 1)..=lookback];
        if S == 1 {
            let (_, mean) = kernels::sma_seed(input, period).expect("complete EMA seed");
            stages[0][i] = mean;
        } else {
            let step = |prev, x| ema::<WEIGHTED, true>(prev, x, k);
            let (_, seeded) = kernels::cascade_warmup_f64::<S>(input, period, false, step)
                .expect("complete cascade seed");
            for (stage, value) in stages.iter_mut().zip(seeded) {
                stage[i] = value;
            }
        }
    }
}
