//! The Mass Index EMA9 cascade and its rolling ratio, including live state.

use volas_numeric::ieee::near_decay;
use crate::guard::{Slide, state_after};
use volas_numeric::scale::{ScalePower, ScaledState};
use volas_numeric::wide::Wide;
use crate::raw::{kernels, smoothing};

pub(crate) const MASS_EMA_PERIOD: usize = 9;
const STAGE_WORDS: usize = ScaledState::<2>::WORDS;
const MASS_RATIOS: usize = STAGE_WORDS + super::super::SUM_STATE;

/// Mass Index: `sum_n( EMA9(H-L) / EMA9(EMA9(H-L)) )`.
/// Source: StockCharts — Mass Index. Row 0 is at absolute position `origin`.
pub fn mass_index(high: &[f64], low: &[f64], n: usize, origin: usize) -> Vec<f64> {
    mass_index_with(high, low, n, origin, false)
}

/// Mass Index with a known price bound, which also proves each range fits.
pub fn mass_index_with(high: &[f64], low: &[f64], n: usize, origin: usize, bounded: bool) -> Vec<f64> {
    if high.len() != low.len() { return Vec::new(); }
    let (ratio, _) = mass_index_ratios(high, low, bounded);
    super::super::sum_internal(&ratio, n, origin)
}

fn mass_index_ratios(high: &[f64], low: &[f64], bounded: bool) -> (Vec<f64>, ScaledState<2>) {
    let ranges: Vec<_> = high.iter().enumerate().map(|(i, &h)| h - low[i]).collect();
    let first_overflow = if bounded { None } else { ranges.iter().position(|x| x.is_infinite()) };
    if first_overflow.is_some() || ranges.iter().copied().any(near_decay) {
        return mass_index_wide(high, low);
    }
    let (single, double) = cascades(&ranges);
    if single.iter().chain(&double).copied().any(near_decay) {
        return mass_index_wide(high, low);
    }
    ratios_from_cascades(&single, &double, ScalePower::PLAIN)
}

fn cascades(ranges: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let single = kernels::ema_seeded(ranges, MASS_EMA_PERIOD);
    let double = kernels::ema_seeded(&single, MASS_EMA_PERIOD);
    (single, double)
}

fn ratios_from_cascades(single: &[f64], double: &[f64], scale: ScalePower) -> (Vec<f64>, ScaledState<2>) {
    let ratio = single.iter().zip(double).map(|(a, b)| a / b).collect();
    let last = |line: &[f64]| line.last().copied().unwrap_or(f64::NAN);
    (ratio, ScaledState::scaled([last(single), last(double)], scale))
}

#[cold]
#[inline(never)]
fn mass_index_wide(high: &[f64], low: &[f64]) -> (Vec<f64>, ScaledState<2>) {
    let ranges = high.iter().zip(low).map(|(&h, &l)| Wide::difference(h, l));
    let mut ratio = vec![f64::NAN; high.len()];
    let Some((seed, values)) = crate::raw::kernels::cascade_warmup_wide(ranges, [MASS_EMA_PERIOD; 2], false) else {
        return (ratio, ScaledState::plain([f64::NAN; 2]));
    };
    let mut stages = ScaledState::from_wide_decay(values);
    let [single, double] = stages.words();
    ratio[seed] = single / double;
    for i in seed + 1..high.len() {
        ratio[i] = advance_emas(&mut stages, [high[i], low[i]]);
    }
    (ratio, stages)
}

#[inline(always)]
fn advance_emas(stages: &mut ScaledState<2>, [high, low]: [f64; 2]) -> f64 {
    stages.advance_signed_decay(high - low, || volas_numeric::scale::lower(high) - volas_numeric::scale::lower(low), |[single, double], input| {
        let k = smoothing::ema_k(MASS_EMA_PERIOD);
        let single = smoothing::ema(single, input, k);
        [single, smoothing::ema(double, single, k)]
    });
    let [single, double] = stages.words();
    single / double
}

/// `[single_ema, double_ema, scale, <the n-sum's slide>, ratio[len-n..len]…]` after a full
/// [`mass_index`] (row 0 at absolute position `origin`): the two EMA9-cascade stages, the
/// state of the guarded `n`-row sum of the ratios (`sum_internal_row`'s [`Slide`]: the
/// exact sum, its count of non-finite rows and the next row's absolute position), and the
/// `n` ratios still in the window. `None` before the `n`-sum emits. The slide is the
/// exact rolling sum's own, so a resume continues on identical bits — an infinite ratio
/// included.
pub fn mass_index_final_state(high: &[f64], low: &[f64], n: usize, origin: usize) -> Option<Vec<f64>> {
    mass_index_final_state_with(high, low, n, origin, false)
}

/// Capture the Mass Index state with a known price bound.
pub fn mass_index_final_state_with(high: &[f64], low: &[f64], n: usize, origin: usize, bounded: bool) -> Option<Vec<f64>> {
    if high.len() != low.len() || n == 0 { return None; }
    let len = high.len();
    let (ratio, stages) = mass_index_ratios(high, low, bounded);
    let start = ratio.iter().position(|x| !x.is_nan()).unwrap_or(len);
    if start.saturating_add(n) > len {
        return None; // the n-window sum has not emitted a valid value yet
    }
    let slide = state_after(Slide::<1>::initial(origin), len, |row, prev, next| {
        super::super::sum_internal_row(n, row, |j| ratio[j], prev, next)
    })?;
    let mut state = stages.state_with(&slide);
    state.extend_from_slice(&ratio[len - n..len]);
    Some(state)
}

volas_numeric::fma_dispatch! {
/// One row of [`mass_index`] from the carried `state` (see [`mass_index_final_state`]):
/// advance the EMA9 cascade by the row's range, form its ratio, and slide the guarded
/// `n`-sum over the window of carried ratios plus the new one; the state as of the row is
/// written into `next`. Returns the exact window sum. The one step of the Vec and scalar resumes.
fn mass_index_step(prices: [f64; 2], n: usize, row: usize, state: &[f64], next: &mut [f64]) -> Option<f64> {
    let mut stages = ScaledState::from_decay_state_in::<false>(state)?;
    let ratio = advance_emas(&mut stages, prices);
    let ring = &state[MASS_RATIOS..MASS_RATIOS + n]; // the ratios of rows `row-n .. row-1`
    let term = |j: usize| if j == row { ratio } else { ring[j + n - row] };
    let total = super::super::sum_internal_row(n, row, term, &state[STAGE_WORDS..MASS_RATIOS], &mut next[STAGE_WORDS..MASS_RATIOS])?;
    stages.write_state(&mut next[..STAGE_WORDS]);
    next[MASS_RATIOS..MASS_RATIOS + n - 1].copy_from_slice(&ring[1..]);
    next[MASS_RATIOS + n - 1] = ratio;
    Some(total)
}
}

fn read_mass_index_state<const COMPLETE: bool>(n: usize, state: &[f64]) -> Option<ScaledState<2>> {
    if mass_index_state_len(n) != Some(state.len()) {
        return None;
    }
    let stages = ScaledState::<2>::from_decay_state_in::<COMPLETE>(state)?;
    crate::guard::Slide::<1>::from_state_for(
        crate::guard::Order::AddReadDrop,
        n,
        &state[STAGE_WORDS..MASS_RATIOS],
    )?;
    Some(stages)
}

/// Resume [`mass_index`] over `[from, n)`: one [`mass_index_step`] per row — bit-identical
/// to `sum_internal(ratio, n)`. `None` for a state that is not this kernel's (the
/// caller then recomputes in full).
/// Appends rows `[from, n)` to `out` and returns the carried state.
pub fn mass_index_resume(
    high: &[f64],
    low: &[f64],
    n: usize,
    from: usize,
    state: &[f64],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    let len = high.len();
    if from < n || from > len || low.len() != len {
        return None; // not this kernel's state: the caller recomputes in full
    }
    let mut stages = read_mass_index_state::<false>(n, state)?;
    let mut slide = [0.0; super::super::SUM_STATE];
    slide.copy_from_slice(&state[STAGE_WORDS..MASS_RATIOS]);
    if from == len {
        return Some(state.to_vec());
    }
    let mut next = slide;
    // Batch continuation keeps a contiguous history rather than shifting the
    // carried n-row window after every value, as the scalar ABI requires.
    let mut ratios = Vec::with_capacity(n + (len - from));
    ratios.extend_from_slice(&state[MASS_RATIOS..]);
    let origin = from - n;
    let at = out.len();
    out.reserve(len - from);
    for i in from..len {
        ratios.push(advance_emas(&mut stages, [high[i], low[i]]));
        let term = |j| ratios[j - origin];
        let Some(total) = super::super::sum_internal_row(n, i, term, &slide, &mut next) else {
            out.truncate(at);
            return None;
        };
        out.push(total);
        std::mem::swap(&mut slide, &mut next);
    }
    let mut state = stages.state_with(&slide);
    state.extend_from_slice(&ratios[ratios.len() - n..]);
    Some(state)
}


/// Scalar single-row twin of [`mass_index_resume`]: one [`mass_index_step`] from `state`,
/// the state as of `row` written into `next`. Bit-identical to one loop iteration of the
/// Vec resume.
pub fn mass_index_resume_one(
    high: &[f64],
    low: &[f64],
    n: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if row >= high.len() || low.len() != high.len() || n == 0 || row < n || state.len().checked_sub(MASS_RATIOS) != Some(n) || next.len() != state.len() {
        return None;
    }
    mass_index_step([high[row], low[row]], n, row, state, next)
}

/// Exact word length of a Mass Index checkpoint state.
#[doc(hidden)]
pub fn mass_index_state_len(n: usize) -> Option<usize> {
    (n > 0).then(|| MASS_RATIOS.checked_add(n))?
}

/// Validate the EMA scale and rolling-sum layout of a Mass Index checkpoint.
#[doc(hidden)]
pub fn mass_index_state_admits(n: usize, state: &[f64]) -> bool {
    read_mass_index_state::<true>(n, state).is_some()
}
