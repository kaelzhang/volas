//! The normalized true-range projections keep decaying ATR and EMA terms live.

use volas_numeric::scale::{ScalePower, Magnitude, ScaledState};
use volas_numeric::wide::Wide;
use super::{ATR_WORDS, Atr, atr_final_state, atr_fold, atr_project, atr_resume_at, atr_resume_project, kcw_value, natr_value, smoothing, tr_value};
use super::super::ema_final_state;

impl Atr {
    #[inline]
    fn natr(self, close: f64) -> f64 {
        if self.scale().exponent() <= 0 {
            return self.read_ratio(close, [100.0, 1.0], natr_value);
        }
        if close == 0.0 && !self.stored().is_nan() { return 0.0; }
        ((self.wide() / Wide::of(close)) * Wide::of(100.0)).value()
    }

    #[inline]
    fn kcw(self, ema: ScaledState<1>, mult: f64) -> f64 {
        let [value] = ema.words();
        if self.scale().exponent() <= 0 && ema.scale().is_plain() {
            return self.read_ratio(value, [mult, 2.0], |a, e| kcw_value(e, a, mult));
        }
        if value == 0.0 { return f64::NAN; }
        ((self.wide() * Wide::new(mult, 1)) / ema.scale().to_wide(value)).value()
    }
}

fn ema_seed(close: &[f64], period: usize) -> Option<(usize, ScaledState<1>)> {
    if period == 0 { return None; }
    let lead = close.iter().take_while(|x| x.is_nan()).count();
    let end = lead.checked_add(period)?;
    let seed = close.get(..end)?;
    let scale = ScalePower::PLAIN.for_step(Magnitude::ZERO, Magnitude::peak(seed));
    let value = if scale.is_plain() {
        ema_final_state(seed, period)?[0]
    } else {
        let seed: Vec<_> = seed.iter().map(|&x| scale.input(x)).collect();
        ema_final_state(&seed, period)?[0]
    };
    Some((end, ScaledState::scaled([value], scale)))
}

#[inline]
fn ema_step(ema: ScaledState<1>, input: f64, k: f64) -> ScaledState<1> {
    let [value] = ema.words();
    if ema.scale().is_plain() && ScalePower::ordinary_input(input) {
        return ScaledState::plain([smoothing::ema(value, input, k)]);
    }
    let retained = if k == 1.0 { Magnitude::ZERO } else { Magnitude::of(value) };
    let scale = ema.scale().for_step(retained, Magnitude::of(input));
    ScaledState::scaled([smoothing::ema(scale.convert(value, ema.scale()), scale.input(input), k)], scale)
}

fn aligned([h, l, c]: [&[f64]; 3]) -> bool {
    h.len() == c.len() && l.len() == c.len()
}

fn scaled_kcw_fold(
    bars @ [_, _, close]: [&[f64]; 3], [ep, ap]: [usize; 2], mut read: impl FnMut(usize, Atr, ScaledState<1>),
) -> Option<(Atr, ScaledState<1>)> {
    let (start, mut ema) = ema_seed(close, ep)?;
    let k = smoothing::ema_k(ep);
    let mut end = start;
    let [high, low, _] = bars;
    let atr = atr_fold(high, low, close, ap, |row, atr| {
        if row + 1 >= start {
            for &x in &close[end..row + 1] {
                ema = ema_step(ema, x, k);
            }
            end = row + 1;
            read(row, atr, ema);
        }
    })?;
    Some((atr, ema))
}

/// Normalized average true range, `100·ATR / close`.
pub fn natr(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Vec<f64> {
    atr_project(high, low, close, period, |row, atr| atr.natr(close[row]))
}

/// The Wilder state and binary scale after the last complete NATR row.
pub fn natr_final_state(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Option<Vec<f64>> {
    atr_final_state(high, low, close, period)
}

/// Keltner width, `2·mult·ATR / EMA(close)`, before rounding the two stages.
pub fn kcw(close: &[f64], high: &[f64], low: &[f64], ep: usize, ap: usize, mult: f64) -> Vec<f64> {
    let bars = [high, low, close];
    if !aligned(bars) { return Vec::new(); }
    let mut out = vec![f64::NAN; close.len()];
    scaled_kcw_fold(bars, [ep, ap], |row, atr, ema| out[row] = atr.kcw(ema, mult));
    out
}

/// Both projected recursions and their binary scales, once seeded.
pub fn kcw_final_state(close: &[f64], high: &[f64], low: &[f64], ep: usize, ap: usize) -> Option<Vec<f64>> {
    let bars = [high, low, close];
    if ap == 0 || !aligned(bars) { return None; }
    let (atr, ema) = scaled_kcw_fold(bars, [ep, ap], |_, _, _| {})?;
    Some(kcw_words(atr, ema).to_vec())
}

const KCW_WORDS: usize = ATR_WORDS + ScaledState::<1>::WORDS;

fn kcw_words(atr: Atr, ema: ScaledState<1>) -> [f64; KCW_WORDS] {
    let mut words = [0.0; KCW_WORDS];
    let (atr_words, ema_words) = words.split_at_mut(ATR_WORDS);
    atr_words.copy_from_slice(&atr.words());
    ema.write_state(ema_words);
    words
}

fn kcw_read_in<const COMPLETE: bool>(state: &[f64]) -> Option<(Atr, ScaledState<1>)> {
    let (atr, ema) = state.split_at_checked(ATR_WORDS)?;
    if ema.len() != ScaledState::<1>::WORDS { return None; }
    let ema = ScaledState::<1>::from_state_in::<COMPLETE>(ema)?;
    ema.scale().is_decay().then_some((Atr::from_state_in::<COMPLETE>(atr)?, ema))
}

fn resume_valid(bars: [&[f64]; 3], period: usize, from: usize) -> bool {
    period != 0 && from != 0 && from <= bars[2].len() && aligned(bars)
}

/// Append the new normalized range values and return the continued state.
pub fn natr_resume(
    high: &[f64], low: &[f64], close: &[f64], period: usize, from: usize, state: &[f64], out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    atr_resume_project([high, low, close], period, from, state, out, |row, atr| atr.natr(close[row]))
}

/// One normalized range value and its new state.
pub fn natr_resume_one(
    high: &[f64], low: &[f64], close: &[f64], period: usize, row: usize, state: &[f64], next: &mut [f64],
) -> Option<f64> {
    Some(atr_resume_at([high, low, close], period, row, state, next)?.natr(close[row]))
}

/// Append the new Keltner widths and return both projected stages.
#[allow(clippy::too_many_arguments)]
pub fn kcw_resume(
    close: &[f64], high: &[f64], low: &[f64], ep: usize, ap: usize, mult: f64,
    from: usize, state: &[f64], out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    if ep == 0 || !resume_valid([high, low, close], ap, from) { return None; }
    let (mut atr, mut ema) = kcw_read_in::<false>(state)?;
    let average = smoothing::Wilder::new(ap);
    let k = smoothing::ema_k(ep);
    out.reserve(close.len() - from);
    let mut start = from;
    while start < close.len() {
        let end = close.len().min(start.saturating_add(ScalePower::SPAN));
        if ap > 1 && atr.plain_span() && ema.scale().is_plain()
            && close[start..end].iter().copied().all(ScalePower::ordinary_input)
        {
            let [mut value] = ema.words();
            let mut plain = atr.stored();
            let mut next_row = start;
            let bars = high[start..end].iter().zip(&low[start..end])
                .zip(&close[start - 1..end - 1]).zip(&close[start..end]);
            for (((&high, &low), &prior), &price) in bars {
                let reads = [high, low, prior];
                let tr = crate::missing::term(&reads, tr_value(reads));
                let next = average.plain(plain, tr);
                if next.is_infinite() {
                    break;
                }
                plain = next;
                value = smoothing::ema(value, price, k);
                out.push(kcw_value(value, plain, mult));
                next_row += 1;
            }
            start = next_row;
            atr = Atr::plain(plain);
            ema = ScaledState::plain([value]);
        }
        if start < end {
            (atr, ema) = kcw_scaled_span([high, low, close], start..end, atr, ema, average, k, mult, out);
        }
        start = end;
    }
    Some(kcw_words(atr, ema).to_vec())
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn kcw_scaled_span(
    [high, low, close]: [&[f64]; 3], rows: std::ops::Range<usize>,
    mut atr: Atr, mut ema: ScaledState<1>, average: smoothing::Wilder,
    k: f64, mult: f64, out: &mut Vec<f64>,
) -> (Atr, ScaledState<1>) {
    for row in rows {
        atr = atr.step(average, [high[row], low[row], close[row - 1]]);
        ema = ema_step(ema, close[row], k);
        out.push(atr.kcw(ema, mult));
    }
    (atr, ema)
}

/// One Keltner width and its new state.
#[allow(clippy::too_many_arguments)]
pub fn kcw_resume_one(
    close: &[f64], high: &[f64], low: &[f64], ep: usize, ap: usize, mult: f64,
    row: usize, state: &[f64], next: &mut [f64],
) -> Option<f64> {
    if ep == 0 || !resume_valid([high, low, close], ap, row) || row == close.len() { return None; }
    let (atr, ema) = kcw_read_in::<false>(state)?;
    let next: &mut [f64; KCW_WORDS] = next.try_into().ok()?;
    let atr = atr.step(smoothing::Wilder::new(ap), [high[row], low[row], close[row - 1]]);
    let ema = ema_step(ema, close[row], smoothing::ema_k(ep));
    *next = kcw_words(atr, ema);
    Some(atr.kcw(ema, mult))
}

/// Validate the normalized-range state received from outside the process.
#[doc(hidden)]
pub fn natr_state_admits(state: &[f64]) -> bool {
    Atr::from_state_in::<true>(state).is_some()
}

/// Validate the width state received from outside the process.
#[doc(hidden)]
pub fn kcw_state_admits(state: &[f64]) -> bool {
    kcw_read_in::<true>(state).is_some()
}
