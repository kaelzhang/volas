//! The normalized true-range projections keep decaying ATR and EMA terms live.

use crate::range::decay::{DecayScale, Magnitude, near_decay};
use volas_core::float::Wide;
use super::{Atr, atr_final_state, atr_project, kcw_value, natr_value, smoothing, tr_at_aligned, tr_value};
use super::super::{ema, ema_final_state};

#[derive(Clone, Copy)]
struct RatioAtr {
    atr: Atr,
    scale: DecayScale,
}

impl RatioAtr {
    fn seed([h, l, c]: [&[f64]; 3], period: usize) -> Option<Self> {
        let end = period.checked_add(1)?;
        let [h, l, c] = [h.get(..end)?, l.get(..end)?, c.get(..end)?];
        let atr = Atr(atr_final_state(h, l, c, period)?[0]);
        let mut scale = DecayScale::PLAIN;
        if atr.0 >= 0.0 && (atr.0 == 0.0 || near_decay(atr.0)) {
            let values = (1..end).map(|row| tr_at_aligned(h, l, c, row));
            let peak = values.clone().fold(Magnitude::ZERO, |peak, x| peak.max(Magnitude::of(x)));
            scale = scale.for_step(Magnitude::ZERO, peak);
            if scale != DecayScale::PLAIN {
                let sum = values.map(|x| scale.input(x)).fold(0.0, |sum, x| sum + x);
                return Some(Self { atr: Atr(sum / period as f64), scale });
            }
        }
        Some(Self { atr, scale })
    }

    fn read_in<const COMPLETE: bool>(state: &[f64]) -> Option<Self> {
        let &[word, scale] = state else { return None; };
        let atr = Atr::from_state_in::<COMPLETE>(word)?;
        let scale = DecayScale::decode(scale)?;
        if word < 0.0 && scale != DecayScale::PLAIN { return None; }
        Some(Self { atr, scale })
    }

    fn words(self) -> [f64; 2] {
        [self.atr.0, self.scale.word()]
    }

    #[inline]
    fn plain_span(self) -> bool {
        self.scale == DecayScale::PLAIN && DecayScale::within_span(self.atr.0)
    }

    #[inline]
    fn step(&mut self, average: smoothing::Wilder, reads: [f64; 3]) {
        if self.atr.0 < 0.0 {
            self.atr = self.atr.step(average, reads);
            return;
        }
        let tr = crate::missing::term(&reads, tr_value(reads));
        let retained = if average.is_identity() { Magnitude::ZERO } else { Magnitude::of(self.atr.0) };
        let scale = self.scale.for_step(retained, Magnitude::of(tr));
        let carried = scale.convert(self.atr.0, self.scale);
        self.atr = if scale == DecayScale::PLAIN {
            Atr(carried).step(average, reads)
        } else {
            Atr(average.plain(carried, scale.input(tr)))
        };
        self.scale = scale;
    }

    fn wide(self) -> Wide {
        if self.atr.0 < 0.0 { Wide::new(-self.atr.0, 64) } else { self.scale.wide(self.atr.0) }
    }

    #[inline]
    fn natr(self, close: f64) -> f64 {
        if self.scale == DecayScale::PLAIN {
            return self.atr.read_ratio(close, [100.0, 1.0], natr_value);
        }
        if close == 0.0 && !self.atr.0.is_nan() { return 0.0; }
        self.wide().div(Wide::of(close)).mul(Wide::of(100.0)).value()
    }

    #[inline]
    fn kcw(self, ema: RatioEma, mult: f64) -> f64 {
        if self.scale == DecayScale::PLAIN && ema.scale == DecayScale::PLAIN {
            return self.atr.read_ratio(ema.value, [mult, 2.0], |a, e| kcw_value(e, a, mult));
        }
        if ema.value == 0.0 { return f64::NAN; }
        self.wide().mul(Wide::new(mult, 1)).div(ema.scale.wide(ema.value)).value()
    }
}

#[derive(Clone, Copy)]
struct RatioEma {
    value: f64,
    scale: DecayScale,
}

impl RatioEma {
    fn seed(close: &[f64], period: usize) -> Option<(usize, Self)> {
        if period == 0 { return None; }
        let lead = close.iter().take_while(|x| x.is_nan()).count();
        let end = lead.checked_add(period)?;
        let seed = close.get(..end)?;
        let scale = DecayScale::PLAIN.for_step(Magnitude::ZERO, Magnitude::peak(seed));
        let value = if scale == DecayScale::PLAIN {
            ema_final_state(seed, period)?[0]
        } else {
            let seed: Vec<_> = seed.iter().map(|&x| scale.input(x)).collect();
            ema_final_state(&seed, period)?[0]
        };
        Some((end, Self { value, scale }))
    }

    fn read_in<const COMPLETE: bool>(state: &[f64]) -> Option<Self> {
        let &[value, scale] = state else { return None; };
        if COMPLETE && !value.is_finite() { return None; }
        Some(Self { value, scale: DecayScale::decode(scale)? })
    }

    fn step(&mut self, input: f64, k: f64) {
        let retained = if k == 1.0 { Magnitude::ZERO } else { Magnitude::of(self.value) };
        let scale = self.scale.for_step(retained, Magnitude::of(input));
        self.value = smoothing::ema(scale.convert(self.value, self.scale), scale.input(input), k);
        self.scale = scale;
    }
}

fn aligned([h, l, c]: [&[f64]; 3]) -> bool {
    h.len() == c.len() && l.len() == c.len()
}

fn needs_scale(bars: [&[f64]; 3], atr: &[f64], ema: &[f64]) -> bool {
    bars.into_iter().flatten().chain(atr).chain(ema).copied().any(near_decay)
}

fn scaled_atr_fold(
    bars: [&[f64]; 3], period: usize, mut read: impl FnMut(usize, RatioAtr),
) -> Option<RatioAtr> {
    let mut atr = RatioAtr::seed(bars, period)?;
    let average = smoothing::Wilder::new(period);
    read(period, atr);
    let [h, l, c] = bars;
    for row in period + 1..c.len() {
        atr.step(average, [h[row], l[row], c[row - 1]]);
        read(row, atr);
    }
    Some(atr)
}

fn scaled_kcw_fold(
    bars @ [_, _, close]: [&[f64]; 3], [ep, ap]: [usize; 2], mut read: impl FnMut(usize, RatioAtr, RatioEma),
) -> Option<(RatioAtr, RatioEma)> {
    let (start, mut ema) = RatioEma::seed(close, ep)?;
    let k = smoothing::ema_k(ep);
    let mut end = start;
    let atr = scaled_atr_fold(bars, ap, |row, atr| {
        if row + 1 >= start {
            for &x in &close[end..row + 1] {
                ema.step(x, k);
            }
            end = row + 1;
            read(row, atr, ema);
        }
    })?;
    Some((atr, ema))
}

/// Normalized average true range, `100·ATR / close`.
pub fn natr(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Vec<f64> {
    let bars = [high, low, close];
    if !aligned(bars) { return Vec::new(); }
    let mut atr = atr_project(high, low, close, period, |_, atr| atr.0);
    if needs_scale(bars, &atr, &[]) {
        scaled_atr_fold(bars, period, |row, value| atr[row] = value.natr(close[row]));
    } else {
        for (word, &price) in atr.iter_mut().zip(close) {
            *word = Atr(*word).read_ratio(price, [100.0, 1.0], natr_value);
        }
    }
    atr
}

/// The Wilder state and binary scale after the last complete NATR row.
pub fn natr_final_state(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Option<Vec<f64>> {
    let bars = [high, low, close];
    if period == 0 || !aligned(bars) { return None; }
    Some(scaled_atr_fold(bars, period, |_, _| {})?.words().to_vec())
}

/// Keltner width, `2·mult·ATR / EMA(close)`, before rounding the two stages.
pub fn kcw(close: &[f64], high: &[f64], low: &[f64], ep: usize, ap: usize, mult: f64) -> Vec<f64> {
    let bars = [high, low, close];
    if !aligned(bars) { return Vec::new(); }
    let ema = ema(close, ep);
    let mut atr = atr_project(high, low, close, ap, |_, atr| atr.0);
    if needs_scale(bars, &atr, &ema) {
        atr.fill(f64::NAN);
        if ap != 0 { scaled_kcw_fold(bars, [ep, ap], |row, a, e| atr[row] = a.kcw(e, mult)); }
    } else {
        for (word, e) in atr.iter_mut().zip(ema) {
            *word = Atr(*word).read_ratio(e, [mult, 2.0], |a, e| kcw_value(e, a, mult));
        }
    }
    atr
}

/// Both projected recursions and their binary scales, once seeded.
pub fn kcw_final_state(close: &[f64], high: &[f64], low: &[f64], ep: usize, ap: usize) -> Option<Vec<f64>> {
    let bars = [high, low, close];
    if ap == 0 || !aligned(bars) { return None; }
    let (atr, ema) = scaled_kcw_fold(bars, [ep, ap], |_, _, _| {})?;
    Some(kcw_words(atr, ema).to_vec())
}

fn kcw_words(atr: RatioAtr, ema: RatioEma) -> [f64; 4] {
    let [a, scale] = atr.words();
    [a, scale, ema.value, ema.scale.word()]
}

fn kcw_read_in<const COMPLETE: bool>(state: &[f64]) -> Option<(RatioAtr, RatioEma)> {
    let (atr, ema) = state.split_at_checked(2)?;
    Some((RatioAtr::read_in::<COMPLETE>(atr)?, RatioEma::read_in::<COMPLETE>(ema)?))
}

fn resume_valid(bars: [&[f64]; 3], period: usize, from: usize) -> bool {
    period != 0 && from != 0 && from <= bars[2].len() && aligned(bars)
}

/// Append the new normalized range values and return the continued state.
pub fn natr_resume(
    high: &[f64], low: &[f64], close: &[f64], period: usize, from: usize, state: &[f64], out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    if !resume_valid([high, low, close], period, from) { return None; }
    let mut atr = RatioAtr::read_in::<false>(state)?;
    let average = smoothing::Wilder::new(period);
    out.reserve(close.len() - from);
    let mut start = from;
    while start < close.len() {
        let end = close.len().min(start.saturating_add(DecayScale::SPAN));
        if period > 1 && atr.plain_span() {
            for row in start..end {
                atr.atr = atr.atr.step(average, [high[row], low[row], close[row - 1]]);
                out.push(atr.atr.read_ratio(close[row], [100.0, 1.0], natr_value));
            }
        } else {
            natr_scaled_span([high, low, close], start..end, &mut atr, average, out);
        }
        start = end;
    }
    Some(atr.words().to_vec())
}

#[cold]
#[inline(never)]
fn natr_scaled_span(
    [high, low, close]: [&[f64]; 3], rows: std::ops::Range<usize>, atr: &mut RatioAtr,
    average: smoothing::Wilder, out: &mut Vec<f64>,
) {
    for row in rows {
        atr.step(average, [high[row], low[row], close[row - 1]]);
        out.push(atr.natr(close[row]));
    }
}

/// One normalized range value and its new state.
pub fn natr_resume_one(
    high: &[f64], low: &[f64], close: &[f64], period: usize, row: usize, state: &[f64], next: &mut [f64],
) -> Option<f64> {
    if !resume_valid([high, low, close], period, row) || row == close.len() { return None; }
    let mut atr = RatioAtr::read_in::<false>(state)?;
    let next: &mut [f64; 2] = next.try_into().ok()?;
    atr.step(smoothing::Wilder::new(period), [high[row], low[row], close[row - 1]]);
    *next = atr.words();
    Some(atr.natr(close[row]))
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
        let end = close.len().min(start.saturating_add(DecayScale::SPAN));
        if ap > 1 && atr.plain_span() && ema.scale == DecayScale::PLAIN
            && close[start..end].iter().copied().all(DecayScale::ordinary_input)
        {
            for row in start..end {
                atr.atr = atr.atr.step(average, [high[row], low[row], close[row - 1]]);
                ema.value = smoothing::ema(ema.value, close[row], k);
                out.push(atr.atr.read_ratio(ema.value, [mult, 2.0], |a, e| kcw_value(e, a, mult)));
            }
        } else {
            kcw_scaled_span([high, low, close], start..end, &mut atr, &mut ema, average, k, mult, out);
        }
        start = end;
    }
    Some(kcw_words(atr, ema).to_vec())
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn kcw_scaled_span(
    [high, low, close]: [&[f64]; 3], rows: std::ops::Range<usize>, atr: &mut RatioAtr, ema: &mut RatioEma,
    average: smoothing::Wilder, k: f64, mult: f64, out: &mut Vec<f64>,
) {
    for row in rows {
        atr.step(average, [high[row], low[row], close[row - 1]]);
        ema.step(close[row], k);
        out.push(atr.kcw(*ema, mult));
    }
}

/// One Keltner width and its new state.
#[allow(clippy::too_many_arguments)]
pub fn kcw_resume_one(
    close: &[f64], high: &[f64], low: &[f64], ep: usize, ap: usize, mult: f64,
    row: usize, state: &[f64], next: &mut [f64],
) -> Option<f64> {
    if ep == 0 || !resume_valid([high, low, close], ap, row) || row == close.len() { return None; }
    let (mut atr, mut ema) = kcw_read_in::<false>(state)?;
    let next: &mut [f64; 4] = next.try_into().ok()?;
    atr.step(smoothing::Wilder::new(ap), [high[row], low[row], close[row - 1]]);
    ema.step(close[row], smoothing::ema_k(ep));
    *next = kcw_words(atr, ema);
    Some(atr.kcw(ema, mult))
}

/// Validate the normalized-range state received from outside the process.
#[doc(hidden)]
pub fn natr_state_admits(state: &[f64]) -> bool {
    RatioAtr::read_in::<true>(state).is_some()
}

/// Validate the width state received from outside the process.
#[doc(hidden)]
pub fn kcw_state_admits(state: &[f64]) -> bool {
    kcw_read_in::<true>(state).is_some()
}
