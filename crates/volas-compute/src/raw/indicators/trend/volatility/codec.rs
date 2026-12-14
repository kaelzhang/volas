//! Live ATR and its observers, shared by batch evaluation and continuation.

use super::{ATR_WORDS, Atr, atr_fold_with, band_value};
use crate::raw::smoothing::{SmoothingCodec, Smoothed, Wilder};
use volas_core::{Result, VolasError};
use std::cmp::Ordering;
use volas_numeric::algebra::midpoint;
use volas_numeric::wide::{Wide, WideSum};

#[derive(Clone, Copy)]
pub(crate) enum Projection {
    Atr,
    Natr,
    Band(f64, bool),
    Width(f64),
    Trend(f64, bool),
}

#[derive(Clone, Copy)]
pub struct VolatilityCodec {
    atr_period: usize,
    ema_period: usize,
    projection: Projection,
}

impl VolatilityCodec {
    pub(crate) fn atr_period(self) -> usize {
        self.atr_period
    }

    pub(crate) fn projection(self) -> Projection {
        self.projection
    }
}

/// The line an activity projects, with the parameters and the live average or
/// bands it carries beside its average true range.
#[derive(Clone, Copy)]
enum Live {
    Atr,
    Natr,
    Band(f64, bool, Smoothed),
    Width(f64, Smoothed),
    Trend(f64, bool, TrailingBands),
}

impl Live {
    fn projection(self) -> Projection {
        match self {
            Self::Atr => Projection::Atr,
            Self::Natr => Projection::Natr,
            Self::Band(mult, upper, _) => Projection::Band(mult, upper),
            Self::Width(mult, _) => Projection::Width(mult),
            Self::Trend(mult, direction, _) => Projection::Trend(mult, direction),
        }
    }
}

/// An activity bound to the parameters of the codec that captured or restored
/// it. A codec of another kind or other parameters rejects it at every entry,
/// and no codec with an invalid period captures or restores one.
#[derive(Clone, Copy)]
pub struct VolatilityState {
    atr_period: usize,
    ema_period: usize,
    atr: Atr,
    prior: f64,
    live: Live,
}

#[derive(Clone, Copy)]
struct Threshold {
    rounded: f64,
    side: Ordering,
}

impl Threshold {
    fn new(atr: Atr, [high, low]: [f64; 2], mult: f64) -> Self {
        let width = atr.wide();
        let value = width.value();
        if value != 0.0 || width.is_zero() {
            if let Some(threshold) = ordinary_threshold(high, low, value, mult) {
                return threshold;
            }
        }
        Self::wide(atr, [high, low], width, mult)
    }

    #[cold]
    #[inline(never)]
    fn wide(atr: Atr, [high, low]: [f64; 2], width: Wide, mult: f64) -> Self {
        #[cfg(all(test, volas_test_work))]
        volas_numeric::exact::work::count_statistic_work(1);
        if !high.is_finite() || !low.is_finite() || !width.is_finite() || !mult.is_finite() {
            return Self { rounded: band_value(atr, midpoint(high, low), mult), side: Ordering::Equal };
        }
        let mut exact = WideSum::default();
        exact.add(Wide::new(high, -1));
        exact.add(Wide::new(low, -1));
        exact.add_float_product(width, Wide::of(mult));
        let estimate = exact.rounded_value();
        let rounded = if estimate.abs() <= f64::MIN_POSITIVE {
            exact.divided_by_wide(Wide::of(1.0))
        } else {
            estimate
        };
        let side = if rounded.is_finite() {
            exact.add_f64(-rounded);
            exact.cmp_zero()
        } else {
            Ordering::Equal
        };
        Self { rounded, side }
    }

    fn compare(self, other: Self) -> Option<Ordering> {
        Some(self.rounded.partial_cmp(&other.rounded)?.then(self.side.cmp(&other.side)))
    }

    fn price(self, price: f64) -> Option<Ordering> {
        self.compare(Self { rounded: price, side: Ordering::Equal })
    }
}

volas_numeric::fma_dispatch! {
fn ordinary_threshold(high: f64, low: f64, width: f64, mult: f64) -> Option<Threshold> {
    use volas_numeric::ieee::{is_ordinary, two_prod, two_sum};
    if !(is_ordinary(high) && is_ordinary(low) && is_ordinary(width) && is_ordinary(mult)) {
        return None;
    }
    // Halves and product residuals stay in range in the ordinary band.
    // The two-sum errors certify the side of the rounded threshold when
    // the residuals fit one word. Other cases need the full expansion.
    let (mid, mid_error) = two_sum(high * 0.5, low * 0.5);
    let (product, product_error) = two_prod(width, mult);
    let (head, head_error) = two_sum(mid, product);
    let (tail, tail_error) = two_sum(mid_error, product_error);
    let (correction, extra) = two_sum(head_error, tail);
    if tail_error != 0.0 || extra != 0.0 {
        return None;
    }
    let (rounded, remainder) = two_sum(head, correction);
    if rounded == 0.0 {
        return None;
    }
    let side = if remainder < 0.0 { Ordering::Less }
        else if remainder > 0.0 { Ordering::Greater }
        else { Ordering::Equal };
    Some(Threshold { rounded, side })
}
}

#[derive(Clone, Copy)]
struct TrailingBands {
    direction: f64,
    upper: Threshold,
    lower: Threshold,
}

impl TrailingBands {
    fn new(atr: Atr, extremes: [f64; 2], mult: f64) -> Self {
        let upper = Threshold::new(atr, extremes, mult);
        let lower = Threshold::new(atr, extremes, -mult);
        let direction = if atr.value().is_nan() || extremes[0].is_nan() || extremes[1].is_nan() {
            f64::NAN
        } else {
            -1.0
        };
        Self { direction, upper, lower }
    }

    fn advance(self, atr: Atr, extremes: [f64; 2], mult: f64, prior: f64, close: f64) -> Self {
        let nan_threshold = Threshold { rounded: f64::NAN, side: Ordering::Equal };
        let raw_upper = Threshold::new(atr, extremes, mult);
        let raw_lower = Threshold::new(atr, extremes, -mult);
        let upper = if prior.is_nan() || raw_upper.rounded.is_nan() || self.upper.rounded.is_nan() {
            nan_threshold
        } else if raw_upper.compare(self.upper) == Some(Ordering::Less) || self.upper.price(prior) == Some(Ordering::Less) {
            raw_upper
        } else {
            self.upper
        };
        let lower = if prior.is_nan() || raw_lower.rounded.is_nan() || self.lower.rounded.is_nan() {
            nan_threshold
        } else if raw_lower.compare(self.lower) == Some(Ordering::Greater) || self.lower.price(prior) == Some(Ordering::Greater) {
            raw_lower
        } else {
            self.lower
        };
        let direction = if self.direction.is_nan() || close.is_nan() {
            f64::NAN
        } else if self.direction < 0.0 {
            match upper.price(close) {
                Some(Ordering::Less) => 1.0,
                Some(_) => -1.0,
                None => f64::NAN,
            }
        } else {
            match lower.price(close) {
                Some(Ordering::Greater) => -1.0,
                Some(_) => 1.0,
                None => f64::NAN,
            }
        };
        Self { direction, upper, lower }
    }

    /// Encode the two relations in the low bits of the direction magnitude.
    fn direction_word(self) -> f64 {
        let code = |side| match side {
            Ordering::Equal => 0,
            Ordering::Less => 1,
            Ordering::Greater => 2,
        };
        f64::from_bits(1.0_f64.to_bits() + code(self.upper.side) * 3 + code(self.lower.side))
            .copysign(self.direction)
    }

    fn from_words(direction: f64, upper: f64, lower: f64) -> Option<Self> {
        let sides = [Ordering::Equal, Ordering::Less, Ordering::Greater];
        let code = direction.abs().to_bits().wrapping_sub(1.0_f64.to_bits());
        if code >= 9 { return None; }
        Some(Self {
            direction: 1.0_f64.copysign(direction),
            upper: Threshold { rounded: upper, side: sides[(code / 3) as usize] },
            lower: Threshold { rounded: lower, side: sides[(code % 3) as usize] },
        })
    }

    #[inline]
    fn value(self, direction: bool) -> f64 {
        if self.direction.is_nan() {
            f64::NAN
        } else if direction {
            self.direction
        } else if self.direction > 0.0 {
            self.lower.rounded
        } else {
            self.upper.rounded
        }
    }
}

impl VolatilityCodec {
    pub const MAX_BOUND_WORDS: usize = ATR_WORDS + 4 + 4;

    pub fn atr(period: usize) -> Self {
        Self { atr_period: period, ema_period: 0, projection: Projection::Atr }
    }

    pub fn natr(period: usize) -> Self {
        Self { projection: Projection::Natr, ..Self::atr(period) }
    }

    pub fn keltner(ema_period: usize, atr_period: usize, mult: f64, upper: bool) -> Self {
        Self { atr_period, ema_period, projection: Projection::Band(mult, upper) }
    }

    pub fn width(ema_period: usize, atr_period: usize, mult: f64) -> Self {
        Self { atr_period, ema_period, projection: Projection::Width(mult) }
    }

    pub fn supertrend(period: usize, mult: f64, direction: bool) -> Self {
        Self { projection: Projection::Trend(mult, direction), ..Self::atr(period) }
    }

    pub fn seed_rows(self) -> usize {
        self.atr_period.saturating_add(1).max(self.ema_period)
    }

    pub(crate) fn parameters(self) -> Option<(usize, usize, usize, f64)> {
        let [kind, _, _, mult] = self.binding();
        (self.valid() && mult.is_finite()).then_some((kind as usize, self.atr_period, self.ema_period, mult))
    }

    pub(crate) fn project(self, state: VolatilityState, close: f64) -> f64 {
        match state.live {
            Live::Atr => state.atr.value(),
            Live::Natr => state.atr.natr(close),
            Live::Band(mult, upper, average) => channel_band(state.atr, average, if upper { mult } else { -mult }),
            Live::Width(mult, average) => state.atr.kcw(average.scaled(), mult),
            Live::Trend(_, direction, bands) => bands.value(direction),
        }
    }

    pub(crate) fn restore_typed(self, words: &[f64]) -> Option<VolatilityState> {
        let (activity, binding) = words.split_at_checked(self.bound_words() - self.binding().len())?;
        if binding.len() != self.binding().len()
            || !binding.iter().zip(self.binding()).all(|(a, b)| a.to_bits() == b.to_bits())
        {
            return None;
        }
        let (payload, prior) = activity.split_at(self.word_len());
        self.decode::<false>(payload, prior.first().copied().unwrap_or(0.0))
    }

    pub(crate) fn advance_typed(self, state: &mut VolatilityState, row: [f64; 3], elapsed: usize) -> Result<f64> {
        self.admit(state)?;
        if elapsed == 1 {
            return Ok(state.observe(state.prior, row));
        }
        let [high, low, close] = row;
        let atr = state.atr.advance_positions(self.atr_period, [high, low, state.prior], elapsed);
        let ema = self.ema();
        match &mut state.live {
            Live::Band(_, _, average) | Live::Width(_, average) => {
                ema.advance_across_gap(average, close, 2.0 / (self.ema_period as f64 + 1.0), elapsed);
            }
            Live::Trend(mult, _, bands) => *bands = bands.advance(atr, [high, low], *mult, state.prior, close),
            _ => {}
        }
        state.atr = atr;
        state.prior = close;
        Ok(self.project(*state, close))
    }

    pub(crate) fn channel(self) -> bool {
        matches!(self.projection, Projection::Band(..) | Projection::Width(_))
    }

    pub(crate) fn is_memoryless_tr(self) -> bool {
        self.atr_period == 1 && matches!(self.projection, Projection::Atr | Projection::Natr)
    }

    /// Whether this volatility line reads `close[i]` to compute row `i`'s output.
    /// ATR only reads `close[i - 1]` via TR; Supertrend does not read `close` on
    /// its seed row (`TrailingBands::new`) but reads `close[i]` on later rows;
    /// NATR and channels read `close[i]` on every output row.
    pub(crate) fn reads_current_close(self, is_seed_row: bool) -> bool {
        match self.projection {
            Projection::Atr => false,
            Projection::Trend(..) => !is_seed_row,
            Projection::Natr | Projection::Band(..) | Projection::Width(_) => true,
        }
    }

    fn valid(self) -> bool {
        self.atr_period > 0 && (!self.channel() || self.ema_period > 0)
    }

    pub(crate) fn ema(self) -> SmoothingCodec {
        SmoothingCodec::ema(self.ema_period)
    }

    fn word_len(self) -> usize {
        ATR_WORDS + match self.projection {
            Projection::Atr | Projection::Natr => 0,
            Projection::Band(..) | Projection::Width(_) => SmoothingCodec::WORDS,
            Projection::Trend(..) => 4,
        }
    }

    fn needs_prior(self) -> bool {
        !matches!(self.projection, Projection::Trend(..))
    }

    pub fn bound_words(self) -> usize {
        self.word_len() + usize::from(self.needs_prior()) + self.binding().len()
    }

    fn binding(self) -> [f64; 4] {
        let (tag, mult) = match self.projection {
            Projection::Atr => (1.0, 0.0),
            Projection::Natr => (2.0, 0.0),
            Projection::Band(mult, true) => (3.0, mult),
            Projection::Band(mult, false) => (4.0, mult),
            Projection::Width(mult) => (5.0, mult),
            Projection::Trend(mult, false) => (6.0, mult),
            Projection::Trend(mult, true) => (7.0, mult),
        };
        [tag, self.atr_period as f64, self.ema_period as f64, mult]
    }

    /// Whether two codecs project the same line with the same parameters.
    pub fn same_binding(self, other: Self) -> bool {
        self.atr_period == other.atr_period
            && self.ema_period == other.ema_period
            && self.binding().map(f64::to_bits) == other.binding().map(f64::to_bits)
    }

    fn state(self, atr: Atr, prior: f64, live: Live) -> VolatilityState {
        VolatilityState { atr_period: self.atr_period, ema_period: self.ema_period, atr, prior, live }
    }

    pub fn capture(self, bars: [&[f64]; 3]) -> Option<VolatilityState> {
        let mut state = None;
        self.fold::<false>(bars, false, |i, atr, live, _| {
            state = Some(self.state(atr, bars[2][i], live));
        });
        state
    }

    fn fold<const PROJECT: bool>(
        self, bars @ [high, low, close]: [&[f64]; 3], bounded: bool,
        mut emit: impl FnMut(usize, Atr, Live, f64),
    ) {
        if !aligned(bars) || !self.valid() || close.len() < self.seed_rows() { return; }
        match self.projection {
            Projection::Atr => {
                self.fold_atr(bars, bounded, |i, atr| {
                    emit(i, atr, Live::Atr, if PROJECT { atr.value() } else { 0.0 });
                });
            }
            Projection::Natr => {
                self.fold_atr(bars, bounded, |i, atr| {
                    emit(i, atr, Live::Natr, if PROJECT { atr.natr(close[i]) } else { 0.0 });
                });
            }
            Projection::Band(mult, upper) => {
                let signed = if upper { mult } else { -mult };
                self.fold_channel(bars, bounded, |i, atr, ema| {
                    emit(i, atr, Live::Band(mult, upper, ema), if PROJECT { channel_band(atr, ema, signed) } else { 0.0 });
                });
            }
            Projection::Width(mult) => {
                self.fold_channel(bars, bounded, |i, atr, ema| {
                    emit(i, atr, Live::Width(mult, ema), if PROJECT { atr.kcw(ema.scaled(), mult) } else { 0.0 });
                });
            }
            Projection::Trend(mult, direction) => {
                let mut trailing: Option<(TrailingBands, f64)> = None;
                self.fold_atr(bars, bounded, |i, atr| {
                    let extremes = [high[i], low[i]];
                    let bands = match trailing {
                        Some((previous, prior)) => previous.advance(atr, extremes, mult, prior, close[i]),
                        None => TrailingBands::new(atr, extremes, mult),
                    };
                    trailing = Some((bands, close[i]));
                    emit(i, atr, Live::Trend(mult, direction, bands), if PROJECT { bands.value(direction) } else { 0.0 });
                });
            }
        }
    }

    #[inline]
    fn fold_atr(
        self, [high, low, close]: [&[f64]; 3], bounded: bool, emit: impl FnMut(usize, Atr),
    ) {
        if bounded {
            atr_fold_with::<true>(high, low, close, self.atr_period, emit);
        } else {
            atr_fold_with::<false>(high, low, close, self.atr_period, emit);
        }
    }

    #[inline]
    fn fold_channel(
        self, bars @ [_, _, close]: [&[f64]; 3], bounded: bool,
        mut emit: impl FnMut(usize, Atr, Smoothed),
    ) {
        let codec = self.ema();
        let Some((mut end, mut ema)) = codec.start(close) else { return; };
        self.fold_atr(bars, bounded, |i, atr| {
            if i < end { return; }
            for &price in &close[end + 1..=i] {
                codec.step(&mut ema, price);
            }
            end = i;
            emit(i, atr, ema);
        });
    }

    /// Activity this codec's kind and parameters captured, or a typed rejection.
    fn admit(self, state: &VolatilityState) -> Result<()> {
        if state.codec().same_binding(self) { Ok(()) } else { Err(foreign_activity()) }
    }

    /// Advance the activity by one bar. Activity captured by a codec of another
    /// kind or other parameters is rejected before it changes.
    pub fn advance(self, state: &mut VolatilityState, row: [f64; 3]) -> Result<f64> {
        self.admit(state)?;
        Ok(state.observe(state.prior, row))
    }

    /// Write the bound snapshot into exactly [`Self::bound_words`] words. Another
    /// width or activity of another kind or other parameters is rejected before
    /// any word is written.
    pub fn write_bound(self, state: VolatilityState, words: &mut [f64]) -> Result<()> {
        if words.len() != self.bound_words() {
            return Err(VolasError::Shape(format!(
                "a bound volatility snapshot has {} words, not {}", self.bound_words(), words.len()
            )));
        }
        self.admit(&state)?;
        state.write_bound_words(words);
        Ok(())
    }

    pub(in crate::raw::indicators) fn decode<const COMPLETE: bool>(self, words: &[f64], prior: f64) -> Option<VolatilityState> {
        if words.len() != self.word_len() { return None; }
        let (atr, live, prior) = match self.projection {
            Projection::Atr => (words, Live::Atr, prior),
            Projection::Natr => (words, Live::Natr, prior),
            Projection::Band(mult, upper) => {
                let (ema, atr) = words.split_at(SmoothingCodec::WORDS);
                (atr, Live::Band(mult, upper, self.ema().restore(ema)?), prior)
            }
            Projection::Width(mult) => {
                let (atr, ema) = words.split_at(ATR_WORDS);
                (atr, Live::Width(mult, self.ema().restore(ema)?), prior)
            }
            Projection::Trend(mult, direction) => {
                let [direction_word, upper, lower, close, ..] = *words else { return None; };
                if COMPLETE && (upper.is_nan() || lower.is_nan() || !close.is_finite()) {
                    return None;
                }
                let bands = TrailingBands::from_words(direction_word, upper, lower)?;
                (&words[4..], Live::Trend(mult, direction, bands), close)
            }
        };
        Some(self.state(Atr::from_state_in::<COMPLETE>(atr)?, prior, live))
    }
}

impl VolatilityState {
    /// Whether the state carries a permanent `NaN` that poisons subsequent rows
    /// for non-memoryless volatility lines.
    pub(crate) fn is_poisoned(self) -> bool {
        self.atr.value().is_nan()
            || matches!(self.live, Live::Trend(_, _, bands) if bands.direction.is_nan())
    }

    /// The codec of the parameters this activity was captured with.
    fn codec(&self) -> VolatilityCodec {
        VolatilityCodec { atr_period: self.atr_period, ema_period: self.ema_period, projection: self.live.projection() }
    }

    /// Step the true range of one bar from the close `prior` and project the row.
    fn observe(&mut self, prior: f64, [high, low, close]: [f64; 3]) -> f64 {
        let atr = self.atr.step(Wilder::new(self.atr_period), [high, low, prior]);
        let ema = SmoothingCodec::ema(self.ema_period);
        let value = match &mut self.live {
            Live::Atr => atr.value(),
            Live::Natr => atr.natr(close),
            Live::Band(mult, upper, average) => {
                ema.step(average, close);
                channel_band(atr, *average, if *upper { *mult } else { -*mult })
            }
            Live::Width(mult, average) => {
                ema.step(average, close);
                atr.kcw(average.scaled(), *mult)
            }
            Live::Trend(mult, direction, bands) => {
                *bands = bands.advance(atr, [high, low], *mult, self.prior, close);
                bands.value(*direction)
            }
        };
        self.atr = atr;
        self.prior = close;
        value
    }

    /// Encode into the codec's word length.
    fn encode(&self, words: &mut [f64]) {
        let atr = match self.live {
            Live::Atr | Live::Natr => words,
            Live::Band(_, _, ema) => {
                let (ema_words, atr) = words.split_at_mut(SmoothingCodec::WORDS);
                ema.write_snapshot(ema_words);
                atr
            }
            Live::Width(_, ema) => {
                let (atr, ema_words) = words.split_at_mut(ATR_WORDS);
                ema.write_snapshot(ema_words);
                atr
            }
            Live::Trend(_, _, bands) => {
                words[..4].copy_from_slice(&[bands.direction_word(), bands.upper.rounded, bands.lower.rounded, self.prior]);
                &mut words[4..]
            }
        };
        atr.copy_from_slice(&self.atr.words());
    }

    /// Write the bound snapshot into exactly its codec's bound words.
    fn write_bound_words(&self, words: &mut [f64]) {
        let codec = self.codec();
        let (payload, tail) = words.split_at_mut(codec.word_len());
        self.encode(payload);
        let binding = if codec.needs_prior() {
            tail[0] = self.prior;
            &mut tail[1..]
        } else {
            tail
        };
        binding.copy_from_slice(&codec.binding());
    }

}

#[inline]
pub(crate) fn channel_band(atr: Atr, ema: Smoothed, multiplier: f64) -> f64 {
    if ema.scaled().scale().is_plain() {
        band_value(atr, ema.value(), multiplier)
    } else {
        channel_band_scaled(atr, ema, multiplier)
    }
}

#[cold]
#[inline(never)]
fn channel_band_scaled(atr: Atr, ema: Smoothed, multiplier: f64) -> f64 {
    let [mid] = ema.scaled().wide_values();
    (mid + atr.wide() * volas_numeric::wide::Wide::of(multiplier)).value()
}

#[cold]
fn foreign_activity() -> VolasError {
    VolasError::Value("the volatility activity was captured by a codec of another kind or other parameters".into())
}

fn aligned([high, low, close]: [&[f64]; 3]) -> bool {
    high.len() == close.len() && low.len() == close.len()
}

#[cfg(test)]
mod activity_contract_support {
    use super::*;
    use super::super::atr_walk;

    impl VolatilityState {
        /// Advance over paired rows whose first true range starts from the close `prior`.
        fn advance_rows(
            &mut self, bars @ [high, low, close]: [&[f64]; 3], prior: f64, mut emit: impl FnMut(usize, f64),
        ) {
            let average = Wilder::new(self.atr_period);
            let ema = SmoothingCodec::ema(self.ema_period);
            let initial = self.atr;
            self.atr = match &mut self.live {
                Live::Atr => walk_atr(average, bars, prior, initial, |i, atr| emit(i, atr.value())),
                Live::Natr => walk_atr(average, bars, prior, initial, |i, atr| emit(i, atr.natr(close[i]))),
                Live::Band(mult, upper, smoothed) => {
                    let mult = if *upper { *mult } else { -*mult };
                    walk_atr(average, bars, prior, initial, |i, atr| {
                        ema.step(smoothed, close[i]);
                        emit(i, channel_band(atr, *smoothed, mult));
                    })
                }
                Live::Width(mult, smoothed) => {
                    let mult = *mult;
                    walk_atr(average, bars, prior, initial, |i, atr| {
                        ema.step(smoothed, close[i]);
                        emit(i, atr.kcw(smoothed.scaled(), mult));
                    })
                }
                Live::Trend(mult, direction, bands) => {
                    let (mult, direction) = (*mult, *direction);
                    let mut before = self.prior;
                    walk_atr(average, bars, prior, initial, |i, atr| {
                        *bands = bands.advance(atr, [high[i], low[i]], mult, before, close[i]);
                        before = close[i];
                        emit(i, bands.value(direction));
                    })
                }
            };
            if let Some(&last) = close.last() {
                self.prior = last;
            }
        }
    }

    #[inline]
    fn walk_atr(
        average: Wilder, bars @ [high, low, _]: [&[f64]; 3], prior: f64, initial: Atr,
        mut emit: impl FnMut(usize, Atr),
    ) -> Atr {
        let (Some(&high_0), Some(&low_0)) = (high.first(), low.first()) else { return initial; };
        let atr = initial.step(average, [high_0, low_0, prior]);
        emit(0, atr);
        atr_walk::<false>(bars, 1, average, atr, emit)
    }

    impl VolatilityCodec {
        /// Advance the activity over paired high, low and close rows into an output
        /// of the same length. Unpaired columns, another output length or activity
        /// of another kind or other parameters are rejected before the activity or
        /// any output row changes.
        pub(crate) fn advance_block(self, state: &mut VolatilityState, bars: [&[f64]; 3], sink: &mut [f64]) -> Result<()> {
            if !aligned(bars) || sink.len() != bars[2].len() {
                return Err(VolasError::Shape(format!(
                    "high, low and close of {:?} rows cannot fill an output of {} rows",
                    bars.map(<[f64]>::len), sink.len()
                )));
            }
            self.admit(state)?;
            let prior = state.prior;
            state.advance_rows(bars, prior, |i, value| sink[i] = value);
            Ok(())
        }

        pub(crate) fn restore_bound(self, words: &[f64]) -> Option<VolatilityState> {
            let (activity, binding) = words.split_at_checked(self.bound_words() - self.binding().len())?;
            if binding.len() != self.binding().len()
                || !binding.iter().zip(self.binding()).all(|(a, b)| a.to_bits() == b.to_bits())
                || !self.valid()
            {
                return None;
            }
            let (payload, prior) = activity.split_at(self.word_len());
            let prior = prior.first().copied().unwrap_or(0.0);
            prior.is_finite().then(|| self.decode::<true>(payload, prior)).flatten()
        }

        /// Append the bound snapshot. A rejected activity leaves `words` untouched.
        pub(crate) fn snapshot_bound(self, state: VolatilityState, words: &mut Vec<f64>) -> Result<()> {
            let mut bound = [0.0; Self::MAX_BOUND_WORDS];
            let bound = &mut bound[..self.bound_words()];
            self.write_bound(state, bound)?;
            words.extend_from_slice(bound);
            Ok(())
        }
    }
}
