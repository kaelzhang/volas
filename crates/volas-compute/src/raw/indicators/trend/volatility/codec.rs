//! Live ATR and its observers, shared by batch evaluation and continuation.

use super::{ATR_WORDS, Atr, atr_fold_with, atr_walk, band_value};
use crate::pass::StateSink;
use crate::raw::smoothing::{SmoothingCodec, SmoothingState, Wilder};
use volas_core::{Result, VolasError};
use volas_numeric::algebra::midpoint;

#[derive(Clone, Copy)]
enum Projection {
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

#[derive(Clone, Copy)]
enum Observer {
    Range,
    Channel(SmoothingState),
    Trend(TrailingBands),
}

#[derive(Clone, Copy)]
pub struct VolatilityState {
    atr: Atr,
    prior: f64,
    observer: Observer,
}

#[derive(Clone, Copy)]
struct TrailingBands {
    direction: f64,
    upper: f64,
    lower: f64,
}

impl TrailingBands {
    fn new(atr: Atr, mid: f64, mult: f64) -> Self {
        Self {
            direction: -1.0,
            upper: band_value(atr, mid, mult),
            lower: band_value(atr, mid, -mult),
        }
    }

    fn advance(self, atr: Atr, mid: f64, mult: f64, prior: f64, close: f64) -> Self {
        let upper = band_value(atr, mid, mult);
        let lower = band_value(atr, mid, -mult);
        let upper = if upper < self.upper || prior > self.upper { upper } else { self.upper };
        let lower = if lower > self.lower || prior < self.lower { lower } else { self.lower };
        let direction = if self.direction < 0.0 {
            if close > upper { 1.0 } else { -1.0 }
        } else if close < lower {
            -1.0
        } else {
            1.0
        };
        Self { direction, upper, lower }
    }

    #[inline]
    fn value(self, direction: bool) -> f64 {
        if direction { self.direction } else if self.direction > 0.0 { self.lower } else { self.upper }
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

    fn channel(self) -> bool {
        matches!(self.projection, Projection::Band(..) | Projection::Width(_))
    }

    fn valid(self) -> bool {
        self.atr_period > 0 && (!self.channel() || self.ema_period > 0)
    }

    fn ema(self) -> SmoothingCodec {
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

    pub fn same_binding(self, other: Self) -> bool {
        self.binding().map(f64::to_bits) == other.binding().map(f64::to_bits)
    }

    pub fn pass<S: StateSink>(self, bars: [&[f64]; 3], bounded: bool, sink: &mut S) -> Vec<f64> {
        if !aligned(bars) { return Vec::new(); }
        let n = bars[2].len();
        let Some(mut values) = sink.output(n, f64::NAN) else { return Vec::new(); };
        let mut next = if S::CAPTURE { sink.next_end(self.seed_rows(), n) } else { usize::MAX };
        let width = self.bound_words();
        let output = values.as_mut_slice();
        self.fold::<true>(bars, bounded, move |i, atr, observer, value| {
            output[i] = value;
            if S::CAPTURE && i + 1 == next {
                let state = VolatilityState { atr, prior: bars[2][i], observer };
                sink.record_sized(i, n, width, |words| {
                    // The fold produced this activity, so the codec owns it.
                    let recorded = self.snapshot_bound(state, words);
                    debug_assert!(recorded.is_ok());
                });
                next = sink.next_end(i + 2, n);
            }
        });
        values
    }

    pub fn capture(self, bars: [&[f64]; 3]) -> Option<VolatilityState> {
        let mut live = None;
        self.fold::<false>(bars, false, |i, atr, observer, _| {
            live = Some(VolatilityState { atr, prior: bars[2][i], observer });
        });
        live
    }

    fn fold<const PROJECT: bool>(
        self, bars @ [high, low, close]: [&[f64]; 3], bounded: bool,
        mut emit: impl FnMut(usize, Atr, Observer, f64),
    ) {
        if !aligned(bars) || !self.valid() || close.len() < self.seed_rows() { return; }
        match self.projection {
            Projection::Atr => {
                self.fold_atr(bars, bounded, |i, atr| {
                    emit(i, atr, Observer::Range, if PROJECT { atr.value() } else { 0.0 });
                });
            }
            Projection::Natr => {
                self.fold_atr(bars, bounded, |i, atr| {
                    emit(i, atr, Observer::Range, if PROJECT { atr.natr(close[i]) } else { 0.0 });
                });
            }
            Projection::Band(mult, upper) => {
                let mult = if upper { mult } else { -mult };
                self.fold_channel(bars, bounded, |i, atr, ema| {
                    emit(i, atr, Observer::Channel(ema), if PROJECT { channel_band(atr, ema, mult) } else { 0.0 });
                });
            }
            Projection::Width(mult) => {
                self.fold_channel(bars, bounded, |i, atr, ema| {
                    emit(i, atr, Observer::Channel(ema), if PROJECT { atr.kcw(ema.scaled(), mult) } else { 0.0 });
                });
            }
            Projection::Trend(mult, direction) => {
                let mut trailing: Option<(TrailingBands, f64)> = None;
                self.fold_atr(bars, bounded, |i, atr| {
                    let mid = midpoint(high[i], low[i]);
                    let bands = match trailing {
                        Some((previous, prior)) => previous.advance(atr, mid, mult, prior, close[i]),
                        None => TrailingBands::new(atr, mid, mult),
                    };
                    trailing = Some((bands, close[i]));
                    emit(i, atr, Observer::Trend(bands), if PROJECT { bands.value(direction) } else { 0.0 });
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
        mut emit: impl FnMut(usize, Atr, SmoothingState),
    ) {
        let codec = self.ema();
        let Some((mut end, mut ema)) = codec.start(close) else { return; };
        self.fold_atr(bars, bounded, |i, atr| {
            if i < end { return; }
            for &price in &close[end + 1..=i] {
                codec.advance(&mut ema, price);
            }
            end = i;
            emit(i, atr, ema);
        });
    }

    /// Project one row, or `None` before any change when another codec owns the activity.
    fn observe(self, state: &mut VolatilityState, atr: Atr, [high, low, close]: [f64; 3]) -> Option<f64> {
        let value = match (self.projection, &mut state.observer) {
            (Projection::Atr, Observer::Range) => atr.value(),
            (Projection::Natr, Observer::Range) => atr.natr(close),
            (Projection::Band(mult, upper), Observer::Channel(ema)) => {
                self.ema().advance(ema, close);
                channel_band(atr, *ema, if upper { mult } else { -mult })
            }
            (Projection::Width(mult), Observer::Channel(ema)) => {
                self.ema().advance(ema, close);
                atr.kcw(ema.scaled(), mult)
            }
            (Projection::Trend(mult, direction), Observer::Trend(bands)) => {
                *bands = bands.advance(atr, midpoint(high, low), mult, state.prior, close);
                bands.value(direction)
            }
            _ => return None,
        };
        state.atr = atr;
        state.prior = close;
        Some(value)
    }

    /// Advance the activity by one bar. Activity captured by a codec of another
    /// kind (range, channel or trailing bands) is rejected before it changes.
    pub fn advance(self, state: &mut VolatilityState, row: [f64; 3]) -> Result<f64> {
        let atr = state.atr.step(Wilder::new(self.atr_period), [row[0], row[1], state.prior]);
        self.observe(state, atr, row).ok_or_else(foreign_activity)
    }

    /// Advance the activity over paired high, low and close rows into an output
    /// of the same length. Unpaired columns, another output length or activity
    /// of another kind are rejected before the activity or any output row changes.
    pub fn advance_block(self, state: &mut VolatilityState, bars: [&[f64]; 3], sink: &mut [f64]) -> Result<()> {
        if !aligned(bars) || sink.len() != bars[2].len() {
            return Err(VolasError::Shape(format!(
                "high, low and close of {:?} rows cannot fill an output of {} rows",
                bars.map(<[f64]>::len), sink.len()
            )));
        }
        let prior = state.prior;
        if self.advance_rows(state, bars, prior, |i, value| sink[i] = value) { Ok(()) } else { Err(foreign_activity()) }
    }

    /// Whether the activity belonged to this codec; it is unchanged when not.
    fn advance_rows(
        self, state: &mut VolatilityState, bars @ [high, low, close]: [&[f64]; 3], prior: f64,
        mut emit: impl FnMut(usize, f64),
    ) -> bool {
        state.atr = match (self.projection, &mut state.observer) {
            (Projection::Atr, Observer::Range) => {
                self.walk_atr(bars, prior, state.atr, |i, atr| emit(i, atr.value()))
            }
            (Projection::Natr, Observer::Range) => {
                self.walk_atr(bars, prior, state.atr, |i, atr| emit(i, atr.natr(close[i])))
            }
            (Projection::Band(mult, upper), Observer::Channel(ema)) => {
                let codec = self.ema();
                let mult = if upper { mult } else { -mult };
                self.walk_atr(bars, prior, state.atr, |i, atr| {
                    codec.advance(ema, close[i]);
                    emit(i, channel_band(atr, *ema, mult));
                })
            }
            (Projection::Width(mult), Observer::Channel(ema)) => {
                let codec = self.ema();
                self.walk_atr(bars, prior, state.atr, |i, atr| {
                    codec.advance(ema, close[i]);
                    emit(i, atr.kcw(ema.scaled(), mult));
                })
            }
            (Projection::Trend(mult, direction), Observer::Trend(bands)) => {
                let mut before = state.prior;
                self.walk_atr(bars, prior, state.atr, |i, atr| {
                    *bands = bands.advance(atr, midpoint(high[i], low[i]), mult, before, close[i]);
                    before = close[i];
                    emit(i, bands.value(direction));
                })
            }
            _ => return false,
        };
        if let Some(&last) = close.last() {
            state.prior = last;
        }
        true
    }

    #[inline]
    fn walk_atr(
        self, bars @ [high, low, _]: [&[f64]; 3], prior: f64, initial: Atr,
        mut emit: impl FnMut(usize, Atr),
    ) -> Atr {
        let (Some(&high_0), Some(&low_0)) = (high.first(), low.first()) else { return initial; };
        let average = Wilder::new(self.atr_period);
        let atr = initial.step(average, [high_0, low_0, prior]);
        emit(0, atr);
        atr_walk::<false>(bars, 1, average, atr, emit)
    }

    pub fn restore_bound(self, words: &[f64]) -> Option<VolatilityState> {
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
    pub fn snapshot_bound(self, state: VolatilityState, words: &mut Vec<f64>) -> Result<()> {
        let mut bound = [0.0; Self::MAX_BOUND_WORDS];
        let bound = &mut bound[..self.bound_words()];
        self.write_bound(state, bound)?;
        words.extend_from_slice(bound);
        Ok(())
    }

    /// Write the bound snapshot into exactly [`Self::bound_words`] words.
    /// Another width or activity of another kind is rejected before any word is written.
    pub fn write_bound(self, state: VolatilityState, words: &mut [f64]) -> Result<()> {
        if words.len() != self.bound_words() {
            return Err(VolasError::Shape(format!(
                "a bound volatility snapshot has {} words, not {}", self.bound_words(), words.len()
            )));
        }
        let (payload, tail) = words.split_at_mut(self.word_len());
        if !self.encode(state, payload) { return Err(foreign_activity()); }
        let binding = if self.needs_prior() {
            tail[0] = state.prior;
            &mut tail[1..]
        } else {
            tail
        };
        binding.copy_from_slice(&self.binding());
        Ok(())
    }

    pub(in crate::raw::indicators) fn decode<const COMPLETE: bool>(self, words: &[f64], prior: f64) -> Option<VolatilityState> {
        if words.len() != self.word_len() { return None; }
        let (atr, observer, prior) = match self.projection {
            Projection::Atr | Projection::Natr => (words, Observer::Range, prior),
            Projection::Band(..) | Projection::Width(_) => {
                let (atr, ema) = if matches!(self.projection, Projection::Band(..)) {
                    let (ema, atr) = words.split_at(SmoothingCodec::WORDS);
                    (atr, ema)
                } else {
                    words.split_at(ATR_WORDS)
                };
                let ema = self.ema().restore::<COMPLETE>(ema)?;
                (atr, Observer::Channel(ema), prior)
            }
            Projection::Trend(..) => {
                let [direction, upper, lower, close, ..] = *words else { return None; };
                if !matches!(direction, -1.0 | 1.0)
                    || (COMPLETE && (upper.is_nan() || lower.is_nan() || !close.is_finite()))
                {
                    return None;
                }
                (&words[4..], Observer::Trend(TrailingBands { direction, upper, lower }), close)
            }
        };
        Some(VolatilityState { atr: Atr::from_state_in::<COMPLETE>(atr)?, prior, observer })
    }

    /// Encode into [`Self::word_len`] words, or write nothing and return `false`
    /// when another codec owns the activity.
    fn encode(self, state: VolatilityState, words: &mut [f64]) -> bool {
        let atr = match (self.projection, state.observer) {
            (Projection::Atr | Projection::Natr, Observer::Range) => words,
            (Projection::Band(..), Observer::Channel(ema)) => {
                let (ema_words, atr) = words.split_at_mut(SmoothingCodec::WORDS);
                ema.write_snapshot(ema_words);
                atr
            }
            (Projection::Width(_), Observer::Channel(ema)) => {
                let (atr, ema_words) = words.split_at_mut(ATR_WORDS);
                ema.write_snapshot(ema_words);
                atr
            }
            (Projection::Trend(..), Observer::Trend(bands)) => {
                words[..4].copy_from_slice(&[bands.direction, bands.upper, bands.lower, state.prior]);
                &mut words[4..]
            }
            _ => return false,
        };
        atr.copy_from_slice(&state.atr.words());
        true
    }

    pub(in crate::raw::indicators) fn raw_state(self, bars: [&[f64]; 3]) -> Option<Vec<f64>> {
        let live = self.capture(bars)?;
        Some(self.raw_snapshot(live))
    }

    /// The unbound words of activity this codec decoded or captured itself.
    fn raw_snapshot(self, state: VolatilityState) -> Vec<f64> {
        let mut words = vec![0.0; self.word_len()];
        let encoded = self.encode(state, &mut words);
        debug_assert!(encoded);
        words
    }

    pub(in crate::raw::indicators) fn raw_resume(
        self, bars: [&[f64]; 3], from: usize, words: &[f64], out: &mut Vec<f64>,
    ) -> Option<Vec<f64>> {
        if !aligned(bars) || !self.valid() || from == 0 || from > bars[2].len() { return None; }
        let prior = bars[2][from - 1];
        let mut live = self.decode::<false>(words, prior)?;
        out.reserve(bars[2].len() - from);
        self.advance_rows(&mut live, bars.map(|values| &values[from..]), prior, |_, value| out.push(value))
            .then(|| self.raw_snapshot(live))
    }

    pub(in crate::raw::indicators) fn raw_step(
        self, [high, low, close]: [&[f64]; 3], row: usize, words: &[f64], next: &mut [f64],
    ) -> Option<f64> {
        if !self.valid() || row == 0 || row >= close.len() || !aligned([high, low, close])
            || next.len() != self.word_len()
        {
            return None;
        }
        let prior = close[row - 1];
        let mut live = self.decode::<false>(words, prior)?;
        let atr = live.atr.step(Wilder::new(self.atr_period), [high[row], low[row], prior]);
        let value = self.observe(&mut live, atr, [high[row], low[row], close[row]])?;
        self.encode(live, next).then_some(value)
    }
}

#[inline]
fn channel_band(atr: Atr, ema: SmoothingState, multiplier: f64) -> f64 {
    if ema.scaled().scale().is_plain() {
        band_value(atr, ema.value(), multiplier)
    } else {
        channel_band_scaled(atr, ema, multiplier)
    }
}

#[cold]
#[inline(never)]
fn channel_band_scaled(atr: Atr, ema: SmoothingState, multiplier: f64) -> f64 {
    let [mid] = ema.scaled().wide_values();
    (mid + atr.wide() * volas_numeric::wide::Wide::of(multiplier)).value()
}

#[cold]
fn foreign_activity() -> VolasError {
    VolasError::Value("the volatility activity was captured by a codec of another kind".into())
}

fn aligned([high, low, close]: [&[f64]; 3]) -> bool {
    high.len() == close.len() && low.len() == close.len()
}
