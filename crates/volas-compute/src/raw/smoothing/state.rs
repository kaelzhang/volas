//! State codec and recurrence for an SMA-seeded EMA or Wilder average.

use volas_numeric::ieee::near_decay;
use volas_numeric::scale::{ScalePower, ScaledState};
use volas_numeric::wide::Wide;

use volas_core::{Result, VolasError};

use crate::pass::StateSink;
use crate::raw::kernels::sma_seed;

use super::{ema_blend_plain, ema_identity, ema_k, Wilder};

/// Output-only EMA. If every carried value stays in the normal working
/// range, a nonzero difference has at most 54 fewer exponent bits than
/// the carried value and the weight costs at most another 63. The plain
/// transition then cannot lose information to intermediate underflow.
#[inline]
pub(crate) fn ema_values<S: StateSink>(data: &[f64], period: usize, states: &mut S) -> Vec<f64> {
    if period <= 1 {
        return ema_short(data, period, states);
    }
    let Some(mut out) = states.output(data.len(), f64::NAN) else { return Vec::new(); };
    let Some((row, seed)) = sma_seed(data, period) else {
        return out;
    };
    let mut previous = seed;
    let mut smallest = seed.abs();
    let factor = ema_k(period);
    *out.get_mut(row).expect("EMA seed row belongs to the output") = seed;
    for i in row + 1..data.len() {
        previous = ema_blend_plain(previous, data[i], factor);
        let magnitude = previous.abs();
        if magnitude < smallest {
            smallest = magnitude;
        }
        out[i] = previous;
    }
    // In a non-unit EMA, a non-finite intermediate poisons the last
    // value. A zero also needs review, as it can hide a live subnormal.
    if previous.abs().to_bits() >= f64::INFINITY.to_bits() || !ScalePower::ordinary_input(smallest) {
        repair_ema(data, period, row, &mut out);
    }
    out
}

#[inline]
fn ema_block(mut previous: f64, factor: f64, data: &[f64], output: &mut [f64]) -> Option<f64> {
    let mut smallest = previous.abs();
    for (&price, result) in data.iter().zip(output) {
        previous = ema_blend_plain(previous, price, factor);
        smallest = smallest.min(previous.abs());
        *result = previous;
    }
    // A non-finite intermediate poisons the final value. A zero may conceal
    // an underflowed activity, so it also requires the scale-aware walk.
    (previous.is_finite() && ScalePower::ordinary_input(smallest)).then_some(previous)
}

#[inline(never)]
fn ema_short<S: StateSink>(data: &[f64], period: usize, states: &mut S) -> Vec<f64> {
    let Some(mut out) = states.output(data.len(), f64::NAN) else { return Vec::new(); };
    if period == 1 {
        for (slot, &price) in out.iter_mut().zip(data) {
            *slot = ema_identity(price);
        }
    }
    out
}

#[cold]
#[inline(never)]
fn repair_ema(data: &[f64], period: usize, row: usize, out: &mut [f64]) {
    let mut live = seeded_state(data, period, row, out[row]);
    out[row] = live.value();
    SmoothingCodec::ema(period).advance_checked_block(&mut live, &data[row + 1..], &mut out[row + 1..]);
}

/// Configuration for a scalar recursive average and its checkpoint codec.
#[derive(Clone, Copy)]
pub struct SmoothingCodec {
    period: usize,
    rule: Rule,
    tag: u8,
}

#[derive(Clone, Copy)]
enum Rule {
    Ema(f64),
    Wilder(Wilder),
}

/// Live and encoded storage needed for one recursive average.
pub struct SmoothingLayout {
    pub snapshot_words: usize,
    pub live_bytes: usize,
    pub undo_bytes: usize,
    pub seed_rows: usize,
}

/// Active recurrence. Projection to a result row never changes this state.
#[derive(Clone, Copy)]
pub(crate) struct Smoothed(ScaledState<1>);

/// An active recurrence bound to the rule and period that captured or restored
/// it. A codec of another rule or period rejects it at every entry, and no
/// codec with an invalid period captures or restores one.
#[derive(Clone, Copy)]
pub struct SmoothingState {
    codec: SmoothingCodec,
    pub(crate) live: Smoothed,
}

impl SmoothingState {
    #[inline(always)]
    pub fn value(self) -> f64 {
        self.live.value()
    }

    /// Append the activity's unbound words.
    pub fn snapshot_into(self, words: &mut Vec<f64>) {
        self.live.snapshot_into(words);
    }
}

impl SmoothingCodec {
    pub fn ema(period: usize) -> Self {
        Self {
            period,
            rule: Rule::Ema(ema_k(period)),
            tag: 1,
        }
    }

    pub fn wilder(period: usize) -> Self {
        Self {
            period,
            rule: Rule::Wilder(Wilder::new(period)),
            tag: 2,
        }
    }

    pub fn keltner_middle(period: usize) -> Self {
        Self {
            tag: 3,
            ..Self::ema(period)
        }
    }

    pub const WORDS: usize = ScaledState::<1>::WORDS;
    pub const BOUND_WORDS: usize = Self::WORDS + 2;

    /// Whether two sessions use the same bound rule and period.
    pub fn same_binding(self, other: Self) -> bool {
        self.tag == other.tag && self.period == other.period
    }

    pub fn layout(self) -> SmoothingLayout {
        SmoothingLayout {
            snapshot_words: Self::BOUND_WORDS,
            live_bytes: std::mem::size_of::<SmoothingState>(),
            undo_bytes: std::mem::size_of::<SmoothingState>(),
            seed_rows: self.period,
        }
    }

    pub(crate) fn restore<const COMPLETE: bool>(self, words: &[f64]) -> Option<Smoothed> {
        Smoothed::decode::<COMPLETE>(words).filter(|_| self.period != 0)
    }

    /// Restore the state of the same bound operation. The activity is validated
    /// before the configuration can advance it.
    pub fn restore_bound(self, snapshot: &[f64]) -> Option<SmoothingState> {
        let (activity, binding) = snapshot.split_at_checked(Self::WORDS)?;
        (binding == self.binding())
            .then(|| self.restore::<true>(activity))
            .flatten()
            .map(|live| SmoothingState { codec: self, live })
    }

    /// Append the bound snapshot. Activity of another rule or period is
    /// rejected before any word is appended.
    pub fn snapshot_bound(self, state: SmoothingState, words: &mut Vec<f64>) -> Result<()> {
        self.admit(&state)?;
        self.append_bound(state.live, words);
        Ok(())
    }

    fn append_bound(self, live: Smoothed, words: &mut Vec<f64>) {
        live.snapshot_into(words);
        words.extend(self.binding());
    }

    /// Write the bound snapshot into exactly [`Self::BOUND_WORDS`] words.
    /// Another width or activity of another rule or period is rejected before
    /// any word is written.
    pub fn write_bound(self, state: SmoothingState, words: &mut [f64]) -> Result<()> {
        if words.len() != Self::BOUND_WORDS {
            return Err(VolasError::Shape(format!(
                "a bound smoothing snapshot has {} words, not {}", Self::BOUND_WORDS, words.len()
            )));
        }
        self.admit(&state)?;
        let (activity, binding) = words.split_at_mut(Self::WORDS);
        state.live.write_snapshot(activity);
        binding.copy_from_slice(&self.binding());
        Ok(())
    }

    /// Activity this codec's rule and period captured, or a typed rejection.
    #[inline(always)]
    fn admit(self, state: &SmoothingState) -> Result<()> {
        if state.codec.same_binding(self) { Ok(()) } else { Err(foreign_activity()) }
    }

    fn binding(self) -> [f64; 2] {
        [f64::from(self.tag), self.period as f64]
    }

    /// Seed from the first `period` present values, in their input order.
    pub(crate) fn start(self, data: &[f64]) -> Option<(usize, Smoothed)> {
        let (row, mean) = sma_seed(data, self.period)?;
        let value = if self.period == 1 {
            self.identity(data[row])
        } else {
            mean
        };
        let state = seeded_state(data, self.period, row, value);
        Some((row, state))
    }

    /// Capture after advancing over the input. No output column is needed.
    pub fn capture(self, data: &[f64]) -> Option<SmoothingState> {
        let (row, mut live) = self.start(data)?;
        for &price in &data[row + 1..] {
            self.step(&mut live, price);
        }
        Some(SmoothingState { codec: self, live })
    }

    /// Advance the activity and project the current row. Activity of another
    /// rule or period is rejected before it changes.
    #[inline]
    pub fn advance(self, state: &mut SmoothingState, price: f64) -> Result<f64> {
        self.admit(state)?;
        Ok(self.step(&mut state.live, price))
    }

    /// Advance the live recurrence and project the current row.
    #[inline]
    pub(crate) fn step(self, state: &mut Smoothed, price: f64) -> f64 {
        let [prev] = state.0.words();
        if self.period == 1 {
            *state = Smoothed::plain(self.identity(price));
        } else if state.0.scale().is_plain() && !near_decay(prev) && !near_decay(price) {
            let next = self.plain_step(prev, price);
            if next.is_finite() && !near_decay(next) {
                *state = Smoothed::plain(next);
            } else {
                *state = self.advance_wide(*state, price);
            }
        } else {
            *state = self.advance_wide(*state, price);
        }
        state.value()
    }

    #[inline(always)]
    fn plain_step(self, prev: f64, price: f64) -> f64 {
        match self.rule {
            Rule::Ema(factor) => ema_blend_plain(prev, price, factor),
            Rule::Wilder(average) => average.plain(prev, price),
        }
    }

    #[inline(always)]
    fn identity(self, price: f64) -> f64 {
        match self.rule {
            Rule::Ema(_) => ema_identity(price),
            Rule::Wilder(_) => price,
        }
    }

    #[cold]
    #[inline(never)]
    fn advance_wide(self, state: Smoothed, price: f64) -> Smoothed {
        self.wide_step(state, Wide::of(price))
    }

    /// Advance with a derived input whose exponent cannot be projected to f64.
    #[cold]
    #[inline(never)]
    pub(crate) fn advance_extended(self, state: &mut Smoothed, price: Wide) -> f64 {
        *state = if self.period == 1 {
            Smoothed::from_wide(price)
        } else {
            self.wide_step(*state, price)
        };
        state.value()
    }

    fn wide_step(self, state: Smoothed, price: Wide) -> Smoothed {
        let [prev] = state.0.wide_values();
        let next = match self.rule {
            Rule::Ema(k) => (price - prev) * k + prev,
            Rule::Wilder(average) => average.step_wide(prev, price),
        };
        Smoothed::from_wide(next)
    }

    /// Compute values and explicitly requested snapshots in the same pass.
    pub fn pass<S: StateSink>(self, data: &[f64], states: &mut S) -> Vec<f64> {
        self.run::<false, S>(data, states)
    }

    /// Compute values and capture snapshots tied to this bound directive.
    pub fn bound_pass<S: StateSink>(self, data: &[f64], states: &mut S) -> Vec<f64> {
        self.run::<true, S>(data, states)
    }

    fn run<const BOUND: bool, S: StateSink>(self, data: &[f64], states: &mut S) -> Vec<f64> {
        let Some(mut output) = states.output(data.len(), f64::NAN) else {
            return Vec::new();
        };
        if self.period == 1 {
            return self.identity_pass::<BOUND, S>(data, output, states);
        }
        let Some((seed, mut live)) = self.start(data) else {
            return output;
        };
        output[seed] = live.value();
        if S::CAPTURE && states.next_end(seed + 1, data.len()) == seed + 1 {
            self.record::<BOUND, S>(states, seed, data.len(), live);
        }
        let mut from = seed + 1;
        while from < data.len() {
            let end = states.next_end(from + 1, data.len());
            self.advance_rows(&mut live, &data[from..end], &mut output[from..end]);
            if S::CAPTURE {
                self.record::<BOUND, S>(states, end - 1, data.len(), live);
            }
            from = end;
        }
        output
    }

    fn record<const BOUND: bool, S: StateSink>(
        self,
        states: &mut S,
        row: usize,
        len: usize,
        live: Smoothed,
    ) {
        let width = if BOUND {
            Self::BOUND_WORDS
        } else {
            Self::WORDS
        };
        states.record_sized(row, len, width, |words| {
            if BOUND {
                self.append_bound(live, words);
            } else {
                live.snapshot_into(words);
            }
        });
    }

    fn identity_pass<const BOUND: bool, S: StateSink>(
        self,
        data: &[f64],
        mut output: Vec<f64>,
        states: &mut S,
    ) -> Vec<f64> {
        for (price, result) in data.iter().copied().zip(&mut output) {
            *result = self.identity(price);
        }
        if S::CAPTURE {
            if let Some(mut from) = data.iter().position(|x| !x.is_nan()) {
                while from < data.len() {
                    let end = states.next_end(from + 1, data.len());
                    self.record::<BOUND, S>(
                        states,
                        end - 1,
                        data.len(),
                        Smoothed::plain(output[end - 1]),
                    );
                    from = end;
                }
            }
        }
        output
    }

    /// Advance consecutive rows with one activity and one caller-owned output span.
    /// An output of another length than `data` or activity of another rule or
    /// period is rejected before the activity or any output row changes.
    pub fn advance_block(self, state: &mut SmoothingState, data: &[f64], output: &mut [f64]) -> Result<()> {
        if data.len() != output.len() {
            return Err(VolasError::Shape(format!(
                "{} smoothing rows cannot fill an output of {} rows", data.len(), output.len()
            )));
        }
        self.admit(state)?;
        self.advance_rows(&mut state.live, data, output);
        Ok(())
    }

    /// [`Self::advance_block`] over an output its caller has paired with `data`.
    pub(crate) fn advance_rows(self, live: &mut Smoothed, data: &[f64], output: &mut [f64]) {
        let [previous] = live.0.words();
        let next = if self.period > 1 && live.0.scale().is_plain() {
            match self.rule {
                Rule::Ema(factor) => ema_block(previous, factor, data, output),
                Rule::Wilder(average) if super::weighted_prices_in_range(
                    std::iter::once(previous).chain(data.iter().copied()),
                ) => {
                    let mut prev = previous;
                    for (&price, result) in data.iter().zip(output.iter_mut()) {
                        prev = average.plain(prev, price);
                        *result = prev;
                    }
                    Some(prev)
                }
                Rule::Wilder(_) => None,
            }
        } else {
            None
        };
        if let Some(next) = next {
            *live = Smoothed::plain(next);
        } else {
            self.advance_checked_block(live, data, output);
        }
    }

    #[cold]
    #[inline(never)]
    fn advance_checked_block(self, live: &mut Smoothed, data: &[f64], output: &mut [f64]) {
        for (&price, result) in data.iter().zip(output) {
            *result = self.step(live, price);
        }
    }
}

#[cold]
fn foreign_activity() -> VolasError {
    VolasError::Value("the smoothing activity was captured by a codec of another rule or period".into())
}

fn seeded_state(data: &[f64], period: usize, row: usize, value: f64) -> Smoothed {
    if period > 1 && (value == 0.0 || near_decay(value)) {
        seed_near_zero(&data[..=row], period, value)
    } else {
        Smoothed::plain(value)
    }
}

impl Smoothed {
    #[inline(always)]
    pub(crate) fn plain(value: f64) -> Self {
        Self(ScaledState::plain([value]))
    }

    pub(crate) fn from_wide(value: Wide) -> Self {
        let (_, exponent) = value.parts();
        // Keep enough headroom for the next operation. Whole blocks bound the
        // exponent spent per row, including when a finite input is subnormal.
        let block = i64::from(ScalePower::BLOCK);
        if exponent < -900 {
            let units = (-(exponent + 900))
                .div_euclid(block)
                .saturating_add(1)
                .saturating_mul(block)
                .min(ScalePower::MAX_EXPONENT);
            let scale = ScalePower::from_exponent(units);
            return Self(ScaledState::scaled(
                [value.scale_pow2(units).value()],
                scale,
            ));
        }
        if exponent > 1023 {
            let block = -i64::from(ScalePower::LOWER_BITS);
            let scale = -(exponent - 960).div_euclid(block) * block;
            return Self(ScaledState::scaled(
                [value.scale_pow2(scale).value()],
                ScalePower::from_exponent(scale),
            ));
        }
        Self::plain(value.value())
    }

    fn decode<const COMPLETE: bool>(words: &[f64]) -> Option<Self> {
        Self::decode_in::<COMPLETE, false>(words)
    }

    pub(crate) fn decode_in<const COMPLETE: bool, const EXTENDED: bool>(
        words: &[f64],
    ) -> Option<Self> {
        let scaled = ScaledState::<1>::decode(words)?;
        let scale = scaled.scale();
        let [value] = scaled.words();
        let valid = if scale.is_plain() {
            !COMPLETE || value.is_finite()
        } else {
            let extended = EXTENDED
                && (-1088..-64).contains(&scale.exponent())
                && scale.exponent() % i64::from(ScalePower::LOWER_BITS) == 0
                && (960..=1023).contains(&volas_numeric::ieee::unbiased_exponent(value)?);
            let raised = scale.is_decay()
                && (!EXTENDED || (-899..=-388).contains(&volas_numeric::ieee::unbiased_exponent(value)?));
            (raised || scale == ScalePower::LOWERED || extended)
                && value.is_finite() && value != 0.0
        };
        valid.then_some(Self(scaled))
    }

    #[inline(always)]
    pub(crate) fn value(self) -> f64 {
        let [value] = self.0.words();
        self.0.scale().unscale(value)
    }

    pub(crate) fn snapshot_into(self, words: &mut Vec<f64>) {
        self.0.state(words);
    }

    pub(crate) fn write_snapshot(self, words: &mut [f64]) -> bool {
        self.0.encode_into(words)
    }

    pub(crate) fn shifted(self, shift: i64) -> Self {
        let [value] = self.0.wide_values();
        Self::from_wide(value.scale_pow2(shift))
    }

    pub(crate) fn scaled(self) -> ScaledState<1> {
        self.0
    }
}

#[cold]
#[inline(never)]
fn seed_near_zero(prices: &[f64], period: usize, plain: f64) -> Smoothed {
    let sum = prices
        .iter()
        .copied()
        .filter(|x| !x.is_nan())
        .fold(Wide::of(0.0), |sum, price| sum + Wide::of(price));
    let mean = sum / period as f64;
    if mean.is_zero() {
        Smoothed::plain(plain)
    } else {
        Smoothed::from_wide(mean)
    }
}
