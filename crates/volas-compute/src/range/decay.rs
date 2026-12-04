//! Binary units for recursive values that are only observed through a ratio.
//!
//! A group changes units before an EMA or Wilder step can round a decaying
//! value to a subnormal. Independently decaying groups keep independent units,
//! and their consumer combines them before rounding to float64.

use super::{Scaled, LOWER};
use volas_numeric::ieee::shift;
use volas_numeric::wide::Wide;

const EDGE: f64 = f64::from_bits((1023 - 900) << 52);
const BLOCK: i32 = 512;
const HEADROOM: f64 = f64::from_bits((1023 + 900) << 52);
const GROUP_LIMIT: f64 = f64::from_bits((1023 + 900 - BLOCK as u64) << 52);

#[inline(always)]
pub(crate) fn near_decay(value: f64) -> bool {
    let magnitude = value.abs().to_bits();
    magnitude.wrapping_sub(1) < EDGE.to_bits() - 1
}

/// A non-negative float magnitude (`|x|`), constructed only from absolute
/// values so scale selection cannot confuse a negative state with a smaller
/// non-negative magnitude.
#[derive(Clone, Copy)]
pub(crate) struct Magnitude(f64);

impl Magnitude {
    pub(crate) const ZERO: Self = Self(0.0);

    #[inline(always)]
    pub(crate) fn of(value: f64) -> Self {
        Self(value.abs())
    }

    #[inline]
    pub(crate) fn peak(values: &[f64]) -> Self {
        Self(values.iter().fold(0.0_f64, |peak, value| peak.max(value.abs())))
    }

    #[inline(always)]
    pub(crate) fn max(self, other: Self) -> Self {
        Self(self.0.max(other.0))
    }

    #[inline(always)]
    pub(crate) fn is_ordinary(self) -> bool {
        self.0 >= EDGE
    }
}

/// A positive exponent means the stored word is larger than the physical
/// value by that power of two. Zero is ordinary price units.
///
/// Scales legitimately exceed the single-`f64` exponent range (~2099 bits) on
/// long flat/zero runs because self-ratios (TRIX, TSI, SMI, Mass Index) and
/// paired-scale ratios (KCW, PPO) cancel their common decay to stay finite.
/// Admission and growth therefore share the `i32` block ceiling (`0..=i32::MAX`
/// multiples of `BLOCK`); `volas_numeric::ieee::shift` owns the O(1) saturation
/// bound when projecting back to `f64`, and `Wide` carries an `i64` exponent.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DecayScale(i32);

impl DecayScale {
    pub(crate) const PLAIN: Self = Self(0);

    /// A nonnegative EMA with non-unit weight is at least one quarter of
    /// its previous value at each step. This reserves two bits per row,
    /// before the next check, for a plain loop over a whole span.
    pub(crate) const SPAN: usize = 64;

    #[inline]
    pub(crate) fn within_span(value: f64) -> bool {
        value.is_finite()
            && value >= f64::from_bits((1023 - 900 + 2 * Self::SPAN as u64) << 52)
    }


    #[inline]
    pub(crate) fn decode(word: f64) -> Option<Self> {
        let power = word as i32;
        (word == f64::from(power) && power >= 0 && power % BLOCK == 0).then_some(Self(power))
    }

    pub(crate) fn word(self) -> f64 {
        f64::from(self.0)
    }

    /// Called before the step with the peak of the live recurrence in its
    /// current units and the next homogeneous input in price units.
    #[inline(always)]
    pub(crate) fn ordinary_input(input: f64) -> bool {
        Magnitude::of(input).is_ordinary()
    }

    #[inline]
    pub(crate) fn for_step(self, carried: Magnitude, input: Magnitude) -> Self {
        self.for_group(carried, false, input)
    }

    /// A signed stage may cancel a slow mode and decay faster than its peers.
    /// Lift it with its group whenever the larger stages have enough headroom.
    #[inline]
    pub(crate) fn for_group(self, carried: Magnitude, small_stage: bool, input: Magnitude) -> Self {
        if input.is_ordinary() {
            return Self::PLAIN;
        }
        let input_at_scale = self.input(input.0);
        if input_at_scale >= HEADROOM {
            return Self(BLOCK);
        }
        let admitted = carried.0.max(input_at_scale);
        if (near_decay(admitted) || small_stage && admitted < GROUP_LIMIT) && self.0 <= i32::MAX - BLOCK {
            Self(self.0 + BLOCK)
        } else {
            self
        }
    }

    /// Scale decision for a multi-channel group sharing one binary unit: even
    /// when the peak channel is ordinary, a smaller nonzero channel below the
    /// decay edge lifts the group whenever the peak has headroom.
    #[inline]
    pub(crate) fn for_channels(self, carried: Magnitude, small_stage: bool, values: &[f64]) -> Self {
        let input = Magnitude::peak(values);
        let small_raw = values.iter().copied().any(near_decay);
        if input.is_ordinary() && !small_raw {
            return Self::PLAIN;
        }
        let input_at_scale = self.input(input.0);
        if input_at_scale >= HEADROOM {
            return if input.0 < GROUP_LIMIT { Self(BLOCK) } else { Self::PLAIN };
        }
        let small_input = values.iter().any(|&v| near_decay(self.input(v)));
        let admitted = carried.0.max(input_at_scale);
        if (near_decay(admitted) || (small_stage || small_input) && admitted < GROUP_LIMIT)
            && self.0 <= i32::MAX - BLOCK
        {
            Self(self.0 + BLOCK)
        } else {
            self
        }
    }

    #[inline]
    pub(crate) fn input(self, value: f64) -> f64 {
        self.convert(value, Self::PLAIN)
    }

    #[inline]
    pub(crate) fn convert(self, value: f64, from: Self) -> f64 {
        if self == from || value == 0.0 || !value.is_finite() {
            value
        } else {
            #[cfg(test)]
            tests::count_work(1);
            shift(value, self.0 - from.0)
        }
    }

    /// Convert a value stored at `2^shift_bits` physical units into this decay scale.
    #[inline]
    pub(crate) fn convert_shifted(self, value: f64, shift_bits: i32) -> f64 {
        let delta = self.0 + shift_bits;
        if delta == 0 || value == 0.0 || !value.is_finite() {
            value
        } else {
            #[cfg(test)]
            tests::count_work(1);
            shift(value, delta)
        }
    }

    pub(crate) fn wide(self, value: f64) -> Wide {
        Wide::new(value, -i64::from(self.0))
    }
}

/// A homogeneous cascade with the existing upper-range recovery and a joint
/// lower-range scale. Its final word encodes either ordinary units, the
/// upper-range marker, or the positive power used by `DecayScale`.
pub(crate) struct RatioState<const N: usize> {
    stages: Scaled<N>,
    scale: DecayScale,
}

impl<const N: usize> RatioState<N> {
    pub(crate) const WORDS: usize = N + 1;

    pub(crate) fn plain(words: [f64; N]) -> Self {
        Self::scaled(words, DecayScale::PLAIN)
    }

    pub(crate) fn scaled(words: [f64; N], scale: DecayScale) -> Self {
        Self { stages: Scaled::plain(words), scale }
    }

    pub(crate) fn lowered(words: [f64; N]) -> Self {
        Self { stages: Scaled::lowered(words), scale: DecayScale::PLAIN }
    }

    pub(crate) fn from_state_in<const COMPLETE: bool>(state: &[f64]) -> Option<Self> {
        let words = *state.first_chunk::<N>()?;
        if COMPLETE && words.iter().any(|w| !w.is_finite()) {
            return None;
        }
        let scale = *state.get(N)?;
        if scale == 1.0 {
            Some(Self::lowered(words))
        } else {
            Some(Self::scaled(words, DecayScale::decode(scale)?))
        }
    }

    pub(crate) fn words(&self) -> [f64; N] {
        self.stages.words
    }

    pub(crate) fn write_state(&self, rest: &[f64], next: &mut [f64]) {
        self.stages.write_state(rest, next);
        if self.scale != DecayScale::PLAIN {
            next[N] = self.scale.word();
        }
    }

    pub(crate) fn state_with(&self, rest: &[f64]) -> Vec<f64> {
        let mut state = vec![0.0; Self::WORDS + rest.len()];
        self.write_state(rest, &mut state);
        state
    }

    #[inline]
    pub(crate) fn advance(
        &mut self,
        input: f64,
        lowered_input: impl Fn() -> f64,
        step: impl Fn([f64; N], f64) -> [f64; N],
    ) {
        if !self.stages.lowered {
            let input_mag = Magnitude::of(input);
            let next = if input_mag.is_ordinary() {
                DecayScale::PLAIN
            } else {
                let stages = &self.stages.words;
                self.scale.for_group(Magnitude::peak(stages), stages.iter().copied().any(near_decay), input_mag)
            };
            if next != self.scale {
                self.stages.words = self.stages.words.map(|word| next.convert(word, self.scale));
                self.scale = next;
            }
        }
        if self.scale == DecayScale::PLAIN {
            self.stages.advance(|words, units| step(words, if units == LOWER { lowered_input() } else { input }));
        } else {
            self.stages.words = step(self.stages.words, self.scale.input(input));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{DecayScale, Magnitude};

    #[test]
    fn a_new_tiny_input_can_outgrow_the_current_scalar_scale() {
        let scale = DecayScale::decode(2048.0).unwrap();
        let price = 2.0_f64.powi(-1000);
        assert_eq!(scale.input(price), f64::INFINITY);
        let reset = scale.for_step(Magnitude::ZERO, Magnitude::of(price));
        assert_eq!(reset.word(), 512.0);
        assert_eq!(reset.input(price), 2.0_f64.powi(-488));
    }
    use crate::raw::indicators::{
        RecursivePpo, kcw, kcw_final_state, kcw_resume, natr, natr_final_state, natr_resume,
        trix_final_state, trix_resume,
    };

    thread_local! {
        static WORK: std::cell::Cell<Option<(usize, usize)>> = const { std::cell::Cell::new(None) };
    }

    pub(super) fn count_work(ops: usize) {
        WORK.with(|work| {
            if let Some((used, limit)) = work.get() {
                let used = used + ops;
                assert!(used <= limit, "{used} decay conversions exceed limit {limit}");
                work.set(Some((used, limit)));
            }
        });
    }

    fn run_counted<T>(limit: usize, f: impl FnOnce() -> T) -> (T, usize) {
        WORK.set(Some((0, limit)));
        let out = f();
        let (used, _) = WORK.replace(None).unwrap();
        (out, used)
    }

    #[test]
    fn convert_saturates_f64_max_to_signed_zero_past_2098_bits() {
        let scale = DecayScale::decode(2560.0).unwrap();
        assert_eq!(DecayScale::PLAIN.convert(f64::MAX, scale).to_bits(), 0.0_f64.to_bits());
        assert_eq!(DecayScale::PLAIN.convert(-f64::MAX, scale).to_bits(), (-0.0_f64).to_bits());
    }

    #[test]
    fn wide_at_max_decay_scale_keeps_relative_ratios_exact() {
        let max = DecayScale::decode(2_147_483_136.0).unwrap();
        assert_eq!(
            (max.wide(2.0_f64.powi(-800)) / max.wide(2.0_f64.powi(-600))).value(),
            2.0_f64.powi(-200),
        );
        assert!(max.for_group(Magnitude::of(2.0_f64.powi(-950)), false, Magnitude::ZERO) == max);
    }

    #[test]
    fn negative_carried_magnitude_prevents_spurious_scale_lift() {
        let scale = DecayScale::PLAIN.for_step(Magnitude::of(-2.0_f64.powi(600)), Magnitude::of(2.0_f64.powi(-1000)));
        assert!(scale == DecayScale::PLAIN);
    }

    #[test]
    fn channel_scale_lifts_tiny_residual_when_peak_has_headroom_and_drops_when_not() {
        let q = f64::from_bits(1);
        let lifted = DecayScale::PLAIN.for_channels(Magnitude::ZERO, false, &[-q, 2.0_f64.powi(-800)]);
        assert!(lifted == DecayScale::decode(512.0).unwrap());
        let high = DecayScale::decode(2048.0).unwrap();
        assert!(high.for_channels(Magnitude::ZERO, false, &[-q, 2.0_f64.powi(-800)]) == lifted);
        assert!(lifted.for_channels(Magnitude::ZERO, false, &[-q, 2.0_f64.powi(500)]) == DecayScale::PLAIN);
        assert!(lifted.for_channels(Magnitude::ZERO, false, &[1.0, 2.0]) == DecayScale::PLAIN);
    }

    #[test]
    fn flat_run_natr_and_kcw_conversion_work_scales_linearly() {
        let bars = |flat_rows: usize| {
            let mut h = vec![101.0, 103.0, 100.0, 102.0];
            let mut l = vec![99.0, 101.0, 98.0, 100.0];
            let mut c = vec![100.0, 102.0, 99.0, 101.0];
            h.resize(4 + flat_rows, 100.0);
            l.resize(4 + flat_rows, 100.0);
            c.resize(4 + flat_rows, 100.0);
            (h, l, c)
        };
        let (sh, sl, sc) = bars(4_000);
        let (lh, ll, lc) = bars(16_000);

        let (small_natr, small_n_ops) = run_counted(sh.len() * 4, || natr(&sh, &sl, &sc, 2));
        let (large_natr, large_n_ops) = run_counted(lh.len() * 4, || natr(&lh, &ll, &lc, 2));
        assert_eq!(small_natr.last(), Some(&0.0));
        assert_eq!(large_natr.last(), Some(&0.0));
        assert!(small_n_ops > 0 && large_n_ops <= small_n_ops * 5);

        let (small_kcw, small_k_ops) = run_counted(sh.len() * 6, || kcw(&sc, &sh, &sl, 2, 2, 1.0));
        let (large_kcw, large_k_ops) = run_counted(lh.len() * 6, || kcw(&lc, &lh, &ll, 2, 2, 1.0));
        assert_eq!(small_kcw.last(), Some(&0.0));
        assert_eq!(large_kcw.last(), Some(&0.0));
        assert!(small_k_ops > 0 && large_k_ops <= small_k_ops * 5);
    }

    #[test]
    fn maximum_scale_recursive_ratios_append_in_bounded_work() {
        const MAX_SCALE: f64 = 2_147_483_136.0;
        const ROWS: usize = 1000;
        let seed_c = [100.0, 102.0, 99.0, 101.0, 103.0, 100.0, 102.0, 101.0];
        let seed_h: Vec<_> = seed_c.iter().map(|x| x + 1.0).collect();
        let seed_l: Vec<_> = seed_c.iter().map(|x| x - 1.0).collect();
        let n = seed_c.len();

        let mut flat_h = seed_h.clone();
        let mut flat_l = seed_l.clone();
        let mut flat_c = seed_c.to_vec();
        flat_h.resize(n + ROWS, seed_c[n - 1]);
        flat_l.resize(n + ROWS, seed_c[n - 1]);
        flat_c.resize(n + ROWS, seed_c[n - 1]);

        let mut natr_state = natr_final_state(&seed_h, &seed_l, &seed_c, 2).unwrap();
        natr_state[1] = MAX_SCALE;
        let mut out = Vec::new();
        let (next, ops) = run_counted(ROWS * 4, || natr_resume(&flat_h, &flat_l, &flat_c, 2, n, &natr_state, &mut out));
        assert!(next.is_some());
        assert!(out.len() == ROWS && out.iter().all(|&v| v == 0.0) && ops <= ROWS * 2);

        let mut kcw_state = kcw_final_state(&seed_c, &seed_h, &seed_l, 3, 2).unwrap();
        kcw_state[1] = MAX_SCALE;
        out.clear();
        let (next, ops) = run_counted(ROWS * 6, || kcw_resume(&flat_c, &flat_h, &flat_l, 3, 2, 1.0, n, &kcw_state, &mut out));
        assert!(next.is_some());
        assert!(out.len() == ROWS && out.iter().all(|&v| v == 0.0) && ops <= ROWS * 2);

        let ppo = RecursivePpo::new(3, 4, 1).unwrap();
        let mut ppo_state = ppo.state(&seed_c, 0).unwrap();
        *ppo_state.last_mut().unwrap() = MAX_SCALE;
        let mut ppo_next = vec![0.0; ppo_state.len()];
        let (values, ops) = run_counted(ROWS * 12, || {
            let mut prev = ppo_state;
            let mut vals = Vec::with_capacity(ROWS);
            for row in n..n + ROWS {
                vals.push(ppo.step(0.0, row, &prev, &mut ppo_next).unwrap());
                std::mem::swap(&mut prev, &mut ppo_next);
            }
            vals
        });
        assert!(values.iter().all(|&v| v == f64::INFINITY) && ops > 0);

        let mut trix_state: [f64; 4] = trix_final_state(&seed_c, 3).unwrap().try_into().unwrap();
        trix_state[3] = MAX_SCALE;
        let mut trix_close = seed_c.to_vec();
        trix_close.push(101.0);
        out.clear();
        let (next, ops) = run_counted(8, || trix_resume(&trix_close, 3, n, &trix_state, &mut out));
        assert!(next.is_some() && out == [f64::INFINITY] && ops == 3);
    }

    #[test]
    fn adaptive_ppo_scale_shifts_stay_bounded_in_work() {
        let mut kama_data = vec![1.0, 2.0, 2.0];
        kama_data.resize(1500, 0.0);
        let kama_ppo = RecursivePpo::new(2, 3, 6).unwrap();
        let (kama_vals, kama_ops) = run_counted(200, || kama_ppo.pass(&kama_data, 0, false, &mut ()));
        assert!((*kama_vals.last().unwrap() - -40.24044773025634).abs() < 1e-11 && kama_ops > 0);

        // Wide seed window where endpoint / 1-bar differences overflow on the seed bar.
        let wide_kama = RecursivePpo::new(1, 2, 6).unwrap();
        assert!(wide_kama.state(&[-1e308, 1e308, 0.0], 0).is_some());

        let mut mama_data = vec![1.0; 40];
        mama_data.resize(1600, 0.0);
        mama_data.push(1.0);
        let mama_ppo = RecursivePpo::new(1, 5, 7).unwrap();
        let (mama_vals, mama_ops) = run_counted(4000, || mama_ppo.pass(&mama_data, 0, false, &mut ()));
        assert_eq!(mama_vals[mama_vals.len() - 2], -100.0);
        assert_eq!(mama_vals[mama_vals.len() - 1], 100.0);
        assert!(mama_ops > 0);
    }
}
