//! Continuation of recursive stages over a composed line.

use super::{MaKind, MaStage, RecursiveKind};
use crate::raw::indicators::trend::kama::kama_chained_wide;
use volas_numeric::scale::ScalePower;
use volas_numeric::wide::Wide;

impl MaStage {
    /// The binary scale and, for KAMA, the overflow words for its raw input tail.
    #[doc(hidden)]
    pub fn recursive_scale_words(self) -> usize {
        ScalePower::WORDS + if matches!(self.kind, MaKind::Recursive(RecursiveKind::Kama)) {
            self.carried_inputs()
        } else {
            0
        }
    }

    /// Admit the binary scale and any overflow words alongside a recursive stage.
    #[doc(hidden)]
    pub fn admits_recursive_scale(self, state: &[f64], extra: &[f64]) -> bool {
        if extra.len() != self.recursive_scale_words() || !self.admits_chained(state) {
            return false;
        }
        let Some(scale) = ScalePower::decode(&extra[..ScalePower::WORDS]) else { return false; };
        let wide = &extra[ScalePower::WORDS..];
        if wide.is_empty() {
            return scale.is_plain() || scale == ScalePower::LOWERED;
        }
        let seed = RecursiveKind::Kama.seed_len(self.period);
        let Some(seen) = RecursiveKind::Kama.seen(self.period, state[0]) else { return false; };
        let tail = &state[state.len() - wide.len()..];
        (scale.is_plain() || (seen == seed && (scale == ScalePower::LOWERED || scale.is_decay())))
            && wide.iter().zip(tail).enumerate().all(|(i, (&word, &price))| {
                word == 0.0 || ((seen == seed || i >= tail.len() - seen) && price == 0.0
                    && word.is_finite() && ScalePower::LOWERED.unscale(word).is_infinite())
            })
    }

    /// Step a composed line using its plain projection when the stage permits it.
    /// `extra` and `next_extra` hold [`recursive_scale_words`](Self::recursive_scale_words)
    /// words and `next` as many as `state`; other widths are declined before any write.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn step_recursive_line(
        self, row: usize, line: Option<f64>, wide: impl FnOnce() -> Option<Wide>, histogram: bool,
        state: &[f64], extra: &[f64], next: &mut [f64], next_extra: &mut [f64],
    ) -> Option<f64> {
        let words = self.recursive_scale_words();
        if extra.len() != words || next_extra.len() != words || next.len() != state.len() {
            return None;
        }
        let scale = ScalePower::decode(&extra[..ScalePower::WORDS])?;
        let tail = &extra[ScalePower::WORDS..];
        if let Some(line) = line.filter(|line| {
            scale.is_plain() && !line.is_infinite() && tail.iter().all(|&w| w == 0.0)
        }) {
            let signal = self.step_chained(row, line, state, next)?;
            if !histogram || !signal.is_infinite() {
                next_extra.fill(0.0);
                return Some(if histogram { line - signal } else { signal });
            }
        }
        self.step_scaled_line(row, wide()?, histogram, state, extra, next, next_extra)
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn step_scaled_line(
        self, row: usize, line: Wide, histogram: bool, state: &[f64],
        extra: &[f64], next: &mut [f64], next_extra: &mut [f64],
    ) -> Option<f64> {
        if !self.admits_recursive_scale(state, extra) { return None; }
        let from = ScalePower::decode(extra.get(..ScalePower::WORDS)?)?;
        let (signal, scale) = if matches!(self.kind, MaKind::Recursive(RecursiveKind::Kama)) {
            self.step_scaled_kama(line, state, from, &extra[ScalePower::WORDS..], next, &mut next_extra[ScalePower::WORDS..])?
        } else {
            let lowered = ScalePower::LOWERED;
            let staged;
            let state = if from.is_plain() {
                staged = self.scale_chained_state(state, ScalePower::LOWER_BITS)?;
                &staged
            } else {
                state
            };
            let word = line.at(-lowered.exponent());
            let value = self.step_chained(row, word, state, next)?;
            let signal = lowered.to_wide(value);
            let scale = if self.recursive_within_magnitude(next, lowered.input(2.0_f64.powi(1012))) {
                let plain = self.scale_chained_state(next, -ScalePower::LOWER_BITS)?;
                next.copy_from_slice(&plain);
                ScalePower::PLAIN
            } else {
                lowered
            };
            (signal, scale)
        };
        next_extra[..ScalePower::WORDS].copy_from_slice(&scale.encode());
        Some(if histogram { line.combine(signal, |l, s| l - s).value() } else { signal.value() })
    }

    #[allow(clippy::too_many_arguments)]
    fn step_scaled_kama(
        self, line: Wide, state: &[f64], from: ScalePower, wide: &[f64],
        next: &mut [f64], next_wide: &mut [f64],
    ) -> Option<(Wide, ScalePower)> {
        if !line.is_finite() {
            next.copy_from_slice(state);
            next_wide.copy_from_slice(wide);
            return Some((Wide::of(f64::NAN), from));
        }
        let seed = RecursiveKind::Kama.seed_len(self.period);
        let seen = RecursiveKind::Kama.seen(self.period, state[0])?;
        let head = state.len() - wide.len();
        let retained = |i: usize| if wide[i] == 0.0 {
            Wide::of(state[head + i])
        } else {
            ScalePower::LOWERED.to_wide(wide[i])
        };
        next.copy_from_slice(state);
        next[0] = (seen + 1).min(seed) as f64;
        next[head..].rotate_left(1);
        let value = line.value();
        let last = next.len() - 1;
        next[last] = if value.is_finite() { value } else { 0.0 };
        next_wide[..wide.len() - 1].copy_from_slice(&wide[1..]);
        next_wide[wide.len() - 1] = if value.is_finite() { 0.0 } else {
            line.at(-ScalePower::LOWERED.exponent())
        };
        if seen + 1 < seed {
            return Some((Wide::of(f64::NAN), ScalePower::PLAIN));
        }
        let (average, scale) = if seen < seed {
            let prev = retained(wide.len() - 1);
            if prev.value().is_finite() {
                (prev.value(), ScalePower::PLAIN)
            } else {
                let scale = ScalePower::LOWERED;
                (prev.at(-scale.exponent()), scale)
            }
        } else {
            (state[1], from)
        };
        let at = |i: usize| if i < self.period { retained(wide.len() - self.period + i) } else { line };
        Some(kama_chained_wide(self.period + 1, at, average, scale, &mut next[1..head]))
    }
}
