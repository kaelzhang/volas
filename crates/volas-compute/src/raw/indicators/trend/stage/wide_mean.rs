use super::{FiniteKind, MaKind, MaStage};
use crate::raw::indicators::trend::cascade::trima_windows;
use volas_numeric::wide::{Wide, WideSum};
use volas_numeric::window::{SlidingWideSum, WideWindowError};
use volas_core::{Result, VolasError, materialization::AdmittedWorkspace};

/// Finite smoothing over intermediate values whose float64 projections can overflow.
/// NaN retains its missing-value meaning. A finite result is returned once the
/// entire window is present, with the same inner and outer rounding as the stage.
pub struct FiniteMeanRecovery {
    period: usize,
    input_len: usize,
    input: SlidingWideSum,
    outer: Option<SlidingWideSum>,
    weighted: Option<WideSum>,
}

impl FiniteMeanRecovery {
    /// Create the accumulator for the given finite stage.
    pub fn new(stage: MaStage) -> Option<Self> {
        Self::try_new_in(stage, None, 0).ok().flatten()
    }

    fn layout(stage: MaStage) -> Option<(usize, Option<usize>, bool)> {
        let MaKind::Finite(kind) = stage.kind else { return None; };
        let (input, outer) = match kind {
            FiniteKind::Trima => {
                let (a, b) = trima_windows(stage.period);
                (a, Some(b))
            }
            _ => (stage.period, None),
        };
        Some((input, outer, matches!(kind, FiniteKind::Wma)))
    }

    /// Budget for both retained windows and the weighted expansion.
    pub fn storage_bytes(stage: MaStage) -> Option<u128> {
        let (input, outer, weighted) = Self::layout(stage)?;
        let mut bytes = SlidingWideSum::max_storage(input)? as u128;
        if let Some(outer) = outer {
            bytes += SlidingWideSum::max_storage(outer)? as u128;
        }
        if weighted {
            bytes += (WideSum::WEIGHTED_WINDOW_TERMS * size_of::<Wide>()) as u128;
        }
        Some(bytes)
    }

    /// Reserve the recovery windows under the same limit as the lines they read.
    pub fn try_new_in(stage: MaStage, workspace: Option<AdmittedWorkspace>, live_bytes: u128) -> Result<Option<Self>> {
        let Some((input_len, outer_len, weighted)) = Self::layout(stage) else { return Ok(None); };
        let bytes = Self::storage_bytes(stage).ok_or_else(recovery_memory)?;
        let total = live_bytes.saturating_add(bytes);
        if let Some(workspace) = workspace {
            workspace.check(stage.period, total)?;
        } else {
            volas_core::admit_bytes(stage.period, total, "composite recovery")?;
        }
        let window = |width| {
            let bytes = SlidingWideSum::max_storage(width).ok_or_else(recovery_memory)?;
            SlidingWideSum::try_new(width, bytes).map_err(recovery_error)
        };
        Ok(Some(Self {
            period: stage.period,
            input_len,
            input: window(input_len)?,
            outer: outer_len.map(window).transpose()?,
            weighted: weighted.then(WideSum::try_weighted_window_sum).transpose().map_err(|_| recovery_memory())?,
        }))
    }

    /// Reuse a triangular average's admitted buffers for a disjoint input window.
    pub(super) fn reset_trima(&mut self) {
        self.input.reset();
        if let Some(outer) = &mut self.outer {
            outer.reset();
        }
    }

    /// Push the next intermediate. Only infinite values read the scaled word.
    pub fn push(&mut self, plain: f64, scaled: f64, shift: i32) -> Option<Wide> {
        self.try_push(plain, scaled, shift).ok().flatten()
    }

    /// Advance a recovery window while propagating a failed reservation.
    pub fn try_push(&mut self, plain: f64, scaled: f64, shift: i32) -> Result<Option<Wide>> {
        let value = if plain.is_infinite() {
            Wide::new(scaled, i64::from(shift))
        } else {
            Wide::of(plain)
        };
        if let Some(weighted) = &mut self.weighted {
            let len = self.input.len();
            if len == self.period {
                weighted.add_signed_sum(self.input.finite_expansion().expect("compact input domain"), -1.0);
            }
            let weight = (len + 1).min(self.period) as f64;
            if value.is_finite() {
                weighted.add_float_product_bounded(value, Wide::of(weight));
            }
        }
        self.input.try_push(value).map_err(recovery_error)?;
        if self.input.len() < self.input_len {
            return Ok(None);
        }
        let mean = if let Some(outer) = &mut self.outer {
            outer.try_push(self.input.mean()).map_err(recovery_error)?;
            if outer.len() < self.period + 1 - self.input_len || outer.has_nonfinite() {
                return Ok(None);
            }
            outer.mean()
        } else if self.input.has_nonfinite() {
            return Ok(None);
        } else if let Some(weighted) = &self.weighted {
            let denom = Wide::of(self.period as f64) * Wide::of((self.period + 1) as f64) * Wide::of(0.5);
            weighted.mean(1) / denom
        } else {
            self.input.mean()
        };
        Ok(Some(mean))
    }
}

fn recovery_memory() -> VolasError {
    VolasError::Memory("cannot reserve composite recovery storage".into())
}

fn recovery_error(error: WideWindowError) -> VolasError {
    match error {
        WideWindowError::Memory => recovery_memory(),
        WideWindowError::Invalid => VolasError::Value("invalid composite recovery window".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovery_refuses_a_window_whose_storage_cannot_be_represented() {
        let stage = MaStage::new(usize::MAX, 0).unwrap();
        assert!(matches!(FiniteMeanRecovery::try_new_in(stage, None, 0),
            Err(VolasError::Memory(message)) if message == "cannot reserve composite recovery storage"));
    }

    #[test]
    fn recovery_keeps_numeric_window_storage_and_shape_errors_distinct() {
        let refused = SlidingWideSum::try_new(1, 0).err().unwrap();
        assert!(matches!(recovery_error(refused), VolasError::Memory(message)
            if message == "cannot reserve composite recovery storage"));
        let invalid = SlidingWideSum::try_new(0, 0).err().unwrap();
        assert!(matches!(recovery_error(invalid), VolasError::Value(message)
            if message == "invalid composite recovery window"));
    }
}
