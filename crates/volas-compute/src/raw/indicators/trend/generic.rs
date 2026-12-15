//! TA-Lib's generic moving average `TA_MA`: one MA-type code selecting the average —
//! 0 SMA, 1 EMA, 2 WMA, 3 DEMA, 4 TEMA, 5 TRIMA, 6 KAMA, 7 MAMA, 8 T3. The one owner of
//! what a `(period, matype)` pair means: the type actually run, its warm-up, whether it
//! is recursive, and the dispatch. Every generic-MA use (`ma`, `apo`, `ppo`, `macdext`,
//! `mavp`, the stochastics, and [`super::MaStage`]'s resumable stages) reads it here.

/// The MA-type code `TA_MA` actually runs over `period`: a period of 1 is the identity
/// for every type — `TA_MA` checks it before dispatching on the type, so even KAMA and
/// MAMA (which otherwise ignores the period) return the input, with no warm-up. volas
/// runs that identity as the 1-bar simple average, whose value is the input.
pub fn generic_ma_type(period: usize, matype: usize) -> usize {
    if period == 1 { 0 } else { matype }
}

/// Validated MA kinds share the generic rule between full evaluation and stages.
/// Only this boundary translates TA-Lib's integer selector into the domain type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaKind {
    Finite(FiniteKind),
    Recursive(RecursiveKind),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FiniteKind { Sma, Wma, Trima }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecursiveKind { Ema, Dema, Tema, Kama, Mama, T3 }

impl MaKind {
    pub fn from_matype(matype: usize) -> Option<Self> {
        Some(match matype {
            0 => Self::Finite(FiniteKind::Sma),
            1 => Self::Recursive(RecursiveKind::Ema),
            2 => Self::Finite(FiniteKind::Wma),
            3 => Self::Recursive(RecursiveKind::Dema),
            4 => Self::Recursive(RecursiveKind::Tema),
            5 => Self::Finite(FiniteKind::Trima),
            6 => Self::Recursive(RecursiveKind::Kama),
            7 => Self::Recursive(RecursiveKind::Mama),
            8 => Self::Recursive(RecursiveKind::T3),
            _ => return None,
        })
    }

    pub fn to_matype(self) -> usize {
        match self {
            Self::Finite(FiniteKind::Sma) => 0,
            Self::Recursive(RecursiveKind::Ema) => 1,
            Self::Finite(FiniteKind::Wma) => 2,
            Self::Recursive(RecursiveKind::Dema) => 3,
            Self::Recursive(RecursiveKind::Tema) => 4,
            Self::Finite(FiniteKind::Trima) => 5,
            Self::Recursive(RecursiveKind::Kama) => 6,
            Self::Recursive(RecursiveKind::Mama) => 7,
            Self::Recursive(RecursiveKind::T3) => 8,
        }
    }

    pub(crate) fn new(period: usize, matype: usize) -> Option<Self> {
        if period == 0 {
            return None;
        }
        Self::from_matype(generic_ma_type(period, matype))
    }

    pub(crate) fn is_cascade(self) -> bool {
        matches!(
            self,
            Self::Recursive(RecursiveKind::Dema | RecursiveKind::Tema | RecursiveKind::T3)
        )
    }

    #[doc(hidden)]
    pub fn is_finite(self) -> bool {
        matches!(self, Self::Finite(_))
    }

    pub(crate) fn is_windowed(self) -> bool {
        matches!(self, Self::Finite(_) | Self::Recursive(RecursiveKind::Kama))
    }

    pub(crate) fn is_ema(self) -> bool {
        matches!(self, Self::Recursive(RecursiveKind::Ema))
    }

    pub(crate) fn is_mama(self) -> bool {
        matches!(self, Self::Recursive(RecursiveKind::Mama))
    }

    pub(crate) fn is_kama(self) -> bool {
        matches!(self, Self::Recursive(RecursiveKind::Kama))
    }

    pub(crate) fn is_sma(self) -> bool {
        matches!(self, Self::Finite(FiniteKind::Sma))
    }

    pub(crate) fn is_trima(self) -> bool {
        matches!(self, Self::Finite(FiniteKind::Trima))
    }

    pub(crate) fn finite(self) -> Option<FiniteKind> {
        match self {
            Self::Finite(kind) => Some(kind),
            Self::Recursive(_) => None,
        }
    }

    pub(super) fn lookback(self, period: usize) -> usize {
        match self {
            Self::Finite(_) => period.saturating_sub(1),
            Self::Recursive(kind) => kind.lookback(period),
        }
    }
}

impl FiniteKind {
    pub(crate) fn numerators(self) -> usize {
        match self {
            Self::Sma => 1,
            Self::Wma => 2,
            Self::Trima => 4,
        }
    }
}

impl RecursiveKind {
    pub(crate) fn is_t3(self) -> bool {
        matches!(self, Self::T3)
    }

    pub(crate) fn cascade_stages(self) -> Option<usize> {
        match self {
            Self::Ema => Some(1),
            Self::Dema => Some(2),
            Self::Tema => Some(3),
            Self::T3 => Some(6),
            Self::Kama | Self::Mama => None,
        }
    }
    pub(super) fn lookback(self, period: usize) -> usize {
        match self {
            Self::Ema => period.saturating_sub(1),
            Self::Dema => period.saturating_sub(1).saturating_mul(2),
            Self::Tema => period.saturating_sub(1).saturating_mul(3),
            Self::Kama => period,
            Self::Mama => crate::raw::indicators::hilbert::MAMA_LOOKBACK,
            Self::T3 => period.saturating_sub(1).saturating_mul(6),
        }
    }

    pub(super) fn compute_in(
        self,
        data: &[f64],
        period: usize,
        workspace: &volas_core::materialization::AdmittedWorkspace,
    ) -> volas_core::Result<Vec<f64>> {
        match self {
            Self::Ema => super::ema_pass(data, period, workspace),
            Self::Dema => super::dema_pass(data, period, workspace),
            Self::Tema => super::tema_pass(data, period, workspace),
            Self::Kama => super::kama_pass(data, period, workspace),
            Self::Mama => crate::raw::indicators::mama_pass(data, 0.5, 0.05, false, workspace),
            Self::T3 => super::t3_pass(data, period, 0.7, workspace),
        }
    }
}

/// Whether the generic MA of `period` and `matype` is recursive: EMA, DEMA, TEMA, KAMA,
/// MAMA, T3 — not SMA, WMA, TRIMA, nor any type at period 1.
pub fn is_recursive_generic_ma(period: usize, matype: usize) -> bool {
    matches!(MaKind::new(period, matype), Some(MaKind::Recursive(_)))
}

/// The generic MA's lookback: DEMA `2·(period-1)`, TEMA `3·(period-1)`, KAMA `period`,
/// T3 `6·(period-1)`, MAMA a fixed `32` (period-independent), SMA / EMA / WMA / TRIMA
/// `period-1` — and 0 for any type at period 1. Saturating: a lookback past `usize` is
/// `usize::MAX` (more rows than any series has), never a wrapped count.
pub fn generic_ma_lookback(period: usize, matype: usize) -> usize {
    MaKind::new(period, matype).map_or(period.saturating_sub(1), |kind| kind.lookback(period))
}

/// PPO and BIAS use the same percentage and zero-base rules in a batch and in
/// each continuation step. A fast average still warming up stays NaN.
#[inline(always)]
pub fn percent_oscillator<const BOUNDED: bool>(fast: f64, slow: f64) -> f64 {
    if slow == 0.0 && !fast.is_nan() {
        return 0.0;
    }
    let difference = fast - slow;
    if !BOUNDED && difference.is_infinite() {
        return volas_numeric::scale::widened([fast, slow], 0, |[f, s]| (f - s) / s * 100.0);
    }
    difference / slow * 100.0
}

/// [`percent_oscillator_in_place`] over averages its caller has paired.
#[inline(never)]
pub(super) fn percent_oscillator_rows(fast: &mut [f64], slow: &[f64], bounded: bool) {
    if !bounded {
        return percent_oscillators_wide(fast, slow);
    }
    apply_percent_oscillator::<true>(fast, slow);
}

#[cold]
#[inline(never)]
fn percent_oscillators_wide(fast: &mut [f64], slow: &[f64]) {
    apply_percent_oscillator::<false>(fast, slow);
}

#[inline(always)]
fn apply_percent_oscillator<const BOUNDED: bool>(fast: &mut [f64], slow: &[f64]) {
    for (fast, &slow) in fast.iter_mut().zip(slow) {
        *fast = percent_oscillator::<BOUNDED>(*fast, slow);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raw::codec_test_support::{capture_words, resume_one};
    use crate::raw::indicators::test_support::{budget, col, prop_options, values};
    use crate::IndicatorKernel;

    #[test]
    fn period_one_is_the_input_for_every_type() {
        let x = [3.0, 1.5, f64::NAN, 4.25, 2.0];
        let xc = col(&x);
        for matype in 0..9 {
            let got = values(crate::indicators::generic_ma(&xc, 1, matype, 0, prop_options(), &mut budget()).unwrap());
            assert!(got.iter().zip(&x).all(|(g, v)| g.to_bits() == v.to_bits() || g.is_nan() && v.is_nan()));
            assert_eq!(generic_ma_lookback(1, matype), 0);
            assert!(!is_recursive_generic_ma(1, matype));
        }
        assert!(is_recursive_generic_ma(2, 6) && !is_recursive_generic_ma(2, 5));
        assert_eq!(generic_ma_lookback(30, 7), 32);
        assert!(crate::indicators::generic_ma(&xc, 2, 9, 0, prop_options(), &mut budget()).is_err());
    }

    /// The resumable stages read the rule too: any type at period 1 is the identity SMA
    /// stage, so a caller cannot reach KAMA / MAMA at period 1 through them.
    #[test]
    fn resumable_stages_apply_the_period_one_identity() {
        use crate::raw::indicators::MaStage;
        assert!(MaStage::new(1, 6).is_some() && MaStage::new(2, 6).is_some());
        // Recursive and finite stages publish the same continuation representation.
        let ws = crate::raw::codec_test_support::workspace();
        assert!(MaStage::new(2, 6).unwrap().pass(&[3.0, 1.5, 4.25], &ws).unwrap().is_some());
        assert!(MaStage::new(0, 1).is_none());
        let x = [3.0, 1.5, 4.25];
        let kernel = IndicatorKernel::MovingAverage(MaStage::new(1, 7).unwrap());
        let state = capture_words(kernel.clone(), &[&x[..2]], 0).expect("period 1 resumes for every type");
        let (val, _) = resume_one(kernel, &[&x], 0, 2, &state).unwrap();
        assert_eq!(val, 4.25);
    }
}
