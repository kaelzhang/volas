//! Extended-exponent candle geometry. An overflowing body or range must still be
//! available to a later comparison, average, or penetration calculation.
use super::*;
use std::ops::{Add, Div, Mul, Sub};
use volas_numeric::wide::{try_wide_mean_in, Wide};
use volas_numeric::SpillBudget;

pub(super) trait Price:
    Copy + PartialOrd + Add<Output = Self> + Sub<Output = Self>
    + Mul<f64, Output = Self> + Div<f64, Output = Self>
{
    const NAN: Self;

    fn abs(self) -> Self;
    fn min(self, other: Self) -> Self;
    fn max(self, other: Self) -> Self;
    #[allow(clippy::too_many_arguments)]
    fn range_mean(
        range: RangeType, p: usize, o: &[Self], h: &[Self], l: &[Self], c: &[Self], origin: usize,
        mem: &mut CandleMem<'_>,
    ) -> volas_core::Result<Vec<Self>>;
    fn candle_mean(setting: Setting, bars: [&[Self]; 4], i: usize) -> Self;
}

volas_numeric::fma_dispatch! {
fn plain_candle_mean(s: Setting, bars: [&[f64]; 4], i: usize) -> f64 {
    let [o, h, l, c] = bars;
    let terms = (i - s.avg_period..i).map(|row| range_at(s.range, o, h, l, c, row));
    let count = s.avg_period as f64;
    if terms.clone().all(f64::is_finite) {
        // `s.avg_period <= 10` is a small fixed candle constant; `ExactExpansion`
        // lifts once into a single `Box<Partials<Wide>>` (~512B), never spilling further.
        let fixed = SpillBudget::new(2048);
        let sum = Csum::try_of(terms.clone(), Some(&fixed))
            .expect("candle avg_period <= 10 fits fixed O(1) box");
        volas_numeric::algebra::try_mean_in(&sum, count, || terms.map(|x| (1.0, x)), &fixed)
            .expect("candle avg_period <= 10 fits fixed O(1) box")
    } else {
        terms.sum::<f64>() / count
    }
}
}

impl Price for f64 {
    const NAN: Self = f64::NAN;

    #[inline(always)]
    fn abs(self) -> Self { self.abs() }

    #[inline(always)]
    fn min(self, other: Self) -> Self { self.min(other) }

    #[inline(always)]
    fn max(self, other: Self) -> Self { self.max(other) }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn range_mean(
        range: RangeType, p: usize, o: &[Self], h: &[Self], l: &[Self], c: &[Self], origin: usize,
        mem: &mut CandleMem<'_>,
    ) -> volas_core::Result<Vec<Self>> {
        super::range_mean(range, p, o, h, l, c, origin, mem)
    }

    #[inline(always)]
    fn candle_mean(setting: Setting, bars: [&[Self]; 4], i: usize) -> Self {
        plain_candle_mean(setting, bars, i)
    }
}

impl Price for Wide {
    const NAN: Self = Wide::NAN;

    fn abs(self) -> Self { Wide::abs(self) }

    fn min(self, other: Self) -> Self { Wide::min(self, other) }

    fn max(self, other: Self) -> Self { Wide::max(self, other) }

    #[allow(clippy::too_many_arguments)]
    fn range_mean(
        range: RangeType, p: usize, o: &[Self], h: &[Self], l: &[Self], c: &[Self], _: usize,
        mem: &mut CandleMem<'_>,
    ) -> volas_core::Result<Vec<Self>> {
        let r = |i| range_at(range, o, h, l, c, i);
        let mut mean = mem.alloc::<Self>(c.len())?;
        if p == 0 {
            mean.extend((0..c.len()).map(r));
            return Ok(mean);
        }
        let warm = (p - 1).min(c.len());
        mean.resize(warm, Self::NAN);
        let inline = SpillBudget::new(0);
        mean.extend((warm..c.len()).map(|i| {
            try_wide_mean_in((i + 1 - p..=i).map(r), p, &inline).expect("candle range_mean fits inline")
        }));
        Ok(mean)
    }

    fn candle_mean(s: Setting, [o, h, l, c]: [&[Self]; 4], i: usize) -> Self {
        let inline = SpillBudget::new(0);
        try_wide_mean_in((i - s.avg_period..i).map(|j| range_at(s.range, o, h, l, c, j)), s.avg_period, &inline)
            .expect("candle avg_period <= 10 fits inline")
    }
}
