//! Indicator values projected from the window summary and retained samples.

use super::{ExactMath, AdmittedWorkspace, Clock, FiniteComposition, IndicatorCursor, Math, Numerator, PowerSums, Reduction,
    Result, Sample, Wide, WindowKind, WindowSpec, Words, extrema, invalid_state, previous_position};
use volas_numeric::exact::{Csum, certified_comoment};
use crate::raw::{exact_average::average_factors, indicators::FiniteKind};

impl WindowSpec {
    pub(super) fn project_scalar_tail(self, math: Math, newest: Sample, clock: Clock, history_start: usize,
        retained: impl Fn(usize) -> Sample,
    ) -> Option<crate::resume::pipeline::Projection> {
        extrema::project_pair(self, math, newest, clock, history_start, retained(0).row, || {
            if math.flat == math.len {
                let value = newest.values[0].expect("complete flat scalar window");
                return (value, value);
            }
            let mut high = f64::NEG_INFINITY;
            let mut low = f64::INFINITY;
            for i in 0..math.len {
                let value = retained(i).values[0].expect("complete scalar window");
                high = high.max(value);
                low = low.min(value);
            }
            (high, low)
        })
    }

    pub(super) fn project_bars(
        self, math: Math, newest: Sample, clock: Clock, budget: &volas_numeric::SpillBudget,
        workspace: &AdmittedWorkspace, get: impl Fn(usize) -> Sample,
    ) -> Result<Option<f64>> {
        if !self.full_window(math, newest, clock, || get(0).row) { return Ok(None); }
        if math.nans != 0 { return Ok(Some(f64::NAN)); }
        match self.kind {
            WindowKind::CommodityChannel => {
                if math.positive + math.negative != 0 { return Ok(Some(f64::NAN)); }
                crate::raw::indicators::cci_borrowed(self.period, |i| {
                    let row = get(i);
                    std::array::from_fn(|slot| row.values[slot].expect("complete CCI bar"))
                }, budget, workspace).map(Some)
            }
            WindowKind::RelativeVigor { period, signal } => {
                crate::raw::indicators::rvi_borrowed(period, signal, |i| {
                    let row = get(i);
                    std::array::from_fn(|slot| row.values[slot].expect("complete relative vigor bar"))
                }, budget, workspace).map(Some)
            }
            _ => unreachable!("price bar window"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn projection(
        self, math: Math, newest: Sample, clock: Clock, history_start: usize, auxiliary: &[f64],
        budget: &volas_numeric::SpillBudget, workspace: &AdmittedWorkspace, get: impl Fn(usize) -> Sample,
    ) -> Result<Option<crate::resume::pipeline::Projection>> {
        use crate::resume::pipeline::Projection;
        if matches!(self.kind, WindowKind::LaggedPair) {
            if math.len == 0 || (clock == Clock::Observations && math.len != self.period) {
                return Ok(None);
            }
            let prior = get(0);
            if clock == Clock::Positions && newest.row - prior.row != self.period - 1 {
                return Ok(None);
            }
            return Ok(Self::deferred(newest).zip(Self::deferred(prior))
                .map(|(n, p)| Projection::lagged(n, p)));
        }
        if self.kind.has_extrema_pair() {
            let (high, low) = auxiliary.split_at(self.queue_words());
            return Ok(extrema::project_pair(self, math, newest, clock, history_start, get(0).row,
                || {
                    if self.kind.indexed_extrema() {
                        let read = |words: &[f64]| {
                            let id = extrema::indexed_front(|i| words[i]);
                            get(id - (math.seen - math.len + 1)).values[0].expect("retained scalar")
                        };
                        (read(high), read(low))
                    } else {
                        (extrema::front(|i| high[i]), extrema::front(|i| low[i]))
                    }
                }));
        }
        Ok(self.project(math, newest, clock, auxiliary, budget, workspace, get)?.map(|value| {
            if matches!(self.kind, WindowKind::Kama) {
                if self.signal_terms() { math.kama().project_signal() } else { Projection::wide(value, math.kama().project()) }
            } else {
                Projection::average(value, self.exact_average(math, newest))
            }
        }))
    }

    pub(super) fn deferred(sample: Sample) -> Option<crate::resume::activity::Deferred> {
        crate::resume::activity::Deferred::restore([sample.values[0]?, sample.values[1]?])
    }

    fn exact_average(self, math: Math, newest: Sample) -> Option<(Numerator, [usize; 2])> {
        if !matches!(self.kind, WindowKind::Average(_)) || math.len != self.period
            || math.gaps + math.nans + math.positive + math.negative != 0
        {
            return None;
        }
        if self.period == 1 {
            let mut numerator = Numerator::default();
            numerator.add_product(newest.values[0]?, 1);
            return Some((numerator, [1; 2]));
        }
        if self.exact_width == 0 { return None; }
        let WindowKind::Average(kind) = self.kind else { unreachable!("average window") };
        let numerator = math.numerators()[usize::from(kind != FiniteKind::Sma)];
        Some((numerator, average_factors(kind, self.period)))
    }

    pub(super) fn full_window(self, math: Math, newest: Sample, clock: Clock, first: impl FnOnce() -> usize) -> bool {
        newest.values[..self.slots].iter().all(Option::is_some) && math.len == self.period && math.gaps == 0
            && (clock != Clock::Positions || newest.row - first() == self.period - 1)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn project(
        self, math: Math, newest: Sample, clock: Clock, auxiliary: &[f64],
        budget: &volas_numeric::SpillBudget, workspace: &AdmittedWorkspace, get: impl Fn(usize) -> Sample,
    ) -> Result<Option<f64>> {
        volas_numeric::fma_dispatch! {
        #[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
        #[allow(clippy::too_many_arguments)]
        fn project(this: WindowSpec, math: Math, newest: Sample, clock: Clock, auxiliary: &[f64],
            budget: &volas_numeric::SpillBudget, workspace: &AdmittedWorkspace, get: impl Fn(usize) -> Sample,
        ) -> Result<Option<f64>> {
            if this.kind.extreme_minimum().is_some() {
                return Ok(extrema::project(this, math, newest, clock, || get(0).row, |i| auxiliary[i]));
            }
            if !this.full_window(math, newest, clock, || get(0).row) {
                return Ok(None);
            }
            if let WindowKind::Reduction(reduction) = this.kind {
                if math.len < reduction.minimum_observations() { return Ok(None); }
            }
            if let WindowKind::StandardDeviation { ddof, .. } = this.kind {
                if math.len < (Reduction::Std { ddof }).minimum_observations() {
                    return Ok(None);
                }
            }
            if math.nans != 0 { return Ok(Some(f64::NAN)); }
            let rows = || (0..math.len).map(|i| get(i).values[0].expect("full window"));
            let count = math.len as f64;
            let nonfinite = math.positive != 0 || math.negative != 0;
            let sum = || {
                if math.positive != 0 && math.negative != 0 { return f64::NAN; }
                if math.positive != 0 { return f64::INFINITY; }
                if math.negative != 0 { return f64::NEG_INFINITY; }
                if math.sums[0].is_exact() { math.sums[0].value() } else {
                    crate::raw::indicators::exact_linear_window(rows().map(|value| (value, 1)), [1, 1])
                }
            };
            let mean = || {
                if nonfinite { return sum(); }
                if this.signal_terms() { return math.numerators()[0].mean(average_factors(FiniteKind::Sma, math.len)); }
                if math.sums[0].is_exact() && math.sums[0].is_finite() { math.sums[0].mean(count) }
                else if this.exact_width != 0 { math.numerators()[0].mean([math.len, 1]) }
                else { crate::raw::indicators::exact_linear_window(rows().map(|value| (value, 1)), [math.len, 1]) }
            };
            let pair_moments = |correlation| {
                let x = math.sums[0].words();
                let y = math.sums[2].words();
                if math.sums.iter().all(Csum::is_exact) {
                    if let (Some(xx), Some(yy), Some(xy)) = (
                        certified_comoment(count, x, x, &[math.sums[1], math.sums[5]]),
                        certified_comoment(count, y, y, &[math.sums[3], math.sums[6]]),
                        certified_comoment(count, x, y, &[math.sums[4], math.sums[7]]),
                    ) {
                        if volas_numeric::ieee::trusted(xx)
                            && volas_numeric::ieee::trusted(yy)
                            && volas_numeric::ieee::trusted(xy.abs())
                        {
                            return [xx, yy, xy].map(Wide::of);
                        }
                    }
                }
                if let ExactMath::Pair(moments) = &math.exact {
                    return moments.fixed_comoments(math.len, correlation);
                }
                let pairs = (0..math.len).map(|i| {
                    let values = get(i).values;
                    (values[0].expect("full pair"), values[1].expect("full pair"))
                });
                if correlation {
                    crate::raw::indicators::exact_pair_moments::<true>(pairs, math.len)
                } else {
                    crate::raw::indicators::exact_pair_moments::<false>(pairs, math.len)
                }
            };
            Ok(Some(match this.kind {
                WindowKind::CommodityChannel | WindowKind::RelativeVigor { .. } => unreachable!("price bar window"),
                WindowKind::Extrema | WindowKind::ScalarExtrema | WindowKind::PartialExtrema | WindowKind::LaggedPair => {
                    unreachable!("window projects a pair")
                }

                WindowKind::ConnorsRank => {
                    let Some(current) = newest.values[0] else { return Ok(None); };
                    let Some(previous) = get(math.len - 2).values[0] else { return Ok(None); };
                    let ratio = current / previous;
                    let rank_len = math.len - 2;
                    let below = (0..rank_len).filter(|&i| {
                        let base = get(i).values[0].expect("full rank window");
                        let price = get(i + 1).values[0].expect("full rank window");
                        crate::raw::indicators::ratio_below(price, base, price / base, current, previous, ratio)
                    }).count();
                    below as f64 / rank_len as f64 * 100.0
                }
                WindowKind::ExtremeIndex(_) => unreachable!("extreme indices project through their queue"),
                WindowKind::StandardDeviation { multiplier, ddof } => {
                    if nonfinite { return Ok(Some(f64::NAN)); }
                    if math.flat == this.period { return Ok(Some(0.0)); }
                    let sums = [math.sums[0], math.sums[1], math.sums[5]];
                    crate::raw::kernels::read_scaled_deviation(
                        &sums, math.len, ddof, multiplier,
                        || math.dispersion().try_readout(math.len, budget).map(|(_, moment)| moment)
                            .map_err(|_| crate::admission::spill_error(workspace, "deviation recovery")),
                    )?
                }
                WindowKind::Correlation => {
                    if nonfinite { return Ok(Some(f64::NAN)); }
                    let moments = pair_moments(true);
                    if moments[0].is_zero() || moments[1].is_zero() { 0.0 }
                    else { volas_numeric::moments::correlation_wide(moments) }
                }
                WindowKind::VolumeWeightedAverage => {
                    let term = math.sums[4];
                    let volume = math.sums[2];
                    if !nonfinite && math.sums[6].value() == 0.0 && term.is_exact() && volume.is_exact() {
                        let denominator = volume.value();
                        let quotient = term.value() / denominator;
                        if denominator.is_finite() && quotient.is_finite() { return Ok(Some(quotient)); }
                        if denominator == 0.0 { return Ok(Some(f64::NAN)); }
                    }
                    let pairs = (0..math.len).map(|i| {
                        let prices = get(i).values;
                        (prices[0].expect("full price window"), prices[1].expect("full volume window"))
                    });
                    crate::raw::indicators::vwma_recover_window(pairs, budget, workspace)?
                }
                WindowKind::LinearRegression(line) => {
                    if nonfinite { return Ok(Some(f64::NAN)); }
                    let [sum, weighted, ..] = math.numerators();
                    let flat = (math.flat == this.period).then(|| newest.values[0].expect("flat regression window"));
                    crate::raw::indicators::statistic::project_regression(sum, weighted, this.period, line, flat, budget)
                        .map_err(|_| crate::admission::spill_error(workspace, "linear regression recovery"))?
                }
                WindowKind::CenterOfGravity => {
                    let total = math.sums[0];
                    let weighted = math.sums[7];
                    if total.is_exact() && weighted.is_exact() && !nonfinite {
                        let (high, low) = total.words();
                        let mut reverse = Csum::default();
                        reverse.add_prod(high, count + 1.0);
                        reverse.add_prod(low, count + 1.0);
                        reverse.sub_sum(&weighted);
                        if reverse.is_exact() && reverse.is_finite() && total.is_finite() {
                            let denominator = total.value();
                            return Ok(Some(if denominator == 0.0 { f64::NAN } else { -reverse.value() / denominator }));
                        }
                    }
                    if nonfinite { f64::NAN } else {
                        crate::raw::indicators::cog_window((0..math.len).rev().map(|i| get(i).values[0].unwrap()), math.len, budget, workspace)?
                    }
                }
                WindowKind::Average(crate::raw::indicators::FiniteKind::Sma) => mean(),
                WindowKind::Kama => math.kama().project().value(),
                WindowKind::Average(crate::raw::indicators::FiniteKind::Wma) => {
                    let factors = average_factors(FiniteKind::Wma, this.period);
                    if nonfinite {
                        sum()
                    } else if this.signal_terms() {
                        math.numerators()[1].mean(factors)
                    } else if math.sums[7].is_exact() && math.sums[7].is_finite() {
                        math.sums[7].mean(factors[0] as f64 * factors[1] as f64)
                    } else if this.exact_width != 0 {
                        math.numerators()[1].mean(factors)
                    } else {
                        crate::raw::indicators::exact_linear_window(
                            rows().enumerate().map(|(i, value)| (value, i + 1)), factors,
                        )
                    }
                }
                WindowKind::Average(crate::raw::indicators::FiniteKind::Trima) => {
                    if nonfinite { return Ok(Some(sum())); }
                    let [inner, outer] = average_factors(FiniteKind::Trima, this.period);
                    if this.signal_terms() { return Ok(Some(math.numerators()[1].mean([inner, outer]))); }
                    if math.flat == this.period {
                        return Ok(newest.values[0].map(crate::raw::kernels::canonical_zero));
                    }
                    let rounded = if math.sums[3].is_exact() && math.sums[3].is_finite() {
                        math.sums[3].mean(outer as f64)
                    } else {
                        let mut sum = Numerator::default();
                        WindowSpec::visit_triangle_inner_means(inner, this.period, |i| get(i).values[0].unwrap(),
                            budget, |mean| sum.add_product(mean, 1))
                            .map_err(|_| crate::admission::spill_error(workspace, "TRIMA recovery"))?;
                        sum.mean([outer, 1])
                    };
                    if rounded.abs() > f64::MIN_POSITIVE || this.period == 1 {
                        return Ok(Some(rounded));
                    }
                    let candidate = if this.exact_width != 0 {
                        math.numerators()[1].mean([inner, outer])
                    } else {
                        crate::raw::indicators::exact_linear_window(
                            rows().enumerate().map(|(i, value)| (value, (i + 1).min(this.period - i))), [inner, outer],
                        )
                    };
                    if candidate.abs() <= f64::MIN_POSITIVE { candidate } else { rounded }
                }
                WindowKind::Boll(times, line) => {
                    let flat = math.flat == this.period;
                    let mut cached = None;
                    let mut recover = || {
                        if let Some(moment) = cached { return Ok(moment); }
                        let moment = math.dispersion().try_readout(math.len, budget)
                            .map_err(|_| crate::admission::spill_error(workspace, "Bollinger recovery"))?;
                        cached = Some(moment);
                        Ok(moment)
                    };
                    let (mean, std) = if nonfinite {
                        (sum(), f64::NAN)
                    } else if flat {
                        (newest.values[0].unwrap(), 0.0)
                    } else {
                        crate::raw::kernels::read_certified_mean_std(
                            &[math.sums[0], math.sums[1], math.sums[5]], math.len, 0, &mut recover,
                        )?
                    };
                    crate::raw::indicators::project_bollinger(mean, std, times, line, this.period, flat, recover)?
                }
                WindowKind::Reduction(reduction) => match reduction {
                    Reduction::Sum => sum(),
                    Reduction::Mean => mean(),
                    Reduction::Var { ddof } | Reduction::Std { ddof } | Reduction::Sem { ddof } => {
                        if nonfinite { return Ok(Some(f64::NAN)); }
                        let finish = |variance: f64, _: usize| match reduction {
                            Reduction::Var { .. } => variance,
                            Reduction::Sem { .. } => (variance / count).sqrt(),
                            _ => variance.sqrt(),
                        };
                        if math.flat == this.period { return Ok(Some(finish(0.0, math.len))); }
                        let sums = [math.sums[0], math.sums[1], math.sums[5]];
                        let degree = if matches!(reduction, Reduction::Var { .. }) { 2 } else { 1 };
                        crate::raw::kernels::read_variance_statistic(
                            &sums, math.len, ddof, degree, &finish,
                            || Ok::<_, volas_core::VolasError>(
                                match &math.exact {
                                    ExactMath::Dispersion(moments) => moments.fixed_comoment(math.len),
                                    _ => crate::raw::indicators::exact_window_moment(rows(), math.len).1,
                                },
                            ),
                        )?
                    }
                    Reduction::Cov { ddof } => {
                        if nonfinite { f64::NAN } else {
                            if [0, 2, 4, 7].iter().all(|&i| math.sums[i].is_exact()) {
                                if let Some(centered) = certified_comoment(
                                    count,
                                    math.sums[0].words(),
                                    math.sums[2].words(),
                                    &[math.sums[4], math.sums[7]],
                                ) {
                                    if volas_numeric::ieee::trusted(centered.abs()) {
                                        return Ok(Some((centered / count) / (math.len - ddof) as f64));
                                    }
                                }
                            }
                            let xy = if let ExactMath::Pair(moments) = &math.exact {
                                moments.fixed_comoments(math.len, false)[2]
                            } else {
                                let pairs = (0..math.len).map(|i| {
                                    let values = get(i).values;
                                    (values[0].expect("full pair"), values[1].expect("full pair"))
                                });
                                crate::raw::indicators::exact_pair_moments::<false>(pairs, math.len)[2]
                            };
                            (xy / Wide::of(count) / Wide::of((math.len - ddof) as f64)).value()
                        }
                    }
                    Reduction::Corr => {
                        if nonfinite { f64::NAN } else {
                            volas_numeric::moments::correlation_wide(pair_moments(true))
                        }
                    }
                    Reduction::Skew | Reduction::Kurt => {
                        let kurt = reduction == Reduction::Kurt;
                        if nonfinite { f64::NAN } else {
                            let at = |i| auxiliary[i];
                            PowerSums::read(Words { at: &at, start: 0, len: auxiliary.len() }, kurt)
                                .expect("validated running powers").project(math.len, kurt, budget)
                                .map_err(|_| crate::admission::spill_error(workspace, "window moment recovery"))?
                        }
                    }
                    _ => unreachable!("validated reduction"),
                },
                WindowKind::Composition | WindowKind::Rolling(_) => unreachable!("kernel projects its own accumulator"),
            }))
        }
        }
        project(self, math, newest, clock, auxiliary, budget, workspace, get)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_composition(self, composition: &FiniteComposition, cursor: IndicatorCursor, clock: Clock,
        previous: &[f64], next: &mut [f64], math: Math, old: Math, newest: Sample,
        get: impl Fn(usize) -> Sample) -> Result<Option<f64>> {
        let row = if clock == Clock::Positions { newest.row - cursor.history_start } else { old.seen };
        let sparse = clock == Clock::Positions && previous_position(old, &get).is_some_and(|row| row + 1 != newest.row);
        let at = |slot: usize, i: usize| {
            if i == row { return Some(newest.values[slot].unwrap_or(f64::NAN)); }
            let lag = row - i;
            let value = if clock == Clock::Observations {
                old.len.checked_sub(lag).and_then(|i| get(i).values[slot])
            } else {
                let position = cursor.history_start + i;
                let mut left = 0;
                let mut right = old.len;
                while left < right {
                    let mid = left + (right - left) / 2;
                    if get(mid).row < position { left = mid + 1; } else { right = mid; }
                }
                (left < old.len && get(left).row == position).then(|| get(left).values[slot]).flatten()
            };
            Some(value.unwrap_or(f64::NAN))
        };
        let projected = if !sparse && old.seen != 0 {
            composition.step(row, at, previous, next)?
        } else { None };
        let projected = match projected {
            Some(value) => value,
            None => composition.seed(row, at, next)?.ok_or_else(invalid_state)?,
        };
        let full = math.len == self.period && math.gaps == 0
            && (clock == Clock::Observations || self.period == 1
                || newest.row - get(old.len - (self.period - 1)).row == self.period - 1);
        if !full { return Ok(None); }
        if math.nans != 0 { return Ok(Some(f64::NAN)); }
        if math.positive != 0 || math.negative != 0 {
            return Ok(Some(composition.project_infinities(row, at).unwrap_or(f64::NAN)));
        }
        Ok(Some(projected))
    }
}

#[cfg(test)]
mod standard_deviation_tests {
    use super::*;

    #[test]
    fn multiplied_standard_deviation_keeps_a_flat_window_at_zero_after_rescaling() {
        let spec = WindowSpec::new(2, 1, WindowKind::StandardDeviation {
            multiplier: f64::INFINITY,
            ddof: 0,
        });
        let row = |i| Sample::new(i, &[Some(f64::MAX)]);
        let mut math = Math { len: 2, seen: 2, flat: 2, exact: ExactMath::for_window(spec, true), ..Math::default() };
        math.account(row(0), spec, true);
        math.account(row(1), spec, true);
        let budget = volas_numeric::SpillBudget::new(0);
        let workspace = crate::raw::codec_test_support::workspace();
        assert_eq!(spec.project(math, row(1), Clock::Observations, &[], &budget, &workspace, row).unwrap(), Some(0.0));
    }
}
