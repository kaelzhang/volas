//! Retained inputs and the mathematical checkpoints of the rolling volume and ROC kernels.

use volas_numeric::state_words::decode_unsigned;
use super::{Math, Numerator, Sample, WindowKind, WindowSpec, Words};
use crate::guard::{Order, Slide};
use volas_numeric::exact::Csum;
use crate::raw::indicators as raw;
use crate::raw::kernels::clock;
use crate::resume::activity::{Deferred, RowInput, read_deferred};
use crate::resume::{IndicatorCursor, read_optional_row, write_optional_row};
use volas_core::materialization::AdmittedWorkspace;
use volas_core::{NanPolicy, Result};
use crate::Clock;

#[derive(Clone, Copy)]
pub(in crate::resume) enum Rolling {
    Chaikin(usize),
    VolumeRatio(usize),
    Coppock { period: usize, lags: [usize; 2] },
    MoneyFlow(usize),
    Kst,
    AccelerationBand { period: usize, upper: bool },
    IntradayMomentum(usize),
    EaseOfMovement(usize),
    UltimateOscillator([usize; 3]),
    WilliamsVariableAccumulationDistribution(usize),
    Beta(usize),
}

impl Rolling {
    pub(in crate::resume) const CLOSE_WORDS: usize = 5;
    pub(super) const MAX_WORDS: usize = 3 * crate::guard::Slide::<2>::STATE;
    pub(in crate::resume) fn window(self) -> Option<WindowSpec> {
        let (reach, slots) = match self {
            Self::Chaikin(period) => (period, 4),
            Self::VolumeRatio(period) => (period.checked_add(1)?, 2),
            Self::Coppock { period, lags } => (period.checked_add(lags[0].max(lags[1]))?, 1),
            Self::MoneyFlow(period) => (period.checked_add(1)?, 4),
            Self::Kst => (raw::KST_FIRST + 1, 1),
            Self::AccelerationBand { period, .. } | Self::IntradayMomentum(period) => (period, 2),
            Self::EaseOfMovement(period) => (period.checked_add(1)?, 3),
            Self::UltimateOscillator(periods) => (periods.into_iter().max()?, 4),
            Self::WilliamsVariableAccumulationDistribution(period) => (period, 5),
            Self::Beta(period) => (period.checked_add(1)?, 2),
        };
        Some(WindowSpec::new(reach, slots, WindowKind::Rolling(self)))
    }

    pub(in crate::resume) fn prior_prices(self) -> std::ops::Range<usize> {
        match self {
            Self::VolumeRatio(_) => 0..1,
            Self::MoneyFlow(_) => 0..3,
            Self::EaseOfMovement(_) => 0..2,
            _ => 0..0,
        }
    }

    pub(in crate::resume) fn input(self, row: RowInput<'_>, has_price: bool, clock: Clock, policy: NanPolicy) -> Result<[Option<f64>; 8]> {
        let (slots, prices) = match self {
            Self::VolumeRatio(_) => (2, 1),
            Self::MoneyFlow(_) => (4, 3),
            Self::EaseOfMovement(_) => (3, 2),
            Self::UltimateOscillator(_) => unreachable!("ultimate oscillator has its own close stage"),
            _ => return row.joint(self.window().expect("validated rolling window").slots, policy),
        };
        if clock == Clock::Observations && !row.complete(slots, policy) {
            return Ok([None; 8]);
        }
        let mut input = [None; 8];
        let found = if prices == 1 {
            row.read([0], policy)?.map(|[close]| { input[0] = Some(close); })
        } else if prices == 2 {
            row.read([0, 1], policy)?.map(|prices| input[..2].copy_from_slice(&prices.map(Some)))
        } else {
            row.read([0, 1, 2], policy)?.map(|prices| input[..3].copy_from_slice(&prices.map(Some)))
        };
        if found.is_none() { return Ok(input); }
        if has_price {
            input[slots - 1] = row.read([slots - 1], policy)?.map(|[volume]| volume);
        } else {
            // The first bar contributes a price for the next comparison.
            input[slots - 1] = Some(0.0);
        }
        Ok(input)
    }

    pub(in crate::resume) fn ultimate_input(
        absolute: usize, input: RowInput<'_>, clock: Clock, policy: NanPolicy,
        words: &[f64],
    ) -> Result<([Option<f64>; 4], [f64; Self::CLOSE_WORDS])> {
        let mut endpoint = Self::read_close(words).ok_or_else(crate::resume::invalid_state)?;
        let bar = if clock == Clock::Positions {
            // The preceding physical slot supplies only its close.
            let close = input.deferred(2, policy);
            let prior = clock::advance_bar(&mut endpoint, absolute, close, clock);
            read_deferred([input.deferred(0, policy), input.deferred(1, policy), close, prior], policy)?
        } else {
            let current = input.read([0, 1, 2], policy)?;
            let close = current.map(|[_, _, close]| Deferred::Number(close));
            let prior = clock::advance_bar(&mut endpoint, absolute, close, clock);
            current.zip(prior).map(|([high, low, close], prior)| {
                Ok::<_, volas_core::VolasError>([high, low, close, prior.read(policy)?])
            }).transpose()?
        };
        let mut next = [0.0; Self::CLOSE_WORDS];
        if let Some((row, close)) = endpoint {
            write_optional_row(Some(row), &mut next[..3]);
            close.write(&mut next[3..]);
        }
        Ok((bar.map_or([None; 4], |values| values.map(Some)), next))
    }

    fn read_close(words: &[f64]) -> Option<Option<(usize, Deferred)>> {
        if let Some(row) = read_optional_row(&words[..3])? {
            Some(Some((row, Deferred::restore(words[3..].try_into().ok()?)?)))
        } else {
            super::super::zero(&words[3..]).then_some(None)
        }
    }

    pub(super) fn inspect_close(words: [f64; Self::CLOSE_WORDS], cursor: IndicatorCursor) -> bool {
        Self::read_close(&words).is_some_and(|close| close.is_none_or(|(row, _)| {
            cursor.range().contains(&row) && cursor.last_observation.is_none_or(|term| term <= row)
        }))
    }

    pub(super) fn words(self) -> usize {
        match self {
            Self::Chaikin(_) => raw::CMF_STATE_WORDS,
            Self::VolumeRatio(_) => raw::VR_STATE_WORDS,
            Self::Coppock { .. } => raw::COPPOCK_STATE_WORDS,
            Self::MoneyFlow(_) => raw::MFI_SLIDE_WORDS,
            Self::Kst => raw::KST_STATE_WORDS,
            Self::AccelerationBand { .. } | Self::EaseOfMovement(_) | Self::WilliamsVariableAccumulationDistribution(_) => crate::guard::Slide::<1>::STATE,
            Self::IntradayMomentum(_) => crate::guard::Slide::<2>::STATE,
            Self::UltimateOscillator(_) => 3 * crate::guard::Slide::<2>::STATE,
            Self::Beta(_) => raw::BETA_STATE,
        }
    }

    pub(super) fn inspect(self, words: Words<'_>, math: Math, cursor: IndicatorCursor, clock: Clock, get: impl Fn(usize) -> Sample) -> bool {
        let mut buffer = [0.0; Self::MAX_WORDS];
        let state = &mut buffer[..words.len];
        words.copy(state);
        if math.seen == 0 { return super::super::zero(state); }
        let sum_words = Slide::<1>::STATE;
        let first = math.seen - math.len;
        let bar = |j| {
            if (first..math.seen).contains(&j) {
                get(j - first).values.map(|value| value.unwrap_or(f64::NAN))
            } else {
                [f64::NAN; 8]
            }
        };
        let close = |j| bar(j)[0];
        let seen = math.seen;
        let full = Order::AddDrop;
        let trailing = Order::AddReadDrop;
        match self {
            Self::Chaikin(period) => {
                let bar = |j| { let [a, b, c, d, ..] = bar(j); [a, b, c, d] };
                raw::cmf_checkpoint_matches(period, seen, bar, state)
            }
            Self::VolumeRatio(period) => raw::vr_state_admits(period, state)
                && state.chunks_exact(sum_words).enumerate().all(|(channel, sum)| {
                    matches_slide::<1>(sum, full, period, seen, |j| {
                        [raw::vr_term_at(|i| { let [c, v, ..] = bar(i); [c, v] }, j)[channel]]
                    })
                }),
            Self::Coppock { period, lags } => raw::coppock_checkpoint_matches(period, lags, seen, close, state),
            Self::Kst => raw::kst_checkpoint_matches(seen, close, state),
            Self::MoneyFlow(period) => raw::mfi_state_admits(period, state)
                && matches_slide::<2>(state, full, period, seen - 1, |j| {
                    let [h, l, c, v, ..] = bar(j + 1);
                    let [ph, pl, pc, ..] = bar(j);
                    raw::mfi_flow_at([h, l, c], [ph, pl, pc], v)
                }),
            Self::AccelerationBand { period, upper } => raw::accbands_band_state_admits(period, state)
                && matches_slide::<1>(state, full, period, seen, |j| {
                    let [high, low, ..] = bar(j);
                    [raw::accband_edge::<false>(high, low, upper)]
                }),
            Self::IntradayMomentum(period) => raw::imi_state_admits(period, state)
                && matches_slide::<2>(state, trailing, period, seen, |j| {
                    let [open, close, ..] = bar(j);
                    raw::imi_term(open, close)
                }),
            Self::EaseOfMovement(period) => raw::emv_state_admits(period, state)
                && matches_slide::<1>(state, full, period, seen, |j| {
                    if j == 0 { return [f64::NAN]; }
                    let [high, low, volume, ..] = bar(j);
                    let [prior_high, prior_low, ..] = bar(j - 1);
                    [raw::emv_term_at([high, low, prior_high, prior_low, volume])]
                }),
            Self::UltimateOscillator(periods) => raw::ultosc_state_admits(periods, state)
                && state.chunks_exact(Slide::<2>::STATE).zip(periods).all(|(leg, period)| {
                    matches_slide::<2>(leg, trailing, period, seen, |j| {
                        let [high, low, close, prior, ..] = bar(j);
                        raw::ultosc_term_at([high, low, close, prior])
                    })
                }),
            Self::WilliamsVariableAccumulationDistribution(period) => raw::wvad_checkpoint_matches(period, seen, |j| {
                let [o, h, l, c, v, ..] = bar(j);
                [o, h, l, c, v]
            }, state),
            Self::Beta(period) => raw::beta_checkpoint_matches(period, seen, math.len, cursor.history_start, clock, |i| {
                let [x, y, ..] = bar(i);
                (get(i - first).row, [x, y])
            }, state),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn step(
        self, spec: WindowSpec, previous: Math, next: Math, newest: Sample, clock: Clock,
        history_start: usize, get: impl Fn(usize) -> Sample, current: &[f64], candidate: &mut [f64],
        workspace: &AdmittedWorkspace, resident: u128,
    ) -> Result<Option<f64>> {
        volas_numeric::fma_dispatch! {
        #[allow(clippy::too_many_arguments)]
        fn step_rolling(
            rolling: Rolling, spec: WindowSpec, previous: Math, next: Math, newest: Sample, clock: Clock,
            history_start: usize, get: impl Fn(usize) -> Sample, current: &[f64], candidate: &mut [f64],
            workspace: &AdmittedWorkspace, resident: u128,
        ) -> Result<Option<f64>> {
        let row = previous.seen;
        let sample = |j: usize| {
            if j == row { return newest; }
            let back = row - j;
            if back <= previous.len { return get(previous.len - back); }
            Sample::new(newest.row, &[])
        };
        let bar = |j| {
            sample(j).values.map(|value| value.unwrap_or(f64::NAN))
        };
        let value = match rolling {
            Rolling::Chaikin(period) => raw::cmf_step_at(|j| { let [a, b, c, d, ..] = bar(j); [a, b, c, d] }, period, row, current, candidate, workspace, resident)?,
            Rolling::VolumeRatio(period) => raw::vr_step_at(|j| {
                let [close, volume, ..] = bar(j);
                [close, volume]
            }, period, row, current, candidate, workspace, resident)?,
            Rolling::Coppock { period, lags } => raw::coppock_step_at(|j| bar(j)[0],
                period, lags, row, current, candidate, workspace, resident)?,
            Rolling::Kst => raw::kst_step_at::<false>(|j| bar(j)[0], row, current, candidate, workspace, resident)?,
            Rolling::MoneyFlow(period) => raw::mfi_step_at(|j| {
                let [a, b, c, d, ..] = bar(j);
                [a, b, c, d]
            }, period, row, current, candidate, workspace, resident)?,
            Rolling::AccelerationBand { period, upper } => {
                let spill = crate::admission::admit_wide_spill(period, workspace, resident)?;
                raw::accbands_step_at(period, upper, row, |j| {
                    let [high, low, ..] = bar(j);
                    [high, low]
                }, current, candidate, &spill, workspace)?
            }
            Rolling::IntradayMomentum(period) => raw::imi_step_at(period, row, |j| {
                let [open, close, ..] = bar(j);
                [open, close]
            }, current, candidate, workspace, resident)?,
            Rolling::EaseOfMovement(period) => raw::emv_step_at(period, row, |j| {
                let [high, low, volume, ..] = bar(j);
                let [prior_high, prior_low, ..] = bar(j - 1);
                [high, low, prior_high, prior_low, volume]
            }, current, candidate, workspace, resident)?,
            Rolling::UltimateOscillator(periods) => raw::ultosc_step_at(periods, row + 1, |j| {
                let [high, low, close, prior, ..] = bar(j - 1);
                [high, low, close, prior]
            }, current, candidate, workspace, resident)?,
            Rolling::WilliamsVariableAccumulationDistribution(period) => raw::wvad_step_at(period, row, |j| {
                let [open, high, low, close, volume, ..] = bar(j);
                [open, high, low, close, volume]
            }, current, candidate, workspace, resident)?,
            Rolling::Beta(period) => {
                let first = if clock == Clock::Positions {
                    first_matching(row + 1 - next.len, row, |j| newest.row - sample(j).row == row - j)
                } else {
                    0
                };
                raw::beta_step_at(period, row, first, |j| {
                    let [x, y, ..] = bar(j);
                    [x, y]
                }, current, candidate, |j, _| {
                    // The return belongs to the position immediately before its ending price.
                    let position = |t| sample(first + t + 1).row - 1;
                    let absolute = position(j);
                    let boundary = (absolute - absolute % period).max(history_start);
                    let rebuild = j == 0 || position(j - 1) < boundary;
                    // A continuous suffix gives the anchor directly. Otherwise select
                    // the first retained return in this absolute anchor interval.
                    let retained = (row - previous.len).saturating_sub(first);
                    let lo = j.saturating_sub(absolute - boundary).max(retained);
                    (first_matching(lo, j, |t| position(t) >= boundary), rebuild)
                }, workspace, resident)?
            }
        };
        if next.len != spec.period { return Ok(None); }
        let first = sample(row + 1 - next.len).row;
        if clock == Clock::Positions && newest.row - first != spec.period - 1 { return Ok(None); }
        if next.gaps != 0 {
            if let Rolling::Coppock { period, lags } = rolling {
                let start = row + 1 - period;
                let present = [0, lags[0], lags[1]].into_iter().all(|lag| {
                    (start - lag..=row - lag).all(|index| sample(index).values[0].is_some())
                });
                return Ok(value.filter(|_| present));
            }
            let first = row + 1 - next.len;
            let compare_prices = match rolling {
                Rolling::VolumeRatio(_) => 1,
                Rolling::MoneyFlow(_) => 3,
                Rolling::EaseOfMovement(_) => 2,
                _ => spec.slots,
            };
            let all_present = (first..=row).all(|j| {
                let slots = if j == first { compare_prices } else { spec.slots };
                sample(j).values[..slots].iter().all(Option::is_some)
            });
            if !all_present { return Ok(None); }
        }
        Ok(value)
        }
        }
        step_rolling(self, spec, previous, next, newest, clock, history_start, get, current, candidate, workspace, resident)
    }
}

/// Authenticate the count and every exact channel from the terms held between steps.
pub(crate) fn matches_slide<const K: usize>(
    words: &[f64], order: Order, period: usize, seen: usize, term: impl Fn(usize) -> [f64; K],
) -> bool {
    matches_fallible_slide(words, order, period, seen, |row| Some(term(row)))
}

pub(crate) fn matches_fallible_slide<const K: usize>(
    words: &[f64], order: Order, period: usize, seen: usize, mut term: impl FnMut(usize) -> Option<[f64; K]>,
) -> bool {
    if Slide::<K>::from_state_for(order, period, words).is_none()
        || decode_unsigned(words[K * Csum::STATE + 1]) != Some(seen)
    {
        return false;
    }
    let held = if matches!(order, Order::AddReadDrop) { period - 1 } else { period };
    let mut expected = [Numerator::default(); K];
    let mut bad = 0;
    for row in seen.saturating_sub(held)..seen {
        let Some(values) = term(row) else { return false; };
        if values.iter().all(|value| value.is_finite()) {
            for (total, value) in expected.iter_mut().zip(values) {
                total.add_product(value, 1);
            }
        } else {
            bad += 1;
        }
    }
    decode_unsigned(words[K * Csum::STATE]) == Some(bad)
        && expected.iter().zip(words.chunks_exact(Csum::STATE)).all(|(total, words)| {
            total.matches_sum(Csum::from_state(words).expect("validated slide channel"))
        })
}

fn first_matching(mut lo: usize, mut hi: usize, matches: impl Fn(usize) -> bool) -> usize {
    if matches(lo) { return lo; }
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if matches(mid) { hi = mid; } else { lo = mid + 1; }
    }
    lo
}

#[cfg(test)]
mod tests {
    use crate::resume::{IndicatorCodec, IndicatorKernel};
    use volas_core::{MaterializationPlan, MemoryBudget};
    use crate::{Clock, IndicatorOptions};

    #[test]
    fn beta_restarts_adjacent_returns_after_a_position_jump() {
        let clock = Clock::Positions;
        let options = IndicatorOptions { window_clock: clock, ..IndicatorOptions::default() };
        let codec = IndicatorCodec::new(IndicatorKernel::Beta { period: 2 }, options).unwrap();
        let mut plan = MaterializationPlan::new("beta position jump", 1);
        let slot = plan.push_workspace(0, 1 << 20);
        let mut _b = MemoryBudget::host_default(); let mut _s = _b.scope();
        let mut admitted = plan.admit(&mut _s).unwrap();
        let storage = admitted.workspace(slot).unwrap();
        admitted.finish(); _s.commit();

        let mut live = codec.start(0, &storage).unwrap();
        for row in 0..14 {
            let x = row as f64;
            codec.advance_row(&mut live, row, &[Some(1.0 + x * x), Some(2.0 + x)], clock, &storage).unwrap();
        }
        let mut fresh = codec.start(40, &storage).unwrap();
        for (row, x) in (40..43).zip([3.0, 4.0, 5.0]) {
            let bar = [Some(1.0 + x * x), Some(2.0 + x)];
            let crate::resume::StepOutcome::Value(actual) = codec.advance_row(&mut live, row, &bar, clock, &storage).unwrap() else {
                panic!("unexpected rescale decline");
            };
            let crate::resume::StepOutcome::Value(expected) = codec.advance_row(&mut fresh, row, &bar, clock, &storage).unwrap() else {
                panic!("unexpected rescale decline");
            };
            assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits), "row {row}");
            assert_eq!(actual.is_some(), row == 42);
        }
    }
}
