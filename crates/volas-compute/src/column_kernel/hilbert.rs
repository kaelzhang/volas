use volas_core::{Column, MemoryBudget, Result};
use crate::IndicatorOptions;

use crate::column_kernel::admit;
use crate::missing::{classify_row, validate_inputs, KernelClock, KernelRow};
use crate::raw::indicators::hilbert::{
    mama_step, DcPhase, HilbertLine, HtCoreState, ITrend, MamaState, TrendMode, TrendModeRun,
    CORE_STATE_LEN, DCPHASE_STATE_LEN, DEG2RAD, MAMA_STATE_LEN, SMOOTH_PRICE_SIZE,
};
use crate::state_words::{read_u32, Words};

impl HilbertLine {
    pub(crate) fn pair(
        self,
        price: &Column,
        options: IndicatorOptions,
        budget: &mut MemoryBudget,
    ) -> Result<(Column, Column)> {
        let [first, second] = self.evaluate(price, [0, 1], options, budget)?;
        Ok((first, second))
    }

    fn evaluate<const N: usize>(
        self,
        price: &Column,
        lines: [usize; N],
        options: IndicatorOptions,
        budget: &mut MemoryBudget,
    ) -> Result<[Column; N]> {
        let len = price.len();
        validate_inputs(
            &[price],
            &(0..len),
            KernelClock::Recursive,
            options.nan_policy,
        )?;
        admit(budget, |workspace| {
            let mut stage = HilbertActivity::new(self);
            let mut values: [Option<volas_core::materialization::AdmittedVec<f64>>; N] = std::array::from_fn(|_| None);
            for slot in &mut values {
                *slot = Some(workspace.vec(len)?);
            }
            let mut values = values.map(|slot| slot.expect("initialized Hilbert values"));
            let mut validity = crate::column_kernel::AdmittedValidity::new(len, workspace)?;
            for row in 0..len {
                let value = match classify_row(&[price], row, options.nan_policy) {
                    KernelRow::Gap => None,
                    _ => stage.advance(price.get_f64(row)),
                };
                validity.push(value.is_some());
                for (destination, line) in values.iter_mut().zip(lines) {
                    destination.try_push(value.map_or(0.0, |value| value[line]), workspace)?;
                }
            }
            let validity = validity.finish(workspace)?;
            let mut result: [Option<Column>; N] = std::array::from_fn(|_| None);
            for (destination, values) in result.iter_mut().zip(values) {
                *destination = Some(crate::column_kernel::f64_column_from_admitted(values, validity.clone(), workspace)?);
            }
            Ok(result.map(|column| column.expect("each Hilbert line was written")))
        })
    }
}

#[derive(Clone)]
pub struct HilbertActivity {
    line: HilbertLine,
    prices: [f64; SMOOTH_PRICE_SIZE],
    used: usize,
    seen: usize,
    core: Option<HtCoreState>,
    phase: DcPhase,
    trend: ITrend,
    mode: TrendMode,
    adaptive: MamaState,
    input_scale: volas_numeric::scale::ScalePower,
    poisoned: bool,
}

/// The live discriminator cannot be represented in the requested price units.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct MamaScaleDeclined;

impl HilbertActivity {
    pub(crate) fn new(line: HilbertLine) -> Self {
        Self {
            line,
            prices: [0.0; SMOOTH_PRICE_SIZE],
            used: 0,
            seen: 0,
            core: None,
            phase: DcPhase::new(),
            trend: ITrend::default(),
            mode: TrendMode::default(),
            adaptive: MamaState::default(),
            input_scale: volas_numeric::scale::ScalePower::PLAIN,
            poisoned: false,
        }
    }

    pub(crate) fn mama_wide(&self) -> volas_numeric::wide::Wide {
        if self.poisoned {
            volas_numeric::wide::Wide::NAN
        } else {
            self.adaptive
                .scale
                .to_wide(self.adaptive.mama)
                .scale_pow2(-self.input_scale.exponent())
        }
    }

    const HEAD: usize = 3 + SMOOTH_PRICE_SIZE + volas_numeric::scale::ScalePower::WORDS;
    pub(crate) const MAX_WORDS: usize = Self::HEAD + TrendModeRun::STATE_LEN;

    fn payload_words(line: HilbertLine) -> usize {
        match line {
            HilbertLine::DcPeriod | HilbertLine::Phasor => CORE_STATE_LEN,
            HilbertLine::DcPhase | HilbertLine::Sine => CORE_STATE_LEN + DCPHASE_STATE_LEN,
            HilbertLine::TrendLine => CORE_STATE_LEN + ITrend::STATE_LEN,
            HilbertLine::TrendMode => TrendModeRun::STATE_LEN,
            HilbertLine::Mama { .. } => MAMA_STATE_LEN,
        }
    }

    pub(crate) fn word_len(line: HilbertLine) -> usize {
        Self::HEAD + Self::payload_words(line)
    }

    pub(crate) fn write(&self, words: &mut [f64]) {
        words.fill(0.0);
        words[0] = self.seen as f64;
        if self.poisoned {
            words[1] = 2.0;
            return;
        }
        words[2] = self.used as f64;
        words[3..3 + self.used].copy_from_slice(&self.prices[..self.used]);
        words[3 + SMOOTH_PRICE_SIZE..Self::HEAD].copy_from_slice(&self.input_scale.encode());
        if let Some(core) = &self.core {
            words[1] = 1.0;
            let (core_words, tail) = words[Self::HEAD..].split_at_mut(CORE_STATE_LEN);
            core.write_state(core_words);
            match self.line {
                HilbertLine::DcPeriod | HilbertLine::Phasor => {}
                HilbertLine::Sine | HilbertLine::DcPhase => self.phase.write_state(tail),
                HilbertLine::TrendLine => tail.copy_from_slice(&self.trend.words()),
                HilbertLine::Mama { .. } => tail.copy_from_slice(&self.adaptive.words()),
                HilbertLine::TrendMode => {
                    let (phase, tail) = tail.split_at_mut(DCPHASE_STATE_LEN);
                    self.phase.write_state(phase);
                    let (trend, mode) = tail.split_at_mut(ITrend::STATE_LEN);
                    trend.copy_from_slice(&self.trend.words());
                    mode.copy_from_slice(&[
                        f64::from(self.mode.days_in_trend),
                        self.mode.prev_phase,
                        self.mode.sine,
                        self.mode.lead,
                    ]);
                }
            }
        }
    }

    pub(crate) fn read(line: HilbertLine, words: Words<'_>, max_seen: usize) -> Option<Self> {
        if words.len != Self::word_len(line) {
            return None;
        }
        let mut state = Self::new(line);
        let (start, lookback) = line.start_and_lookback();
        let seen = read_u32(words.get(0))? as usize;
        let tag = read_u32(words.get(1))?;
        let used = read_u32(words.get(2))? as usize;
        let trend = matches!(line, HilbertLine::TrendLine | HilbertLine::TrendMode);
        if seen > max_seen.min(lookback + 1) || (seen == 0) != (max_seen == 0) {
            return None;
        }
        let used_max = if trend {
            if seen == lookback + 1 {
                max_seen.min(SMOOTH_PRICE_SIZE)
            } else {
                seen.min(SMOOTH_PRICE_SIZE)
            }
        } else if seen <= start {
            seen
        } else {
            4
        };
        state.seen = seen;
        let payload = words.sub(Self::HEAD, Self::payload_words(line));
        match tag {
            2 if seen != 0 && words.sub(2, words.len - 2).is_zero() => {
                state.poisoned = true;
                return Some(state);
            }
            0 if seen <= start && used == seen && payload.is_zero() => {}
            1 if seen > start
                && used <= used_max
                && used
                    >= (if trend {
                        seen.min(SMOOTH_PRICE_SIZE)
                    } else {
                        4
                    }) =>
            {
                let mut buffer = [0.0; TrendModeRun::STATE_LEN];
                let source = &mut buffer[..payload.len];
                payload.copy(source);
                let (core, _) = source.split_first_chunk::<CORE_STATE_LEN>()?;
                state.core = Some(HtCoreState::deserialize_in::<false>(core)?);
                let mut offset = CORE_STATE_LEN;
                match line {
                    HilbertLine::DcPeriod | HilbertLine::Phasor => {}
                    HilbertLine::Sine | HilbertLine::DcPhase => {
                        state.phase = DcPhase::from_state_in::<false>(source, &mut offset)?
                    }
                    HilbertLine::TrendLine => {
                        state.trend = ITrend::from_state_in::<false>(source, &mut offset)?
                    }
                    HilbertLine::Mama { .. } => {
                        state.adaptive = MamaState::read_in::<false>(&source[offset..])?
                    }
                    HilbertLine::TrendMode => {
                        state.phase = DcPhase::from_state_in::<false>(source, &mut offset)?;
                        state.trend = ITrend::from_state_in::<false>(source, &mut offset)?;
                        let &[days, prev_phase, sine, lead] = &source[offset..] else {
                            return None;
                        };
                        let days_in_trend = i32::try_from(read_u32(days)?).ok()?;
                        let unit = |value: f64| value.is_nan() || (-1.0..=1.0).contains(&value);
                        if !unit(sine) || !unit(lead) {
                            return None;
                        }
                        state.mode = TrendMode {
                            days_in_trend,
                            prev_phase,
                            sine,
                            lead,
                        };
                    }
                }
            }
            _ => return None,
        }
        state.used = used;
        state.prices = words.array(3);
        use volas_numeric::scale::ScalePower;
        state.input_scale =
            ScalePower::decode(&words.array::<{ ScalePower::WORDS }>(3 + SMOOTH_PRICE_SIZE))?;
        if !state.input_scale.is_plain()
            && (!matches!(line, HilbertLine::Mama { .. })
                || state.input_scale != ScalePower::LOWERED
                || used == 0)
        {
            return None;
        }
        if state.prices[..used].iter().any(|v| v.is_nan())
            || !crate::state_words::zero(&state.prices[used..])
        {
            return None;
        }
        Some(state)
    }

    pub(crate) fn advance_mama_wide(
        &mut self,
        price: volas_numeric::wide::Wide,
    ) -> std::result::Result<Option<volas_numeric::wide::Wide>, MamaScaleDeclined> {
        use volas_numeric::scale::ScalePower;
        let desired = if self.poisoned || !price.is_finite() {
            self.input_scale
        } else if price.value().is_infinite() {
            ScalePower::LOWERED
        } else if self.input_scale == ScalePower::LOWERED {
            let limit = self.input_scale.input(f64::from_bits((1023 + 1012) << 52));
            let fits = |value: f64| value.abs() <= limit;
            if self.prices[..self.used].iter().copied().all(fits)
                && self
                    .core
                    .as_ref()
                    .is_none_or(|core| core.within_magnitude(limit))
                && fits(self.adaptive.value(false))
                && fits(self.adaptive.value(true))
            {
                ScalePower::PLAIN
            } else {
                self.input_scale
            }
        } else {
            self.input_scale
        };
        if desired != self.input_scale {
            let change = (desired.exponent() - self.input_scale.exponent()) as i32;
            if let Some(core) = &mut self.core {
                core.rescale_units(change).ok_or(MamaScaleDeclined)?;
            }
            for value in self.prices[..self.used]
                .iter_mut()
                .chain([&mut self.adaptive.mama, &mut self.adaptive.fama])
            {
                *value = volas_numeric::ieee::shift(*value, change);
            }
            self.input_scale = desired;
        }
        Ok(self
            .advance(price.at(-desired.exponent()))
            .map(|_| self.mama_wide()))
    }

    pub(crate) fn advance(&mut self, price: f64) -> Option<[f64; 2]> {
        let (start, lookback) = self.line.start_and_lookback();
        let seen = self.seen;
        self.seen = (seen + 1).min(lookback + 1);
        self.poisoned |= price.is_nan();
        if self.poisoned {
            return (seen >= lookback).then_some([f64::NAN; 2]);
        }
        let trend = matches!(self.line, HilbertLine::TrendLine | HilbertLine::TrendMode);
        let capacity = if trend {
            self.prices.len()
        } else if self.core.is_none() {
            start + 1
        } else {
            4
        };
        if self.used == capacity {
            self.prices.copy_within(1..capacity, 0);
            self.used -= 1;
        }
        let today = self.used;
        self.prices[today] = price;
        self.used += 1;
        if seen < start {
            return None;
        }
        let core = self
            .core
            .get_or_insert_with(|| HtCoreState::seed(&self.prices[..=today], start));
        let bar = core.step(&self.prices[..=today], today);
        let result = match self.line {
            HilbertLine::DcPeriod => [bar.smooth_period, 0.0],
            HilbertLine::Phasor => [
                bar.price_units.unscale(bar.i1),
                bar.price_units.unscale(bar.q1),
            ],
            HilbertLine::DcPhase => [self.phase.bar(bar), 0.0],
            HilbertLine::Sine => {
                let phase = self.phase.bar(bar);
                [(phase * DEG2RAD).sin(), ((phase + 45.0) * DEG2RAD).sin()]
            }
            HilbertLine::TrendLine => {
                let value = bar
                    .price_units
                    .unscale(self.trend.push(&self.prices, today, bar));
                if value.is_nan() {
                    self.poisoned = true;
                }
                [value, 0.0]
            }
            HilbertLine::TrendMode => {
                let phase = self.phase.bar(bar);
                let trend = self.trend.push(&self.prices, today, bar);
                if phase.is_nan()
                    || bar.smooth_period.is_nan()
                    || bar.smoothed.is_nan()
                    || trend.is_nan()
                {
                    self.poisoned = true;
                    [f64::NAN, 0.0]
                } else {
                    [
                        f64::from(
                            self.mode
                                .decide(phase, bar.smooth_period, bar.smoothed, trend),
                        ),
                        0.0,
                    ]
                }
            }
            HilbertLine::Mama {
                fast_limit,
                slow_limit,
            } => {
                mama_step(&bar, price, fast_limit, slow_limit, &mut self.adaptive);
                [self.adaptive.value(false), self.adaptive.value(true)]
            }
        };
        if self.used > 4 && !trend {
            self.prices.copy_within(self.used - 4..self.used, 0);
            self.used = 4;
        }
        (seen >= lookback).then_some(result)
    }
}
