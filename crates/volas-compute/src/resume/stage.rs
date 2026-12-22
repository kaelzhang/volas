//! Stage specifications, stage state, and bank allocation and advancement.

use std::ops::{Deref, DerefMut, Range};

use volas_core::budget::{try_box, MemoryHold, MemoryReservation, OwnerDescriptor, OwnerId};
use volas_core::Result;
use crate::buf::HeldVec;
use crate::Clock;

use super::classic::Streak;
use super::ring::{Window, WindowKind, WindowSpec};
use super::stochastic_momentum::Momentum;
use super::{
    capacity_error, mass_cascade, pipeline, ring, Body, IndicatorCursor,
    IndicatorOptions, Projection, StageSpec, StageSpecs, StageState, Words, MAMA_STAGE,
};
use super::gain_loss::GainLossActivity;
use super::hilbert::HilbertActivity;
use crate::raw::indicators::{FiniteKind, MaKind, MaStage, RecursiveKind};
use crate::raw::smoothing::{SmoothingCodec, Stage};

/// Fallibly allocated `Box<T>` paired with its AR7 [`MemoryHold`] and [`OwnerId`].
///
/// Field order is load-bearing (AR7 §5.2): `value` drops strictly BEFORE `_hold` refunds.
pub(super) struct HeldBox<T> {
    value: Box<T>,
    _hold: MemoryHold,
    owner_id: OwnerId,
}

impl<T> HeldBox<T> {
    pub(super) fn try_new(value: T, res: &mut MemoryReservation, role: &'static str) -> Result<Self> {
        let bytes = size_of::<T>() as u64;
        if bytes > 0 {
            res.try_grow(u128::from(bytes), role)?;
        }
        let boxed = match try_box(value, role) {
            Ok(boxed) => boxed,
            Err(err) => {
                if bytes > 0 {
                    res.shrink(bytes);
                }
                return Err(err);
            }
        };
        let hold = if bytes == 0 {
            MemoryHold::empty()
        } else {
            match res
                .carve_retained(bytes, role)
                .and_then(MemoryReservation::into_hold)
            {
                Ok(hold) => hold,
                Err(err) => {
                    // AR7 §5.2: drop heap payload strictly BEFORE shrinking `res`.
                    drop(boxed);
                    res.shrink(bytes);
                    return Err(err);
                }
            }
        };
        Ok(Self {
            value: boxed,
            _hold: hold,
            owner_id: OwnerId::next(),
        })
    }

    #[inline]
    pub(super) const fn allocated_bytes() -> u128 {
        size_of::<T>() as u128
    }

    #[inline]
    pub(super) fn collect_owner(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        crate::buf::collect_hold_owner(self.owner_id, &self._hold, size_of::<T>() as u64, out)
    }
}

impl<T> Deref for HeldBox<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.value
    }
}

impl<T> DerefMut for HeldBox<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.value
    }
}

impl StageSpecs {
    pub(super) fn start_bank(self, rows: usize, res: &mut MemoryReservation) -> Result<Body> {
        let mut stages = HeldVec::try_alloc(self.len(), res, "indicator stage bank")?;
        let candidates = HeldVec::try_alloc(self.len(), res, "indicator stage candidates")?;
        for index in 0..self.len() {
            stages.try_push(self.at(index).for_prefix(rows).start(res)?, res, "indicator stage bank")?;
        }
        let (stages, stages_hold) = stages.into_parts();
        let (candidates, candidates_hold) = candidates.into_parts();
        Ok(Body::Bank {
            stages,
            candidates,
            _holds: [stages_hold, candidates_hold],
            owner_ids: [OwnerId::next(), OwnerId::next()],
        })
    }

    pub(super) fn len(self) -> usize {
        match self {
            Self::One(_) => 1,
            Self::Ppo(_) => 2,
            Self::Mavp {
                min_period,
                max_period,
                ..
            } => max_period - min_period + 1,
        }
    }

    pub(super) fn decode_bank(
        self,
        rows: usize,
        words: Words<'_>,
        cursor: IndicatorCursor,
        res: &mut MemoryReservation,
    ) -> Result<Body> {
        let mut stages = HeldVec::try_alloc(self.len(), res, "indicator stage bank")?;
        let candidates = HeldVec::try_alloc(self.len(), res, "indicator stage candidates")?;
        let mut offset = 0usize;
        for index in 0..self.len() {
            let spec = self.at_prefix(index, rows);
            let width = spec.word_len()?;
            if offset + width > words.len {
                return Err(super::invalid_state());
            }
            stages.try_push(spec.decode(words.sub(offset, width), cursor, res)?, res, "indicator stage bank")?;
            offset += width;
        }
        if offset != words.len {
            return Err(super::invalid_state());
        }
        let (stages, stages_hold) = stages.into_parts();
        let (candidates, candidates_hold) = candidates.into_parts();
        Ok(Body::Bank {
            stages,
            candidates,
            _holds: [stages_hold, candidates_hold],
            owner_ids: [OwnerId::next(), OwnerId::next()],
        })
    }

    pub(super) fn advance(
        self,
        values: &[Option<f64>],
        observed: bool,
        mut step: impl FnMut(usize, StageSpec, Option<f64>) -> super::StepResult<Option<Projection>>,
    ) -> super::StepResult<Option<f64>> {
        let value = if observed { values[0] } else { None };
        match self {
            Self::One(spec) => Ok(step(0, spec, value)?.map(|projection| projection.value)),
            Self::Ppo(_) => {
                let fast = step(0, self.at(0), value)?;
                let slow = step(1, self.at(1), value)?;
                Ok(fast.zip(slow).map(|(fast, slow)| fast.percentage(slow)))
            }
            Self::Mavp {
                min_period,
                max_period,
                ..
            } => {
                let selector = if observed { values[1] } else { None };
                let selected = selector
                    .and_then(|value| crate::params::mavp_period(value, min_period, max_period))
                    .map_or(0, |period| period - min_period);
                let value = if selector.is_some_and(f64::is_nan) {
                    Some(f64::NAN)
                } else {
                    value
                };
                let mut result = None;
                let mut ready = true;
                for index in 0..self.len() {
                    let output = step(index, self.at(index), value)?;
                    ready &= output.is_some();
                    if index == selected {
                        result = output.map(|projection| projection.value);
                    }
                }
                Ok(if observed && ready {
                    if selector.is_some_and(f64::is_nan) {
                        Some(f64::NAN)
                    } else {
                        result
                    }
                } else {
                    None
                })
            }
        }
    }

    fn enveloped(self) -> bool {
        !matches!(self, Self::One(_))
    }

    pub(super) fn sizes(self, rows: usize) -> Result<(usize, u128)> {
        let resident = if self.enveloped() {
            self.len() as u128 * (size_of::<StageState>() + size_of::<pipeline::Update>()) as u128
        } else {
            0
        };
        if let Self::Mavp {
            min_period,
            max_period,
            matype,
        } = self
        {
            let count = self.len() as u128;
            // Each bank has either uniform stage widths or widths linear in
            // period, plus the finite window's packed validity track.
            let (words, bytes) = if matype.is_windowed() {
                ring::bank_sizes(min_period, max_period, matype)?
            } else {
                let identity = usize::from(min_period == 1);
                let (first_words, first_bytes) = if identity == 1 {
                    (self.at(0).word_len()? as u128, self.at(0).live_bytes())
                } else {
                    (0, 0)
                };
                let remaining = count - identity as u128;
                if remaining == 0 {
                    return Ok((first_words as usize, resident + first_bytes));
                }
                let first = self.at(identity);
                let first_width = first.word_len()? as u128;
                let first_bytes_at_period = first.live_bytes();
                let last = self.at(self.len() - 1);
                let sum = |a: u128, b: u128| {
                    remaining
                        .checked_mul(a + b)
                        .map(|value| value / 2)
                        .ok_or_else(capacity_error)
                };
                (
                    first_words + sum(first_width, last.word_len()? as u128)?,
                    first_bytes + sum(first_bytes_at_period, last.live_bytes())?,
                )
            };
            return Ok((
                usize::try_from(words).map_err(|_| capacity_error())?,
                resident.checked_add(bytes).ok_or_else(capacity_error)?,
            ));
        }
        let mut words = 0usize;
        let mut bytes = resident;
        for index in 0..self.len() {
            let spec = self.at(index).for_prefix(rows);
            words = words
                .checked_add(spec.word_len()?)
                .ok_or_else(capacity_error)?;
            bytes += spec.live_bytes();
        }
        Ok((words, bytes))
    }

    pub(super) fn at_prefix(self, index: usize, rows: usize) -> StageSpec {
        let spec = self.at(index);
        if matches!(self, Self::Ppo(_)) {
            spec.for_prefix(rows)
        } else {
            spec
        }
    }

    pub(super) fn supports_recursive_position_clock(self) -> bool {
        match self {
            Self::One(spec) => spec.supports_recursive_position_clock(),
            Self::Ppo(stages) => {
                (0..stages.len()).all(|i| self.at(i).supports_recursive_position_clock())
            }
            Self::Mavp {
                max_period, matype, ..
            } => !(matype.is_mama() && max_period > 1),
        }
    }

    pub(super) fn at(self, index: usize) -> StageSpec {
        match self {
            Self::One(spec) => spec,
            Self::Ppo(stages) => {
                let stage = stages[index];
                if stage.parameters().0 == 1 {
                    // The other recursive leg carries any permanent NaN poison.
                    StageSpec::Window(WindowSpec::new(1, 1, WindowKind::Average(FiniteKind::Sma)))
                } else {
                    StageSpec::ma_with_precision(stage, true).bank()
                }
            }
            Self::Mavp {
                min_period, matype, ..
            } => StageSpec::ma(
                MaStage::from_kind(min_period + index, matype).expect("validated MAVP selector"),
            )
            .bank(),
        }
    }
}

impl StageSpec {
    pub(super) fn supports_recursive_position_clock(self) -> bool {
        !matches!(self, Self::Mama | Self::Streak)
    }

    pub(super) fn observes(self, values: &[Option<f64>]) -> bool {
        values.iter().all(Option::is_some)
    }

    pub(super) fn ma(stage: MaStage) -> Self {
        Self::ma_with_precision(stage, false)
    }

    pub(super) fn ma_with_precision(stage: MaStage, extended: bool) -> Self {
        let (period, _) = stage.parameters();
        match stage.kind() {
            MaKind::Recursive(kind) => match kind.cascade_stages() {
                Some(stages) => Self::Smooth {
                    codec: SmoothingCodec::ema(period),
                    kind,
                    stages,
                    rounded: !extended && matches!(kind, RecursiveKind::Dema | RecursiveKind::Tema),
                    extended: extended || kind.is_t3(),
                },
                None if kind == RecursiveKind::Kama => Self::Window(WindowSpec::new(
                    period.saturating_add(1),
                    1,
                    WindowKind::Kama,
                )),
                None => Self::Mama,
            },
            MaKind::Finite(kind) => Self::Window(WindowSpec::new(period, 1, WindowKind::Average(kind))),
        }
    }

    pub(super) fn bank(self) -> Self {
        match self {
            Self::Window(spec) => Self::Window(spec.bank_average()),
            _ => self,
        }
    }

    pub(super) fn for_prefix(self, rows: usize) -> Self {
        if let Self::Window(spec) = self {
            Self::Window(spec.for_prefix(rows))
        } else {
            self
        }
    }

    pub(super) fn word_len(self) -> Result<usize> {
        match self {
            Self::Smooth { stages, .. } => Ok(stages * Stage::WORDS),
            Self::Mama => Ok(HilbertActivity::word_len(MAMA_STAGE)),
            Self::MassCascade => Ok(2 * Stage::WORDS),
            Self::Initialized { .. } => Ok(Stage::WORDS),
            Self::Streak => Ok(Streak::WORDS),
            Self::GainLoss(_) => Ok(GainLossActivity::WORDS),
            Self::Momentum(_) => Ok(Momentum::WORDS),
            Self::Window(spec) => spec.word_len(None),
        }
    }

    pub(super) const fn smooth_live_bytes() -> u128 {
        HeldBox::<[Stage; 6]>::allocated_bytes()
    }

    pub(super) fn live_bytes(self) -> u128 {
        match self {
            Self::Smooth { .. } | Self::MassCascade => Self::smooth_live_bytes(),
            Self::Mama => HeldBox::<HilbertActivity>::allocated_bytes(),
            Self::Initialized { .. }
            | Self::Streak
            | Self::GainLoss(_)
            | Self::Momentum(_) => 0,
            Self::Window(spec) => spec.live_bytes(None),
        }
    }

    pub(super) fn start(self, res: &mut MemoryReservation) -> Result<StageState> {
        Ok(match self {
            Self::Smooth { codec, kind, .. } => {
                StageState::smooth([Stage::cascade(codec, kind.is_t3()); 6], res)?
            }
            Self::Mama => StageState::mama(HilbertActivity::new(MAMA_STAGE), res)?,
            Self::MassCascade => StageState::smooth([Stage::periodic(mass_cascade()); 6], res)?,
            Self::Initialized { period, init } => {
                StageState::Initialized(Stage::initialized(period, init))
            }
            Self::Streak => StageState::Streak(Streak::default()),
            Self::GainLoss(_) => StageState::GainLoss(GainLossActivity::new()),
            Self::Momentum(period) => StageState::Momentum(Momentum::new(period)),
            Self::Window(spec) => StageState::Window(Box::new(Window::new(spec, None, res)?)),
        })
    }

    fn read_smooth_stages(self, words: Words<'_>, cursor: IndicatorCursor) -> Result<[Stage; 6]> {
        match self {
            Self::Smooth {
                codec,
                kind,
                stages: count,
                ..
            } => {
                let mut stages = [Stage::cascade(codec, kind.is_t3()); 6];
                let mut end = cursor
                    .last_observation
                    .map_or(cursor.history_start, |row| row + 1);
                for (i, slot) in stages.iter_mut().enumerate().take(count) {
                    let range = cursor.history_start..end;
                    let stage = self
                        .read_smooth(&words.array::<{ Stage::WORDS }>(i * Stage::WORDS), &range)
                        .ok_or_else(super::invalid_state)?;
                    if i == 0 && stage.last_observation() != cursor.last_observation {
                        return Err(super::invalid_state());
                    }
                    end = stage
                        .last_observation()
                        .map_or(cursor.history_start, |row| row + 1);
                    *slot = stage;
                }
                Ok(stages)
            }
            Self::MassCascade => {
                let first = self
                    .read_smooth(&words.array::<{ Stage::WORDS }>(0), &cursor.range())
                    .ok_or_else(super::invalid_state)?;
                let second = self
                    .read_smooth(&words.array::<{ Stage::WORDS }>(Stage::WORDS), &cursor.range())
                    .ok_or_else(super::invalid_state)?;
                if first.last_observation() != cursor.last_observation
                    || second.last_observation() > first.last_observation()
                    || (second.last_observation().is_some() && first.seed_remaining() != 0)
                {
                    return Err(super::invalid_state());
                }
                let mut stages = [Stage::periodic(mass_cascade()); 6];
                stages[0] = first;
                stages[1] = second;
                Ok(stages)
            }
            _ => unreachable!("smoothing stage specification"),
        }
    }

    fn read_mama(words: Words<'_>, cursor: IndicatorCursor) -> Result<HilbertActivity> {
        let maximum = cursor
            .last_observation
            .map_or(0, |row| row - cursor.history_start + 1);
        HilbertActivity::read(MAMA_STAGE, words, maximum).ok_or_else(super::invalid_state)
    }

    pub(super) fn inspect(self, words: Words<'_>, cursor: IndicatorCursor) -> bool {
        match self {
            Self::Window(spec) => spec.inspect(words, cursor, None, crate::Clock::Observations),
            Self::Smooth { .. } | Self::MassCascade => {
                self.read_smooth_stages(words, cursor).is_ok()
            }
            Self::Mama => Self::read_mama(words, cursor).is_ok(),
            Self::Initialized { period, init } => Stage::read_initialized(
                period,
                init,
                &words.array::<{ Stage::WORDS }>(0),
                cursor.last_observation,
            )
            .is_some(),
            Self::Streak => Streak::read(words.array(0), cursor).is_some(),
            Self::GainLoss(codec) => GainLossActivity::read(codec, words, cursor).is_some(),
            Self::Momentum(period) => Momentum::read(period, words, cursor).is_some(),
        }
    }

    pub(super) fn decode(
        self,
        words: Words<'_>,
        cursor: IndicatorCursor,
        res: &mut MemoryReservation,
    ) -> Result<StageState> {
        match self {
            Self::Window(spec) => {
                let window = Window::decode(spec, None, words, cursor, crate::Clock::Observations, res)?;
                Ok(StageState::Window(Box::new(window)))
            }
            Self::Smooth { .. } | Self::MassCascade => {
                let stages = self.read_smooth_stages(words, cursor)?;
                StageState::smooth(stages, res)
            }
            Self::Mama => {
                let activity = Self::read_mama(words, cursor)?;
                StageState::mama(activity, res)
            }
            Self::Initialized { period, init } => {
                let stage = Stage::read_initialized(
                    period,
                    init,
                    &words.array::<{ Stage::WORDS }>(0),
                    cursor.last_observation,
                )
                .ok_or_else(super::invalid_state)?;
                Ok(StageState::Initialized(stage))
            }
            Self::Streak => {
                let state =
                    Streak::read(words.array(0), cursor).ok_or_else(super::invalid_state)?;
                Ok(StageState::Streak(state))
            }
            Self::GainLoss(codec) => {
                let activity = GainLossActivity::read(codec, words, cursor)
                    .ok_or_else(super::invalid_state)?;
                Ok(StageState::GainLoss(activity))
            }
            Self::Momentum(period) => {
                let activity =
                    Momentum::read(period, words, cursor).ok_or_else(super::invalid_state)?;
                Ok(StageState::Momentum(activity))
            }
        }
    }

    pub(super) fn smooth(codec: SmoothingCodec, extended: bool) -> Self {
        Self::Smooth {
            codec,
            kind: RecursiveKind::Ema,
            stages: 1,
            rounded: false,
            extended,
        }
    }

    pub(super) fn smooth_codec(self) -> SmoothingCodec {
        match self {
            Self::Smooth { codec, .. } => codec,
            _ => unreachable!("smoothing specification"),
        }
    }

    pub(super) fn read_smooth(self, words: &[f64], range: &Range<usize>) -> Option<Stage> {
        match self {
            Self::Smooth {
                codec,
                kind,
                extended,
                ..
            } => Stage::read(codec, words, range, kind.is_t3(), extended),
            Self::MassCascade => Stage::read(mass_cascade(), words, range, false, true),
            _ => unreachable!("smoothing specification"),
        }
    }
}

impl StageState {
    pub(super) fn smooth(stages: [Stage; 6], res: &mut MemoryReservation) -> Result<Self> {
        Ok(Self::Smooth(HeldBox::try_new(
            stages,
            res,
            "indicator smoothing stage",
        )?))
    }

    pub(super) fn mama(activity: HilbertActivity, res: &mut MemoryReservation) -> Result<Self> {
        Ok(Self::Mama(HeldBox::try_new(
            activity,
            res,
            "indicator MAMA stage",
        )?))
    }

    pub(super) fn allocated_bytes(&self) -> u128 {
        match self {
            Self::Smooth(_) => HeldBox::<[Stage; 6]>::allocated_bytes(),
            Self::Mama(_) => HeldBox::<HilbertActivity>::allocated_bytes(),
            Self::Window(window) => window.allocated_bytes(),
            Self::Initialized(_)
            | Self::Streak(_)
            | Self::GainLoss(_)
            | Self::Momentum(_) => 0,
        }
    }

    pub(super) fn collect_owners(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        match self {
            Self::Smooth(stages) => stages.collect_owner(out),
            Self::Mama(activity) => activity.collect_owner(out),
            Self::Window(window) => window.collect_owners(out),
            Self::Initialized(_)
            | Self::Streak(_)
            | Self::GainLoss(_)
            | Self::Momentum(_) => Ok(()),
        }
    }

    pub(super) fn can_copy_from(&self, src: &Self) -> bool {
        match (self, src) {
            (Self::Smooth(_), Self::Smooth(_))
            | (Self::Mama(_), Self::Mama(_))
            | (Self::Initialized(_), Self::Initialized(_))
            | (Self::Streak(_), Self::Streak(_))
            | (Self::GainLoss(_), Self::GainLoss(_))
            | (Self::Momentum(_), Self::Momentum(_)) => true,
            (Self::Window(d), Self::Window(s)) => d.can_copy_from(s),
            _ => false,
        }
    }

    pub(super) fn copy_from(&mut self, src: &Self) -> bool {
        match (self, src) {
            (Self::Smooth(d), Self::Smooth(s)) => { **d = **s; true }
            (Self::Mama(d), Self::Mama(s)) => { (**d).clone_from(s); true }
            (Self::Initialized(d), Self::Initialized(s)) => { *d = *s; true }
            (Self::Streak(d), Self::Streak(s)) => { *d = *s; true }
            (Self::GainLoss(d), Self::GainLoss(s)) => { d.clone_from(s); true }
            (Self::Momentum(d), Self::Momentum(s)) => { *d = *s; true }
            (Self::Window(d), Self::Window(s)) => d.copy_from(s),
            _ => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn advance(
        &mut self,
        spec: StageSpec,
        cursor: IndicatorCursor,
        absolute: usize,
        value: Option<f64>,
        clock: Clock,
        options: IndicatorOptions,
        res: &mut MemoryReservation,
    ) -> Result<Option<Projection>> {
        Ok(match (self, spec) {
            (Self::Smooth(stages), spec @ StageSpec::Smooth { .. }) => {
                let Some(value) = value else {
                    return Ok(None);
                };
                let mut next = **stages;
                let output = pipeline::advance_smooth(
                    &mut next,
                    spec,
                    absolute,
                    volas_numeric::wide::Wide::of(value),
                    clock,
                    options.nan_policy,
                )?;
                **stages = next;
                output
            }
            (Self::Mama(activity), StageSpec::Mama) => value.and_then(|value| {
                activity
                    .advance(value)
                    .map(|values| Projection::wide(values[0], activity.mama_wide()))
            }),
            (Self::Window(window), StageSpec::Window(spec)) => window
                .advance(
                    spec,
                    None,
                    cursor,
                    absolute,
                    &[value],
                    options.window_clock,
                    clock,
                    res,
                )?
                .map(Projection::value),
            _ => unreachable!("stage and mathematical state have the same specification"),
        })
    }

    pub(super) fn write(&self, spec: StageSpec, words: &mut [f64]) {
        match (self, spec) {
            (Self::Smooth(stages), StageSpec::Smooth { .. } | StageSpec::MassCascade) => {
                for (stage, words) in stages.iter().zip(words.chunks_exact_mut(Stage::WORDS)) {
                    stage.write(words);
                }
            }
            (Self::Mama(activity), StageSpec::Mama) => activity.write(words),
            (Self::Initialized(stage), StageSpec::Initialized { .. }) => stage.write(words),
            (Self::Streak(state), StageSpec::Streak) => state.write(words),
            (Self::GainLoss(activity), StageSpec::GainLoss(_)) => activity.write(words),
            (Self::Momentum(activity), StageSpec::Momentum(_)) => activity.write(words),
            (Self::Window(window), StageSpec::Window(spec)) => window.write(spec, words),
            _ => unreachable!("stage and mathematical state have the same specification"),
        }
    }
}
