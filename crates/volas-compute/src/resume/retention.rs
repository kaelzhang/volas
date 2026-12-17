//! Participation proofs shared by indicator execution and continuation.

use volas_core::{Column, MemoryBudget, NanPolicy, Result, VolasError};

use super::{Body, Clock, IndicatorCodec, IndicatorInput, IndicatorKernel, IndicatorOptions, IndicatorState, MaStage, StageSpecs, invalid_state};
use crate::raw::indicators as ind;

/// Retention and exactness bounds for a bound indicator over a supplied prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HistoryNeed {
    pub earliest_exact_row: Option<usize>,
    pub retain_from: usize,
    pub first_mark: Option<usize>,
}

fn observation_retain_from(
    columns: &[&Column],
    origin: usize,
    local_end: usize,
    count: usize,
    nan_policy: NanPolicy,
) -> usize {
    if count == 0 {
        return origin + local_end;
    }
    let mut seen = 0usize;
    for r in (0..local_end).rev() {
        if crate::missing::classify_row(columns, r, nan_policy) != crate::missing::KernelRow::Gap {
            seen += 1;
            if seen == count {
                return origin + r;
            }
        }
    }
    origin
}

impl IndicatorCodec {
    pub fn required_history(
        &self,
        input: IndicatorInput<'_>,
        row: usize,
        state: Option<&IndicatorState>,
    ) -> Result<HistoryNeed> {
        if input.columns.len() != self.kernel.inputs() {
            return Err(VolasError::Shape("incorrect number of indicator operands".into()));
        }
        let len = input.columns.first().map_or(0, |column| column.len());
        if input.columns.iter().any(|column| column.len() != len) {
            return Err(VolasError::Shape("indicator operand lengths differ".into()));
        }
        let input_end = input.origin.checked_add(len).ok_or_else(invalid_state)?;
        if row < input.origin || row > input_end {
            return Err(VolasError::Shape("invalid indicator history row".into()));
        }
        if let Some(st) = state {
            self.require_state(st)?;
        }
        let local_end = row - input.origin;
        let first_mark = if local_end == 0 {
            None
        } else if let IndicatorKernel::MovingAverage(stage) = self.kernel {
            if stage.kind().is_ema() && self.clock() == Clock::Observations {
                let (period, _) = stage.parameters();
                let col = input.columns[0];
                if !col.validity().has_nulls() && self.options.nan_policy != NanPolicy::Omit {
                    (period <= local_end).then(|| input.origin + period)
                } else {
                    (0..local_end)
                        .filter(|&r| crate::missing::classify_row(&[col], r, self.options.nan_policy) != crate::missing::KernelRow::Gap)
                        .nth(period - 1)
                        .map(|r| input.origin + r + 1)
                }
            } else {
                Some(input.origin + 1)
            }
        } else {
            Some(input.origin + 1)
        };

        if let Some(st) = state {
            if !matches!(&st.body, Body::TtmSqueeze) {
                if let Some(specs @ StageSpecs::Mavp { .. }) = self.kernel.stage_specs() {
                    let lanes = match &st.body {
                        Body::MavpWarmup(_) => 0,
                        Body::MavpCovered(covered) => covered.seeded_lanes(),
                        Body::Bank { .. } => specs.len(),
                        _ => 0,
                    };
                    let retain_from = match MavpHistory::for_lanes(specs, self.options, lanes) {
                        MavpHistory::Complete => st.next_row().min(row),
                        MavpHistory::DormantRecursive => input.origin,
                        MavpHistory::FinitePositions(lb) => row.saturating_sub(lb).max(input.origin),
                        MavpHistory::FiniteObservations(lb) => {
                            observation_retain_from(input.columns, input.origin, local_end, lb, self.options.nan_policy)
                        }
                    };
                    return Ok(HistoryNeed {
                        earliest_exact_row: Some(st.next_row().min(row)),
                        retain_from,
                        first_mark,
                    });
                }
                let at = st.next_row().min(row);
                return Ok(HistoryNeed {
                    earliest_exact_row: Some(at),
                    retain_from: at,
                    first_mark,
                });
            }
        }

        if let IndicatorKernel::TtmSqueeze { period, on, .. } = self.kernel {
            if on {
                let (earliest_exact_row, retain_from) = if self.options.window_clock == Clock::Observations
                    && self.options.nan_policy == NanPolicy::Omit
                {
                    let obs = SqueezeObservations::new([input.columns[0], input.columns[1], input.columns[2]], period);
                    let rel = obs.earliest(0..local_end, period);
                    let earliest = (rel != usize::MAX).then(|| input.origin + rel);
                    let mut min_r = local_end;
                    obs.frontier(0..local_end, period, |r| min_r = min_r.min(r));
                    (earliest, input.origin + min_r)
                } else if self.options.window_clock == Clock::Observations {
                    let rel = crate::missing::observation_end(input.columns, 0..local_end, period, self.options.nan_policy);
                    let earliest = (rel != usize::MAX).then(|| input.origin + rel);
                    let retain = observation_retain_from(input.columns, input.origin, local_end, period, self.options.nan_policy);
                    (earliest, retain)
                } else {
                    let earliest = (local_end >= period).then(|| input.origin + period);
                    let retain = row.saturating_sub(period).max(input.origin);
                    (earliest, retain)
                };
                return Ok(HistoryNeed { earliest_exact_row, retain_from, first_mark });
            } else {
                let lb = 2 * period.saturating_sub(1);
                let (earliest_exact_row, retain_from) = if self.options.window_clock == Clock::Observations {
                    let rel = crate::missing::observation_end(input.columns, 0..local_end, lb, self.options.nan_policy);
                    let earliest = (rel != usize::MAX).then(|| input.origin + rel);
                    let retain = observation_retain_from(input.columns, input.origin, local_end, lb, self.options.nan_policy);
                    (earliest, retain)
                } else {
                    let earliest = (local_end >= lb).then(|| input.origin + lb);
                    let retain = row.saturating_sub(lb).max(input.origin);
                    (earliest, retain)
                };
                return Ok(HistoryNeed { earliest_exact_row, retain_from, first_mark });
            }
        }

        if let Some(lb) = self.kernel.finite_lookback() {
            let earliest_exact_row = if lb == 0 {
                Some(input.origin)
            } else if !self.kernel.uses_observation_clock(self.options) {
                (local_end >= lb).then(|| input.origin + lb)
            } else {
                let mut budget = MemoryBudget::host_default();
                let rel = self.kernel.earliest_exact_row(input.columns, 0..local_end, lb, self.options, &mut budget)?;
                (rel != usize::MAX).then(|| input.origin + rel)
            };
            let retain_from = if lb == 0 {
                row
            } else if !self.kernel.uses_observation_clock(self.options) {
                row.saturating_sub(lb).max(input.origin)
            } else {
                observation_retain_from(input.columns, input.origin, local_end, lb, self.options.nan_policy)
            };
            return Ok(HistoryNeed { earliest_exact_row, retain_from, first_mark });
        }

        Ok(HistoryNeed {
            earliest_exact_row: (input.origin == 0).then_some(0),
            retain_from: input.origin,
            first_mark,
        })
    }
}

#[derive(Clone, Copy)]
pub(super) enum MavpHistory {
    DormantRecursive,
    FiniteObservations(usize),
    FinitePositions(usize),
    Complete,
}

impl MavpHistory {
    pub(super) fn for_lanes(specs: StageSpecs, options: IndicatorOptions, lanes: usize) -> Self {
        if lanes == specs.len() { return Self::Complete; }
        let (_, max, kind) = super::mavp::parameters(specs);
        if !kind.is_finite() { return Self::DormantRecursive; }
        let lookback = MaStage::from_kind(max, kind).expect("validated MAVP period").lookback();
        match options.window_clock {
            Clock::Observations => Self::FiniteObservations(lookback),
            Clock::Positions => Self::FinitePositions(lookback),
        }
    }
}

/// Whether a generated range advances the observation-clock ATR under Omit.
#[inline]
pub(crate) fn range_participates(range: f64) -> bool {
    !range.is_nan()
}

/// The raw observation and generated-range clocks of Squeeze containment.
#[doc(hidden)]
pub struct SqueezeObservations<'a> {
    inputs: [&'a volas_core::Column; 3],
    period: usize,
}

impl<'a> SqueezeObservations<'a> {
    pub fn new(inputs: [&'a volas_core::Column; 3], period: usize) -> Self {
        Self { inputs, period }
    }

    fn rows(&self, rows: std::ops::Range<usize>) -> impl DoubleEndedIterator<Item = usize> + '_ {
        rows.filter(|&row| {
            crate::missing::classify_row(&self.inputs, row, volas_core::NanPolicy::Omit)
                != crate::missing::KernelRow::Gap
        })
    }

    fn range_at(&self, row: usize, previous: usize) -> bool {
        let [high, low, close] = self.inputs;
        range_participates(ind::projected_true_range([
            high.get_f64(row), low.get_f64(row), close.get_f64(previous),
        ]))
    }

    /// Upper bound for close observations, prior true ranges and their witnesses.
    pub fn frontier_limit(period: usize, closes: usize) -> usize {
        closes.saturating_add(period.saturating_sub(1).saturating_mul(2))
    }

    /// First position after a prefix that supplies both warm-up clocks.
    pub fn earliest(&self, rows: std::ops::Range<usize>, closes: usize) -> usize {
        let need_ranges = closes.saturating_sub(1).max(self.period.saturating_sub(1));
        let mut previous = None;
        let mut ranges = 0;
        for (index, row) in self.rows(rows).enumerate() {
            if previous.is_some_and(|previous| self.range_at(row, previous)) {
                ranges += 1;
            }
            if index + 1 >= closes && ranges >= need_ranges {
                return row + 1;
            }
            previous = Some(row);
        }
        usize::MAX
    }

    /// Emit a bounded raw-coordinate representation in reverse order.
    ///
    /// Keep each participating range together with its immediate close witness.
    /// A hole inside this range suffix can contain only omitted ranges. Such a
    /// range has equal infinite high and low and remains omitted for every
    /// preceding close. This makes the retained raw rows equivalent on replay.
    pub fn frontier(
        &self, rows: std::ops::Range<usize>, closes: usize, mut push: impl FnMut(usize),
    ) {
        let mut closes = closes;
        let mut ranges = self.period.saturating_sub(1);
        let mut newer = None;
        let mut last = None;
        let mut keep = |row| {
            if last != Some(row) {
                push(row);
                last = Some(row);
            }
        };
        for row in self.rows(rows).rev() {
            let mut witness = false;
            if ranges != 0 {
                if let Some(newer) = newer.filter(|&newer| self.range_at(newer, row)) {
                    keep(newer);
                    ranges -= 1;
                    witness = true;
                }
            }
            if witness || closes != 0 {
                keep(row);
            }
            closes = closes.saturating_sub(1);
            if closes == 0 && ranges == 0 {
                break;
            }
            newer = Some(row);
        }
    }
}
