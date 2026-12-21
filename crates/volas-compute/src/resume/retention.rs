//! Participation proofs shared by indicator execution and continuation.

use volas_core::budget::BudgetArg;
use volas_core::{Column, NanPolicy, PhysicalRow, Result, VolasError};

use super::{
    Body, Clock, IndicatorCodec, IndicatorInput, IndicatorKernel, IndicatorOptions, IndicatorState,
    MaStage, StageSpecs, invalid_state,
};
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

fn squeeze_range_at(inputs: [&Column; 3], row: usize, previous: usize) -> bool {
    let [high, low, close] = inputs;
    crate::missing::range_participates(ind::projected_true_range([
        high.get_f64(row),
        low.get_f64(row),
        close.get_f64(previous),
    ]))
}

fn squeeze_earliest_and_retain(
    inputs: [&Column; 3],
    origin: usize,
    local_end: usize,
    period: usize,
) -> (Option<usize>, usize) {
    let rows = || {
        (0..local_end).filter(|&row| {
            crate::missing::classify_row(&inputs, row, NanPolicy::Omit) != crate::missing::KernelRow::Gap
        })
    };
    let need_ranges = period.saturating_sub(1);
    let mut previous = None;
    let mut ranges = 0;
    let mut earliest = None;
    for (index, row) in rows().enumerate() {
        if previous.is_some_and(|prev| squeeze_range_at(inputs, row, prev)) {
            ranges += 1;
        }
        if index + 1 >= period && ranges >= need_ranges {
            earliest = Some(origin + row + 1);
            break;
        }
        previous = Some(row);
    }

    let mut closes = period;
    let mut rem_ranges = period.saturating_sub(1);
    let mut newer = None;
    let mut min_r = local_end;
    for row in rows().rev() {
        let mut witness = false;
        if rem_ranges != 0 {
            if let Some(n) = newer.filter(|&n| squeeze_range_at(inputs, n, row)) {
                min_r = min_r.min(n);
                rem_ranges -= 1;
                witness = true;
            }
        }
        if witness || closes != 0 {
            min_r = min_r.min(row);
        }
        closes = closes.saturating_sub(1);
        if closes == 0 && rem_ranges == 0 {
            break;
        }
        newer = Some(row);
    }
    (earliest, origin + min_r)
}

impl IndicatorCodec {
    pub fn required_history(
        &self,
        input: IndicatorInput<'_>,
        row: PhysicalRow,
        state: Option<&IndicatorState>,
        budget: &mut impl BudgetArg,
    ) -> Result<HistoryNeed> {
        let mut budget = budget.ar7_budget(); // M26 compat
        let origin = input.origin.0;
        let row = row.0;
        if input.columns.len() != self.kernel.inputs() {
            return Err(VolasError::Shape("incorrect number of indicator operands".into()));
        }
        let len = input.columns.first().map_or(0, |column| column.len());
        if input.columns.iter().any(|column| column.len() != len) {
            return Err(VolasError::Shape("indicator operand lengths differ".into()));
        }
        let input_end = origin.checked_add(len).ok_or_else(invalid_state)?;
        if row < origin || row > input_end {
            return Err(VolasError::Shape("invalid indicator history row".into()));
        }
        if let Some(st) = state {
            self.require_state(st)?;
        }
        let local_end = row - origin;
        let first_mark = if local_end == 0 {
            None
        } else if let IndicatorKernel::MovingAverage(stage) = self.kernel {
            if stage.kind().is_ema() && self.clock() == Clock::Observations {
                let (period, _) = stage.parameters();
                let col = input.columns[0];
                if !col.validity().has_nulls() && self.options.nan_policy != NanPolicy::Omit {
                    (period <= local_end).then(|| origin + period)
                } else {
                    (0..local_end)
                        .filter(|&r| crate::missing::classify_row(&[col], r, self.options.nan_policy) != crate::missing::KernelRow::Gap)
                        .nth(period - 1)
                        .map(|r| origin + r + 1)
                }
            } else {
                Some(origin + 1)
            }
        } else {
            Some(origin + 1)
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
                        MavpHistory::DormantRecursive => origin,
                        MavpHistory::FinitePositions(lb) => row.saturating_sub(lb).max(origin),
                        MavpHistory::FiniteObservations(lb) => {
                            observation_retain_from(input.columns, origin, local_end, lb, self.options.nan_policy)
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
                    squeeze_earliest_and_retain(
                        [input.columns[0], input.columns[1], input.columns[2]],
                        origin,
                        local_end,
                        period,
                    )
                } else if self.options.window_clock == Clock::Observations {
                    let rel = crate::missing::observation_end(input.columns, 0..local_end, period, self.options.nan_policy);
                    let earliest = (rel != usize::MAX).then(|| origin + rel);
                    let retain = observation_retain_from(input.columns, origin, local_end, period, self.options.nan_policy);
                    (earliest, retain)
                } else {
                    let earliest = (local_end >= period).then(|| origin + period);
                    let retain = row.saturating_sub(period).max(origin);
                    (earliest, retain)
                };
                return Ok(HistoryNeed { earliest_exact_row, retain_from, first_mark });
            } else {
                let lb = 2 * period.saturating_sub(1);
                let (earliest_exact_row, retain_from) = if self.options.window_clock == Clock::Observations {
                    let rel = crate::missing::observation_end(input.columns, 0..local_end, lb, self.options.nan_policy);
                    let earliest = (rel != usize::MAX).then(|| origin + rel);
                    let retain = observation_retain_from(input.columns, origin, local_end, lb, self.options.nan_policy);
                    (earliest, retain)
                } else {
                    let earliest = (local_end >= lb).then(|| origin + lb);
                    let retain = row.saturating_sub(lb).max(origin);
                    (earliest, retain)
                };
                return Ok(HistoryNeed { earliest_exact_row, retain_from, first_mark });
            }
        }

        if let Some(lb) = self.kernel.finite_lookback() {
            let earliest_exact_row = if lb == 0 {
                Some(origin)
            } else if !self.kernel.uses_observation_clock(self.options) {
                (local_end >= lb).then(|| origin + lb)
            } else {
                let rel = self.kernel.earliest_exact_row(input.columns, 0..local_end, lb, self.options, &mut budget)?;
                (rel != usize::MAX).then(|| origin + rel)
            };
            let retain_from = if lb == 0 {
                row
            } else if !self.kernel.uses_observation_clock(self.options) {
                row.saturating_sub(lb).max(origin)
            } else {
                observation_retain_from(input.columns, origin, local_end, lb, self.options.nan_policy)
            };
            return Ok(HistoryNeed { earliest_exact_row, retain_from, first_mark });
        }

        Ok(HistoryNeed {
            earliest_exact_row: (origin == 0).then_some(0),
            retain_from: origin,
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
        if lanes == specs.len() {
            return Self::Complete;
        }
        let (_, max, kind) = super::mavp::parameters(specs);
        if !kind.is_finite() {
            return Self::DormantRecursive;
        }
        let lookback = MaStage::from_kind(max, kind).expect("validated MAVP period").lookback();
        match options.window_clock {
            Clock::Observations => Self::FiniteObservations(lookback),
            Clock::Positions => Self::FinitePositions(lookback),
        }
    }
}
