use volas_core::NanPolicy;
use crate::Clock;

use crate::missing::KernelRow;
use volas_core::missing::{CellFact, joint_cell_fact};

/// A directive advances on the intersection of its operands' validity.
/// Classify the intersection before applying NaN policy so a gap wins.
#[inline]
pub(crate) fn participation(
    operands: impl IntoIterator<Item = CellFact>, policy: NanPolicy,
) -> KernelRow {
    crate::missing::participation(joint_cell_fact(operands), policy)
}

/// Read a stage's preceding endpoint on its window clock.
#[inline]
pub(crate) fn lagged<T>(previous: Option<(usize, T)>, row: usize, clock: Clock) -> Option<T> {
    previous
        .filter(|(prior, _)| clock == Clock::Observations || prior.checked_add(1) == Some(row))
        .map(|(_, value)| value)
}

/// Carry the endpoint of an admitted row and return the preceding endpoint.
#[inline]
pub(crate) fn advance_bar<T: Copy>(
    previous: &mut Option<(usize, T)>, row: usize, current: Option<T>, clock: Clock,
) -> Option<T> {
    let prior = lagged(*previous, row, clock);
    if current.is_some() || clock == Clock::Positions {
        *previous = current.map(|value| (row, value));
    }
    prior
}

#[inline]
pub(crate) fn elapsed(clock: Clock, row: usize, previous: Option<usize>, initial: usize) -> usize {
    match clock {
        Clock::Observations => 1,
        Clock::Positions => previous.map_or(initial, |previous| row - previous),
    }
}
