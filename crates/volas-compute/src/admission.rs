//! Unified memory admission and spill-budget helpers for compute kernels.

use volas_core::{Result, VolasError, materialization::AdmittedWorkspace};
use volas_numeric::{SpillBudget, SpillExhausted, window::{SlidingQuotientSum, SlidingWideSum, WideWindowError}};

/// Map a [`SpillExhausted`] failure to a [`VolasError::Memory`] reporting the
/// workspace's real parent budget cap and cap source.
#[cold]
#[inline(never)]
pub(crate) fn spill_error(
    workspace: &AdmittedWorkspace,
    role: &str,
    _err: SpillExhausted,
) -> VolasError {
    workspace.over_budget_for_spill(role, 1)
}

/// Map a [`WideWindowError`] failure to a [`VolasError`], reporting the
/// workspace's real parent budget cap and cap source on spill exhaustion.
#[cold]
#[inline(never)]
pub(crate) fn wide_window_error(
    workspace: &AdmittedWorkspace,
    role: &str,
    err: WideWindowError,
) -> VolasError {
    match err {
        WideWindowError::Memory => workspace.over_budget_for_spill(role, 1),
        WideWindowError::Invalid => VolasError::Value(format!("invalid {role} window")),
    }
}

/// Reserve the spill of an indicator's exact linear window before recovery begins.
pub(crate) fn sum_recovery_budget(
    input: &[f64],
    period: usize,
    workspace: &AdmittedWorkspace,
    resident: u128,
) -> Result<SpillBudget> {
    Ok(SpillBudget::new(workspace.remaining_for(
        input.len().min(period),
        resident,
    )?))
}

pub(crate) fn lazy_sum_recovery<'a>(
    slot: &'a std::cell::OnceCell<Result<SpillBudget>>,
    rows: usize,
    workspace: &AdmittedWorkspace,
    resident: u128,
) -> Result<&'a SpillBudget> {
    slot.get_or_init(|| workspace.remaining_for(rows, resident).map(SpillBudget::new))
        .as_ref()
        .map_err(Clone::clone)
}

/// Admit and construct `N` compact `SlidingWideSum` rings under `workspace`,
/// charging `live + N * compact_storage(period)` against `workspace.remaining_for`.
pub(crate) fn admit_wide_rings<const N: usize>(
    period: usize,
    workspace: &AdmittedWorkspace,
    live: u128,
    role: &'static str,
) -> Result<([SlidingWideSum; N], u128)> {
    let over = || workspace.over_budget_for_spill(role, live.max(1));
    let per_ring = SlidingWideSum::compact_storage(period).ok_or_else(over)?;
    let total = (N as u128).checked_mul(per_ring as u128).ok_or_else(over)?;
    let needed = live.checked_add(total).ok_or_else(over)?;
    workspace.remaining_for(period, needed)?;
    let mut rings = Vec::with_capacity(N);
    for _ in 0..N {
        rings.push(
            SlidingWideSum::try_new(period, per_ring)
                .map_err(|err| wide_window_error(workspace, role, err))?,
        );
    }
    let array = rings.try_into().ok().expect("exact ring count");
    Ok((array, total))
}

/// Reserve a `SpillBudget` for `SlidingWideSums` / `WideExpansion` recovery under `workspace`.
pub(crate) fn admit_wide_spill(
    rows: usize,
    workspace: &AdmittedWorkspace,
    live: u128,
) -> Result<SpillBudget> {
    Ok(SpillBudget::new(workspace.remaining_for(rows, live)?))
}

pub(crate) struct QuotientRecovery<const WEIGHTED: bool> {
    pub(crate) sum: SlidingQuotientSum<WEIGHTED>,
    pub(crate) budget: SpillBudget,
}

impl<const WEIGHTED: bool> QuotientRecovery<WEIGHTED> {
    pub(crate) fn new(window: usize) -> Self {
        Self {
            sum: SlidingQuotientSum::new(window),
            budget: SpillBudget::new(0),
        }
    }
}
