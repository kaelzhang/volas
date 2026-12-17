//! Unified memory admission and spill-budget helpers for compute kernels.

use volas_core::{Result, VolasError, materialization::{AdmittedWorkspace, capacity_overflow, reservation_error}};
use volas_numeric::{SpillBudget, window::{SlidingWideSum, WideWindowError}};

use crate::resume::params::validate_period;

/// Map a spill-budget exhaustion failure to a [`VolasError::Memory`] reporting the
/// workspace's real parent budget cap and cap source.
#[cold]
#[inline(never)]
pub(crate) fn spill_error(
    workspace: &AdmittedWorkspace,
    role: &str,
) -> VolasError {
    workspace.over_budget_for_spill(role)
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
        WideWindowError::Memory => spill_error(workspace, role),
        WideWindowError::Invalid => VolasError::Value(format!("invalid {role} window")),
        WideWindowError::Capacity => capacity_overflow(role),
        WideWindowError::Allocation(count) => reservation_error(count, role),
    }
}

pub(crate) fn lazy_sum_recovery<'a>(
    slot: &'a std::cell::OnceCell<Result<SpillBudget>>,
    rows: usize,
    workspace: &AdmittedWorkspace,
    resident: u128,
) -> Result<&'a SpillBudget> {
    slot.get_or_init(|| admit_wide_spill(rows, workspace, resident))
        .as_ref()
        .map_err(Clone::clone)
}

/// Admit and construct `N` compact `SlidingWideSum` rings under `workspace`,
/// checking `live + N * compact_storage(period)` against `workspace`.
pub(crate) fn admit_wide_rings<const N: usize>(
    period: usize,
    workspace: &AdmittedWorkspace,
    live: u128,
    role: &'static str,
) -> Result<([SlidingWideSum; N], u128)> {
    validate_period(period)?;
    if period as u64 > volas_core::numeric::F64_EXACT_INT {
        return Err(VolasError::Value(format!("invalid {role} window")));
    }
    let overflow = || capacity_overflow(role);
    let per_ring = SlidingWideSum::compact_storage(period).ok_or_else(overflow)?;
    let total = (N as u128).checked_mul(per_ring as u128).ok_or_else(overflow)?;
    workspace.check(period, live.checked_add(total).ok_or_else(overflow)?)?;
    let mut rings = [const { None }; N];
    let mut allocated = 0;
    for ring in &mut rings {
        let next = SlidingWideSum::try_new(period, per_ring)
            .map_err(|err| wide_window_error(workspace, role, err))?;
        allocated += next.storage_bytes() as u128;
        workspace.check(period, live.checked_add(allocated).ok_or_else(overflow)?)?;
        *ring = Some(next);
    }
    Ok((rings.map(|ring| ring.expect("initialized ring")), allocated))
}

pub(crate) static INLINE_SPILL: SpillBudget = SpillBudget::new(0);

/// Create a parent-backed `SpillBudget` for `SlidingWideSums` / `WideExpansion` recovery under `workspace`.
pub(crate) fn admit_wide_spill(
    _rows: usize,
    workspace: &AdmittedWorkspace,
    _live: u128,
) -> Result<SpillBudget> {
    workspace.admit_wide_spill()
}

/// Reserve exact capacity for `additional` elements in `vec` after checking `workspace`.
pub(crate) fn reserve_vec<T>(
    vec: &mut Vec<T>,
    additional: usize,
    live_bytes: u128,
    workspace: &AdmittedWorkspace,
) -> Result<()> {
    let target = vec.len().checked_add(additional).ok_or_else(|| capacity_overflow("compute vector"))?;
    if target <= vec.capacity() {
        return Ok(());
    }
    let bytes = std::alloc::Layout::array::<T>(target)
        .map_err(|_| capacity_overflow("compute vector"))?
        .size() as u128;
    workspace.check(target, live_bytes.saturating_add(bytes))?;
    vec.try_reserve_exact(target - vec.len())
        .map_err(|_| reservation_error(target, "compute vector"))?;
    Ok(())
}
