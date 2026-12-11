//! Unified memory admission and spill-budget helpers for compute kernels.

use volas_core::{Result, VolasError, materialization::AdmittedWorkspace};
use volas_numeric::{SpillBudget, window::{SlidingQuotientSum, SlidingWideSum}};

/// Reserve the spill of an indicator's exact linear window before recovery begins.
pub(crate) fn sum_recovery_budget(
    input: &[f64],
    period: usize,
    workspace: Option<&AdmittedWorkspace>,
    resident: u128,
) -> Result<SpillBudget> {
    Ok(SpillBudget::new(sum_recovery_limit(
        input.len().min(period),
        workspace,
        resident,
    )?))
}

pub(crate) fn sum_recovery_limit(
    rows: usize,
    workspace: Option<&AdmittedWorkspace>,
    resident: u128,
) -> Result<u128> {
    recovery_capacity(workspace, resident, rows, "indicator sum recovery")
}

pub(crate) fn lazy_sum_recovery<'a>(
    slot: &'a std::cell::OnceCell<Result<SpillBudget>>,
    rows: usize,
    workspace: Option<&AdmittedWorkspace>,
    resident: u128,
) -> Result<&'a SpillBudget> {
    slot.get_or_init(|| sum_recovery_limit(rows, workspace, resident).map(SpillBudget::new))
        .as_ref()
        .map_err(Clone::clone)
}

pub(crate) fn recovery_capacity(
    workspace: Option<&AdmittedWorkspace>,
    resident: u128,
    rows: usize,
    role: &'static str,
) -> Result<u128> {
    match workspace {
        Some(workspace) => {
            workspace.check(rows, resident)?;
            Ok(u128::from(workspace.remaining_bytes().expect("checked workspace")) - resident)
        }
        None => {
            let host = volas_core::materialization::MemoryBudget::host_default();
            host.check_transient(rows, resident, role)?;
            Ok(host.remaining() - resident)
        }
    }
}

/// Admit and construct `N` compact `SlidingWideSum` rings under `workspace`,
/// charging `live + N * compact_storage(period)` against `recovery_capacity`.
pub(crate) fn admit_wide_rings<const N: usize>(
    period: usize,
    workspace: Option<&AdmittedWorkspace>,
    live: u128,
    role: &'static str,
) -> Result<([SlidingWideSum; N], u128)> {
    let memory = || VolasError::Memory(format!("cannot reserve {role}"));
    let per_ring = SlidingWideSum::compact_storage(period).ok_or_else(memory)?;
    let total = (N as u128).checked_mul(per_ring as u128).ok_or_else(memory)?;
    let needed = live.checked_add(total).ok_or_else(memory)?;
    recovery_capacity(workspace, needed, period, role)?;
    let mut rings = Vec::with_capacity(N);
    for _ in 0..N {
        rings.push(SlidingWideSum::try_new(period, per_ring).map_err(|_| memory())?);
    }
    let array = rings.try_into().ok().expect("exact ring count");
    Ok((array, total))
}

/// Reserve a `SpillBudget` for `SlidingWideSums` / `WideExpansion` recovery under `workspace`.
pub(crate) fn admit_wide_spill(
    rows: usize,
    workspace: Option<&AdmittedWorkspace>,
    live: u128,
    role: &'static str,
) -> Result<SpillBudget> {
    Ok(SpillBudget::new(recovery_capacity(workspace, live, rows, role)?))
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
