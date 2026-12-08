//! Working sets for column windows and numerical recovery.

use volas_core::{Result, materialization::AdmittedWorkspace};

use super::operation::{WindowMetric, bytes, distinct_bytes, distinct_capacity};
use super::{order, pair};

#[derive(Clone, Copy, Default)]
pub(super) struct KernelLayout {
    storage: u128,
}

impl KernelLayout {
    pub(super) fn new(metric: WindowMetric<'_>, rows: usize, window: usize) -> Self {
        use WindowMetric::*;

        let active = rows.min(window);
        if active == 0 {
            return Self::default();
        }
        let storage = match metric {
            Median | Quantile { .. } | Rank { .. } | Mode => {
                order::scratch_bytes(rows, window, matches!(metric, Mode))
            }
            Dev => order::dev_scratch_bytes(rows, window),
            Min | Max => bytes::<usize>(active),
            Nunique => distinct_bytes(distinct_capacity(rows, window)),
            Skew | Kurt => 2 * bytes::<f64>(active),
            Cov(_) | Corr => pair::recovery_bytes(rows, window),
            _ => 0,
        };
        Self { storage }
    }

    pub(super) fn bytes(self) -> u128 {
        self.storage
    }
}

/// Reserve the spill of an indicator's exact linear window before recovery begins.
pub(crate) fn sum_recovery_budget(
    input: &[f64], period: usize, workspace: Option<&AdmittedWorkspace>, resident: u128,
) -> Result<volas_numeric::SpillBudget> {
    Ok(volas_numeric::SpillBudget::new(sum_recovery_limit(input.len().min(period), workspace, resident)?))
}

pub(crate) fn sum_recovery_limit(rows: usize, workspace: Option<&AdmittedWorkspace>, resident: u128) -> Result<u128> {
    recovery_capacity(workspace, resident, rows, "indicator sum recovery")
}

pub(crate) fn lazy_sum_recovery<'a>(
    slot: &'a std::cell::OnceCell<Result<volas_numeric::SpillBudget>>, rows: usize,
    workspace: Option<&AdmittedWorkspace>, resident: u128,
) -> Result<&'a volas_numeric::SpillBudget> {
    slot.get_or_init(|| sum_recovery_limit(rows, workspace, resident).map(volas_numeric::SpillBudget::new))
        .as_ref().map_err(Clone::clone)
}

pub(crate) fn recovery_capacity(
    workspace: Option<&AdmittedWorkspace>, resident: u128, rows: usize, role: &'static str,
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

pub(crate) struct QuotientRecovery<const WEIGHTED: bool> {
    pub(crate) sum: volas_numeric::window::SlidingQuotientSum<WEIGHTED>,
    pub(crate) budget: volas_numeric::SpillBudget,
}

impl<const WEIGHTED: bool> QuotientRecovery<WEIGHTED> {
    pub(crate) fn new(window: usize) -> Self {
        Self {
            sum: volas_numeric::window::SlidingQuotientSum::new(window),
            budget: volas_numeric::SpillBudget::new(0),
        }
    }
}
