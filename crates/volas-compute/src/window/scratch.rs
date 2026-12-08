//! Working sets shared by column requests and raw float64 window plans.

use volas_core::{Result, VolasError, materialization::AdmittedWorkspace};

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

/// A trailing window metric bound to its float64 input extent and workspace.
pub struct F64WindowPlan<'a> {
    metric: WindowMetric<'a>,
    rows: usize,
    window: usize,
    min_periods: usize,
    layout: KernelLayout,
}

impl<'a> WindowMetric<'a> {
    /// Price the output and geometry-derived kernel storage for the supplied values.
    pub fn plan_f64(self, source: &[f64], window: usize, min_periods: usize) -> Result<F64WindowPlan<'a>> {
        self.plan_f64_for_extent(source.len(), window, min_periods)
    }

    /// Price an unevaluated input. Expansion growth draws on the runtime workspace.
    pub fn plan_f64_for_extent(self, rows: usize, window: usize, min_periods: usize) -> Result<F64WindowPlan<'a>> {
        self.validate(window, min_periods)?;
        if bytes::<f64>(rows) > isize::MAX as u128 {
            return Err(VolasError::Memory("window output exceeds the maximum vector size".into()));
        }
        let layout = KernelLayout::new(self, rows, window);
        Ok(F64WindowPlan { metric: self, rows, window, min_periods, layout })
    }
}

impl F64WindowPlan<'_> {
    pub fn retained_bytes(&self) -> u128 {
        bytes::<f64>(self.rows)
    }

    /// Quote the structural peak, including the returned values.
    pub fn peak_bytes(&self) -> u128 {
        self.retained_bytes() + self.layout.bytes()
    }

    pub fn run(self, source: &[f64], workspace: &AdmittedWorkspace, resident: u128) -> Result<Vec<f64>> {
        if source.len() != self.rows {
            return Err(super::operation::window_error(super::WindowError::Shape));
        }
        let live = resident.saturating_add(self.retained_bytes());
        workspace.check(self.rows, live.saturating_add(self.layout.bytes()))?;
        let output = workspace.alloc_vec(self.rows, resident)?;
        self.metric.execute(source, source, self.rows, self.window, self.min_periods, output, workspace, live, self.layout)
    }
}
