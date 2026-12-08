//! Working sets shared by column requests and raw float64 window plans.

use volas_core::{Result, VolasError, materialization::AdmittedWorkspace};
use volas_numeric::ieee::lsb_msb_exponent;
use volas_numeric::wide::{Wide, WideSum};

use super::operation::{WindowMetric, bytes, distinct_bytes, distinct_capacity};
use super::{order, pair};

const F64_SPAN: usize = 1023 + 1074 + 1;

#[derive(Clone, Copy, Default)]
pub(super) struct KernelLayout {
    storage: u128,
    partials: u128,
}

impl KernelLayout {
    pub(super) fn new(
        metric: WindowMetric<'_>, rows: usize, window: usize, span: impl FnOnce() -> usize,
    ) -> Self {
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
        let (degree, wide, boxed) = match metric {
            Sum | Mean => (1, 3, 2),
            Var(_) | Std(_) | Sem(_) => (2, 6, 4),
            Cov(_) | Corr => (2, 12, 2),
            Skew => (3, 15, 2),
            Kurt => (4, 15, 2),
            Dev => (2, 8, 2),
            _ => return Self { storage, partials: 0 },
        };
        let count_bits = (active.ilog2() + 1) as usize;
        // The lattice for each central polynomial grows with its degree and
        // the count factors. Allow extra bits for the next update and midpoint.
        let terms = degree * (span() + count_bits + 1) + 12;
        let capacity = terms.next_power_of_two().max(2 * WideSum::INLINE_WORDS);
        let wide = bytes::<Wide>(capacity) * (wide + 1);
        // Native promotion retains the original words while rebuilding in Wide.
        // Normalization can hold two native expansions, including old capacity
        // while either buffer (or the division residual) grows.
        let native = 3 * bytes::<f64>(capacity);
        let residual = 2 * bytes::<Wide>(capacity);
        let tree = if matches!(metric, Dev) { order::dev_partial_bytes(rows, window, capacity) } else { 0 };
        Self {
            storage: storage + bytes::<WideSum>(boxed),
            partials: wide + native + residual + tree,
        }
    }

    /// All geometry and the smallest possible finite significand span.
    pub(super) fn minimum_bytes(metric: WindowMetric<'_>, rows: usize, window: usize) -> u128 {
        Self::new(metric, rows, window, || 1).bytes()
    }

    pub(super) fn bytes(self) -> u128 {
        self.storage + self.partials
    }

    pub(super) fn partial_bytes(self) -> u128 {
        self.partials
    }
}

/// Reserve the spill of an indicator's exact linear window before recovery begins.
pub(crate) fn sum_recovery_budget(
    input: &[f64], period: usize, resident: u128,
) -> Result<volas_numeric::SpillBudget> {
    let layout = KernelLayout::new(WindowMetric::Sum, input.len(), period, || significand_span(input.iter().copied()));
    volas_core::admit_bytes(input.len(), resident + layout.bytes(), "indicator sum recovery")?;
    Ok(volas_numeric::SpillBudget::new(layout.partial_bytes()))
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
    /// Price the kernel using the significand span of the supplied values.
    pub fn plan_f64(self, source: &[f64], window: usize, min_periods: usize) -> Result<F64WindowPlan<'a>> {
        self.plan_f64_with_span(source.len(), window, min_periods, || significand_span(source.iter().copied()))
    }

    /// Price an unevaluated input against the full finite float64 domain.
    pub fn plan_f64_for_extent(self, rows: usize, window: usize, min_periods: usize) -> Result<F64WindowPlan<'a>> {
        self.plan_f64_with_span(rows, window, min_periods, || F64_SPAN)
    }

    fn plan_f64_with_span(
        self, rows: usize, window: usize, min_periods: usize, span: impl FnOnce() -> usize,
    ) -> Result<F64WindowPlan<'a>> {
        self.validate(window, min_periods)?;
        if bytes::<f64>(rows) > isize::MAX as u128 {
            return Err(VolasError::Memory("window output exceeds the maximum vector size".into()));
        }
        let layout = KernelLayout::new(self, rows, window, span);
        Ok(F64WindowPlan { metric: self, rows, window, min_periods, layout })
    }
}

impl F64WindowPlan<'_> {
    pub fn retained_bytes(&self) -> u128 {
        bytes::<f64>(self.rows)
    }

    pub fn peak_bytes(&self) -> u128 {
        self.retained_bytes() + self.layout.bytes()
    }

    pub fn run(self, source: &[f64], workspace: &AdmittedWorkspace, resident: u128) -> Result<Vec<f64>> {
        if source.len() != self.rows {
            return Err(super::operation::window_error(super::WindowError::Shape));
        }
        let layout = KernelLayout::new(self.metric, self.rows, self.window, || significand_span(source.iter().copied()));
        if layout.bytes() > self.layout.bytes() {
            return Err(VolasError::Memory("window input exceeds the planned expansion span".into()));
        }
        let live = resident.saturating_add(self.retained_bytes());
        workspace.check(self.rows, live.saturating_add(layout.bytes()))?;
        let output = workspace.alloc_vec(self.rows, resident)?;
        self.metric.execute(source, source, self.rows, self.window, self.min_periods, output, workspace, live, layout)
    }
}

/// The binary lattice occupied by the nonzero finite inputs.
pub(super) fn significand_span(values: impl Iterator<Item = f64>) -> usize {
    let mut low = i32::MAX;
    let mut high = i32::MIN;
    for (lsb, msb) in values.filter_map(lsb_msb_exponent) {
        low = low.min(lsb);
        high = high.max(msb);
    }
    if low <= high { (high - low + 1) as usize } else { 1 }
}
