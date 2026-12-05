//! One time-grid admission shared by the downstream period operations.
use volas_core::{AdmittedBar, IndexKind, MaterializationPlan, MemoryBudget, Result, Tz, VolasError};
use crate::fold_plan::{GridLabels, ROLE};
use crate::TimeFrame;

/// A schema-admitted bar whose instant and period key were computed once by the
/// time owner. Neither its instant nor its grid can be supplied independently.
pub struct TimedBar<'b, 'a, 'p, 'z> {
    bar: &'b AdmittedBar<'a, 'p>,
    tf: TimeFrame,
    tz: &'z Tz,
    timestamp: i64,
    key: i64,
}
impl<'b, 'a, 'p, 'z> TimedBar<'b, 'a, 'p, 'z> {
    /// Admit the bar's immutable timestamp on this grid.
    pub fn new(bar: &'b AdmittedBar<'a, 'p>, tf: TimeFrame, tz: &'z Tz) -> Result<Self> {
        let IndexKind::Datetime(ts, zone) = bar.rows().index().kind() else {
            return Err(VolasError::Value("a timed bar requires a DatetimeIndex".into()));
        };
        if zone.is_aware() != tz.is_aware() { return Err(VolasError::Value("timed bar timezone awareness differs from its grid".into())); }
        let timestamp = ts[0];
        let key = tf.period_start(timestamp, tz)?;
        Ok(Self { bar, tf, tz, timestamp, key })
    }
    /// Reduce and append the first bar using its existing schema and time proof.
    pub fn start(&self, target: &mut volas_core::DataFrame) -> Result<volas_core::DataFrame> {
        let name = target.index().name().map(str::to_owned);
        self.start_named(target, name)
    }

    pub(crate) fn start_named(&self, target: &mut volas_core::DataFrame, name: Option<String>) -> Result<volas_core::DataFrame> {
        let key = [self.key];
        let mut mat = MaterializationPlan::new(ROLE, 1);
        let labels = GridLabels::new(&mut mat, &key, 1);
        let reduction = self.bar.plan_reduction(&mut mat)?;
        let mut budget = MemoryBudget::host_default();
        let mut admitted = mat.admit(&mut budget)?;
        let index = labels.execute(name.as_deref(), self.tz, &mut admitted)?;
        let row = reduction.execute(index, &mut admitted)?;
        admitted.finish();
        row.append_new_with_budget(target, Some(&mut budget))?;
        Ok(row.into_frame())
    }

    /// The one computed period key.
    pub fn key(&self) -> i64 { self.key }
    pub(crate) fn bar(&self) -> &'b AdmittedBar<'a, 'p> { self.bar }
    pub(crate) fn timestamp(&self) -> i64 { self.timestamp }
    pub(crate) fn time_frame(&self) -> TimeFrame { self.tf }
    pub(crate) fn zone(&self) -> &'z Tz { self.tz }
}
