//! Python boundary for cached directive refresh.

use pyo3::prelude::*;
use volas_core::MemoryBudget;

use crate::errors::service_pyerr;
use crate::frame::PyDataFrame;

impl PyDataFrame {
    pub(crate) fn refresh_computed(&mut self, only: Option<&str>) -> PyResult<()> {
        self.refresh_computed_in(only, &mut MemoryBudget::host_default())
    }

    pub(crate) fn refresh_computed_in(&mut self, only: Option<&str>, budget: &mut MemoryBudget) -> PyResult<()> {
        let outcome = self.inner.refresh_cached(only, budget).map_err(service_pyerr)?;
        if outcome.changed {
            self.record_write();
        }
        Ok(())
    }
}
