//! Python boundary for cached directive refresh.

use pyo3::prelude::*;
use volas_core::MemoryBudget;

use crate::errors::pyerr;
use crate::frame::PyDataFrame;

impl PyDataFrame {
    pub(crate) fn refresh_computed(&mut self, only: Option<&str>) -> PyResult<()> {
        let mut budget = MemoryBudget::host_default();
        let (published, result) = self.inner.refresh_cached_reporting(only, &mut budget);
        if published {
            self.record_write();
        }
        result.map_err(pyerr)
    }
}
