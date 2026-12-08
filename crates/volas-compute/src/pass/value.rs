use super::{AdmittedWorkspace, StateSink};

/// Bytes still live during a kernel transition. The capture sink already
/// includes its output in `resident_bytes`.
pub(crate) fn output_resident<S: StateSink>(states: &S, output: &Vec<f64>) -> u128 {
    states.resident_bytes() + if S::CAPTURE { 0 } else { output.capacity() as u128 * 8 }
}

/// Allocate a typed kernel temporary and defer a failure to the pass owner.
#[inline]
pub(crate) fn scratch<T>(states: &mut impl StateSink, count: usize, live_bytes: u128) -> Option<Vec<T>> {
    let Some(workspace) = states.workspace() else { return Some(Vec::with_capacity(count)); };
    match workspace.alloc_vec(count, live_bytes) {
        Ok(values) => Some(values),
        Err(error) => { states.allocation_failed(error); None }
    }
}

/// Value-only pass that uses the caller's workspace for writable buffers.
#[derive(Default)]
pub struct ValueSink {
    workspace: Option<AdmittedWorkspace>,
    error: Option<volas_core::VolasError>,
}

impl ValueSink {
    /// Run a value kernel with fallible output allocation.
    pub fn run<T>(
        workspace: Option<AdmittedWorkspace>, run: impl FnOnce(&mut Self) -> volas_core::Result<T>,
    ) -> volas_core::Result<T> {
        let mut sink = Self { workspace, error: None };
        let value = run(&mut sink);
        sink.error.map_or(value, Err)
    }

    // Keep the production ValueSink specialization visible to assembly inspection.
    #[inline(never)]
    fn sma_value_kernel(&mut self, data: &[f64], period: usize, origin: usize) -> Vec<f64> {
        crate::raw::kernels::sma_sink_kernel(data, period, origin, self)
    }
}

impl StateSink for ValueSink {
    const CAPTURE: bool = false;

    #[inline]
    fn sma_kernel(&mut self, data: &[f64], period: usize, origin: usize) -> Vec<f64> {
        self.sma_value_kernel(data, period, origin)
    }

    fn workspace(&self) -> Option<AdmittedWorkspace> { self.workspace.clone() }

    fn with_resident<T>(&mut self, bytes: u128, run: impl FnOnce(&mut Self) -> T) -> T {
        let workspace = self.workspace.take();
        self.workspace = workspace.as_ref().map(|space| space.with_resident(bytes));
        let value = run(self);
        self.workspace = workspace;
        value
    }


    fn output(&mut self, len: usize, fill: f64) -> Option<Vec<f64>> {
        let mut values = match &self.workspace {
            Some(workspace) => match workspace.alloc_vec(len, 0) {
                Ok(values) => values,
                Err(error) => { self.allocation_failed(error); return None; }
            },
            None => return Some(vec![fill; len]),
        };
        values.resize(len, fill);
        Some(values)
    }

    fn child(&self) -> Self {
        Self { workspace: self.workspace.clone(), error: self.error.clone() }
    }

    fn allocation_failed(&mut self, error: volas_core::VolasError) {
        if self.error.is_none() { self.error = Some(error); }
    }

    fn adopt_errors(&mut self, stages: &[&Self]) {
        if let Some(error) = stages.iter().find_map(|stage| stage.error.as_ref()) {
            self.allocation_failed(error.clone());
        }
    }

    fn record(&mut self, _: usize, _: usize, _: impl FnOnce(&mut Vec<f64>)) {}
    fn compose(&mut self, _: usize, stages: &[&Self], _: usize, _: impl Fn(usize, &mut Vec<f64>)) {
        self.adopt_errors(stages);
    }
}

