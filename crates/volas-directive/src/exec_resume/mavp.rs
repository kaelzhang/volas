//! Bound MAVP inputs and its compute-owned mathematical activity.

use crate::exec::arg_usize;
use crate::operands::Operands;
use crate::types::ArgValue;
use volas_compute::pass::KernelPass;
use volas_compute::resume::{IndicatorCodec, IndicatorKernel};
use volas_core::materialization::{AdmittedWorkspace, MaterializationPlan, MemoryBudget};
use volas_core::{Clock, Column, IndicatorOptions, Result};

pub(super) struct Mavp {
    min_period: usize,
    max_period: usize,
    matype: usize,
    storage: Option<AdmittedWorkspace>,
}

pub(crate) fn values(ops: &Operands<'_>, args: &[ArgValue]) -> Result<Column> {
    let real = ops.column(0, "close")?;
    let resident = if let std::borrow::Cow::Owned(column) = &real { column.storage_bytes() } else { 0 };
    let periods = ops.column_in(1, "", resident)?;
    let resident = resident + if let std::borrow::Cow::Owned(column) = &periods { column.storage_bytes() } else { 0 };
    let frame = ops.frame().with_resident(resident);
    let mavp = Mavp::new(args).with_storage(frame.storage());
    let pass = mavp.pass(&real, &periods, ops.origin(), &[], frame.options())?
        .expect("MAVP has a math pass");
    Ok(pass.values)
}

impl Mavp {
    pub(super) fn new(args: &[ArgValue]) -> Self {
        Self { min_period: arg_usize(args, 0), max_period: arg_usize(args, 1), matype: arg_usize(args, 2), storage: None }
    }

    pub(super) fn with_storage(mut self, storage: Option<AdmittedWorkspace>) -> Self {
        self.storage = storage;
        self
    }

    pub(super) fn codec(&self, options: IndicatorOptions) -> Result<(IndicatorCodec, Clock)> {
        let kernel = IndicatorKernel::Mavp {
            min_period: self.min_period, max_period: self.max_period, matype: self.matype,
        };
        let recursive = volas_compute::raw::indicators::is_recursive_generic_ma(self.max_period, self.matype);
        let clock = if recursive { options.recursive_clock } else { options.window_clock };
        Ok((IndicatorCodec::new(kernel, options)?, clock))
    }

    fn workspace(&self, codec: &IndicatorCodec, rows: usize, marks: usize) -> Result<AdmittedWorkspace> {
        if let Some(storage) = &self.storage { return Ok(storage.clone()); }
        let words = codec.max_state_words()? as u128;
        let bytes = codec.peak_state_bytes()?.saturating_add(
            (marks as u128 + 4) * (words * 8 + size_of::<usize>() as u128) + rows as u128 * 16,
        );
        let mut plan = MaterializationPlan::new("MAVP work space", rows);
        let slot = plan.push_workspace(0, bytes);
        let mut admitted = plan.admit(&mut MemoryBudget::host_default())?;
        let result = admitted.workspace(slot)?;
        admitted.finish();
        Ok(result)
    }

    pub(super) fn pass(
        &self, real: &Column, periods: &Column, origin: usize,
        marks: &[usize], options: IndicatorOptions,
    ) -> Result<Option<KernelPass>> {
        let (codec, _) = self.codec(options)?;
        let storage = self.workspace(&codec, real.len(), marks.len())?;
        codec.capture_pass(&[real, periods], origin, 0..real.len(), marks, &storage)
            .map(Some)
    }

    pub(super) fn resume(
        &self, real: &Column, periods: &Column, origin: usize, from: usize,
        prior: &[f64], options: IndicatorOptions,
    ) -> Result<Option<(Column, Vec<f64>)>> {
        let (codec, clock) = self.codec(options)?;
        let Some(first) = origin.checked_add(from) else { return Ok(None); };
        let Ok(cursor) = codec.inspect_words(prior.len(), |i| prior[i]) else { return Ok(None); };
        if cursor.next_row != first || from > real.len() || real.len() != periods.len() { return Ok(None); }
        let storage = self.workspace(&codec, real.len() - from, 0)?;
        let mut state = codec.restore(prior, &storage)?;
        let output = super::recurrence::advance_columns(
            &codec, &mut state, &[real, periods], origin, from..real.len(), clock, &storage,
        )?;
        let mut words = storage.alloc_vec(state.word_len(), output.storage_bytes())?;
        words.resize(state.word_len(), 0.0);
        codec.write_words(&state, &mut words)?;
        Ok(Some((output, words)))
    }
}
