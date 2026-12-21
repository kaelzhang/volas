//! Linear interpolation, math transforms, and validity masking on [`Column`].

use super::*;

impl Column {
    /// Interpolate between present neighbors in one funded float buffer.
    #[doc(hidden)]
    pub fn interpolate(&self, budget: &mut crate::MemoryBudget) -> Result<Column> {
        self.require_numeric()?;
        let mut plan = AllocPlan::empty();
        let buf_tok = plan.output(BufferLayout::<f64>::new(self.len()))?;
        let val_tok = if self.has_missing() {
            Some(plan.output(ValidityLayout::new(self.len()))?)
        } else {
            None
        };
        let mut scope = budget.scope();
        let funded = plan.fund(&mut scope, "interpolated column bytes", self.len())?;
        let mut spill = None;
        let col = self.interpolate_funded(&funded, buf_tok, val_tok, &mut spill)?;
        drop(spill);
        drop(funded);
        scope.commit();
        Ok(col)
    }

    /// Interpolate between present neighbors using pre-funded buffer/validity
    /// tokens and a lazily acquired direct-ledger `spill` budget (`G2`).
    pub(crate) fn interpolate_funded(
        &self,
        funded: &crate::materialization::FundedPlan<'_, '_>,
        buf_tok: crate::materialization::LayoutToken<BufferLayout<f64>>,
        val_tok: Option<crate::materialization::LayoutToken<ValidityLayout>>,
        spill: &mut Option<volas_numeric::SpillBudget>,
    ) -> Result<Column> {
        self.require_numeric()?;
        self.check_f64_domain("interpolate")?;
        let mut out = funded.alloc(buf_tok)?;
        for i in 0..self.len() {
            out.push(if self.is_valid_in_bounds(i) { self.get_f64(i) } else { 0.0 });
        }
        let mut previous = None;
        let slice = out.as_mut_slice();
        for i in 0..slice.len() {
            if self.is_valid_in_bounds(i) {
                if let Some(left) = previous {
                    if i > left + 1 {
                        let spill_budget = match spill {
                            Some(existing) => existing,
                            None => {
                                let created = funded
                                    .growth_sink()
                                    .with_role("linear interpolation recovery")
                                    .admit_wide_spill()?;
                                spill.insert(created)
                            }
                        };
                        let (a, b) = (slice[left], slice[i]);
                        volas_numeric::quotient::interpolate_linear_gap(
                            a,
                            b,
                            &mut slice[left + 1..i],
                            spill_budget,
                        )
                        .map_err(|_| {
                            funded
                                .growth_sink()
                                .over_budget_for_spill("linear interpolation recovery")
                        })?;
                    }
                }
                previous = Some(i);
            }
        }
        let first = (0..slice.len()).find(|&i| self.is_valid_in_bounds(i));
        let validity = if let Some(val_tok) = val_tok {
            let mut vb = funded.alloc(val_tok)?;
            vb.extend((0..self.len()).map(|i| {
                first.zip(previous).is_some_and(|(first, last)| (first..=last).contains(&i))
            }));
            vb.finish()?
        } else {
            Validity::dense()
        };
        Ok(Column {
            data: ColumnValues::F64(out.finish()?),
            validity,
        })
    }

    /// Evaluate a float-domain transform directly in its admitted result buffer.
    #[doc(hidden)]
    pub fn math_transform(
        &self,
        map: impl Fn(f64) -> f64,
        budget: &mut crate::MemoryBudget,
    ) -> Result<Column> {
        self.require_numeric()?;
        let mut scope = budget.scope();
        let col = {
            let mut sink = scope.sink("math transform bytes");
            let mut out = sink.vec::<f64>(self.len())?;
            self.check_f64_domain("a math transform")?;
            for i in 0..self.len() {
                let v = if self.is_valid_in_bounds(i) { map(self.get_f64(i)) } else { 0.0 };
                out.push_reserved(v);
            }
            let validity = self.validity().clone();
            validity.admit_storage_in(sink.scope_mut())?;
            Column {
                data: ColumnValues::F64(sink.buffer(out)?),
                validity,
            }
        };
        scope.commit();
        Ok(col)
    }

    /// Share the value buffer and intersect the existing validity with a row predicate.
    pub(in crate::column) fn missing_unless(&self, keep: impl Fn(usize) -> bool) -> Result<Column> {
        let n = self.len();
        let valid = |i| keep(i) && self.is_valid_in_bounds(i);
        if (0..n).all(|i| !self.is_valid_in_bounds(i) || keep(i)) {
            return Ok(self.clone());
        }
        let validity = Validity::from_valid_iter(n, (0..n).map(valid))?;
        Ok(self.clone().with_validity(validity))
    }
}
