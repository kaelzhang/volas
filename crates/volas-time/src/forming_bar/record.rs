//! Canonical Time continuation payload. Frame fragments are owned by Core.

use volas_core::materialization::{AdmittedVec, AdmittedWorkspace};
use volas_core::{CombineOp, DataFrame, MemoryBudget, NanPolicy, ReductionOptions, Result, VolasError};

use crate::agg::{check_display_dtype, AggSpec, TimeError};
use crate::time_frame::{check_labels, period_key, require_datetime, TimeFrame};

use super::validate::{validate_empty_raw_seed_input, validate_open_bars_input};
use super::{FormingBar, FormingState, RunningAggregate};

const FORMAT: u8 = 1;

impl FormingBar {
    pub fn encode_state(
        &self, out: &mut AdmittedVec<u8>, workspace: &AdmittedWorkspace,
    ) -> Result<()> {
        let mut encoded = workspace.vec(0)?;
        encoded.try_extend_from_slice(&[FORMAT], workspace)?;
        write_text(&mut encoded, workspace, self.time_frame.label())?;
        write_text(&mut encoded, workspace, self.spec.default.name())?;
        let options = self.spec.reduction_options();
        encoded.try_extend_from_slice(&[
            u8::from(self.spec.ohlcv_defaults), u8::from(options.skipna), options.nan_policy.code(),
        ], workspace)?;
        write_len(&mut encoded, workspace, options.min_count)?;
        let overrides = self.spec.overrides();
        write_len(&mut encoded, workspace, overrides.len())?;
        let assignments_workspace = workspace.with_role("aggregation assignments");
        let mut assignments = assignments_workspace.vec(overrides.len())?;
        for (name, &op) in overrides {
            assignments.try_push((name.as_str(), op), &assignments_workspace)?;
        }
        assignments.as_mut_slice().sort_unstable_by(|left, right| left.0.cmp(right.0));
        for &(name, op) in assignments.as_slice() {
            write_text(&mut encoded, workspace, name)?;
            write_text(&mut encoded, workspace, op.name())?;
        }
        drop(assignments);
        let tag = match &self.state {
            FormingState::Unseeded => 0,
            FormingState::EmptySeed(_) => 1,
            FormingState::Open { .. } => 2,
        };
        encoded.try_push(tag, workspace)?;
        if let Some(raw) = self.raw_bars_or_seed() {
            raw.encode_record(&mut encoded, workspace)?;
        }
        out.try_extend_from_slice(encoded.as_slice(), workspace)
    }

    pub fn restore(
        display: &DataFrame, bytes: &[u8], budget: &mut MemoryBudget,
    ) -> std::result::Result<Self, TimeError> {
        let mut input = Reader(bytes);
        if input.byte()? != FORMAT {
            return Err(invalid("unknown format").into());
        }
        let label = input.text()?;
        let tf = TimeFrame::from_label(label)?;
        if tf.label() != label {
            return Err(invalid("noncanonical interval").into());
        }
        let (labels, display_tz) = require_datetime(
            display.index(), true, "restored period display requires a DatetimeIndex",
        )?;
        let last_key = check_labels(tf, display_tz, labels)?;
        let mut scope = budget.scope();
        let spec = input.spec(&mut scope)?;
        let state = match input.byte()? {
            0 if input.0.is_empty() && last_key.is_none() => {
                spec.check(display)?;
                FormingState::Unseeded
            }
            tag @ (1 | 2) => {
                let raw = DataFrame::decode_record(input.0, &mut scope)?;
                let (_, raw_tz) = require_datetime(
                    raw.index(), true, "restored fine rows require a DatetimeIndex",
                )?;
                if raw.names() != display.names() || raw_tz != display_tz {
                    return Err(invalid("fine schema or timezone differs from the display").into());
                }
                for ((name, fine), coarse) in raw.names().iter().zip(raw.columns()).zip(display.columns()) {
                    check_display_dtype(spec.op_for(name), name, fine.dtype(), coarse.dtype())?;
                }
                if tag == 1 && last_key.is_none() {
                    validate_empty_raw_seed_input(&raw, &spec)?;
                    FormingState::EmptySeed(raw)
                } else if tag == 2 {
                    validate_open_bars_input(&raw, &spec)?;
                    let key = period_key(&raw, tf, display_tz)?;
                    if Some(key) != last_key {
                        return Err(invalid("fine rows do not match the last display period").into());
                    }
                    let aggregate = RunningAggregate::from_record(
                        &raw, display, &spec, tf, display_tz, &mut scope,
                    )?;
                    FormingState::Open { bars: raw, key, aggregate: Some(aggregate) }
                } else {
                    return Err(invalid("raw seed requires an empty display").into());
                }
            }
            _ => return Err(invalid("state does not match the display").into()),
        };
        let forming = Self::from_admitted(tf, spec, state);
        forming.admit_in(&mut scope)?;
        scope.commit();
        Ok(forming)
    }
}

fn write_text(out: &mut AdmittedVec<u8>, workspace: &AdmittedWorkspace, text: &str) -> Result<()> {
    write_len(out, workspace, text.len())?;
    out.try_extend_from_slice(text.as_bytes(), workspace)
}

fn write_len(out: &mut AdmittedVec<u8>, workspace: &AdmittedWorkspace, size: usize) -> Result<()> {
    let size = u64::try_from(size).map_err(|_| volas_core::materialization::capacity_overflow("time record"))?;
    out.try_extend_from_slice(&size.to_le_bytes(), workspace)
}

fn invalid(detail: &str) -> VolasError {
    VolasError::Value(format!("restored period state does not match its frame: {detail}"))
}

#[derive(Clone, Copy)]
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, size: usize) -> Result<&'a [u8]> {
        let (prefix, rest) = self.0.split_at_checked(size).ok_or_else(|| invalid("truncated record"))?;
        self.0 = rest;
        Ok(prefix)
    }

    fn byte(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn boolean(&mut self) -> Result<bool> {
        match self.byte()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(invalid("invalid boolean")),
        }
    }

    fn len(&mut self) -> Result<usize> {
        let bytes = self.take(8)?.try_into().expect("fixed record word");
        usize::try_from(u64::from_le_bytes(bytes)).map_err(|_| invalid("length exceeds platform range"))
    }

    fn text(&mut self) -> Result<&'a str> {
        let size = self.len()?;
        std::str::from_utf8(self.take(size)?).map_err(|_| invalid("invalid UTF-8"))
    }

    fn spec(&mut self, scope: &mut volas_core::BudgetScope<'_>) -> Result<AggSpec> {
        let default = CombineOp::from_name(self.text()?)?;
        let ohlcv_defaults = self.boolean()?;
        let skipna = self.boolean()?;
        let nan_policy = NanPolicy::from_code(self.byte()?)
            .ok_or_else(|| invalid("invalid NaN policy"))?;
        let min_count = self.len()?;
        let count = self.len()?;
        if count > self.0.len() / 16 {
            return Err(invalid("invalid override count"));
        }
        let mut check = *self;
        let mut previous = None;
        let mut name_bytes = 0;
        for _ in 0..count {
            let name = check.text()?;
            if previous.is_some_and(|previous| previous >= name) {
                return Err(invalid("unordered or duplicate override"));
            }
            previous = Some(name);
            name_bytes += name.len() as u128;
            CombineOp::from_name(check.text()?)?;
        }

        let upper = AggSpec::override_bytes(count, name_bytes);
        let reservation = scope.workspace("aggregation overrides").reserve(count, upper)?;
        let mut entries = std::collections::HashMap::new();
        entries.try_reserve(count)
            .map_err(|_| volas_core::materialization::reservation_error(count, "aggregation overrides"))?;
        let mut actual_names = 0;
        for _ in 0..count {
            let name = self.text()?;
            let op = CombineOp::from_name(self.text()?)?;
            let mut owned = String::new();
            owned.try_reserve_exact(name.len())
                .map_err(|_| volas_core::materialization::reservation_error(1, "aggregation override name"))?;
            owned.push_str(name);
            actual_names += owned.capacity() as u128;
            entries.insert(owned, op);
        }
        let actual = AggSpec::override_bytes(entries.capacity(), actual_names);
        let owner = reservation.publish_from_scope(scope, actual)?;
        let mut spec = AggSpec::new(default, []).with_decoded_overrides(entries, owner);
        spec.ohlcv_defaults = ohlcv_defaults;
        spec.options = ReductionOptions { skipna, min_count, nan_policy };
        Ok(spec)
    }
}
