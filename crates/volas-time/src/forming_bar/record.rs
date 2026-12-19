//! Canonical Time continuation payload. Frame fragments are owned by Core.

use volas_core::materialization::{AdmittedVec, AllocSink};
use volas_core::{CombineOp, DataFrame, MemoryBudget, NanPolicy, ReductionOptions, Result, VolasError};

use crate::agg::{check_display_dtype, AdmittedOverrides, AggSpec};
use crate::error::TimeError;
use crate::time_frame::{period_key, require_datetime, TimeFrame};

use super::validate::{check_labels, validate_empty_raw_seed_input, validate_open_bars_input};
use super::{FormingBar, FormingState, RunningAggregate};

const FORMAT: u8 = 1;

impl FormingBar {
    pub fn encode_state(
        &self, out: &mut AdmittedVec<u8>, sink: &mut AllocSink<'_, '_>,
    ) -> Result<()> {
        let mut encoded = sink.vec(0)?;
        encoded.try_extend_from_slice(&[FORMAT], sink)?;
        write_text(&mut encoded, sink, self.time_frame.label())?;
        write_text(&mut encoded, sink, self.spec.default.name())?;
        let options = self.spec.reduction_options();
        encoded.try_extend_from_slice(&[
            u8::from(self.spec.ohlcv_defaults), u8::from(options.skipna), options.nan_policy.code(),
        ], sink)?;
        write_len(&mut encoded, sink, options.min_count)?;
        write_len(&mut encoded, sink, self.spec.overrides_len())?;
        for (name, op) in self.spec.sorted_overrides() {
            write_text(&mut encoded, sink, name)?;
            write_text(&mut encoded, sink, op.name())?;
        }
        let tag = match &self.state {
            FormingState::Unseeded => 0,
            FormingState::EmptySeed(_) => 1,
            FormingState::Open { .. } => 2,
        };
        encoded.try_push(tag, sink)?;
        if let Some(raw) = self.raw_bars_or_seed() {
            raw.encode_record(&mut encoded, sink)?;
        }
        out.try_extend_from_slice(encoded.as_slice(), sink)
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
        let spec = {
            let mut scope = budget.scope();
            let spec = input.spec(&mut scope)?;
            scope.commit();
            spec
        };
        let state = match input.byte()? {
            0 if input.0.is_empty() && last_key.is_none() => {
                spec.check(display)?;
                FormingState::Unseeded
            }
            tag @ (1 | 2) => {
                let raw = DataFrame::decode_record(input.0, budget)?;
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
                        &raw, display, &spec, tf, display_tz, budget,
                    )?;
                    FormingState::open(raw, key, Some(aggregate))
                } else {
                    return Err(invalid("raw seed requires an empty display").into());
                }
            }
            _ => return Err(invalid("state does not match the display").into()),
        };
        let mut scope = budget.scope();
        let forming = Self::from_admitted(tf, spec, state);
        forming.admit_in(&mut scope)?;
        scope.commit();
        Ok(forming)
    }
}

fn write_text(out: &mut AdmittedVec<u8>, sink: &mut AllocSink<'_, '_>, text: &str) -> Result<()> {
    write_len(out, sink, text.len())?;
    out.try_extend_from_slice(text.as_bytes(), sink)
}

fn write_len(out: &mut AdmittedVec<u8>, sink: &mut AllocSink<'_, '_>, size: usize) -> Result<()> {
    let size = u64::try_from(size).map_err(|_| volas_core::materialization::capacity_overflow("time record"))?;
    out.try_extend_from_slice(&size.to_le_bytes(), sink)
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
        for _ in 0..count {
            let name = check.text()?;
            if previous.is_some_and(|previous| previous >= name) {
                return Err(invalid("unordered or duplicate override"));
            }
            previous = Some(name);
            CombineOp::from_name(check.text()?)?;
        }

        let mut pairs_sink = scope.sink("aggregation override pairs");
        let mut pairs = pairs_sink.vec::<(&'a str, CombineOp)>(count)?;
        for _ in 0..count {
            let name = self.text()?;
            let op = CombineOp::from_name(self.text()?)?;
            pairs.try_push((name, op), &mut pairs_sink)?;
        }
        drop(pairs_sink);
        let admitted = AdmittedOverrides::from_pairs(pairs.as_slice().iter().copied(), scope)?;
        drop(pairs);
        Ok(AggSpec::from_admitted_overrides(
            default,
            ohlcv_defaults,
            ReductionOptions { skipna, min_count, nan_policy },
            admitted,
        ))
    }
}
