//! Canonical Time continuation payload. Frame fragments are owned by Core.

use volas_core::budget::{
    capacity_overflow, try_alloc_exact_vec, try_extend_exact_vec, try_push_exact_vec, BudgetArg,
    MemoryBudget, MemoryReservation,
};
use volas_core::{CombineOp, DataFrame, NanPolicy, ReductionOptions, Result, VolasError};

use crate::agg::{check_display_dtype, AdmittedOverrides, AggSpec};
use crate::error::TimeError;
use crate::time_frame::{period_key, require_datetime, TimeFrame};

use super::validate::{check_labels, validate_empty_raw_seed_input, validate_open_bars_input};
use super::{FormingBar, FormingState, RunningAggregate};

const FORMAT: u8 = 1;

impl FormingBar {
    /// Encode this forming bar's continuation state onto `out`, funded on `res` (AR7).
    pub fn encode_state_funded(
        &self,
        out: &mut Vec<u8>,
        res: &mut MemoryReservation,
    ) -> Result<()> {
        let mut encoded: Vec<u8> = Vec::new();
        let write_result = (|| -> Result<()> {
            try_push_exact_vec(&mut encoded, FORMAT, res, "time record")?;
            write_text(&mut encoded, res, self.time_frame.label())?;
            write_text(&mut encoded, res, self.spec.default.name())?;
            let options = self.spec.reduction_options();
            try_extend_exact_vec(
                &mut encoded,
                &[
                    u8::from(self.spec.ohlcv_defaults),
                    u8::from(options.skipna),
                    options.nan_policy.code(),
                ],
                res,
                "time record",
            )?;
            write_len(&mut encoded, res, options.min_count)?;
            write_len(&mut encoded, res, self.spec.overrides_len())?;
            for (name, op) in self.spec.sorted_overrides() {
                write_text(&mut encoded, res, name)?;
                write_text(&mut encoded, res, op.name())?;
            }
            let tag = match &self.state {
                FormingState::Unseeded => 0,
                FormingState::EmptySeed(_) => 1,
                FormingState::Open { .. } => 2,
            };
            try_push_exact_vec(&mut encoded, tag, res, "time record")?;
            if let Some(raw) = self.raw_bars_or_seed() {
                raw.encode_record_funded(&mut encoded, res)?;
            }
            try_extend_exact_vec(out, &encoded, res, "time record")
        })();
        let cap = encoded.capacity() as u64;
        drop(encoded);
        res.shrink(cap);
        write_result
    }

    // M26 compat: deleted in Step 10 Contract
    pub fn encode_state(
        &self,
        out: &mut volas_core::materialization::AdmittedVec<u8>,
        sink: &mut volas_core::materialization::AllocSink<'_, '_>,
    ) -> Result<()> {
        let budget = MemoryBudget::try_tracked()?;
        let mut res = budget.try_reserve(0, "time record")?;
        let mut buf = Vec::new();
        self.encode_state_funded(&mut buf, &mut res)?;
        out.try_extend_from_slice(&buf, sink)
    }

    /// Restore a [`FormingBar`] from `display` and encoded continuation `bytes` funded on `budget` (AR7).
    pub fn restore_funded(
        display: &DataFrame,
        bytes: &[u8],
        budget: &MemoryBudget,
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
            display.index(),
            true,
            "restored period display requires a DatetimeIndex",
        )?;
        let last_key = check_labels(tf, display_tz, labels)?;
        let spec = input.spec_funded(budget)?;
        let state = match input.byte()? {
            0 if input.0.is_empty() && last_key.is_none() => {
                spec.check(display)?;
                FormingState::Unseeded
            }
            tag @ (1 | 2) => {
                let raw = DataFrame::decode_record_funded(input.0, budget)?;
                let (_, raw_tz) = require_datetime(
                    raw.index(),
                    true,
                    "restored fine rows require a DatetimeIndex",
                )?;
                if raw.names() != display.names() || raw_tz != display_tz {
                    return Err(invalid("fine schema or timezone differs from the display").into());
                }
                for ((name, fine), coarse) in raw
                    .names()
                    .iter()
                    .zip(raw.columns())
                    .zip(display.columns())
                {
                    check_display_dtype(spec.op_for(name), name, fine.dtype(), coarse.dtype())?;
                }
                if tag == 1 && last_key.is_none() {
                    validate_empty_raw_seed_input(&raw, &spec)?;
                    FormingState::EmptySeed(raw)
                } else if tag == 2 {
                    validate_open_bars_input(&raw, &spec)?;
                    let key = period_key(&raw, tf, display_tz)?;
                    if Some(key) != last_key {
                        return Err(
                            invalid("fine rows do not match the last display period").into()
                        );
                    }
                    let aggregate =
                        RunningAggregate::from_record(&raw, display, &spec, tf, display_tz, budget)?;
                    FormingState::open(raw, key, Some(aggregate))
                } else {
                    return Err(invalid("raw seed requires an empty display").into());
                }
            }
            _ => return Err(invalid("state does not match the display").into()),
        };
        Self::from_state(tf, spec, state, budget).map_err(Into::into)
    }

    pub fn restore(
        display: &DataFrame,
        bytes: &[u8],
        budget: &mut impl BudgetArg,
    ) -> std::result::Result<Self, TimeError> {
        let budget = budget.ar7_budget();
        Self::restore_funded(display, bytes, &budget)
    }
}

fn write_text(out: &mut Vec<u8>, res: &mut MemoryReservation, text: &str) -> Result<()> {
    write_len(out, res, text.len())?;
    try_extend_exact_vec(out, text.as_bytes(), res, "time record")
}

fn write_len(out: &mut Vec<u8>, res: &mut MemoryReservation, size: usize) -> Result<()> {
    let size = u64::try_from(size).map_err(|_| capacity_overflow("time record"))?;
    try_extend_exact_vec(out, &size.to_le_bytes(), res, "time record")
}

fn invalid(detail: &str) -> VolasError {
    VolasError::Value(format!(
        "restored period state does not match its frame: {detail}"
    ))
}

#[derive(Clone, Copy)]
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, size: usize) -> Result<&'a [u8]> {
        let (prefix, rest) = self
            .0
            .split_at_checked(size)
            .ok_or_else(|| invalid("truncated record"))?;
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
        usize::try_from(u64::from_le_bytes(bytes))
            .map_err(|_| invalid("length exceeds platform range"))
    }

    fn text(&mut self) -> Result<&'a str> {
        let size = self.len()?;
        std::str::from_utf8(self.take(size)?).map_err(|_| invalid("invalid UTF-8"))
    }

    fn spec_funded(&mut self, budget: &MemoryBudget) -> Result<AggSpec> {
        let default = CombineOp::from_name(self.text()?)?;
        let ohlcv_defaults = self.boolean()?;
        let skipna = self.boolean()?;
        let nan_policy =
            NanPolicy::from_code(self.byte()?).ok_or_else(|| invalid("invalid NaN policy"))?;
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

        let mut pairs_res = budget.try_reserve(0, "aggregation override pairs")?;
        let mut pairs =
            try_alloc_exact_vec::<(&'a str, CombineOp)>(count, &mut pairs_res, "aggregation override pairs")?;
        for _ in 0..count {
            let name = self.text()?;
            let op = CombineOp::from_name(self.text()?)?;
            pairs.push((name, op));
        }
        let admitted = AdmittedOverrides::from_pairs(pairs.iter().copied(), budget)?;
        drop(pairs);
        drop(pairs_res);
        Ok(AggSpec::from_admitted_overrides(
            default,
            ohlcv_defaults,
            ReductionOptions {
                skipna,
                min_count,
                nan_policy,
            },
            admitted,
        ))
    }
}
