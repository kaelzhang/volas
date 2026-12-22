//! AR7 quantized-reservation binary record codec and casting kernels on [`Column`].

use std::fmt::Write as _;

use crate::budget::{
    capacity_overflow, try_alloc_exact_vec, try_grow_exact_vec, FundedStrBuilder,
    MemoryBudget, MemoryReservation,
};
use crate::buffer::{Buffer, Element};
use crate::datetime;
use crate::dtype::DType;
use crate::error::{Result, VolasError};
use crate::numeric::{exact_into, ExactConverted, ExactTarget, ExactValue};
use crate::strbuf::StrBuffer;
use crate::validity::Validity;
use crate::Tz;

use super::cast::{
    can_cast_fixed_numeric, explicit_infinity, parse_cell_errors, utf8_cast_payload_bytes,
    CastTarget, DatetimeParseErrors,
};
use super::funded::{drop_and_shrink_vec, finish_str_vecs, finish_vec_buffer};
use super::record::{invalid_record, RecordReader};
use super::{Column, ColumnValues};

impl Column {
    // ── Binary record codec ──────────────────────────────────────────────────

    #[doc(hidden)]
    pub fn encode_record_funded(
        &self,
        out: &mut Vec<u8>,
        res: &mut MemoryReservation,
    ) -> Result<()> {
        let n = self.len();
        let payload_bytes = match &self.data {
            ColumnValues::F64(_) | ColumnValues::I64(_) | ColumnValues::Datetime(_) => {
                n.checked_mul(8).ok_or_else(|| capacity_overflow("column record"))?
            }
            ColumnValues::F32(_) | ColumnValues::I32(_) => {
                n.checked_mul(4).ok_or_else(|| capacity_overflow("column record"))?
            }
            ColumnValues::Bool(_) => n,
            ColumnValues::Str(values) => {
                let mut total = n.checked_mul(8).ok_or_else(|| capacity_overflow("column record"))?;
                for (row, value) in values.iter().enumerate() {
                    if self.is_valid_in_bounds(row) {
                        total = total
                            .checked_add(value.len())
                            .ok_or_else(|| capacity_overflow("column record"))?;
                    }
                }
                total
            }
        };
        let record_len = 1usize
            .checked_add(8)
            .and_then(|v| v.checked_add(n))
            .and_then(|v| v.checked_add(payload_bytes))
            .ok_or_else(|| capacity_overflow("column record"))?;
        let new_cap = out
            .len()
            .checked_add(record_len)
            .ok_or_else(|| capacity_overflow("column record"))?;
        try_grow_exact_vec(out, new_cap, res, "column record")?;
        out.push(match self.dtype() {
            DType::F64 => 0,
            DType::F32 => 1,
            DType::I64 => 2,
            DType::I32 => 3,
            DType::Bool => 4,
            DType::Datetime => 5,
            DType::Utf8 => 6,
        });
        let n_u64 = u64::try_from(n).map_err(|_| capacity_overflow("record length"))?;
        out.extend_from_slice(&n_u64.to_le_bytes());
        for row in 0..n {
            out.push(u8::from(self.is_valid_in_bounds(row)));
        }
        match &self.data {
            ColumnValues::F64(values) => {
                for (row, &value) in values.iter().enumerate() {
                    let bits = if self.is_valid_in_bounds(row) { value.to_bits() } else { 0 };
                    out.extend_from_slice(&bits.to_le_bytes());
                }
            }
            ColumnValues::F32(values) => {
                for (row, &value) in values.iter().enumerate() {
                    let bits = if self.is_valid_in_bounds(row) { value.to_bits() } else { 0 };
                    out.extend_from_slice(&bits.to_le_bytes());
                }
            }
            ColumnValues::I64(values) | ColumnValues::Datetime(values) => {
                for (row, &value) in values.iter().enumerate() {
                    let v = if self.is_valid_in_bounds(row) { value } else { 0 };
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            ColumnValues::I32(values) => {
                for (row, &value) in values.iter().enumerate() {
                    let v = if self.is_valid_in_bounds(row) { value } else { 0 };
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            ColumnValues::Bool(values) => {
                for (row, &value) in values.iter().enumerate() {
                    out.push(u8::from(self.is_valid_in_bounds(row) && value));
                }
            }
            ColumnValues::Str(values) => {
                for (row, value) in values.iter().enumerate() {
                    let text = if self.is_valid_in_bounds(row) { value } else { "" };
                    let len = u64::try_from(text.len())
                        .map_err(|_| capacity_overflow("record length"))?;
                    out.extend_from_slice(&len.to_le_bytes());
                    out.extend_from_slice(text.as_bytes());
                }
            }
        }
        Ok(())
    }

    #[doc(hidden)]
    pub fn decode_record_funded(bytes: &[u8], budget: &MemoryBudget) -> Result<Column> {
        let mut reader = RecordReader::new(bytes);
        let tag = reader.byte()?;
        let rows = reader.len()?;
        crate::bounds::admit_rows(rows)?;
        let flags = reader.take(rows)?;
        if flags.iter().any(|&flag| flag > 1) {
            return Err(invalid_record("invalid validity flag"));
        }
        let mut res = budget.try_reserve(0, "record values")?;
        fn decode_words<T: Element, const N: usize>(
            reader: &mut RecordReader<'_>,
            rows: usize,
            res: &mut MemoryReservation,
            decode: impl Fn([u8; N]) -> Result<T>,
        ) -> Result<Buffer<T>> {
            reader.require_items(rows, N)?;
            let raw = reader.take(rows * N)?;
            let mut out = try_alloc_exact_vec::<T>(rows, res, "record values")?;
            for chunk in raw.chunks_exact(N) {
                match decode(chunk.try_into().expect("checked word length")) {
                    Ok(v) => out.push(v),
                    Err(err) => {
                        drop_and_shrink_vec(out, res);
                        return Err(err);
                    }
                }
            }
            finish_vec_buffer(out, res, "record values")
        }
        let data = match tag {
            0 => ColumnValues::F64(decode_words(&mut reader, rows, &mut res, |b| {
                Ok(f64::from_bits(u64::from_le_bytes(b)))
            })?),
            1 => ColumnValues::F32(decode_words(&mut reader, rows, &mut res, |b| {
                Ok(f32::from_bits(u32::from_le_bytes(b)))
            })?),
            2 => ColumnValues::I64(decode_words(&mut reader, rows, &mut res, |b| {
                Ok(i64::from_le_bytes(b))
            })?),
            3 => ColumnValues::I32(decode_words(&mut reader, rows, &mut res, |b| {
                Ok(i32::from_le_bytes(b))
            })?),
            4 => ColumnValues::Bool(decode_words(&mut reader, rows, &mut res, |[b]| match b {
                0 => Ok(false),
                1 => Ok(true),
                _ => Err(invalid_record("invalid boolean value")),
            })?),
            5 => ColumnValues::Datetime(decode_words(&mut reader, rows, &mut res, |b| {
                Ok(i64::from_le_bytes(b))
            })?),
            6 => {
                reader.require_items(rows, 8)?;
                let mut scan = reader;
                let mut total_bytes = 0usize;
                for _ in 0..rows {
                    total_bytes += scan.text()?.len();
                }
                let mut builder = FundedStrBuilder::try_with_capacity(rows, total_bytes, &mut res)?;
                for _ in 0..rows {
                    builder.try_push(reader.text()?)?;
                }
                ColumnValues::Str(builder.finish()?)
            }
            _ => return Err(invalid_record("unknown column dtype")),
        };
        reader.finish()?;
        let validity = Validity::try_from_flags_funded(flags.iter().map(|&f| f == 1), &mut res)?;
        Column { data, validity }.checked_layout()
    }

    // ── Casting ──────────────────────────────────────────────────────────────

    #[doc(hidden)]
    pub fn astype_funded(&self, target: CastTarget<'_>, budget: &MemoryBudget) -> Result<Column> {
        target.check(self.dtype())?;
        if self.dtype() == target.dtype() {
            let mut out = self.clone();
            out.admit_on(budget, target.role())?;
            return Ok(out);
        }
        // M14: zero-copy Datetime -> I64 keeping values+validity owners & leases with 0 debit on same ledger.
        if matches!((self.dtype(), target), (DType::Datetime, CastTarget::DType(DType::I64))) {
            let ColumnValues::Datetime(values) = &self.data else {
                unreachable!("checked datetime");
            };
            let mut out = Column::from_i64_buffer(values.clone(), self.validity.clone())?;
            out.admit_on(budget, target.role())?;
            return Ok(out);
        }
        let mut res = budget.try_reserve(0, target.role())?;
        self.astype_on_reservation(target, &mut res)
    }

    #[doc(hidden)]
    pub fn astype_on_reservation(
        &self,
        target: CastTarget<'_>,
        res: &mut MemoryReservation,
    ) -> Result<Column> {
        self.astype_on_reservation_with_utf8_payload(target, None, res)
    }

    #[doc(hidden)]
    pub fn utf8_cast_payload_bytes(&self) -> usize {
        utf8_cast_payload_bytes(self)
    }

    pub(crate) fn astype_on_reservation_with_utf8_payload(
        &self,
        target: CastTarget<'_>,
        precomputed_utf8_payload: Option<usize>,
        res: &mut MemoryReservation,
    ) -> Result<Column> {
        let dtype = self.dtype();
        target.check(dtype)?;
        if dtype == target.dtype() {
            let mut out = self.clone();
            if let Some(budget) = res.budget() {
                out.admit_on(&budget, target.role())?;
            }
            return Ok(out);
        }
        if matches!((dtype, target), (DType::Datetime, CastTarget::DType(DType::I64))) {
            let ColumnValues::Datetime(values) = &self.data else {
                unreachable!("checked datetime");
            };
            let mut out = Column::from_i64_buffer(values.clone(), self.validity.clone())?;
            if let Some(budget) = res.budget() {
                out.admit_on(&budget, target.role())?;
            }
            return Ok(out);
        }
        if can_cast_fixed_numeric(dtype, target.dtype()) {
            return self.cast_fixed_numeric_on_res(target.dtype(), res);
        }
        match (target, &self.data) {
            (CastTarget::DType(to), ColumnValues::Str(values)) if to.is_numeric() => {
                cast_str_to_numeric_on_res(values, self.validity(), to, res)
            }
            (CastTarget::DType(DType::Utf8), _) => {
                self.cast_utf8_on_res(precomputed_utf8_payload, res)
            }
            (target, _) => self.cast_to_datetime_on_res(target, res),
        }
    }

    #[doc(hidden)]
    pub fn convert_lossless_funded(&self, target: DType, budget: &MemoryBudget) -> Result<Column> {
        if !target.accepts_write_from(self.dtype()) {
            return Err(VolasError::DType(format!(
                "cannot store {} values in a {target} column",
                self.dtype()
            )));
        }
        if self.dtype() == target {
            let mut out = self.clone();
            out.admit_on(budget, "cast values")?;
            return Ok(out);
        }
        self.astype_funded(CastTarget::DType(target), budget)
    }

    pub(crate) fn convert_lossless_on_res(
        &self,
        target: DType,
        res: &mut MemoryReservation,
    ) -> Result<Column> {
        if !target.accepts_write_from(self.dtype()) {
            return Err(VolasError::DType(format!(
                "cannot store {} values in a {target} column",
                self.dtype()
            )));
        }
        if self.dtype() == target {
            let mut out = self.clone();
            if let Some(budget) = res.budget() {
                out.admit_on(&budget, "cast values")?;
            }
            return Ok(out);
        }
        self.astype_on_reservation(CastTarget::DType(target), res)
    }

    fn cast_fixed_numeric_on_res(
        &self,
        to: DType,
        res: &mut MemoryReservation,
    ) -> Result<Column> {
        macro_rules! run_fixed {
            ($ty:ty, $missing:expr, $target:expr, $proj:expr, $variant:ident) => {{
                let mut out = try_alloc_exact_vec::<$ty>(self.len(), res, "cast values")?;
                for row in 0..self.len() {
                    let value = if !self.is_valid_in_bounds(row) {
                        $missing
                    } else {
                        let cell = match &self.data {
                            ColumnValues::F64(v) => ExactValue::Float(v[row]),
                            ColumnValues::F32(v) => ExactValue::Float(f64::from(v[row])),
                            _ => ExactValue::Int(i128::from(self.get_i64(row))),
                        };
                        let converted = match (cell, $target) {
                            (ExactValue::Float(value), ExactTarget::Bool) => {
                                match crate::numeric::float_to_bool_at(row, value) {
                                    Ok(b) => ExactConverted::Bool(b),
                                    Err(err) => {
                                        drop_and_shrink_vec(out, res);
                                        return Err(err);
                                    }
                                }
                            }
                            _ => match exact_into(cell, $target) {
                                Ok(c) => c,
                                Err(err) => {
                                    drop_and_shrink_vec(out, res);
                                    return Err(err);
                                }
                            },
                        };
                        ($proj)(converted)
                    };
                    out.push(value);
                }
                Column {
                    data: ColumnValues::$variant(finish_vec_buffer(out, res, "cast values")?),
                    validity: self.validity.clone(),
                }
            }};
        }
        let mut col = match to {
            DType::F64 => run_fixed!(f64, 0.0, ExactTarget::F64, ExactConverted::as_f64, F64),
            DType::F32 => run_fixed!(f32, 0.0, ExactTarget::F32, ExactConverted::as_f32, F32),
            DType::I64 => run_fixed!(i64, 0, ExactTarget::I64, ExactConverted::as_i64, I64),
            DType::I32 => run_fixed!(i32, 0, ExactTarget::I32, ExactConverted::as_i32, I32),
            DType::Bool => run_fixed!(bool, false, ExactTarget::Bool, ExactConverted::as_bool, Bool),
            _ => unreachable!("checked numeric cast"),
        };
        if let Some(budget) = res.budget() {
            col.validity.admit_on(&budget, "cast values")?;
        }
        Ok(col)
    }

    fn cast_utf8_on_res(
        &self,
        precomputed_payload: Option<usize>,
        res: &mut MemoryReservation,
    ) -> Result<Column> {
        // M16(b): reserve metadata floor `(rows + 1) * 8` BEFORE scanning column values.
        let off_count = self
            .len()
            .checked_add(1)
            .ok_or_else(|| capacity_overflow("cast string offsets"))?;
        let mut offsets = try_alloc_exact_vec::<i64>(off_count, res, "cast string offsets")?;
        offsets.push(0);
        let payload_len = precomputed_payload.unwrap_or_else(|| utf8_cast_payload_bytes(self));
        let mut data = match try_alloc_exact_vec::<u8>(payload_len, res, "cast string bytes") {
            Ok(v) => v,
            Err(err) => {
                drop_and_shrink_vec(offsets, res);
                return Err(err);
            }
        };
        struct BytesWriter<'a>(&'a mut Vec<u8>);
        impl std::fmt::Write for BytesWriter<'_> {
            fn write_str(&mut self, s: &str) -> std::fmt::Result {
                self.0.extend_from_slice(s.as_bytes());
                Ok(())
            }
        }
        for row in 0..self.len() {
            if self.is_valid_in_bounds(row) {
                let mut w = BytesWriter(&mut data);
                let _ = match &self.data {
                    ColumnValues::F64(v) => write!(w, "{}", v[row]),
                    ColumnValues::F32(v) => write!(w, "{}", v[row]),
                    ColumnValues::I64(v) => write!(w, "{}", v[row]),
                    ColumnValues::I32(v) => write!(w, "{}", v[row]),
                    ColumnValues::Bool(v) => w.write_str(if v[row] { "True" } else { "False" }),
                    ColumnValues::Datetime(v) => datetime::write_ns(&mut w, v[row]),
                    ColumnValues::Str(_) => unreachable!("str->str handled earlier"),
                };
            }
            match i64::try_from(data.len()) {
                Ok(end) => offsets.push(end),
                Err(_) => {
                    drop_and_shrink_vec(data, res);
                    drop_and_shrink_vec(offsets, res);
                    return Err(capacity_overflow("cast string offsets"));
                }
            }
        }
        let strings = finish_str_vecs(offsets, data, res, "cast string offsets", "cast string bytes")?;
        let mut col = Column { data: ColumnValues::Str(strings), validity: self.validity.clone() };
        if let Some(budget) = res.budget() {
            col.validity.admit_on(&budget, "cast string bytes")?;
        }
        Ok(col)
    }

    fn cast_to_datetime_on_res(
        &self,
        target: CastTarget<'_>,
        res: &mut MemoryReservation,
    ) -> Result<Column> {
        let n = self.len();
        let role = target.role();
        let pre_reserved = n > 0
            && res.logical_bytes() == 0
            && res.held_bytes() == 0
            && target.metadata_may_introduce_missing(self.dtype(), n);
        if pre_reserved {
            let val_bytes = (n as u128).saturating_mul(8);
            let mask_bytes = (crate::validity::words_for(n) as u128).saturating_mul(8);
            res.try_grow(val_bytes.saturating_add(mask_bytes), role)?;
            res.clear_logical_for_prepaid();
        }
        let mut values = match try_alloc_exact_vec::<i64>(n, res, role) {
            Ok(v) => v,
            Err(err) => {
                if pre_reserved {
                    res.trim_to_logical();
                }
                return Err(err);
            }
        };
        let mut introduced_missing = false;
        let fill_res: Result<()> = (|| {
            match (target, &self.data) {
                (target, ColumnValues::Str(src)) => {
                    let (format, tz, errors) = match target {
                        CastTarget::Ingest { format, tz, errors, .. } => (format, tz, errors),
                        _ => (None, &Tz::Utc, DatetimeParseErrors::Raise),
                    };
                    let mut parser: Option<datetime::StrptimeFunded<'_>> = None;
                    for row in 0..n {
                        let present = self.is_valid_in_bounds(row);
                        let instant = if present {
                            let text = src.get(row);
                            if text.trim().is_empty() || datetime::is_nat_text(text) {
                                None
                            } else if let Some(fmt) = format {
                                if parser.is_none() {
                                    parser = Some(datetime::Strptime::new_funded(fmt, res)?);
                                }
                                parser.as_ref().unwrap().parse_funded(text, tz, errors, res)?
                            } else {
                                parse_cell_errors(errors, datetime::parse_ns_in_tz(text, tz))?
                            }
                        } else {
                            None
                        };
                        introduced_missing |= present && instant.is_none();
                        values.push(instant.unwrap_or(datetime::NAT));
                    }
                }
                (CastTarget::Datetime { unit }, _) => {
                    for row in 0..n {
                        let instant = if self.is_valid_in_bounds(row) {
                            Some(unit.integer_to_ns(self.get_i64(row))?)
                        } else {
                            None
                        };
                        values.push(instant.unwrap_or(datetime::NAT));
                    }
                }
                (CastTarget::Ingest { unit, errors, nan_to_na, .. }, _) => {
                    for row in 0..n {
                        let present = self.is_valid_in_bounds(row);
                        let instant = if present {
                            match self.valid_float_at(row) {
                                Some(value) if nan_to_na.is_na(value) => None,
                                Some(value) => parse_cell_errors(errors, datetime::epoch_float_to_ns(value, unit))?,
                                None => Some(unit.integer_to_ns(self.get_i64(row))?),
                            }
                        } else {
                            None
                        };
                        introduced_missing |= present && instant.is_none();
                        values.push(instant.unwrap_or(datetime::NAT));
                    }
                }
                _ => unreachable!("checked datetime cast"),
            }
            Ok(())
        })();
        if let Err(err) = fill_res {
            drop_and_shrink_vec(values, res);
            if pre_reserved {
                res.trim_to_logical();
            }
            return Err(err);
        }
        let validity = if introduced_missing {
            let v = match Validity::try_from_flags_funded(values.iter().map(|&ns| ns != datetime::NAT), res) {
                Ok(v) => v,
                Err(err) => {
                    drop_and_shrink_vec(values, res);
                    if pre_reserved {
                        res.trim_to_logical();
                    }
                    return Err(err);
                }
            };
            if pre_reserved {
                res.trim_to_logical();
            }
            v
        } else {
            if pre_reserved {
                res.trim_to_logical();
            }
            let mut v = self.validity.clone();
            if let Some(budget) = res.budget() {
                if let Err(err) = v.admit_on(&budget, role) {
                    drop_and_shrink_vec(values, res);
                    return Err(err);
                }
            }
            v
        };
        for value in &mut values {
            if *value == datetime::NAT {
                *value = 0;
            }
        }
        let buf = finish_vec_buffer(values, res, role)?;
        Column::from_datetime_buffer(buf, validity)
    }
}

fn parse_bad(v: &StrBuffer, i: usize, target: &str) -> VolasError {
    VolasError::InvalidCastValue(format!(
        "cannot convert string {:?} to {target} (astype)",
        v.get(i)
    ))
}

fn parse_overflow(v: &StrBuffer, i: usize, target: &str) -> VolasError {
    VolasError::Overflow(format!(
        "string {:?} is out of the {target} range (astype)",
        v.get(i)
    ))
}

fn parse_int_err(v: &StrBuffer, i: usize, target: &str, err: std::num::ParseIntError) -> VolasError {
    if matches!(
        err.kind(),
        std::num::IntErrorKind::PosOverflow | std::num::IntErrorKind::NegOverflow
    ) && datetime::signed_ascii_integer(v.get(i).trim())
    {
        parse_overflow(v, i, target)
    } else {
        parse_bad(v, i, target)
    }
}

fn parse_str_f64(v: &StrBuffer, i: usize, text: &str) -> Result<f64> {
    let value = text.parse::<f64>().map_err(|_| parse_bad(v, i, "float64"))?;
    if value.is_infinite() && !explicit_infinity(text) {
        return Err(parse_overflow(v, i, "float64"));
    }
    Ok(value)
}

fn parse_str_f32(v: &StrBuffer, i: usize, text: &str) -> Result<f32> {
    let value = text.parse::<f32>().map_err(|_| parse_bad(v, i, "float32"))?;
    if value.is_infinite() && !explicit_infinity(text) {
        return Err(parse_overflow(v, i, "float32"));
    }
    Ok(value)
}

fn parse_str_i64(v: &StrBuffer, i: usize, text: &str) -> Result<i64> {
    text.parse::<i64>().map_err(|err| parse_int_err(v, i, "int64", err))
}

fn parse_str_i32(v: &StrBuffer, i: usize, text: &str) -> Result<i32> {
    text.parse::<i32>().map_err(|err| parse_int_err(v, i, "int32", err))
}

fn cast_str_to_numeric_on_res(
    values: &StrBuffer,
    valid: &Validity,
    to: DType,
    res: &mut MemoryReservation,
) -> Result<Column> {
    fn parse<T: Element + Default>(
        values: &StrBuffer,
        valid: &Validity,
        res: &mut MemoryReservation,
        parse_cell: impl Fn(&StrBuffer, usize, &str) -> Result<T>,
    ) -> Result<(Buffer<T>, bool, bool)> {
        let mut out = try_alloc_exact_vec::<T>(values.len(), res, "cast values")?;
        let mut has_missing = false;
        let mut has_present = false;
        for (row, text) in values.iter().enumerate() {
            let trimmed = text.trim();
            if valid.is_valid_in_bounds(row) && !trimmed.is_empty() {
                has_present = true;
                match parse_cell(values, row, trimmed) {
                    Ok(v) => out.push(v),
                    Err(err) => {
                        drop_and_shrink_vec(out, res);
                        return Err(err);
                    }
                }
            } else {
                has_missing = true;
                out.push(T::default());
            }
        }
        Ok((finish_vec_buffer(out, res, "cast values")?, has_missing, has_present))
    }
    let n = values.len();
    let (data, has_missing, has_present) = match to {
        DType::F64 => {
            let (b, m, p) = parse(values, valid, res, parse_str_f64)?;
            (ColumnValues::F64(b), m, p)
        }
        DType::F32 => {
            let (b, m, p) = parse(values, valid, res, parse_str_f32)?;
            (ColumnValues::F32(b), m, p)
        }
        DType::I32 => {
            let (b, m, p) = parse(values, valid, res, parse_str_i32)?;
            (ColumnValues::I32(b), m, p)
        }
        DType::I64 => {
            let (b, m, p) = parse(values, valid, res, parse_str_i64)?;
            (ColumnValues::I64(b), m, p)
        }
        _ => unreachable!("numeric target checked before parsing"),
    };
    let validity = if !has_missing {
        Validity::dense()
    } else if !has_present {
        Validity::missing_prefix(n, n)
    } else {
        Validity::try_from_flags_funded(
            (0..n).map(|i| valid.is_valid_in_bounds(i) && !values.get(i).trim().is_empty()),
            res,
        )?
    };
    Ok(Column { data, validity })
}
