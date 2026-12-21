//! Pre-funded and streaming execution kernels for [`super::CastPlan`] and
//! [`Column::convert_lossless`].

use super::*;
use crate::materialization::{
    AdmittedBufferBuilder, AdmittedUtf8Builder, AllocPlan, BufferLayout, FundedPlan, LayoutToken,
    ValidityLayout,
};

struct TypedCastSpec<T: crate::Element> {
    target: ExactTarget,
    project: fn(ExactConverted) -> T,
    parse_str: fn(&StrBuffer, usize, &str) -> Result<T>,
    wrap: fn(Buffer<T>) -> ColumnValues,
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
    text.parse::<i64>()
        .map_err(|err| parse_int_err(v, i, "int64", err))
}

fn parse_str_i32(v: &StrBuffer, i: usize, text: &str) -> Result<i32> {
    text.parse::<i32>()
        .map_err(|err| parse_int_err(v, i, "int32", err))
}

impl Column {
    pub(super) fn fill_utf8_builder(&self, builder: &mut AdmittedUtf8Builder) -> Result<()> {
        use std::fmt::Write;
        struct StackFmt {
            buf: [u8; 512],
            len: usize,
        }
        impl Write for StackFmt {
            fn write_str(&mut self, s: &str) -> std::fmt::Result {
                let b = s.as_bytes();
                self.buf[self.len..self.len + b.len()].copy_from_slice(b);
                self.len += b.len();
                Ok(())
            }
        }
        for row in 0..self.len() {
            if !self.is_valid_in_bounds(row) {
                builder.push_empty()?;
                continue;
            }
            match &self.data {
                ColumnValues::Bool(v) => builder.push(if v[row] { "True" } else { "False" })?,
                ColumnValues::Str(_) => unreachable!("str->str handled earlier"),
                _ => {
                    let mut fmt = StackFmt { buf: [0; 512], len: 0 };
                    let _ = match &self.data {
                        ColumnValues::F64(v) => write!(fmt, "{}", v[row]),
                        ColumnValues::F32(v) => write!(fmt, "{}", v[row]),
                        ColumnValues::I64(v) => write!(fmt, "{}", v[row]),
                        ColumnValues::I32(v) => write!(fmt, "{}", v[row]),
                        ColumnValues::Datetime(v) => datetime::write_ns(&mut fmt, v[row]),
                        ColumnValues::Bool(_) | ColumnValues::Str(_) => unreachable!(),
                    };
                    let s = std::str::from_utf8(&fmt.buf[..fmt.len]).expect("ASCII numeric/datetime");
                    builder.push(s)?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn execute_datetime_funded<'a>(
        &self,
        target: CastTarget<'a>,
        values_tok: LayoutToken<BufferLayout<i64>>,
        validity_tok: Option<LayoutToken<ValidityLayout>>,
        mut parser_tok: Option<LayoutToken<datetime::StrptimeLayout<'a>>>,
        funded: &mut FundedPlan<'_, '_>,
    ) -> Result<Column> {
        let n = self.len();
        let mut parser_guard = None;
        let mut builder = funded.alloc(values_tok)?;
        let mut introduced_missing = false;
        match (target, &self.data) {
            (target, ColumnValues::Str(values)) => {
                let (tz, errors) = match target {
                    CastTarget::Ingest { tz, errors, .. } => (tz, errors),
                    _ => (&Tz::Utc, DatetimeParseErrors::Raise),
                };
                let mut parse_sink = funded.growth_sink();
                for row in 0..n {
                    let present = self.is_valid_in_bounds(row);
                    let instant = if present {
                        let text = values.get(row);
                        if text.trim().is_empty() || datetime::is_nat_text(text) {
                            None
                        } else {
                            if parser_guard.is_none() {
                                if let Some(tok) = parser_tok.take() {
                                    parser_guard = Some(funded.alloc_scratch(tok)?);
                                }
                            }
                            Self::parse_datetime_cell(
                                text,
                                parser_guard.as_deref(),
                                tz,
                                errors,
                                &mut parse_sink,
                            )?
                        }
                    } else {
                        None
                    };
                    introduced_missing |= present && instant.is_none();
                    builder.push(instant.unwrap_or(datetime::NAT));
                }
            }
            (CastTarget::Datetime { unit }, _) => {
                for row in 0..n {
                    let present = self.is_valid_in_bounds(row);
                    let instant = if present {
                        Some(unit.integer_to_ns(self.get_i64(row))?)
                    } else {
                        None
                    };
                    builder.push(instant.unwrap_or(datetime::NAT));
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
                    builder.push(instant.unwrap_or(datetime::NAT));
                }
            }
            _ => unreachable!("checked datetime cast"),
        }
        drop(parser_guard);
        let validity = if introduced_missing {
            if let Some(val_tok) = validity_tok {
                let mut vb = funded.alloc(val_tok)?;
                vb.extend(builder.as_slice().iter().map(|&ns| ns != datetime::NAT));
                vb.finish()?
            } else {
                let mut growth = funded.growth_sink();
                let mut vb = growth.validity(n)?;
                vb.extend(builder.as_slice().iter().map(|&ns| ns != datetime::NAT))?;
                vb.finish()?
            }
        } else {
            self.validity.clone()
        };
        for value in builder.as_mut_slice() {
            if *value == datetime::NAT {
                *value = 0;
            }
        }
        Column::from_datetime_buffer(builder.finish()?, validity)
    }

    fn execute_typed_funded<T: crate::Element + Default>(
        &self,
        tok: LayoutToken<BufferLayout<T>>,
        validity_tok: Option<LayoutToken<ValidityLayout>>,
        spec: TypedCastSpec<T>,
        funded: &mut FundedPlan<'_, '_>,
    ) -> Result<Column> {
        let mut builder = funded.alloc(tok)?;
        if let ColumnValues::Str(values) = &self.data {
            let mut has_missing = false;
            let mut has_present = false;
            for (row, text) in values.iter().enumerate() {
                let trimmed = text.trim();
                if self.is_valid_in_bounds(row) && !trimmed.is_empty() {
                    has_present = true;
                    builder.push((spec.parse_str)(values, row, trimmed)?);
                } else {
                    has_missing = true;
                    builder.push(T::default());
                }
            }
            let buf = builder.finish()?;
            let validity = if !has_missing {
                Validity::dense()
            } else if !has_present {
                Validity::missing_prefix(self.len(), self.len())
            } else if let Some(vtok) = validity_tok {
                let mut vb = funded.alloc(vtok)?;
                vb.extend((0..self.len()).map(|i| self.is_valid_in_bounds(i) && !values.get(i).trim().is_empty()));
                vb.finish()?
            } else {
                let mut growth = funded.growth_sink();
                let mut vb = growth.validity(self.len())?;
                vb.extend((0..self.len()).map(|i| self.is_valid_in_bounds(i) && !values.get(i).trim().is_empty()))?;
                vb.finish()?
            };
            return Ok(Column { data: (spec.wrap)(buf), validity });
        }
        self.fill_numeric_builder(&mut builder, T::default(), spec.target, spec.project)?;
        Ok(Column { data: (spec.wrap)(builder.finish()?), validity: self.validity.clone() })
    }

    pub(super) fn execute_bool_funded(
        &self,
        tok: LayoutToken<BufferLayout<bool>>,
        funded: &mut FundedPlan<'_, '_>,
    ) -> Result<Column> {
        let mut builder = funded.alloc(tok)?;
        self.fill_numeric_builder(&mut builder, false, ExactTarget::Bool, ExactConverted::as_bool)?;
        Ok(Column { data: ColumnValues::Bool(builder.finish()?), validity: self.validity.clone() })
    }

    pub(super) fn execute_f64_funded(
        &self,
        tok: LayoutToken<BufferLayout<f64>>,
        validity_tok: Option<LayoutToken<ValidityLayout>>,
        funded: &mut FundedPlan<'_, '_>,
    ) -> Result<Column> {
        self.execute_typed_funded(
            tok,
            validity_tok,
            TypedCastSpec {
                target: ExactTarget::F64,
                project: ExactConverted::as_f64,
                parse_str: parse_str_f64,
                wrap: ColumnValues::F64,
            },
            funded,
        )
    }

    pub(super) fn execute_f32_funded(
        &self,
        tok: LayoutToken<BufferLayout<f32>>,
        validity_tok: Option<LayoutToken<ValidityLayout>>,
        funded: &mut FundedPlan<'_, '_>,
    ) -> Result<Column> {
        self.execute_typed_funded(
            tok,
            validity_tok,
            TypedCastSpec {
                target: ExactTarget::F32,
                project: ExactConverted::as_f32,
                parse_str: parse_str_f32,
                wrap: ColumnValues::F32,
            },
            funded,
        )
    }

    pub(super) fn execute_i64_funded(
        &self,
        tok: LayoutToken<BufferLayout<i64>>,
        validity_tok: Option<LayoutToken<ValidityLayout>>,
        funded: &mut FundedPlan<'_, '_>,
    ) -> Result<Column> {
        self.execute_typed_funded(
            tok,
            validity_tok,
            TypedCastSpec {
                target: ExactTarget::I64,
                project: ExactConverted::as_i64,
                parse_str: parse_str_i64,
                wrap: ColumnValues::I64,
            },
            funded,
        )
    }

    pub(super) fn execute_i32_funded(
        &self,
        tok: LayoutToken<BufferLayout<i32>>,
        validity_tok: Option<LayoutToken<ValidityLayout>>,
        funded: &mut FundedPlan<'_, '_>,
    ) -> Result<Column> {
        self.execute_typed_funded(
            tok,
            validity_tok,
            TypedCastSpec {
                target: ExactTarget::I32,
                project: ExactConverted::as_i32,
                parse_str: parse_str_i32,
                wrap: ColumnValues::I32,
            },
            funded,
        )
    }

    fn fill_numeric_builder<T: crate::Element>(
        &self,
        builder: &mut AdmittedBufferBuilder<T>,
        missing: T,
        target: ExactTarget,
        project: impl Fn(ExactConverted) -> T,
    ) -> Result<()> {
        for row in 0..self.len() {
            let value = if !self.is_valid_in_bounds(row) {
                missing
            } else {
                let cell = match &self.data {
                    ColumnValues::F64(v) => ExactValue::Float(v[row]),
                    ColumnValues::F32(v) => ExactValue::Float(f64::from(v[row])),
                    _ => ExactValue::Int(i128::from(self.get_i64(row))),
                };
                let converted = match (cell, target) {
                    (ExactValue::Float(value), ExactTarget::Bool) => {
                        ExactConverted::Bool(crate::numeric::float_to_bool_at(row, value)?)
                    }
                    _ => exact_into(cell, target)?,
                };
                project(converted)
            };
            builder.push(value);
        }
        Ok(())
    }

    pub(super) fn cast_utf8_in(
        &self,
        precomputed_payload_len: Option<usize>,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<Column> {
        use std::fmt::Write;
        struct ReservedBytesWriter<'a> {
            data: &'a mut crate::materialization::AdmittedVec<u8>,
        }
        impl Write for ReservedBytesWriter<'_> {
            fn write_str(&mut self, s: &str) -> std::fmt::Result {
                let start = self.data.len();
                self.data.resize_within_capacity(start + s.len(), 0);
                self.data.as_mut_slice()[start..].copy_from_slice(s.as_bytes());
                Ok(())
            }
        }
        let payload_len = precomputed_payload_len.unwrap_or_else(|| utf8_cast_payload_bytes(self));
        let off_count = self
            .len()
            .checked_add(1)
            .ok_or_else(|| crate::materialization::capacity_overflow("cast string offsets"))?;
        let mut offsets = {
            let mut off_sink = sink.with_role("cast string offsets");
            let mut v = off_sink.vec::<i64>(off_count)?;
            v.push_reserved(0);
            v
        };
        let mut data = {
            let mut data_sink = sink.with_role("cast string bytes");
            data_sink.vec::<u8>(payload_len)?
        };
        for row in 0..self.len() {
            if self.is_valid_in_bounds(row) {
                let mut writer = ReservedBytesWriter { data: &mut data };
                let _ = match &self.data {
                    ColumnValues::F64(v) => write!(writer, "{}", v[row]),
                    ColumnValues::F32(v) => write!(writer, "{}", v[row]),
                    ColumnValues::I64(v) => write!(writer, "{}", v[row]),
                    ColumnValues::I32(v) => write!(writer, "{}", v[row]),
                    ColumnValues::Bool(v) => writer.write_str(if v[row] { "True" } else { "False" }),
                    ColumnValues::Datetime(v) => datetime::write_ns(&mut writer, v[row]),
                    ColumnValues::Str(_) => unreachable!("str->str handled earlier"),
                };
            }
            let end = i64::try_from(data.len())
                .map_err(|_| crate::materialization::capacity_overflow("cast string offsets"))?;
            offsets.push_reserved(end);
        }
        let strings = StrBuffer::try_from_buffers(
            sink.buffer(offsets)?,
            sink.buffer(data)?,
            self.validity(),
        )?;
        Ok(Column { data: ColumnValues::Str(strings), validity: self.validity.clone() })
    }

    pub(super) fn realize_fixed_cast(
        &self,
        to: DType,
        staged: bool,
        budget: &mut MemoryBudget,
    ) -> Result<Column> {
        if self.dtype() == to {
            return Ok(self.clone());
        }
        let mut plan = AllocPlan::empty();
        let val_tok = if staged && self.has_missing() && !self.validity.has_inline_missing_prefix() {
            Some(plan.output(ValidityLayout::new(self.len()))?)
        } else {
            None
        };
        let mut scope = budget.scope();
        macro_rules! run_fixed {
            ($ty:ty, $default:expr, $target:expr, $proj:expr, $variant:ident) => {{
                let tok = plan.output(BufferLayout::<$ty>::new(self.len()))?;
                let funded = plan.fund(&mut scope, "cast values", self.len())?;
                let mut builder = funded.alloc(tok)?;
                self.fill_numeric_builder(&mut builder, $default, $target, $proj)?;
                let validity = if let Some(val_tok) = val_tok {
                    let mut vb = funded.alloc(val_tok)?;
                    vb.extend((0..self.len()).map(|row| self.is_valid_in_bounds(row)));
                    vb.finish()?
                } else {
                    self.validity.clone()
                };
                Column { data: ColumnValues::$variant(builder.finish()?), validity }
            }};
        }
        let output = match to {
            DType::F64 => run_fixed!(f64, 0.0, ExactTarget::F64, ExactConverted::as_f64, F64),
            DType::F32 => run_fixed!(f32, 0.0, ExactTarget::F32, ExactConverted::as_f32, F32),
            DType::I64 => run_fixed!(i64, 0, ExactTarget::I64, ExactConverted::as_i64, I64),
            DType::I32 => run_fixed!(i32, 0, ExactTarget::I32, ExactConverted::as_i32, I32),
            DType::Bool => run_fixed!(bool, false, ExactTarget::Bool, ExactConverted::as_bool, Bool),
            _ => unreachable!("checked numeric cast"),
        };
        scope.commit();
        Ok(output)
    }

    pub(super) fn realize_fixed_cast_in(
        &self,
        to: DType,
        staged: bool,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<Column> {
        if self.dtype() == to {
            return Ok(self.clone());
        }
        let data = match to {
            DType::F64 => ColumnValues::F64(self.realize_numeric_values_in(
                sink, 0.0, ExactTarget::F64, ExactConverted::as_f64,
            )?),
            DType::F32 => ColumnValues::F32(self.realize_numeric_values_in(
                sink, 0.0, ExactTarget::F32, ExactConverted::as_f32,
            )?),
            DType::I64 => ColumnValues::I64(self.realize_numeric_values_in(
                sink, 0, ExactTarget::I64, ExactConverted::as_i64,
            )?),
            DType::I32 => ColumnValues::I32(self.realize_numeric_values_in(
                sink, 0, ExactTarget::I32, ExactConverted::as_i32,
            )?),
            DType::Bool => ColumnValues::Bool(self.realize_numeric_values_in(
                sink, false, ExactTarget::Bool, ExactConverted::as_bool,
            )?),
            _ => unreachable!("checked numeric cast"),
        };
        let validity = if staged && self.has_missing() {
            let mut vb = sink.validity(self.len())?;
            vb.extend((0..self.len()).map(|row| self.is_valid_in_bounds(row)))?;
            vb.finish()?
        } else {
            self.validity.clone()
        };
        Ok(Column { data, validity })
    }

    fn realize_numeric_values_in<T: crate::Element>(
        &self,
        sink: &mut crate::AllocSink<'_, '_>,
        missing: T,
        target: ExactTarget,
        project: impl Fn(ExactConverted) -> T,
    ) -> Result<Buffer<T>> {
        let mut val_sink = sink.with_role("cast values");
        let mut values = val_sink.vec::<T>(self.len())?;
        for row in 0..self.len() {
            let value = if !self.is_valid_in_bounds(row) {
                missing
            } else {
                let cell = match &self.data {
                    ColumnValues::F64(v) => ExactValue::Float(v[row]),
                    ColumnValues::F32(v) => ExactValue::Float(f64::from(v[row])),
                    _ => ExactValue::Int(i128::from(self.get_i64(row))),
                };
                let converted = match (cell, target) {
                    (ExactValue::Float(value), ExactTarget::Bool) => {
                        ExactConverted::Bool(crate::numeric::float_to_bool_at(row, value)?)
                    }
                    _ => exact_into(cell, target)?,
                };
                project(converted)
            };
            values.try_push(value, &mut val_sink)?;
        }
        val_sink.buffer(values)
    }

    pub(super) fn cast_str_to_numeric_in(
        v: &StrBuffer,
        val: &Validity,
        to: DType,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<Column> {
        fn parse<T: crate::Element + Default>(
            values: &StrBuffer,
            valid: &Validity,
            sink: &mut crate::AllocSink<'_, '_>,
            parse_cell: impl Fn(&StrBuffer, usize, &str) -> Result<T>,
        ) -> Result<(Buffer<T>, bool, bool)> {
            let mut val_sink = sink.with_role("cast values");
            let mut out = val_sink.vec::<T>(values.len())?;
            let mut has_missing = false;
            let mut has_present = false;
            for (row, text) in values.iter().enumerate() {
                let text = text.trim();
                let value = if valid.is_valid_in_bounds(row) && !text.is_empty() {
                    has_present = true;
                    parse_cell(values, row, text)?
                } else {
                    has_missing = true;
                    T::default()
                };
                out.try_push(value, &mut val_sink)?;
            }
            Ok((val_sink.buffer(out)?, has_missing, has_present))
        }
        let n = v.len();
        let (data, has_missing, has_present) = match to {
            DType::F64 => {
                let (b, m, p) = parse(v, val, sink, parse_str_f64)?;
                (ColumnValues::F64(b), m, p)
            }
            DType::F32 => {
                let (b, m, p) = parse(v, val, sink, parse_str_f32)?;
                (ColumnValues::F32(b), m, p)
            }
            DType::I32 => {
                let (b, m, p) = parse(v, val, sink, parse_str_i32)?;
                (ColumnValues::I32(b), m, p)
            }
            DType::I64 => {
                let (b, m, p) = parse(v, val, sink, parse_str_i64)?;
                (ColumnValues::I64(b), m, p)
            }
            _ => unreachable!("numeric target checked before parsing"),
        };
        let validity = if !has_missing {
            Validity::dense()
        } else if !has_present {
            Validity::missing_prefix(n, n)
        } else {
            let mut vb = sink.validity(n)?;
            vb.extend((0..n).map(|i| val.is_valid_in_bounds(i) && !v.get(i).trim().is_empty()))?;
            vb.finish()?
        };
        Ok(Column { data, validity })
    }
}
