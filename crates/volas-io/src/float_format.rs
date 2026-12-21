//! Validated printf-style float formatting backed by AR7 reservations.

use std::fmt::{self, Write as _};

use volas_core::budget::{try_alloc_exact_string, MemoryReservation};
use volas_core::{Result, VolasError};

use crate::records::try_push_str_bounded;

/// Maximum fractional precision accepted by `float_format` (matches the exact
/// decimal expansion length of the smallest finite `f64`, `2^-1074`).
pub const MAX_FLOAT_PRECISION: usize = 1074;

/// Validated printf-style float format specification (`%[.N](f|e|g)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FloatFormat {
    precision: Option<usize>,
    kind: char,
}

pub(crate) trait FmtCtx {
    type Buf;
    fn clear(buf: &mut Self::Buf);
    fn as_str(buf: &Self::Buf) -> &str;
    fn push_str(&mut self, buf: &mut Self::Buf, s: &str) -> Result<()>;
}

pub(crate) struct FundedCtx<'a> {
    pub(crate) res: &'a mut MemoryReservation,
    pub(crate) role: &'static str,
}

impl FmtCtx for FundedCtx<'_> {
    type Buf = String;

    #[inline]
    fn clear(buf: &mut String) {
        buf.clear();
    }

    #[inline]
    fn as_str(buf: &String) -> &str {
        buf.as_str()
    }

    #[inline]
    fn push_str(&mut self, buf: &mut String, s: &str) -> Result<()> {
        try_push_str_bounded(buf, s, self.res, self.role)
    }
}

// M26 compat: replaced by frame_to_csv_string_funded / try_format_funded in Step 10 Contract
struct AdmittedCtx<'a, 's, 'b>(&'a mut volas_core::materialization::AllocSink<'s, 'b>);

// M26 compat: replaced by frame_to_csv_string_funded / try_format_funded in Step 10 Contract
impl FmtCtx for AdmittedCtx<'_, '_, '_> {
    type Buf = volas_core::materialization::AdmittedString;

    #[inline]
    fn clear(buf: &mut Self::Buf) {
        buf.clear();
    }

    #[inline]
    fn as_str(buf: &Self::Buf) -> &str {
        buf.as_str()
    }

    #[inline]
    fn push_str(&mut self, buf: &mut Self::Buf, s: &str) -> Result<()> {
        buf.try_push_str(s, self.0)
    }
}

pub(crate) struct CtxFmt<'a, C: FmtCtx> {
    pub(crate) out: &'a mut C::Buf,
    pub(crate) ctx: &'a mut C,
    pub(crate) err: Option<VolasError>,
}

impl<C: FmtCtx> fmt::Write for CtxFmt<'_, C> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        if let Err(err) = self.ctx.push_str(self.out, s) {
            self.err = Some(err);
            return Err(fmt::Error);
        }
        Ok(())
    }
}

fn fmt_into_ctx<C: FmtCtx>(
    out: &mut C::Buf,
    ctx: &mut C,
    args: fmt::Arguments<'_>,
) -> Result<()> {
    let mut writer = CtxFmt {
        out,
        ctx,
        err: None,
    };
    if writer.write_fmt(args).is_err() {
        return Err(writer
            .err
            .unwrap_or_else(|| VolasError::Value("CSV formatting failed".into())));
    }
    Ok(())
}

pub(crate) fn fmt_into_funded(
    out: &mut String,
    res: &mut MemoryReservation,
    role: &'static str,
    args: fmt::Arguments<'_>,
) -> Result<()> {
    let mut ctx = FundedCtx { res, role };
    fmt_into_ctx(out, &mut ctx, args)
}

impl FloatFormat {
    /// Validate and construct a `FloatFormat` from `(precision, kind)`.
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::Value`] if `kind` is not `'f'`, `'e'`, or `'g'`, or if
    /// `precision` exceeds `1074`.
    pub fn new(precision: Option<usize>, kind: char) -> Result<Self> {
        if !matches!(kind, 'f' | 'e' | 'g') || precision.is_some_and(|p| p > MAX_FLOAT_PRECISION) {
            return Err(VolasError::Value(format!(
                "invalid float_format specification: ({precision:?}, {kind:?})"
            )));
        }
        Ok(Self { precision, kind })
    }

    /// Parse a printf-style float format `%[.prec](f|e|g)` (the common pandas
    /// `float_format` forms).
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::Value`] if `fmt` is not a valid `%[.N](f|e|g)` specifier or
    /// its precision exceeds `1074`.
    pub fn parse(fmt: &str) -> Result<Self> {
        let invalid = || {
            VolasError::Value(format!(
                "unsupported float_format \"{fmt}\": expected %[.N]f, %[.N]e or %[.N]g with N <= {MAX_FLOAT_PRECISION}"
            ))
        };
        let body = fmt.strip_prefix('%').ok_or_else(invalid)?;
        let kind = body.chars().last().ok_or_else(invalid)?;
        if !matches!(kind, 'f' | 'e' | 'g') {
            return Err(invalid());
        }
        let precision = match body.strip_prefix('.') {
            Some(rest) => {
                let digits = &rest[..rest.len() - 1];
                if !digits.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(invalid());
                }
                Some(
                    digits
                        .parse::<usize>()
                        .ok()
                        .filter(|p| *p <= MAX_FLOAT_PRECISION)
                        .ok_or_else(invalid)?,
                )
            }
            None if body.len() == 1 => None,
            None => return Err(invalid()),
        };
        Ok(Self { precision, kind })
    }

    /// Apply this float format specification to `value`, appending into `out`
    /// with exact-capacity reservation growth on `res` (AR7 §6.3).
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::Memory`] if scratch or output allocation exceeds
    /// the caller's reservation budget or if the allocator refuses the request.
    pub fn try_format_funded(
        &self,
        value: f64,
        out: &mut String,
        res: &mut MemoryReservation,
    ) -> Result<()> {
        let [_, rounded_cap] = self.scratch_caps();
        let mut rounded = try_alloc_exact_string(rounded_cap, res, "CSV float format")?;
        let result = {
            let mut ctx = FundedCtx {
                res,
                role: "CSV float format",
            };
            self.write_formatted(value, out, &mut rounded, &mut ctx)
        };
        let freed = rounded.capacity() as u64;
        drop(rounded);
        res.shrink(freed);
        result
    }

    // M26 compat: replaced by frame_to_csv_string_funded / try_format_funded in Step 10 Contract
    /// Apply this float format specification to `val` on the caller's allocation sink.
    pub fn try_format_in(
        &self,
        val: f64,
        sink: &mut volas_core::materialization::AllocSink<'_, '_>,
    ) -> Result<volas_core::materialization::AdmittedString> {
        let [field_cap, rounded_cap] = self.scratch_caps();
        let mut fmt_sink = sink.with_role("CSV float format");
        let mut field = fmt_sink.string(field_cap)?;
        let mut rounded = fmt_sink.string(rounded_cap)?;
        let mut ctx = AdmittedCtx(&mut fmt_sink);
        self.write_formatted(val, &mut field, &mut rounded, &mut ctx)?;
        Ok(field)
    }

    pub(crate) fn scratch_caps(self) -> [usize; 2] {
        let p = self.precision.unwrap_or(6);
        match self.kind {
            'e' => [p + 8, p + 8],
            'g' => [p + 8, p + 8],
            _ => [p + 311, 0],
        }
    }

    pub(crate) fn write_formatted<C: FmtCtx>(
        self,
        x: f64,
        field: &mut C::Buf,
        rounded: &mut C::Buf,
        ctx: &mut C,
    ) -> Result<()> {
        if !x.is_finite() {
            return fmt_into_ctx(field, ctx, format_args!("{x}"));
        }
        let p = self.precision.unwrap_or(6);
        if self.kind == 'f' {
            return fmt_into_ctx(field, ctx, format_args!("{x:.p$}"));
        }
        let digits = if self.kind == 'g' {
            p.saturating_sub(1)
        } else {
            p
        };
        C::clear(rounded);
        fmt_into_ctx(rounded, ctx, format_args!("{x:.digits$e}"))?;
        let (mantissa, exponent) = C::as_str(rounded)
            .split_once('e')
            .expect("scientific form");
        let exponent: i32 = exponent.parse().expect("decimal exponent");
        if self.kind == 'e' {
            fmt_into_ctx(field, ctx, format_args!("{mantissa}e{exponent:+03}"))
        } else if exponent < -4 || exponent >= p.max(1) as i32 {
            fmt_into_ctx(
                field,
                ctx,
                format_args!("{}e{exponent:+03}", trim_fraction(mantissa)),
            )
        } else {
            let decimals = (p.max(1) as i64 - 1 - i64::from(exponent)).max(0) as usize;
            C::clear(rounded);
            fmt_into_ctx(rounded, ctx, format_args!("{x:.decimals$}"))?;
            let trimmed = trim_fraction(C::as_str(rounded));
            ctx.push_str(field, trimmed)
        }
    }
}

fn trim_fraction(s: &str) -> &str {
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.')
    } else {
        s
    }
}
