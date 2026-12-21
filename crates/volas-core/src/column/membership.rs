//! Exact comparison probes for columns and frames.

use super::{pair::check_comparable_dtypes, CellKey, Column, DType, Scalar};
use crate::Result;

pub enum MembershipValue<'a> {
    Scalar(Scalar),
    U64(u64),
    Integer { negative: bool, magnitude_le: &'a [u8] },
    Text(&'a str),
    DatetimeNs(i64),
}

pub enum MembershipInput<'a> {
    Column(&'a Column),
    Values(&'a [MembershipValue<'a>]),
    U64s { values: &'a [u64], has_na: bool },
}

pub(super) enum Probe<'a> {
    Na,
    Key(CellKey<'a>),
    Inexact,
}

pub(super) fn probe_value<'a>(dtype: DType, value: &MembershipValue<'a>) -> Result<Probe<'a>> {
    use crate::missing::float_key;
    let key = match *value {
        MembershipValue::Scalar(Scalar::NA(_)) => return Ok(Probe::Na),
        MembershipValue::Scalar(value) => {
            check_comparable_dtypes(dtype, value.dtype())?;
            match value {
                Scalar::F64(value) => CellKey::Float(float_key(value)),
                Scalar::F32(value) => CellKey::Float(float_key(f64::from(value))),
                Scalar::I64(value) => CellKey::Int(value),
                Scalar::I32(value) => CellKey::Int(i64::from(value)),
                Scalar::Bool(value) => CellKey::Bool(value),
                Scalar::NA(_) => unreachable!("missing scalar handled above"),
            }
        }
        MembershipValue::U64(value) => {
            check_comparable_dtypes(dtype, DType::I64)?;
            return integer_probe(false, &value.to_le_bytes());
        }
        MembershipValue::Integer { negative, magnitude_le } => {
            check_comparable_dtypes(dtype, DType::I64)?;
            return integer_probe(negative, magnitude_le);
        }
        MembershipValue::Text(text) if dtype == DType::Datetime => return datetime_text(text),
        MembershipValue::Text(text) => {
            check_comparable_dtypes(dtype, DType::Utf8)?;
            CellKey::Str(text)
        }
        MembershipValue::DatetimeNs(ns) => {
            check_comparable_dtypes(dtype, DType::Datetime)?;
            if ns == crate::datetime::NAT {
                return Ok(Probe::Na);
            }
            CellKey::Datetime(ns)
        }
    };
    Ok(Probe::Key(key.comparable()))
}

pub(super) fn datetime_text(text: &str) -> Result<Probe<'_>> {
    use crate::datetime::{is_nat_text, locate_ns_in_tz};
    if is_nat_text(text) {
        return Ok(Probe::Na);
    }
    Ok(locate_ns_in_tz(text, &crate::Tz::Naive)?
        .exact()
        .map_or(Probe::Inexact, |value| Probe::Key(CellKey::Datetime(value))))
}

fn integer_probe(negative: bool, bytes: &[u8]) -> Result<Probe<'static>> {
    let Some(high) = bytes.iter().rposition(|&byte| byte != 0) else {
        return Ok(Probe::Key(CellKey::Int(0)));
    };
    if high < 8 {
        let mut word = [0; 8];
        word[..=high].copy_from_slice(&bytes[..=high]);
        let magnitude = i128::from(u64::from_le_bytes(word));
        if let Ok(value) = i64::try_from(if negative { -magnitude } else { magnitude }) {
            return Ok(Probe::Key(CellKey::Int(value)));
        }
    }
    // Larger integers can match only when they have an exact finite binary64
    // representation. Zero low bits are implicit in the exponent.
    if high >= 128 {
        return Err(crate::VolasError::PrecisionLoss(
            "integer value exceeds exact finite Float64 range".into(),
        ));
    }
    let low = bytes.iter().position(|&byte| byte != 0).unwrap();
    let first_bit = low * 8 + bytes[low].trailing_zeros() as usize;
    let last_bit = high * 8 + (7 - bytes[high].leading_zeros() as usize);
    if last_bit - first_bit >= 53 {
        return Err(crate::VolasError::PrecisionLoss(
            "integer value cannot be represented exactly as Float64".into(),
        ));
    }
    let mut significand = 0u64;
    for bit in first_bit..=last_bit {
        significand |= u64::from((bytes[bit / 8] >> (bit % 8)) & 1) << (bit - first_bit);
    }
    let mantissa = (significand << (52 - (last_bit - first_bit))) & ((1 << 52) - 1);
    let bits = (u64::from(negative) << 63) | (((last_bit as u64) + 1023) << 52) | mantissa;
    Ok(Probe::Key(CellKey::Float(bits)))
}
