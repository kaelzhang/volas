//! Exact comparison probes for columns and frames.

use super::{pair::check_comparable_dtypes, CellKey, Column, DType, Scalar};
use crate::materialization::{AdmittedWorkspace, AllocationOwner, BudgetScope, MemoryBudget};
use crate::{Result, SeededHashSet};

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

pub(crate) struct Membership<'a> {
    keys: SeededHashSet<CellKey<'a>>,
    has_na: bool,
    table: Option<AllocationOwner>,
}

impl Column {
    pub fn isin_many(
        &self, candidates: &[MembershipInput<'_>], budget: &mut MemoryBudget,
    ) -> Result<Column> {
        let mut scope = budget.scope();
        let probes = Membership::new(self.dtype(), candidates, &mut scope)?;
        let out = probes.apply(self, &mut scope)?;
        scope.commit();
        Ok(out)
    }
}

impl<'a> Membership<'a> {
    pub(crate) fn new(
        dtype: DType, candidates: &[MembershipInput<'a>], scope: &mut BudgetScope<'_>,
    ) -> Result<Self> {
        let mut set = Self { keys: SeededHashSet::default(), has_na: false, table: None };
        let workspace = scope.workspace("isin membership set");
        for source in candidates {
            match *source {
                MembershipInput::Column(column) => {
                    let parse_text = dtype == DType::Datetime && column.dtype() == DType::Utf8;
                    if !parse_text {
                        check_comparable_dtypes(dtype, column.dtype())?;
                    }
                    for row in 0..column.len() {
                        let probe = match column.cell_key(row) {
                            None => Probe::Na,
                            Some(CellKey::Str(text)) if parse_text => datetime_text(text)?,
                            Some(key) => Probe::Key(key.comparable()),
                        };
                        set.insert(probe, &workspace, scope)?;
                    }
                }
                MembershipInput::Values(values) => {
                    for value in values {
                        set.insert(probe_value(dtype, value)?, &workspace, scope)?;
                    }
                }
                MembershipInput::U64s { values, has_na } => {
                    if has_na {
                        set.insert(Probe::Na, &workspace, scope)?;
                    }
                    for &value in values {
                        set.insert(probe_value(dtype, &MembershipValue::U64(value))?, &workspace, scope)?;
                    }
                }
            }
        }
        Ok(set)
    }

    fn insert(
        &mut self, probe: Probe<'a>, workspace: &AdmittedWorkspace, scope: &mut BudgetScope<'_>,
    ) -> Result<()> {
        let key = match probe {
            Probe::Na => {
                self.has_na = true;
                return Ok(());
            }
            Probe::Key(key) if !self.keys.contains(&key) => key,
            _ => return Ok(()),
        };
        if self.keys.len() == self.keys.capacity() {
            use crate::materialization::{capacity_overflow, hashset_table_bytes, reservation_error};
            let needed = self.keys.len().checked_add(1).ok_or_else(|| capacity_overflow("isin membership set"))?;
            let capacity = needed.max(self.keys.len().saturating_mul(2)).max(4);
            let bytes = hashset_table_bytes::<CellKey<'_>>(capacity);
            let reservation = workspace.reserve(capacity, bytes)?;
            self.keys.try_reserve(capacity - self.keys.len())
                .map_err(|_| reservation_error(capacity, "isin membership set"))?;
            let actual = hashset_table_bytes::<CellKey<'_>>(self.keys.capacity());
            self.table = Some(reservation.publish_from_scope(scope, actual)?);
        }
        self.keys.insert(key);
        Ok(())
    }

    pub(crate) fn apply(&self, input: &Column, scope: &mut BudgetScope<'_>) -> Result<Column> {
        let workspace = scope.workspace("isin result");
        let mut values = workspace.vec(input.len())?;
        for row in 0..input.len() {
            let present = input.cell_key(row).map_or(self.has_na, |key| self.keys.contains(&key.comparable()));
            values.try_push(present, &workspace)?;
        }
        let data = super::ColumnValues::Bool(crate::Buffer::from_admitted(values, &workspace)?);
        Ok(Column { data, validity: crate::Validity::dense() })
    }
}

enum Probe<'a> {
    Na,
    Key(CellKey<'a>),
    Inexact,
}

fn probe_value<'a>(dtype: DType, value: &MembershipValue<'a>) -> Result<Probe<'a>> {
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

fn datetime_text(text: &str) -> Result<Probe<'_>> {
    use crate::datetime::{is_nat_text, locate_ns_in_tz};
    if is_nat_text(text) {
        return Ok(Probe::Na);
    }
    Ok(locate_ns_in_tz(text, &crate::Tz::Naive)?.exact()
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
