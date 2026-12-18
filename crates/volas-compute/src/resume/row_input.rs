//! Shared row-input decoding and cursor metadata for column kernels and continuation codecs.

use std::ops::Range;

use volas_core::{Column, NanPolicy, Result, VolasError};

use crate::missing::KernelRow;
use volas_core::missing::CellFact;
use crate::raw::kernels::clock;
use crate::state_words::{read_integer, read_optional_row, read_u32, write_integer, write_optional_row};

/// Position of a continuation checkpoint within the original table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndicatorCursor {
    pub history_start: usize,
    pub next_row: usize,
    pub last_observation: Option<usize>,
}

impl IndicatorCursor {
    pub(crate) fn new(history_start: usize) -> Self {
        Self { history_start, next_row: history_start, last_observation: None }
    }

    pub(crate) fn candidate(self, absolute: usize, observed: bool) -> Result<Self> {
        if absolute < self.next_row {
            return Err(VolasError::Value("indicator rows must advance".into()));
        }
        let next_row = absolute
            .checked_add(1)
            .ok_or_else(|| VolasError::Value("invalid indicator continuation state".into()))?;
        let last_observation = if observed { Some(absolute) } else { self.last_observation };
        Ok(Self { next_row, last_observation, ..self })
    }

    pub(crate) fn range(self) -> Range<usize> { self.history_start..self.next_row }

    pub(crate) fn write(self, words: &mut [f64]) {
        write_integer(self.history_start, &mut words[..2]);
        write_integer(self.next_row, &mut words[2..4]);
        write_optional_row(self.last_observation, &mut words[4..7]);
    }

    pub(crate) fn read(words: &[f64]) -> Option<Self> {
        let history_start = read_integer(&words[..2])?;
        let next_row = read_integer(&words[2..4])?;
        let last_observation = read_optional_row(&words[4..7])?;
        let cursor = Self { history_start, next_row, last_observation };
        (history_start <= next_row
            && last_observation.is_none_or(|row| cursor.range().contains(&row))).then_some(cursor)
    }
}

#[derive(Clone, Copy)]
pub(crate) enum RowInput<'a> {
    Columns {
        inputs: &'a [&'a Column],
        row: usize,
    },
    Values(&'a [Option<f64>]),
    Scalars(&'a [volas_core::Scalar]),
}

#[derive(Clone, Copy)]
pub(crate) enum Deferred {
    Number(f64),
    OutsideFloatDomain(i64),
}

impl Deferred {
    fn class(value: Option<Self>) -> CellFact {
        match value {
            Some(Self::OutsideFloatDomain(_)) => CellFact::Finite,
            Some(Self::Number(value)) => CellFact::of_f64(Some(value)),
            None => CellFact::Na,
        }
    }

    pub(crate) fn read(self, policy: NanPolicy) -> Result<f64> {
        self.read_as(policy, "an indicator")
    }

    pub(crate) fn read_as(self, policy: NanPolicy, role: &str) -> Result<f64> {
        match self {
            Self::Number(number) => {
                crate::missing::admit_value(Some(number), policy)?;
                Ok(number)
            }
            Self::OutsideFloatDomain(value) => {
                Err(volas_core::numeric::outside_f64_domain(value, role))
            }
        }
    }

    pub(crate) fn restore([tag, value]: [f64; 2]) -> Option<Self> {
        match read_u32(tag)? {
            1 => Some(Self::Number(value)),
            2 if !volas_core::numeric::in_f64_domain(value.to_bits() as i64) => {
                Some(Self::OutsideFloatDomain(value.to_bits() as i64))
            }
            _ => None,
        }
    }

    pub(crate) fn write(self, words: &mut [f64]) {
        words.copy_from_slice(&match self {
            Self::Number(value) => [1.0, value],
            Self::OutsideFloatDomain(value) => [2.0, f64::from_bits(value as u64)],
        });
    }
}

/// Resolve a joint observation after testing presence in every slot.
pub(crate) fn read_deferred<const N: usize>(
    values: [Option<Deferred>; N],
    policy: NanPolicy,
) -> Result<Option<[f64; N]>> {
    if crate::missing::admit_participation(values.into_iter().map(Deferred::class), policy)?
        == KernelRow::Gap
    {
        return Ok(None);
    }
    let mut output = [0.0; N];
    for (destination, value) in output.iter_mut().zip(values) {
        *destination = value.expect("joint observation").read(policy)?;
    }
    Ok(Some(output))
}

impl RowInput<'_> {
    pub(crate) fn check_width(self, expected: usize) -> Result<()> {
        let actual = match self {
            Self::Columns { inputs, .. } => inputs.len(),
            Self::Values(values) => values.len(),
            Self::Scalars(values) => values.len(),
        };
        if actual != expected {
            return Err(VolasError::Shape(
                "incorrect number of indicator operands".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn validate_f64(self, absolute: usize) -> Result<()> {
        if let Self::Scalars(values) = self {
            for value in values {
                if let volas_core::Scalar::I64(integer) = *value {
                    if !volas_core::numeric::in_f64_domain(integer) {
                        return Err(crate::missing::input_error_at_row(
                            volas_core::numeric::outside_f64_domain(integer, "an indicator"),
                            absolute,
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    pub(crate) fn deferred(self, slot: usize, policy: NanPolicy) -> Option<Deferred> {
        let integer = |value: i64| {
            if volas_core::numeric::in_f64_domain(value) {
                Deferred::Number(value as f64)
            } else {
                Deferred::OutsideFloatDomain(value)
            }
        };
        let value = match self {
            Self::Values(values) => Deferred::Number(values[slot]?),
            Self::Scalars(values) => match values[slot] {
                volas_core::Scalar::NA(_) => return None,
                volas_core::Scalar::F64(v) => Deferred::Number(v),
                volas_core::Scalar::F32(v) => Deferred::Number(f64::from(v)),
                volas_core::Scalar::I32(v) => Deferred::Number(f64::from(v)),
                volas_core::Scalar::I64(v) => integer(v),
                volas_core::Scalar::Bool(v) => Deferred::Number(f64::from(u8::from(v))),
            },
            Self::Columns { inputs, row } => {
                let column = inputs[slot];
                if !column.is_valid(row) {
                    return None;
                }
                if let Some(values) = column.as_i64() {
                    integer(values[row])
                } else {
                    Deferred::Number(column.get_f64(row))
                }
            }
        };
        (clock::participation([Deferred::class(Some(value))], policy) != KernelRow::Gap).then_some(value)
    }

    pub(crate) fn read<const N: usize>(
        self,
        indices: [usize; N],
        policy: NanPolicy,
    ) -> Result<Option<[f64; N]>> {
        read_deferred(
            indices.map(|i| self.deferred(i, NanPolicy::Propagate)),
            policy,
        )
    }

    pub(crate) fn complete(self, count: usize, policy: NanPolicy) -> bool {
        let classes =
            (0..count).map(|slot| Deferred::class(self.deferred(slot, NanPolicy::Propagate)));
        clock::participation(classes, policy) != KernelRow::Gap
    }

    pub(crate) fn joint(self, count: usize, policy: NanPolicy) -> Result<[Option<f64>; 8]> {
        let mut values = [None; 8];
        let mut read = [Some(Deferred::Number(0.0)); 8];
        for (slot, value) in read[..count].iter_mut().enumerate() {
            *value = self.deferred(slot, NanPolicy::Propagate);
        }
        if let Some(row) = read_deferred(read, policy)? {
            for (value, input) in values[..count].iter_mut().zip(row) {
                *value = Some(input);
            }
        }
        Ok(values)
    }
}
