//! The text a cast to `str` writes for one cell, and the exact price of a column of
//! such cells. Values that are not yet a column (NumPy values, held Python cells,
//! Arrow values) use the same encoding and price as the column built from them.

use super::{Column, ColumnValues};
use crate::datetime;

/// One cell a cast to `str` formats: a present value of a volas dtype (including
/// IEEE `NaN` in `F64` / `F32`), or a missing (`NA` / `NaT`) cell. A datetime is
/// its UTC epoch nanoseconds, written as the naive wall clock a datetime column
/// formats to.
#[derive(Clone, Copy, Debug)]
pub enum TextCastCell {
    F64(f64),
    F32(f32),
    I64(i64),
    I32(i32),
    Bool(bool),
    Datetime(i64),
    Missing,
}

/// What a column of cells formats to: the UTF-8 bytes of its present cells, and
/// whether one cell is missing (the output then carries a validity bitmap).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TextCastPrice {
    pub payload_bytes: u128,
    pub has_missing: bool,
}

impl TextCastCell {
    /// Whether the cell is missing: written as no text under a cleared validity bit.
    #[inline]
    pub fn is_missing(self) -> bool {
        matches!(self, Self::Missing)
    }

    /// Write the cell's text into `out` (nothing for a missing cell).
    #[inline]
    pub(crate) fn write(self, out: &mut impl std::fmt::Write) {
        if self.is_missing() {
            return;
        }
        self.write_present(out);
    }

    #[inline]
    fn write_present(self, out: &mut impl std::fmt::Write) {
        // Writing into a counter or a `String` cannot fail.
        let _ = match self {
            Self::F64(x) => write!(out, "{x}"),
            Self::F32(x) => write!(out, "{x}"),
            Self::I64(x) => write!(out, "{x}"),
            Self::I32(x) => write!(out, "{x}"),
            Self::Bool(flag) => out.write_str(bool_text(flag)),
            Self::Datetime(ns) => datetime::write_ns(out, ns),
            Self::Missing => Ok(()),
        };
    }

    #[inline]
    fn present_bytes(self) -> u128 {
        match self {
            Self::I64(x) => integer_bytes(x),
            Self::I32(x) => integer_bytes(i64::from(x)),
            Self::Bool(flag) => bool_text(flag).len() as u128,
            Self::F64(_) | Self::F32(_) | Self::Datetime(_) => {
                let mut counter = LenCounter(0);
                self.write_present(&mut counter);
                counter.0
            }
            Self::Missing => 0,
        }
    }
}

#[inline]
fn integer_bytes(x: i64) -> u128 {
    // Zero has one digit, and unsigned_abs handles i64::MIN.
    u128::from(x.unsigned_abs().checked_ilog10().unwrap_or(0)) + 1 + u128::from(x < 0)
}

#[inline]
fn bool_text(flag: bool) -> &'static str {
    if flag { "True" } else { "False" }
}

impl TextCastPrice {
    #[inline]
    fn add_cell(&mut self, cell: TextCastCell) {
        if cell.is_missing() {
            self.has_missing = true;
        } else {
            self.payload_bytes = self.payload_bytes.saturating_add(cell.present_bytes());
        }
    }
}

/// Counts the bytes written to it, holding none of them.
struct LenCounter(u128);

impl std::fmt::Write for LenCounter {
    #[inline]
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.0 = self.0.saturating_add(s.len() as u128);
        Ok(())
    }
}

/// The exact price of casting `cells` to `str`: the UTF-8 bytes [`TextCastCell::write`]
/// writes for them, and whether one is missing.
pub fn text_cast_price(cells: impl IntoIterator<Item = TextCastCell>) -> TextCastPrice {
    let mut price = TextCastPrice::default();
    for cell in cells {
        price.add_cell(cell);
    }
    price
}

impl Column {
    /// Visit the cells that a cast to text must format, in row order.
    pub(crate) fn try_for_each_text_cell<E>(&self, mut visit: impl FnMut(TextCastCell) -> std::result::Result<(), E>) -> std::result::Result<(), E> {
        macro_rules! cells {
            ($values:expr, $validity:expr, $variant:ident) => {
                for row in 0..$values.len() {
                    visit(if $validity.is_valid_in_bounds(row) {
                        TextCastCell::$variant($values[row])
                    } else {
                        TextCastCell::Missing
                    })?;
                }
            };
        }
        let valid = &self.validity;
        match &self.data {
            ColumnValues::F64(v) => cells!(v, valid, F64),
            ColumnValues::F32(v) => cells!(v, valid, F32),
            ColumnValues::I64(v) => cells!(v, valid, I64),
            ColumnValues::I32(v) => cells!(v, valid, I32),
            ColumnValues::Bool(v) => cells!(v, valid, Bool),
            ColumnValues::Datetime(v) => cells!(v, valid, Datetime),
            ColumnValues::Str(_) => (),
        }
        Ok(())
    }

    /// The exact price of casting this column to `str` ([`text_cast_price`]); a text
    /// column keeps its own payload.
    pub(crate) fn text_cast_price(&self) -> TextCastPrice {
        if let ColumnValues::Str(buffer) = &self.data {
            return TextCastPrice { payload_bytes: buffer.buffers().1.len() as u128, has_missing: self.validity.has_nulls() };
        }
        let mut price = TextCastPrice::default();
        self.try_for_each_text_cell(|cell| {
            price.add_cell(cell);
            Ok::<(), std::convert::Infallible>(())
        }).expect("counting text bytes is infallible");
        price
    }
}

#[cfg(test)]
mod tests {
    use crate::{CastTarget, Column, ColumnView, DType, Validity};

    #[test]
    fn text_cast_price_payload_bytes_is_exact_across_all_dtypes_and_missing_cells() {
        let f64_c = Column::f64(vec![1.5, f64::NAN, 1e20, -0.0]);
        let f32_c = Column::f32(vec![1.5, f32::NAN, -2.25]);
        let i64_c = Column::i64_with(
            vec![0, i64::MIN, i64::MAX, 42],
            Validity::from_valid_iter(4, [true, true, true, false]).unwrap(),
        )
        .unwrap();
        let i32_c = Column::i32_with(
            vec![-100, 0, i32::MAX],
            Validity::from_valid_iter(3, [true, false, true]).unwrap(),
        )
        .unwrap();
        let bool_c = Column::bool_with(
            vec![true, false, true],
            Validity::from_valid_iter(3, [true, true, false]).unwrap(),
        )
        .unwrap();
        let dt_c = {
            let values = vec![0, crate::datetime::NAT, 1_700_000_000_000_000_000];
            let valid = Validity::from_valid_iter(values.len(), values.iter().map(|&v| v != i64::MIN)).unwrap();
            Column::datetime_with(values, valid).unwrap()
        };
        let str_c = Column::str(vec!["abc".into(), "de".into()]);

        for col in [&f64_c, &f32_c, &i64_c, &i32_c, &bool_c, &dt_c, &str_c] {
            let predicted = col.text_cast_price().payload_bytes;
            let cast = col.astype(CastTarget::DType(DType::Utf8)).unwrap();
            let ColumnView::Str(buf, _) = cast.view() else { unreachable!() };
            assert_eq!(
                buf.buffers().1.len() as u128,
                predicted,
                "exact UTF-8 payload mismatch for {:?}",
                col.dtype()
            );
        }
    }
}
