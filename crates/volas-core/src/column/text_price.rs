//! The text a cast to `str` writes for one cell, and the exact price of a column of
//! such cells. Values that are not yet a column (NumPy values, held Python cells,
//! Arrow values) use the same encoding and price as the column built from them.

use crate::column::{Column, ColumnData};
use crate::datetime;

/// One cell a cast to `str` formats: a value of a volas dtype, or a missing cell
/// (a float NaN and a datetime NaT are missing too). A datetime is its UTC epoch
/// nanoseconds, written as the naive wall clock a datetime column formats to.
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
        match self {
            Self::F64(x) => x.is_nan(),
            Self::F32(x) => x.is_nan(),
            Self::Datetime(ns) => ns == datetime::NAT,
            Self::Missing => true,
            Self::I64(_) | Self::I32(_) | Self::Bool(_) => false,
        }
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
    /// Visit the cells of a non-text column in row order as a cast to `str` reads
    /// them; `false` (nothing visited) for a text column, which a cast to `str` keeps.
    pub(crate) fn for_each_text_cell(&self, mut visit: impl FnMut(TextCastCell)) -> bool {
        let masked = |valid: bool, cell: TextCastCell| if valid { cell } else { TextCastCell::Missing };
        match &self.data {
            ColumnData::F64(v) => v.iter().for_each(|&x| visit(TextCastCell::F64(x))),
            ColumnData::F32(v) => v.iter().for_each(|&x| visit(TextCastCell::F32(x))),
            ColumnData::I64(v, val) => {
                v.iter().enumerate().for_each(|(i, &x)| visit(masked(val.is_valid_in_bounds(i), TextCastCell::I64(x))));
            }
            ColumnData::I32(v, val) => {
                v.iter().enumerate().for_each(|(i, &x)| visit(masked(val.is_valid_in_bounds(i), TextCastCell::I32(x))));
            }
            ColumnData::Bool(v, val) => {
                v.iter().enumerate().for_each(|(i, &b)| visit(masked(val.is_valid_in_bounds(i), TextCastCell::Bool(b))));
            }
            ColumnData::Datetime(v) => v.iter().for_each(|&ns| visit(TextCastCell::Datetime(ns))),
            ColumnData::Str(..) => return false,
        }
        true
    }

    /// The exact price of casting this column to `str` ([`text_cast_price`]); a text
    /// column keeps its own payload.
    pub(crate) fn text_cast_price(&self) -> TextCastPrice {
        if let ColumnData::Str(buffer, validity) = &self.data {
            return TextCastPrice { payload_bytes: buffer.buffers().1.len() as u128, has_missing: validity.has_nulls() };
        }
        let mut price = TextCastPrice::default();
        self.for_each_text_cell(|cell| price.add_cell(cell));
        price
    }
}
