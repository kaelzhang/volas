//! Float input facts learned while reading a column.
use std::ops::Range;

use crate::column::{Column, ColumnData};
use crate::Validity;

use super::{Buffer, Float, InputFact, INFINITY_BIT, NAN_BIT, TESTED_FLOOR, ValidFloatFacts, missing};

impl Buffer<f64> {
    /// Refine the numeric fact once for a range that can remember it. An ordinary
    /// append or write may conservatively fall back to the upper bound.
    pub(crate) fn input_fact_with_floor(&self) -> InputFact {
        let known = self.input_fact();
        let before = self.input_state();
        if known != InputFact::Bounded || before & TESTED_FLOOR != 0 {
            return known;
        }
        let fact = known.with_floor(self.as_slice());
        // A recorded Bounded fact proves that this buffer can remember results.
        // A borrowed mutable producer keeps its state unknown.
        if before == InputFact::Bounded as u8 {
            let state = if fact == known { before | TESTED_FLOOR } else { fact as u8 };
            self.set_input_state(state);
        }
        fact
    }
}

impl ValidFloatFacts {
    pub(super) fn scan<T: Float + Into<f64>>(values: &[T], valid: &Validity, start: usize) -> Self {
        let dense = valid.null_count() == 0;
        let mut facts = Self::EMPTY;
        for (offset, &value) in values.iter().enumerate() {
            if dense || valid.is_valid_in_bounds(start + offset) {
                facts.observe(value.into());
                if facts.0 == (InputFact::NonFinite as u64 | NAN_BIT | INFINITY_BIT) {
                    break;
                }
            }
        }
        facts
    }

    fn observe(&mut self, value: f64) {
        let input = InputFact::of(value);
        let input = if input == InputFact::Bounded
            && (value == 0.0 || value.abs() >= missing::INPUT_MAGNITUDE_FLOOR)
        {
            InputFact::WithinBand
        } else {
            input
        };
        let flags = if value.is_nan() { NAN_BIT } else if value.is_infinite() { INFINITY_BIT } else { 0 };
        *self = self.merge(Self(input as u64 | flags));
    }
}

impl Column {
    /// Observe each row during an existing capture pass. The observer memoizes
    /// the facts of valid cells after a complete, ordered pass on owned storage.
    #[doc(hidden)]
    pub fn capture_nan_fact(&self, rows: Range<usize>) -> Option<impl FnMut(usize) + '_> {
        if rows != (0..self.len()) || rows.is_empty() || self.known_has_nan().is_some() {
            return None;
        }
        let owned = match &self.data {
            ColumnData::F64(buffer, _) => !buffer.is_borrowed(),
            ColumnData::F32(buffer, _) => !buffer.is_borrowed(),
            _ => false,
        };
        let mut next = 0;
        let mut facts = ValidFloatFacts::EMPTY;
        owned.then_some(move |row| {
            if row != next || next >= rows.end {
                next = rows.end;
                return;
            }
            if let Some(value) = self.valid_float_at(row) {
                facts.observe(value);
            }
            next += 1;
            if next == rows.end {
                match &self.data {
                    ColumnData::F64(buffer, valid) => buffer.remember_valid_float_facts(valid, facts),
                    ColumnData::F32(buffer, valid) => buffer.remember_valid_float_facts(valid, facts),
                    _ => unreachable!("only owned floats observe NaN facts"),
                }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn capture_remembers_only_a_complete_owned_pass_over_valid_cells() {
        let valid = Validity::from_valid_iter(2, [true, false]).unwrap();
        let masked = Column::f64_with(vec![1.0, f64::NAN], valid).unwrap();
        let clean = Column::f32(vec![1.0, f32::INFINITY]);
        let dirty = Column::f64(vec![1.0, f64::NAN]);
        let foreign = Column::from_f64_buffer(super::super::tests::borrowed(vec![1.0, f64::NAN]), Validity::dense()).unwrap();
        for (column, expected) in [(&masked, false), (&clean, false), (&dirty, true)] {
            assert!(column.capture_nan_fact(0..1).is_none());
            column.capture_nan_fact(0..2).unwrap()(1);
            assert_eq!(column.known_has_nan(), None);
            let mut observe = column.capture_nan_fact(0..2).unwrap();
            observe(0);
            assert_eq!(column.known_has_nan(), None);
            observe(1);
            assert_eq!(column.known_has_nan(), Some(expected));
        }
        assert!(foreign.capture_nan_fact(0..2).is_none());
        assert_eq!(foreign.known_has_nan(), None);
        assert!(clean.valid_float_facts().has_infinity);
    }

    #[test]
    fn a_float64_band_fact_follows_the_visible_values_after_writes() {
        let mut owned = Buffer::from_vec(vec![-0.0, 100.0, -1.0]);
        assert_eq!(owned.input_fact_with_floor(), InputFact::WithinBand);
        let held = owned.clone();
        owned.append(&[f64::from_bits(1)]);
        assert_eq!(held.input_fact(), InputFact::WithinBand);
        assert_eq!(owned.input_fact_with_floor(), InputFact::Bounded);
        assert_eq!(owned.input_fact_with_floor(), InputFact::Bounded);
        owned.set(3, 0.0);
        assert_eq!(owned.input_fact_with_floor(), InputFact::WithinBand);
        owned.set(3, f64::INFINITY);
        assert_eq!(owned.input_fact_with_floor(), InputFact::NonFinite);

        let owner = Arc::new(vec![f64::from_bits(1), 100.0]);
        let immutable = Buffer::from_shared_range(owner, 1..2).unwrap();
        assert_eq!(immutable.input_fact_with_floor(), InputFact::WithinBand);
        assert_eq!(immutable.known_input_fact(), Some(InputFact::WithinBand));
        let foreign = super::super::tests::borrowed(vec![100.0, -0.0]);
        assert_eq!(foreign.input_fact_with_floor(), InputFact::WithinBand);
        assert_eq!(foreign.known_input_fact(), None);
    }
}
