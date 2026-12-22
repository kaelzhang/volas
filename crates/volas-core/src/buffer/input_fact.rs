//! Float input facts learned while reading a buffer.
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

    pub(crate) fn observe(&mut self, value: f64) {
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

#[cfg(test)]
mod tests {
    use super::*;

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

        let budget = crate::MemoryBudget::tracked();
        let slab = Buffer::try_slab_with_reservation(
            vec![f64::from_bits(1), 100.0],
            budget.try_reserve(0, "test slab").unwrap(),
        )
        .unwrap();
        let immutable = slab(1..2, false, None).unwrap();
        assert_eq!(immutable.input_fact_with_floor(), InputFact::WithinBand);
        assert_eq!(immutable.known_input_fact(), Some(InputFact::WithinBand));
        let foreign = super::super::tests::borrowed(vec![100.0, -0.0]);
        assert_eq!(foreign.input_fact_with_floor(), InputFact::WithinBand);
        assert_eq!(foreign.known_input_fact(), None);
    }
}
