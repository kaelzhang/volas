//! The lazily learned lower magnitude bound for a contiguous float64 view.
use super::{Buffer, InputFact, NanFact, TESTED_FLOOR};

impl Buffer<f64> {
    /// Refine the numeric fact once for a range that can remember it. An ordinary
    /// append or write may conservatively fall back to the upper bound.
    pub(crate) fn input_fact_with_floor(&self) -> InputFact {
        let known = self.input_fact();
        let before = self.input.get();
        if known != InputFact::Bounded || before & TESTED_FLOOR != 0 {
            return known;
        }
        let fact = known.with_floor(self.as_slice());
        // A recorded Bounded fact proves that this buffer can remember results.
        // A borrowed mutable producer keeps its state unknown.
        if before == InputFact::Bounded as u8 {
            let state = if fact == known { before | TESTED_FLOOR } else { fact as u8 };
            self.input.set(state);
        }
        fact
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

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
