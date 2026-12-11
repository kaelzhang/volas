use super::*;
#[derive(Default)]
struct Calls(usize);
impl super::sealed::Sealed for Calls {}
impl StateSink for Calls {
    const CAPTURE: bool = true;
    fn next_end(&self, start: usize, len: usize) -> usize {
        if start < len { len - 1 } else { len }
    }
    fn record(&mut self, _: usize, _: usize, _: impl FnOnce(&mut Vec<f64>)) { self.0 += 1; }
    fn compose(&mut self, _: usize, _: &[&Self], _: usize, _: impl Fn(usize, &mut Vec<f64>)) { self.0 += 1; }
}
#[test]
fn a_seeded_smoother_publishes_only_its_terminal_rows() {
    for n in [100, 10_000] {
        let data = vec![100.0; n];
        let mut calls = Calls::default();
        crate::raw::indicators::ema_pass(&data, 20, &mut calls);
        assert_eq!(calls.0, 2, "n={n}");
    }
}
#[test]
fn a_composite_uses_one_publication_envelope() {
    for n in [100, 10_000] {
        let data = vec![100.0; n];
        let mut calls = Calls::default();
        let op = crate::raw::indicators::FiniteComposition::bbi([2, 3, 5, 20]).unwrap();
        let values = op.series(n, |_, i| Some(data[i]), &mut calls);
        assert_eq!(values.len(), n);
        assert_eq!(values[n - 1], 100.0);
        assert_eq!(calls.0, 1, "n={n}");
    }
}

#[test]
fn mfi_publishes_outside_its_numerical_spans() {
    use crate::raw::indicators::mfi_pass;
    for n in [100, 10_000] {
        let data: Vec<_> = (0..n).map(|i| 100.0 + (i as f64 / 7.0).sin()).collect();
        let mut calls = Calls::default();
        let captured = mfi_pass(&data, &data, &data, &data, 14, 0, &mut calls);
        let plain = mfi_pass(&data, &data, &data, &data, 14, 0, &mut ());
        assert!(captured.iter().zip(plain).all(|(a, b)| a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan()));
        assert_eq!(calls.0, 3, "n{n}");
    }
}
