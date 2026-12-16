use volas_core::{Column, DataFrame};

pub(super) const ROWS: usize = 80;
pub(super) const CUT: usize = 40;

pub(super) fn frame() -> DataFrame {
    let names = ["open", "high", "low", "close"];
    let wave =
        |i: usize, k: usize| 100.0 + 9.0 * ((i * (k + 3)) as f64 * 0.37).sin() + (i % 7) as f64;
    let cols = names
        .iter()
        .enumerate()
        .map(|(k, _)| Column::f64((0..ROWS).map(|i| wave(i, k)).collect()))
        .collect();
    DataFrame::new(names.iter().map(|s| s.to_string()).collect(), cols, None).unwrap()
}
