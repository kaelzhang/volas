use volas_core::{Column, Scalar, Validity};

#[path = "na_model/column.rs"]
mod column;
#[path = "na_model/reduction.rs"]
mod reduction;
#[path = "na_model/frame.rs"]
mod frame;
#[path = "na_model/ring.rs"]
mod ring;

fn mask(flags: &[bool]) -> Validity {
    Validity::from_valid_iter(flags.len(), flags.iter().copied()).unwrap()
}

fn scalars(column: &Column) -> Vec<Scalar> {
    (0..column.len()).map(|i| column.numeric_scalar_at(i).unwrap()).collect()
}
