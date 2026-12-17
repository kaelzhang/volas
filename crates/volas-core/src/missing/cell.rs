use crate::{Column, Result, Scalar};

/// Physical validity and IEEE classification of one cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CellFact {
    Finite,
    Na,
    Nan,
    PositiveInfinity,
    NegativeInfinity,
}

/// Physical facts across the operands at one row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JointCellFact {
    Finite,
    Na,
    Nan,
    PositiveInfinity,
    NegativeInfinity,
    MixedInfinity,
}

impl CellFact {
    pub fn of_f64(value: Option<f64>) -> Self {
        match value {
            None => Self::Na,
            Some(value) if value.is_nan() => Self::Nan,
            Some(value) if value == f64::INFINITY => Self::PositiveInfinity,
            Some(value) if value == f64::NEG_INFINITY => Self::NegativeInfinity,
            Some(_) => Self::Finite,
        }
    }

    pub fn of_scalar(value: Scalar) -> Self {
        match value {
            Scalar::NA(_) => Self::Na,
            Scalar::F64(value) => Self::of_f64(Some(value)),
            Scalar::F32(value) => Self::of_f64(Some(f64::from(value))),
            _ => Self::Finite,
        }
    }
}

impl Column {
    pub fn cell_fact(&self, row: usize) -> Result<CellFact> {
        crate::bounds::check_pos(row, self.len(), "row")?;
        Ok(self.cell_fact_in_bounds(row))
    }

    pub(crate) fn cell_fact_in_bounds(&self, row: usize) -> CellFact {
        if !self.is_valid_in_bounds(row) {
            CellFact::Na
        } else {
            self.valid_float_at(row).map_or(CellFact::Finite, |value| CellFact::of_f64(Some(value)))
        }
    }
}

pub fn joint_cell_fact(facts: impl IntoIterator<Item = CellFact>) -> JointCellFact {
    use JointCellFact as Joint;
    let mut joint = Joint::Finite;
    for fact in facts {
        joint = match (joint, fact) {
            (_, CellFact::Na) => return Joint::Na,
            (Joint::Nan, _) | (_, CellFact::Nan) => Joint::Nan,
            (Joint::NegativeInfinity, CellFact::PositiveInfinity)
            | (Joint::PositiveInfinity, CellFact::NegativeInfinity) => Joint::MixedInfinity,
            (Joint::Finite, CellFact::PositiveInfinity) => Joint::PositiveInfinity,
            (Joint::Finite, CellFact::NegativeInfinity) => Joint::NegativeInfinity,
            (joint, _) => joint,
        };
    }
    joint
}
