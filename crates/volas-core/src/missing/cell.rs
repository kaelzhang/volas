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
