//! Publish a compute-owned scalar transition through the cache session.

use crate::types::Ast;
use volas_core::{DataFrame, IndicatorOptions, Result, Scalar, dataframe::CacheSession};

#[derive(Clone, Copy)]
pub(crate) enum StepOutcome {
    NotApplicable,
    Declined,
    Stepped,
}

impl StepOutcome {
    pub(super) fn stepped(value: Option<Scalar>) -> Self {
        value.map_or(Self::Declined, |_| Self::Stepped)
    }
}

pub(crate) fn advance(
    session: &mut CacheSession<'_>, df: &DataFrame, ast: &Ast, position: (usize, usize), options: IndicatorOptions,
) -> Result<StepOutcome> {
    super::state::advance_ring(session, df, ast, position, options)
}
