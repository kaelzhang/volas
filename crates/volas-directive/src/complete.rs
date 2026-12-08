//! The arguments and operand slots of a bound command.

use crate::spec::CommandSpec;
use crate::types::{ArgValue, BoundNode};

/// A bound command: canonical name / sub, typed arguments, `@` series, its line's spec.
#[derive(Clone, Copy)]
pub(crate) struct BoundCommand<'a> {
    pub(crate) name: &'a str,
    pub(crate) sub: Option<&'a str>,
    pub(crate) args: &'a [ArgValue],
    pub(crate) series: &'a [BoundNode],
    pub(crate) spec: &'a CommandSpec,
}
