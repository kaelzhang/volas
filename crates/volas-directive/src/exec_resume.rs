//! Incremental directive resume support for cached computed columns.

use std::borrow::Cow;

use crate::bind::bind_bare;
use crate::spec::CommandSpec;
use crate::types::{ArgValue, Bound, BoundNode, Command, Node};

/// A bound command: canonical name / sub, typed arguments, `@` series, its line's spec.
#[derive(Clone, Copy)]
pub(crate) struct BoundCommand<'a> {
    pub(crate) name: &'a str,
    pub(crate) sub: Option<&'a str>,
    pub(crate) args: &'a [ArgValue],
    pub(crate) series: &'a [BoundNode],
    pub(crate) spec: &'a CommandSpec,
}

mod chain;
pub(crate) mod history;
pub(crate) mod plan;
pub(crate) mod recurrence;
pub(crate) mod states;

pub(crate) use recurrence::typed_values;

/// The bound command run by a continuation, including a bare command name.
pub(crate) fn as_command(node: &BoundNode) -> Option<Cow<'_, Command<Bound>>> {
    match node {
        Node::Command(cmd) if cmd.args.slot.is_none() => Some(Cow::Borrowed(cmd)),
        Node::Name(name) if !name.is_empty() => Some(Cow::Owned(bind_bare(name).ok()?)),
        _ => None,
    }
}

/// The bound command `cmd` as the execution and recurrence arms read it.
pub(crate) fn bound(cmd: &Command<Bound>) -> BoundCommand<'_> {
    BoundCommand {
        name: &cmd.name,
        sub: cmd.sub.as_deref(),
        args: &cmd.args.values,
        series: &cmd.series,
        spec: &cmd.args.spec,
    }
}
