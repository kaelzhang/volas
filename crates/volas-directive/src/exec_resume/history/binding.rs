use std::collections::HashSet;
use std::fmt::Write;
use std::sync::Arc;

use volas_core::{Column, DataFrame, DType, Result, VolasError};
use volas_compute::IndicatorOptions;

use crate::exec_resume::{as_command, required_raw_from, state};
use crate::live::{Checkpoint, CheckpointBinding, CheckpointPhase, LiveFrame, SourceGeneration};
use crate::operands::Frame;
use crate::types::{Ast, BoundNode, Node};

use super::raw_checkpoint_supported;

pub(crate) fn all_columns(node: &BoundNode, accepts: &mut impl FnMut(&str) -> bool) -> bool {
    match node {
        Node::Data(n) => accepts(n),
        Node::Name(n) if as_command(node).is_none() => accepts(n),
        Node::Command(_) | Node::Name(_) => {
            let cmd = as_command(node).expect("a bound command or a command name");
            cmd.args.spec.series.iter().enumerate().all(|(i, default)| {
                match crate::exec::operand(&cmd.series, i) {
                    Some(s) => all_columns(s, accepts),
                    None => accepts(default),
                }
            })
        }
        Node::Unary { operand, .. } => all_columns(operand, accepts),
        Node::Binary { left, right, .. } => all_columns(left, accepts) && all_columns(right, accepts),
        Node::Scalar(_) => true,
    }
}

/// Whether the retained schema contains every physical input of the bound directive.
pub(crate) fn inputs_present(node: &Ast, frame: &DataFrame) -> bool {
    inputs_present_in(node, |name| frame.has_column(name))
}

pub(crate) fn inputs_present_in(node: &Ast, mut has: impl FnMut(&str) -> bool) -> bool {
    all_columns(node.node(), &mut has)
}

/// Identity of a bound directive and its ordered resolved input schema.
pub fn checkpoint_key(node: &Ast, source_dtype: impl Fn(&str) -> Option<DType>) -> Result<Arc<str>> {
    fn field(key: &mut String, value: &str) {
        write!(key, "{}:", value.len()).expect("writing to a String");
        key.push_str(value);
    }

    fn source(key: &mut String, name: &str, dtype: &impl Fn(&str) -> Option<DType>) -> Result<()> {
        let dtype = dtype(name).ok_or_else(|| crate::operands::missing_column(name))?;
        field(key, "data");
        field(key, name);
        field(key, &dtype.to_string());
        Ok(())
    }

    fn inputs(key: &mut String, node: &BoundNode, dtype: &impl Fn(&str) -> Option<DType>) -> Result<()> {
        let command = |key: &mut String, cmd: &crate::types::Command<crate::types::Bound>| {
            field(key, "command");
            field(key, &cmd.name);
            field(key, cmd.sub.as_deref().unwrap_or_default());
            field(key, &cmd.args.values.len().to_string());
            for arg in &cmd.args.values {
                field(key, &arg.to_token());
            }
            field(key, &cmd.args.spec.series.len().to_string());
            for (slot, role) in cmd.args.spec.series.iter().enumerate() {
                field(key, role);
                match crate::exec::operand(&cmd.series, slot) {
                    Some(operand) => inputs(key, operand, dtype)?,
                    None => source(key, role, dtype)?,
                }
            }
            Ok(())
        };
        match node {
            Node::Data(name) => source(key, name, dtype),
            Node::Name(name) => {
                if dtype(name).is_some() {
                    source(key, name, dtype)
                } else if let Ok(cmd) = crate::bind::bind_bare(name) {
                    command(key, &cmd)
                } else {
                    source(key, name, dtype)
                }
            }
            Node::Command(cmd) => command(key, cmd),
            Node::Scalar(number) => {
                field(key, "literal");
                field(key, if matches!(number, crate::types::Number::Int(_)) { "int" } else { "float" });
                field(key, &number.token());
                Ok(())
            }
            Node::Unary { op, operand } => {
                field(key, match op { crate::types::UnaryOp::Not => "not", crate::types::UnaryOp::Neg => "neg" });
                inputs(key, operand, dtype)
            }
            Node::Binary { left, op, right } => {
                field(key, op.token());
                inputs(key, left, dtype)?;
                inputs(key, right, dtype)
            }
        }
    }

    let mut key = String::new();
    field(&mut key, &crate::stringify(node));
    inputs(&mut key, node.node(), &source_dtype)?;
    Ok(key.into())
}

/// Match the bound directive, argument and input identity fields while
/// permitting the numeric dtypes of previously admitted inputs to change.
#[doc(hidden)]
pub fn same_binding_lineage(mut left: &str, mut right: &str) -> bool {
    if left == right {
        return true;
    }
    fn field<'a>(key: &mut &'a str) -> Option<&'a str> {
        let (len, rest) = key.split_once(':')?;
        let len = len.parse::<usize>().ok()?;
        let value = rest.get(..len)?;
        *key = rest.get(len..)?;
        Some(value)
    }
    let numeric = |name: &str| {
        DType::ALL.iter().any(|dtype| dtype.is_numeric() && dtype.name() == name)
    };
    let head = field(&mut left);
    if head.is_none() || head != field(&mut right) {
        return false;
    }
    while !left.is_empty() && !right.is_empty() {
        let part = field(&mut left);
        if part.is_none() || part != field(&mut right) {
            return false;
        }
        if part == Some("data") {
            let name = field(&mut left);
            if name.is_none() || name != field(&mut right) {
                return false;
            }
            let (Some(a), Some(b)) = (field(&mut left), field(&mut right)) else {
                return false;
            };
            if a != b && !(numeric(a) && numeric(b)) {
                return false;
            }
        }
    }
    left.is_empty() && right.is_empty()
}

pub(crate) fn key_for(frame: &LiveFrame, node: &Ast) -> Result<Arc<str>> {
    checkpoint_key(node, |name| {
        (!frame.is_computed(name)).then(|| frame.frame().column(name).ok().map(Column::dtype)).flatten()
    })
}

pub(crate) fn key_for_data(frame: &DataFrame, node: &Ast) -> Result<Arc<str>> {
    checkpoint_key(node, |name| frame.column(name).ok().map(Column::dtype))
}

pub(crate) fn source_binding(
    frame: Frame<'_>, node: &Ast, since: usize, end: usize,
) -> Result<CheckpointBinding> {
    binding_for_key(frame, since, end, || key_for_data(frame.data(), node))
}

pub(super) fn binding_for_key(
    frame: Frame<'_>, since: usize, end: usize, key: impl FnOnce() -> Result<Arc<str>>,
) -> Result<CheckpointBinding> {
    let end = frame.origin().checked_add(end)
        .ok_or_else(|| VolasError::Value("checkpoint end is out of range".into()))?;
    if let Some(proof) = frame.proof() {
        return proof.checkpoint_binding(key()?, frame.options(), since, end);
    }
    let height = frame.height();
    let frame_end = frame.origin().checked_add(height)
        .ok_or_else(|| VolasError::Value("checkpoint end is out of range".into()))?;
    if since >= end || end > frame_end {
        return Err(VolasError::Value("checkpoint range is outside source history".into()));
    }
    Ok(CheckpointBinding {
        key: key()?,
        options: frame.options(),
        source: SourceGeneration::standalone(),
        history_start: since,
        covered: since..end,
        phase: if height > 0 && end == frame_end { CheckpointPhase::Forming } else { CheckpointPhase::Closed },
    })
}

pub(crate) fn applicable(
    frame: Frame<'_>, node: &Ast, since: usize, point: &Checkpoint,
) -> Result<bool> {
    let proven = match frame.proof() {
        Some(proof) => proof.proves_checkpoint_record(point),
        None => {
            let binding = point.binding();
            binding.source == SourceGeneration::standalone()
                && binding.covered.start == binding.history_start
                && !binding.covered.is_empty()
                && binding.covered.end <= frame.origin().saturating_add(frame.height())
        }
    };
    if !proven {
        return Ok(false);
    }
    let key = key_for_data(frame.data(), node)?;
    match validate_checkpoint_record(node, &key, frame.options(), since, point) {
        Ok(()) => {
            let needs = point.state.as_deref().map(|words| required_raw_from(node, frame.options(), words))
                .transpose()?.flatten();
            Ok(needs.is_none_or(|start| frame.origin() <= start))
        }
        Err(error @ VolasError::Memory(_)) => Err(error),
        Err(_) => Ok(false),
    }
}

pub fn validate_checkpoint_record(
    node: &Ast, key: &str, options: IndicatorOptions, since: usize, point: &Checkpoint,
) -> Result<()> {
    let binding = point.binding();
    let invalid = || VolasError::Value("invalid directive checkpoint".into());
    let start = binding.history_start;
    if binding.key.as_ref() != key || binding.options != options
        || !checkpoint_history_start_matches(node, point, since)
        || binding.covered.start != start || binding.covered.is_empty()
        || point.at.checked_add(1) != Some(binding.covered.end)
    {
        return Err(invalid());
    }
    if let Some(words) = point.state.as_deref() {
        if point.raw_rows != 0 || !point.raw.is_empty() {
            return Err(invalid());
        }
        return state::validate_state_record_by(node, key, options, since, binding, words.len(), |i| words[i]);
    }
    let packed = point.observation_positions().is_some();
    if !super::raw_checkpoint_extent_is_valid(node, options, point.raw_rows, packed)
        || !point.valid_record()
        || packed && !crate::exec_resume::window_history::validate(node, options, point)
    {
        return Err(invalid());
    }
    let mut expected = checkpoint_raw_columns(node, options).ok_or_else(invalid)?;
    if point.raw_span() != Some((start, binding.covered.end))
        || point.raw.len() != expected.len()
        || !point.raw.iter().all(|(name, col)| col.len() == point.raw_rows && expected.remove(name))
    {
        return Err(invalid());
    }
    let raw_key = checkpoint_key(node, |name| {
        point.raw.iter().find(|(input, _)| input == name).map(|(_, column)| column.dtype())
    }).map_err(|_| invalid())?;
    if raw_key.as_ref() != key {
        return Err(invalid());
    }
    Ok(())
}

/// A stateless finite window may carry only the suffix of its input history.
pub fn checkpoint_history_start_matches(node: &Ast, point: &Checkpoint, since: usize) -> bool {
    checkpoint_history_start_is_valid(node, point.state.is_some(), point.binding().history_start, since)
}

pub fn checkpoint_history_start_is_valid(
    node: &Ast, stateful: bool, history_start: usize, since: usize,
) -> bool {
    history_start == since
        || (!stateful && history_start > since && super::bounded_raw_history(node))
}

/// The data column names a raw checkpoint of `node` carries, or `None` when
/// `node` does not support raw checkpoints (neither carries continuation state
/// nor needs an observation-clock prefix).
pub fn checkpoint_raw_columns(node: &Ast, options: IndicatorOptions) -> Option<HashSet<String>> {
    if !raw_checkpoint_supported(node, options) {
        return None;
    }
    let mut seen = HashSet::new();
    all_columns(node.node(), &mut |name| {
        seen.insert(name.to_owned());
        true
    });
    Some(seen)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lossy_or_signed_zero_prefixes_cannot_rebind() {
        use crate::live::computed::same_indicator_f64_prefix;
        for (before, after) in [
            (Column::f64(vec![(1u64 << 53) as f64]), Column::i64(vec![(1i64 << 53) + 1])),
            (Column::f64(vec![-0.0]), Column::i64(vec![0])),
        ] {
            assert!(!same_indicator_f64_prefix(&before, &after, 1));
            assert!(!same_indicator_f64_prefix(&after, &before, 1));
        }
        assert!(same_indicator_f64_prefix(&Column::f32(vec![42.0]), &Column::i32(vec![42]), 1));
    }

    #[test]
    fn raw_checkpoint_inputs_follow_the_callers_window_clock() {
        let node = crate::parse("median:4@close").unwrap();
        let options = IndicatorOptions::default();
        assert_eq!(checkpoint_raw_columns(&node, options), Some(HashSet::from(["close".into()])));
        let options = IndicatorOptions { window_clock: volas_compute::Clock::Positions, ..options };
        assert!(checkpoint_raw_columns(&node, options).is_none());
    }
}
