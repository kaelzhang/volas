//! Directive schema binding keys and lineage checks.

use std::fmt::Write;
use std::sync::Arc;

use volas_core::{DataFrame, DType, Result};

use crate::types::{Ast, BoundNode, Node};

pub(crate) fn all_columns(node: &BoundNode, accepts: &mut impl FnMut(&str) -> bool) -> bool {
    match node {
        Node::Data(n) | Node::Name(n) => accepts(n),
        Node::Command(cmd) => cmd.args.spec.series.iter().enumerate().all(|(i, default)| {
            match crate::exec::operand(&cmd.series, i) {
                Some(s) => all_columns(s, accepts),
                None => accepts(default),
            }
        }),
        Node::Unary { operand, .. } => all_columns(operand, accepts),
        Node::Binary { left, right, .. } => {
            all_columns(left, accepts) && all_columns(right, accepts)
        }
        Node::Scalar(_) => true,
    }
}

/// Whether the retained schema contains every physical input of the bound directive.
pub(crate) fn inputs_present(node: &Ast, frame: &DataFrame) -> bool {
    crate::bind::bind_for_execution(frame, node)
        .is_ok_and(|node| all_columns(node.node(), &mut |name| frame.has_column(name)))
}

/// Identity of a bound directive and its ordered resolved input schema.
pub(crate) fn checkpoint_key(
    node: &Ast,
    source_dtype: impl Fn(&str) -> Option<DType>,
) -> Result<Arc<str>> {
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

    fn inputs(
        key: &mut String,
        node: &BoundNode,
        dtype: &impl Fn(&str) -> Option<DType>,
    ) -> Result<()> {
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
            Node::Data(name) | Node::Name(name) => source(key, name, dtype),
            Node::Command(cmd) => command(key, cmd),
            Node::Scalar(number) => {
                field(key, "literal");
                field(
                    key,
                    if matches!(number, crate::types::Number::Int(_)) {
                        "int"
                    } else {
                        "float"
                    },
                );
                field(key, &number.token());
                Ok(())
            }
            Node::Unary { op, operand } => {
                field(
                    key,
                    match op {
                        crate::types::UnaryOp::Not => "not",
                        crate::types::UnaryOp::Neg => "neg",
                    },
                );
                inputs(key, operand, dtype)
            }
            Node::Binary { left, op, right } => {
                field(key, op.token());
                inputs(key, left, dtype)?;
                inputs(key, right, dtype)
            }
        }
    }

    let bound;
    let node = if node.frame_bound {
        node
    } else {
        bound = crate::bind::bind_frame(node, &|name| source_dtype(name).is_some())
            .map_err(|e| volas_core::VolasError::Value(e.to_string()))?;
        &bound
    };
    let mut key = String::new();
    field(&mut key, &crate::stringify(node));
    inputs(&mut key, node.node(), &source_dtype)?;
    Ok(key.into())
}

/// Match the bound directive, argument and input identity fields while
/// permitting the numeric dtypes of previously admitted inputs to change.
pub(crate) fn same_binding_lineage(mut left: &str, mut right: &str) -> bool {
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
        DType::ALL
            .iter()
            .any(|dtype| dtype.is_numeric() && dtype.name() == name)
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

pub(crate) fn key_for_data(frame: &DataFrame, node: &Ast) -> Result<Arc<str>> {
    checkpoint_key(node, |name| frame.column(name).ok().map(volas_core::Column::dtype))
}

/// Collect unique physical input column names referenced by `node`, in source order.
pub(crate) fn input_names(node: &BoundNode, out: &mut Vec<String>) {
    match node {
        Node::Data(n) | Node::Name(n) => {
            if !out.iter().any(|existing| existing == n) {
                out.push(n.clone());
            }
        }
        Node::Command(cmd) => {
            for (i, default) in cmd.args.spec.series.iter().enumerate() {
                match crate::exec::operand(&cmd.series, i) {
                    Some(s) => input_names(s, out),
                    None if !default.is_empty() && !out.iter().any(|existing| existing == default) => {
                        out.push((*default).to_owned());
                    }
                    None => {}
                }
            }
        }
        Node::Unary { operand, .. } => input_names(operand, out),
        Node::Binary { left, right, .. } => {
            input_names(left, out);
            input_names(right, out);
        }
        Node::Scalar(_) => {}
    }
}
