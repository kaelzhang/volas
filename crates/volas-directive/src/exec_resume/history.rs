//! Checkpoints store exactly the continuation state. Replay is ordinary resume.
//! Recursive warm-up uses the same bounded continuation model as seeded history.
//! Lines without a representable continuation retain raw inputs until they can resume.

use volas_core::{Checkpoint, Column, DataFrame};
use crate::types::{Ast, BoundNode, Node};

fn supported(node: &Ast) -> bool {
    !matches!(node.continuation(), crate::types::Continuation::None)
}

fn columns(node: &BoundNode, names: &mut Vec<String>) {
    match node {
        Node::Data(n) => {
            if !names.contains(n) { names.push(n.clone()); }
        }
        Node::Name(n) if super::as_command(node).is_none() => {
            if !names.contains(n) { names.push(n.clone()); }
        }
        Node::Command(_) | Node::Name(_) => {
            let cmd = super::as_command(node).expect("a bound command or a command name");
            for (i, default) in cmd.args.spec.series.iter().enumerate() {
                if let Some(s) = crate::exec::operand(&cmd.series, i) { columns(s, names); }
                else if !names.iter().any(|n| n == default) { names.push((*default).into()); }
            }
        }
        Node::Unary { operand, .. } => columns(operand, names),
        Node::Binary { left, right, .. } => { columns(left, names); columns(right, names); }
        Node::Scalar(_) => {}
    }
}

pub fn capture(df: &DataFrame, node: &Ast, end: usize) -> Option<Checkpoint> {
    if !supported(node) || end == 0 || end > df.height() { return None; }
    // Validate every input even while no node has seeded yet.
    crate::exec::execute(&df.slice_data(0, end), node).ok()?;
    checkpoint(df, node, super::prefix::seal(df, node, end), end, true)
}

pub fn checkpoint(df: &DataFrame, node: &Ast, state: Option<Vec<f64>>, end: usize, whole: bool) -> Option<Checkpoint> {
    if !supported(node) || df.origin() + end == 0 || end > df.height() { return None; }
    let raw = if state.is_none() {
        if !whole { return None; }
        let mut names = Vec::new();
        columns(node.node(), &mut names);
        names.into_iter().map(|n| Some((n.clone(), df.column(&n).ok()?.slice(0, end)))).collect::<Option<Vec<_>>>()?
    } else { Vec::new() };
    Some(Checkpoint { at: df.origin() + end - 1, state: state.map(volas_core::StateWords::from), raw })
}

/// Form checkpoints from states already published by the computing pass.
pub fn checkpoints(df: &DataFrame, node: &Ast, states: Vec<(usize, volas_core::StateWords)>) -> Vec<Checkpoint> {
    if !supported(node) { return Vec::new(); }
    states.into_iter().filter(|(end, _)| *end > 0 && *end <= df.height()).map(|(end, state)| {
        Checkpoint { at: df.origin() + end - 1, state: Some(state), raw: Vec::new() }
    }).collect()
}

pub fn replay(df: &DataFrame, node: &Ast, cp: &Checkpoint, end: usize) -> Option<(Column, Checkpoint)> {
    replay_for(df, node, cp, end, super::prefix::Use::Preserve)
}

/// Recompute the suffix from a retained boundary and return its live terminal
/// states. Each run chooses its stages from the rows it reads.
pub fn replay_live(df: &DataFrame, node: &Ast, cp: &Checkpoint, end: usize) -> Option<(Column, Vec<f64>, Vec<f64>)> {
    let run = |end| {
        let (values, point) = replay_for(df, node, cp, end, super::prefix::Use::Values)?;
        Some((values, super::prefix::live(node, point.state?.to_vec())?))
    };
    let (_, before) = run(end.checked_sub(1)?)?;
    let (values, after) = run(end)?;
    Some((values, after, before))
}

fn replay_for(df: &DataFrame, node: &Ast, cp: &Checkpoint, end: usize, prefix: super::prefix::Use) -> Option<(Column, Checkpoint)> {
    if !supported(node) { return None; }
    let first = (cp.at + 1).checked_sub(df.origin())?;
    if first > end || end > df.height() { return None; }
    if first == end {
        // no rows: no values, of the dtype the directive's own rows have
        let none = crate::exec::execute(&df.slice_data(first, first), node).ok()?;
        return Some((none, cp.clone()));
    }
    if let Some(state) = &cp.state {
        let (values, state) = super::resume::resume_for(df, node, state, first..end, 0, prefix)?;
        return Some((values, Checkpoint { at: df.origin() + end - 1, state: Some(state.into()), raw: Vec::new() }));
    }
    let held = cp.raw.first()?.1.len();
    let names: Vec<String> = cp.raw.iter().map(|(n, _)| n.clone()).collect();
    let cols = cp.raw.iter().map(|(n, c)| {
        let mut c = c.clone();
        c.append(&df.column(n).ok()?.slice(first, end)).ok()?;
        Some(c)
    }).collect::<Option<Vec<_>>>()?;
    let joined = DataFrame::new(names, cols, None).ok()?.with_origin(cp.at + 1 - held);
    let (values, mut state, _) = super::execute_with_states(&joined, node).ok()?;
    if prefix == super::prefix::Use::Preserve && super::prefix::requires_prefix_checkpoint(node) {
        state = super::prefix::seal(&joined, node, joined.height());
    }
    let next = checkpoint(&joined, node, state, joined.height(), true)?;
    Some((values.slice(held, joined.height()), next))
}
