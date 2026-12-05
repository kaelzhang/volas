//! Checkpoints store exactly the continuation state. Replay is ordinary resume.
//! Recursive warm-up uses the same bounded continuation model as seeded history.
//! Lines without a representable continuation retain raw inputs until they can resume.

use std::collections::HashSet;
use volas_core::{Checkpoint, Column, DataFrame, Result, VolasError};
use crate::types::{Ast, Bound, BoundNode, Command, Continuation, Node};

/// Propagate host-memory / allocation errors unchanged; decline semantic failures
/// so replay callers can fall back or report missing history.
#[inline]
pub(crate) fn propagate_memory<T>(result: Result<T>) -> Result<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(err @ VolasError::Memory(_)) => Err(err),
        Err(_) => Ok(None),
    }
}

fn command_buffers(cmd: &Command<Bound>, live: usize) -> usize {
    if cmd.args.slot.is_some() {
        return live.saturating_add(1);
    }
    let mut peak = live;
    let mut owned_reads = 0usize;
    for i in 0..cmd.args.spec.series.len().max(cmd.series.len()) {
        if let Some(series) = crate::exec::operand(&cmd.series, i) {
            let borrowed = match series {
                Node::Data(_) => true,
                Node::Name(_) => super::as_command(series).is_none(),
                Node::Command(c) => c.args.slot.is_some(),
                _ => false,
            };
            if !borrowed {
                let base = live.saturating_add(owned_reads);
                peak = peak.max(expr_buffers(series, base)).max(base.saturating_add(2));
                owned_reads = owned_reads.saturating_add(1);
            }
        }
    }
    let extra = if cmd.args.spec.history(&cmd.args) == crate::spec::History::Recursive { 2 } else { 1 };
    peak.max(live.saturating_add(owned_reads).saturating_add(extra))
}

fn expr_buffers(node: &BoundNode, live: usize) -> usize {
    match node {
        Node::Data(_) | Node::Scalar(_) => live.saturating_add(1),
        Node::Name(_) => match super::as_command(node) {
            Some(cmd) => command_buffers(&cmd, live),
            None => live.saturating_add(1),
        },
        Node::Command(cmd) => command_buffers(cmd, live),
        Node::Unary { operand, .. } => expr_buffers(operand, live).max(live.saturating_add(2)),
        Node::Binary { left, right, .. } => expr_buffers(left, live)
            .max(expr_buffers(right, live.saturating_add(1)))
            .max(live.saturating_add(3)),
    }
}

/// Simultaneous 8-byte row buffers needed to evaluate or replay `root` under `continuation`.
pub(crate) fn working_buffers(root: &BoundNode, continuation: &Continuation) -> usize {
    match continuation {
        Continuation::Chain(plan) => {
            let mut peak = 1usize;
            for (live, own) in plan.nodes.iter().enumerate() {
                peak = peak.max(expr_buffers(own.node(), live));
            }
            peak.max(expr_buffers(&plan.top, plan.nodes.len()))
        }
        Continuation::Own(_) | Continuation::None => expr_buffers(root, 0),
    }
}

/// Working-set bytes required to evaluate or replay `node` across `rows` rows.
/// Single owner shared by pickle raw-checkpoint admission, raw warm-up replay,
/// and direct directive execution.
#[inline]
pub fn working_bytes(node: &Ast, rows: usize) -> u128 {
    Checkpoint::unbacked_raw_bytes(rows).saturating_mul(node.working_buffers() as u128)
}

fn supported(node: &Ast) -> bool {
    !matches!(node.continuation(), crate::types::Continuation::None)
}

fn columns(node: &BoundNode, names: &mut Vec<String>, seen: &mut HashSet<String>) {
    match node {
        Node::Data(n) => {
            if seen.insert(n.clone()) { names.push(n.clone()); }
        }
        Node::Name(n) if super::as_command(node).is_none() => {
            if seen.insert(n.clone()) { names.push(n.clone()); }
        }
        Node::Command(_) | Node::Name(_) => {
            let cmd = super::as_command(node).expect("a bound command or a command name");
            for (i, default) in cmd.args.spec.series.iter().enumerate() {
                if let Some(s) = crate::exec::operand(&cmd.series, i) { columns(s, names, seen); }
                else if seen.insert((*default).into()) { names.push((*default).into()); }
            }
        }
        Node::Unary { operand, .. } => columns(operand, names, seen),
        Node::Binary { left, right, .. } => { columns(left, names, seen); columns(right, names, seen); }
        Node::Scalar(_) => {}
    }
}

/// The data column names a raw (unseeded) checkpoint of `node` carries, or `None`
/// when `node` has no continuation and therefore never carries a checkpoint.
pub fn checkpoint_raw_columns(node: &Ast) -> Option<HashSet<String>> {
    if !supported(node) {
        return None;
    }
    let mut names = Vec::new();
    let mut seen = HashSet::new();
    columns(node.node(), &mut names, &mut seen);
    Some(seen)
}

/// Whether `point` is a history checkpoint of `node` in the producer's format:
/// `node` supports continuation, a carried state has no raw columns and passes
/// [`super::admits_state`], and a raw checkpoint carries exactly the columns `node` reads.
pub fn admits_checkpoint(node: &Ast, point: &Checkpoint) -> bool {
    let Some(mut expected) = checkpoint_raw_columns(node) else {
        return false;
    };
    if let Some(words) = point.state.as_deref() {
        return point.raw_rows == 0 && point.raw.is_empty() && super::state::admits(node, words);
    }
    point.raw_rows > 0
        && point.raw.len() == expected.len()
        && point.raw.iter().all(|(n, col)| col.len() == point.raw_rows && expected.remove(n))
}

pub fn capture(df: &DataFrame, node: &Ast, end: usize) -> Option<Checkpoint> {
    if !supported(node) || end == 0 || end > df.height() { return None; }
    // Validate every input even while no node has seeded yet.
    crate::exec::execute(&df.slice_data(0, end).ok()?, node).ok()?;
    checkpoint(df, node, super::prefix::seal(df.into(), node, end), end, true)
}

pub fn checkpoint(df: &DataFrame, node: &Ast, state: Option<Vec<f64>>, end: usize, whole: bool) -> Option<Checkpoint> {
    if !supported(node) || end > df.height() || (df.origin() == 0 && end == 0) { return None; }
    if let Some(state) = state {
        return Some(Checkpoint::with_state(df.origin() + end - 1, state));
    }
    if !whole || end == 0 { return None; }
    let mut names = Vec::new();
    let mut seen = HashSet::new();
    columns(node.node(), &mut names, &mut seen);
    let raw = names.into_iter().map(|n| Some((n.clone(), df.column(&n).ok()?.slice(0, end).ok()?))).collect::<Option<Vec<_>>>()?;
    Some(Checkpoint::with_raw(df.origin() + end - 1, end, raw))
}

/// Form checkpoints from states already published by the computing pass.
pub fn checkpoints(df: &DataFrame, node: &Ast, states: Vec<(usize, volas_core::StateWords)>) -> Vec<Checkpoint> {
    if !supported(node) { return Vec::new(); }
    states.into_iter().filter(|(end, _)| *end > 0 && *end <= df.height()).map(|(end, state)| {
        Checkpoint::with_state(df.origin() + end - 1, state)
    }).collect()
}

/// Replay through the frame's row `end - 1` and preserve its boundary state.
/// `since` is the absolute first row of the directive's history.
pub fn replay(df: &DataFrame, node: &Ast, cp: &Checkpoint, end: usize, since: usize) -> Result<Option<(Column, Checkpoint)>> {
    replay_for(df, node, cp, end, since, super::prefix::Use::Preserve)
}

/// Recompute the suffix from a retained boundary and return its live terminal
/// states, which may be absent in warm-up. Each run chooses its stages from the
/// rows it reads. `since` is the absolute first row of the directive's history.
pub fn replay_live(df: &DataFrame, node: &Ast, cp: &Checkpoint, end: usize, since: usize) -> Result<Option<super::WithStates>> {
    let run = |end| -> Result<Option<(Column, Option<Vec<f64>>)>> {
        let Some((values, point)) = replay_for(df, node, cp, end, since, super::prefix::Use::Values)? else {
            return Ok(None);
        };
        let state = match point.state {
            Some(words) => {
                let Some(live) = super::prefix::live(node, words.to_vec()) else { return Ok(None); };
                Some(live)
            }
            None => None,
        };
        Ok(Some((values, state)))
    };
    let Some(prev) = end.checked_sub(1) else { return Ok(None); };
    let Some((_, before)) = run(prev)? else { return Ok(None); };
    let Some((values, after)) = run(end)? else { return Ok(None); };
    Ok(Some((values, after, before)))
}

/// Join a raw warm-up checkpoint's retained prefix with `df`'s rows through `end`,
/// widening each input column losslessly once. Works for zero-column directives too.
fn join_raw(df: &DataFrame, node: &Ast, cp: &Checkpoint, end: usize) -> Result<Option<(DataFrame, usize)>> {
    let Some((raw_start, next)) = cp.raw_span() else { return Ok(None); };
    let Some(first) = next.checked_sub(df.origin()) else { return Ok(None); };
    if first > end || end > df.height() { return Ok(None); }
    let held = cp.raw_rows;
    if !cp.raw.iter().all(|(_, c)| c.len() == held) { return Ok(None); }
    let Some(total) = held.checked_add(end - first) else { return Ok(None); };
    let mut joined_bytes = 0u128;
    for (n, c) in &cp.raw {
        let Ok(frame_col) = df.column(n) else { return Ok(None); };
        joined_bytes = joined_bytes
            .saturating_add(c.storage_bytes())
            .saturating_add(frame_col.slice_bytes(first, end));
    }
    volas_core::admit_bytes(total, joined_bytes.saturating_add(working_bytes(node, total)), "checkpoint raw rows")?;
    let names: Vec<String> = cp.raw.iter().map(|(n, _)| n.clone()).collect();
    let mut cols = Vec::with_capacity(cp.raw.len());
    for (n, c) in &cp.raw {
        let Ok(frame_col) = df.column(n) else { return Ok(None); };
        let tail = frame_col.slice(first, end)?;
        let Some(col) = propagate_memory(c.clone().join_lossless(&tail))? else { return Ok(None); };
        cols.push(col);
    }
    let Ok(joined) = DataFrame::from_columns(names, cols, total) else { return Ok(None); };
    let Ok(joined) = joined.with_origin(raw_start) else { return Ok(None); };
    Ok(Some((joined, held)))
}

/// Values, terminal states, and optional pending checkpoint from a raw warm-up replay.
pub type RawReplay = (Column, Option<Vec<f64>>, Option<Vec<f64>>, Option<Checkpoint>);

/// Replay a raw warm-up checkpoint over `df` through its last row in one pass, returning
/// the rows after the checkpoint, the terminal and penultimate states, and an optional
/// checkpoint at absolute row `pending`.
pub fn replay_raw(
    df: &DataFrame,
    node: &Ast,
    cp: &Checkpoint,
    pending: Option<usize>,
) -> Result<Option<RawReplay>> {
    if !supported(node) || cp.state.is_some() { return Ok(None); }
    let Some((joined, held)) = join_raw(df, node, cp, df.height())? else { return Ok(None); };
    let pending_end = pending
        .and_then(|at| at.checked_add(1)?.checked_sub(joined.origin()))
        .filter(|&end| end > held && end <= joined.height());
    let deferred = super::prefix::requires_prefix_checkpoint(node);
    let marks: Vec<usize> = if deferred {
        Vec::new()
    } else {
        pending_end.filter(|&end| end + 1 < joined.height()).into_iter().collect()
    };
    let Some((values, last, before, snapshots)) =
        propagate_memory(super::states::execute_marked((&joined).into(), node, &marks))?
    else { return Ok(None); };
    let kept = pending_end.and_then(|end| {
        let state = if deferred {
            super::prefix::seal((&joined).into(), node, end)
        } else if end == joined.height() {
            last.clone()
        } else if end + 1 == joined.height() {
            before.clone()
        } else {
            snapshots.into_iter().find(|(at, _)| *at == end).map(|(_, words)| words.to_vec())
                .or_else(|| super::initial_state::initial_state_in((&joined).into(), node, end))
        };
        checkpoint(&joined, node, state, end, true)
    });
    Ok(Some((values.slice(held, joined.height())?, last, before, kept)))
}

/// Advance a raw warm-up checkpoint through absolute row `at` in one pass, publishing
/// any periodic anchors strictly before `last_row` along the way.
pub(crate) fn replay_raw_anchors(
    df: &DataFrame,
    node: &Ast,
    cp: &Checkpoint,
    at: usize,
    last_row: usize,
    deferred: bool,
) -> Result<Option<(Checkpoint, Vec<Checkpoint>)>> {
    let Some(end) = at.checked_add(1).and_then(|n| n.checked_sub(df.origin())) else { return Ok(None); };
    let Some((joined, _)) = join_raw(df, node, cp, end)? else { return Ok(None); };
    if deferred {
        super::states::admit_execution((&joined).into(), node, 0)?;
        let plan = super::anchor_plan::AnchorPlan::for_grid(node, joined.height(), volas_core::dataframe::ANCHOR_SPACING, 1, true);
        plan.admit(working_bytes(node, joined.height()), joined.height())?;
        let state = super::prefix::seal((&joined).into(), node, joined.height());
        return Ok(checkpoint(&joined, node, state, joined.height(), true).map(|pt| (pt, Vec::new())));
    }
    let spacing = volas_core::dataframe::ANCHOR_SPACING;
    let Some(first_anchor) = cp.at.checked_add(1)
        .and_then(|n| n.checked_div(spacing))
        .and_then(|n| n.checked_add(1))
        .and_then(|n| n.checked_mul(spacing))
        .map(|n| n - 1)
    else { return Ok(None); };
    let anchor_rows = (first_anchor..last_row.min(at)).step_by(spacing);
    let extra_at = usize::from((at + 1).is_multiple_of(spacing) && at < last_row);
    let total_anchors = anchor_rows.len().saturating_add(extra_at);
    if total_anchors > 0 {
        let first_end = if anchor_rows.len() > 0 { first_anchor + 1 - joined.origin() } else { at + 1 - joined.origin() };
        let plan = super::anchor_plan::AnchorPlan::for_grid(node, first_end, spacing, total_anchors, false);
        plan.admit(working_bytes(node, joined.height()), joined.height())?;
    }
    super::states::admit_execution((&joined).into(), node, anchor_rows.len())?;
    let mut marks = volas_core::reserve_rows(anchor_rows.len(), "checkpoint marks")?;
    marks.extend(anchor_rows.map(|row| row + 1 - joined.origin()));
    let Some((_, after, _, snapshots)) =
        propagate_memory(super::states::execute_marked((&joined).into(), node, &marks))?
    else { return Ok(None); };
    let mut anchors = checkpoints(&joined, node, snapshots);
    for &end in &marks {
        let row = joined.origin() + end - 1;
        if !anchors.iter().any(|cp| cp.at == row) {
            let state = super::initial_state::initial_state_in((&joined).into(), node, end);
            if let Some(cp) = state.and_then(|s| checkpoint(&joined, node, Some(s), end, true)) {
                anchors.push(cp);
            }
        }
    }
    let Some(point) = checkpoint(&joined, node, after, joined.height(), true) else { return Ok(None); };
    if (point.at + 1) % spacing == 0 && point.at < last_row {
        anchors.push(point.clone());
    }
    Ok(Some((point, anchors)))
}

/// Recover the terminal and optional penultimate states at absolute row `last` from a
/// raw warm-up checkpoint in one pass.
pub(crate) fn replay_raw_states(
    df: &DataFrame,
    node: &Ast,
    cp: &Checkpoint,
    last: usize,
    keep_before: bool,
) -> Result<Option<volas_core::CarriedStates>> {
    let Some((joined, _)) = join_raw(df, node, cp, last + 1 - df.origin())? else { return Ok(None); };
    let Some((_, after, before)) = propagate_memory(super::execute_with_states(&joined, node))? else { return Ok(None); };
    Ok(after.map(|after| (after, before.filter(|_| keep_before))))
}

fn replay_for(df: &DataFrame, node: &Ast, cp: &Checkpoint, end: usize, since: usize, prefix: super::prefix::Use) -> Result<Option<(Column, Checkpoint)>> {
    if !supported(node) { return Ok(None); }
    // the checkpoint is a caller's: its row and its rows are checked, never trusted
    let Some(next) = cp.at.checked_add(1) else { return Ok(None); };
    let Some(first) = next.checked_sub(df.origin()) else { return Ok(None); };
    if first > end || end > df.height() { return Ok(None); }
    if first == end {
        // no rows: no values, of the dtype the directive's own rows have
        let empty = df.slice_data(first, first)?;
        let Ok(none) = crate::exec::execute(&empty, node) else { return Ok(None); };
        return Ok(Some((none, cp.clone())));
    }
    if let Some(state) = &cp.state {
        // A lead kept by another directive may predate this history. Those rows
        // cannot warm up the replay's stateless operands.
        let skip = since.saturating_sub(df.origin());
        let Some(start) = first.checked_sub(skip) else { return Ok(None); };
        let rows = start..end - skip;
        volas_core::admit_bytes(rows.len(), working_bytes(node, rows.len()), "directive working values")?;
        let retained = if skip > 0 { Some(df.slice_data(skip, end)?) } else { None };
        let Some((values, state)) = super::resume::resume_for(
            retained.as_ref().unwrap_or(df).into(), node, state, rows, since, prefix,
        ) else { return Ok(None); };
        return Ok(Some((values, Checkpoint::with_state(df.origin() + end - 1, state))));
    }
    let Some((joined, held)) = join_raw(df, node, cp, end)? else { return Ok(None); };
    let Some((values, mut state, _)) = propagate_memory(super::execute_with_states(&joined, node))? else { return Ok(None); };
    if prefix == super::prefix::Use::Preserve && super::prefix::requires_prefix_checkpoint(node) {
        state = super::prefix::seal((&joined).into(), node, joined.height());
    }
    let Some(next) = checkpoint(&joined, node, state, joined.height(), true) else { return Ok(None); };
    Ok(Some((values.slice(held, joined.height())?, next)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_anchor_replay_declines_when_the_next_grid_point_overflows() {
        let origin = usize::MAX - 2;
        let col = Column::f64(vec![1.0, 2.0]);
        let df = DataFrame::new(vec!["close".into()], vec![col.clone()], None)
            .unwrap().with_origin(origin).unwrap();
        let raw = Checkpoint::with_raw(origin, 1, vec![("close".into(), col.slice(0, 1).unwrap())]);
        let node = crate::parse("ema:2").unwrap();
        assert!(join_raw(&df, &node, &raw, 2).unwrap().is_some());
        assert!(replay_raw_anchors(&df, &node, &raw, origin + 1, origin + 1, false).unwrap().is_none());
    }

    #[test]
    fn checkpoint_rejects_an_end_outside_the_frame_before_offsetting_it() {
        let df = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1.0])], None)
            .unwrap().with_origin(1).unwrap();
        let node = crate::parse("ema:5").unwrap();
        assert!(checkpoint(&df, &node, Some(vec![]), usize::MAX, true).is_none());
    }

    /// A checkpoint is a caller's: the row it names and the rows it holds are checked
    /// against each other and the frame, never trusted — a row past every `usize`, or more
    /// raw rows than the history has up to its row, is no checkpoint to replay.
    #[test]
    fn a_checkpoint_whose_row_and_rows_disagree_is_not_replayed() {
        let df = DataFrame::new(vec!["close".into()], vec![Column::f64((0..30).map(|i| 100.0 + i as f64).collect())], None).unwrap();
        let node = crate::parse("ema:5").unwrap();
        let raw = |n| vec![("close".to_string(), df.column("close").unwrap().slice(0, n).unwrap())];
        let own = Checkpoint::with_raw(9, 10, raw(10));
        assert!(replay(&df, &node, &own, 20, 0).unwrap().is_some());
        let sealed = capture(&df, &node, 10).unwrap();
        assert!(sealed.state.is_some() && replay(&df, &node, &sealed, 20, 0).unwrap().is_some());
        for cp in [Checkpoint::with_raw(usize::MAX, 10, raw(10)),
                   Checkpoint { at: usize::MAX, ..sealed },
                   Checkpoint::with_raw(2, 10, raw(10))] {
            assert!(replay(&df, &node, &cp, 20, 0).unwrap().is_none(), "at {}", cp.at);
            assert!(replay_live(&df, &node, &cp, 20, 0).unwrap().is_none(), "at {}", cp.at);
        }
    }

    #[test]
    fn checkpoint_admission_enforces_state_xor_raw_and_exact_column_set() {
        let df = DataFrame::new(
            vec!["high".into(), "low".into(), "close".into(), "extra".into()],
            vec![
                Column::f64(vec![2., 3., 4., 5., 6., 7.]),
                Column::f64(vec![0., 1., 2., 3., 4., 5.]),
                Column::f64(vec![1., 2., 3., 4., 5., 6.]),
                Column::f64(vec![9., 9., 9., 9., 9., 9.]),
            ],
            None,
        ).unwrap();
        let bind = |expr: &str| {
            let parsed = crate::parse(expr).unwrap();
            crate::bind_frame_resolved(&parsed, &|n| df.has_column(n).then(|| n.to_string()), expr).unwrap()
        };
        let col = || Column::f64(vec![1., 2., 3.]);

        // Single recursive directive (ema:3)
        let ema = bind("ema:3");
        let expected = checkpoint_raw_columns(&ema).unwrap();
        assert_eq!(expected, HashSet::from(["close".to_string()]));
        let sealed = capture(&df, &ema, 4).unwrap();
        assert!(admits_checkpoint(&ema, &sealed));
        assert!(!admits_checkpoint(&ema, &Checkpoint {
            raw: vec![("close".into(), col())],
            ..sealed.clone()
        }));
        assert!(!admits_checkpoint(&ema, &Checkpoint::with_state(3, vec![99.0])));
        assert!(admits_checkpoint(&ema, &Checkpoint::with_raw(2, 3, vec![("close".into(), col())])));
        assert!(!admits_checkpoint(&ema, &Checkpoint::with_raw(2, 0, Vec::new())));
        assert!(!admits_checkpoint(&ema, &Checkpoint::with_raw(2, 3, vec![("close".into(), col()), ("extra".into(), col())])));
        assert!(!admits_checkpoint(&ema, &Checkpoint::with_raw(2, 3, vec![("close".into(), col()), ("close".into(), col())])));

        // Multi-column directive (atr:3)
        let atr = bind("atr:3");
        assert!(admits_checkpoint(&atr, &Checkpoint::with_raw(
            2, 3, vec![("high".into(), col()), ("low".into(), col()), ("close".into(), col())],
        )));
        assert!(!admits_checkpoint(&atr, &Checkpoint::with_raw(
            2, 3, vec![("high".into(), col()), ("low".into(), col())],
        )));

        // Stateless directive (close + 1)
        let plain = bind("close + 1");
        assert!(checkpoint_raw_columns(&plain).is_none());
        assert!(!admits_checkpoint(&plain, &Checkpoint::with_raw(2, 3, vec![("close".into(), col())])));
    }

    #[test]
    fn raw_warmup_replay_handles_pending_anchors_and_deferred_prefix() {
        let full_close: Vec<f64> = (1..=1040).map(|i| i as f64).collect();
        let full = DataFrame::new(vec!["close".into()], vec![Column::f64(full_close.clone())], None).unwrap();
        let node = crate::parse("ema:3+wma:600+hhv:100@close").unwrap();
        let raw_cp = Checkpoint::with_raw(549, 550, vec![("close".into(), Column::i64((1..=550).collect()))]);
        let tail_short = DataFrame::new(
            vec!["close".into()],
            vec![Column::f64(full_close[550..604].to_vec())],
            None,
        ).unwrap().with_origin(550).unwrap();
        let expected = crate::execute(&full.slice_data(0, 604).unwrap(), &node).unwrap().to_f64_vec().unwrap();

        // Reject unsupported directives and state checkpoints
        assert!(replay_raw(&tail_short, &crate::parse("close + 1").unwrap(), &raw_cp, None).unwrap().is_none());
        let seeded_cp = Checkpoint::with_state(549, vec![1.0]);
        assert!(replay_raw(&tail_short, &node, &seeded_cp, None).unwrap().is_none());

        // Pending before height-1 (both fallback and same-pass snapshot), at height-2, and at height-1
        for pending in [None, Some(600), Some(602), Some(603)] {
            let (values, last, before, kept) = replay_raw(&tail_short, &node, &raw_cp, pending).unwrap().unwrap();
            let got = values.to_f64_vec().unwrap();
            assert_eq!(got.len(), 54);
            assert!(got.iter().zip(&expected[550..]).all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())));
            assert!(last.is_some() && before.is_some());
            assert_eq!(kept.as_ref().map(|cp| cp.at), pending);
        }
        let short_node = crate::parse("ema:3+wma:20").unwrap();
        let short_raw = Checkpoint::with_raw(14, 15, vec![("close".into(), Column::i64((1..=15).collect()))]);
        let short_tail = DataFrame::new(
            vec!["close".into()],
            vec![Column::f64((16..=80).map(|i| i as f64).collect())],
            None,
        ).unwrap().with_origin(15).unwrap();
        let (_, _, _, snap_kept) = replay_raw(&short_tail, &short_node, &short_raw, Some(60)).unwrap().unwrap();
        assert_eq!(snap_kept.as_ref().map(|cp| cp.at), Some(60));
        assert!(snap_kept.unwrap().state.is_some());

        // Single-pass state recovery from a raw warm-up checkpoint
        let bits = |v: Option<Vec<f64>>| v.map(|w| w.into_iter().map(f64::to_bits).collect::<Vec<_>>());
        let (after, before) = replay_raw_states(&tail_short, &node, &raw_cp, 603, true).unwrap().unwrap();
        assert_eq!(bits(Some(after)), bits(super::super::initial_state(&full.slice_data(0, 604).unwrap(), &node, 604)));
        assert_eq!(bits(before), bits(super::super::initial_state(&full.slice_data(0, 603).unwrap(), &node, 603)));

        // Anchors crossing periodic spacing (1023), stopping on an anchor, and past warm_span
        let tail_long = DataFrame::new(
            vec!["close".into()],
            vec![Column::f64((551..=1250).map(|i| i as f64).collect())],
            None,
        ).unwrap().with_origin(550).unwrap();
        let (pt_after, anchors_after) = replay_raw_anchors(&tail_long, &node, &raw_cp, 1030, 1249, false).unwrap().unwrap();
        assert_eq!(pt_after.at, 1030);
        assert!(pt_after.state.is_some());
        assert_eq!(anchors_after.iter().map(|cp| cp.at).collect::<Vec<_>>(), vec![1023]);
        let (pt_warm, anchors_warm) = replay_raw_anchors(&tail_long, &node, &raw_cp, 1240, 1249, false).unwrap().unwrap();
        assert_eq!(pt_warm.at, 1240);
        assert_eq!(anchors_warm.iter().map(|cp| cp.at).collect::<Vec<_>>(), vec![1023]);
        let (pt_exact, anchors_exact) = replay_raw_anchors(&tail_long, &node, &raw_cp, 1023, 1249, false).unwrap().unwrap();
        assert_eq!(pt_exact.at, 1023);
        assert_eq!(anchors_exact.iter().map(|cp| cp.at).collect::<Vec<_>>(), vec![1023]);

        // Deferred prefix checkpoint (recursive mavp) through replay_raw_anchors
        let mavp = crate::parse("ma:550@(mavp:2,10,1@close,p)").unwrap();
        let mavp_tail = DataFrame::new(
            vec!["close".into(), "p".into()],
            vec![Column::f64(full_close[520..560].to_vec()), Column::f64(vec![3.0; 40])],
            None,
        ).unwrap().with_origin(520).unwrap();
        let mavp_raw = Checkpoint::with_raw(
            519,
            520,
            vec![
                ("close".into(), Column::f64(full_close[..520].to_vec())),
                ("p".into(), Column::f64(vec![3.0; 520])),
            ],
        );
        let (mavp_pt, mavp_anchors) = replay_raw_anchors(&mavp_tail, &mavp, &mavp_raw, 555, 559, true).unwrap().unwrap();
        assert_eq!(mavp_pt.at, 555);
        assert!(mavp_pt.state.is_some() && mavp_anchors.is_empty());
    }

    #[test]
    fn replay_raw_seals_pending_checkpoint_for_deferred_prefix_directives() {
        let close: Vec<f64> = (1..=40).map(|i| 10.0 + (i as f64) * 0.25).collect();
        let periods: Vec<f64> = (0..40).map(|i| if i < 25 { 2.0 } else { 8.0 }).collect();
        let full = DataFrame::new(
            vec!["close".into(), "p".into()],
            vec![Column::f64(close.clone()), Column::f64(periods.clone())],
            None,
        ).unwrap();
        let tail = full.slice_data(10, 40).unwrap();
        let raw_cp = Checkpoint::with_raw(
            9,
            10,
            vec![
                ("close".into(), Column::f64(close[..10].to_vec())),
                ("p".into(), Column::f64(periods[..10].to_vec())),
            ],
        );
        let node = crate::parse("mavp:2,10,1@close,p").unwrap();
        let expected = crate::execute(&full, &node).unwrap().to_f64_vec().unwrap();

        // Pending at row 24 (before period 8 first appears at row 25) must carry dormant seeds.
        for pending in [24, 38, 39] {
            let (values, _, _, kept) = replay_raw(&tail, &node, &raw_cp, Some(pending)).unwrap().unwrap();
            assert_eq!(values.to_f64_vec().unwrap(), expected[10..]);
            let kept = kept.expect("pending checkpoint");
            assert_eq!(kept.at, pending);
            let (after, _) = replay(&tail, &node, &kept, tail.height(), 0)
                .unwrap()
                .expect("sealed pending checkpoint must replay newly selected period 8");
            assert_eq!(after.to_f64_vec().unwrap(), expected[pending + 1..]);
        }
    }

    #[test]
    fn zero_column_raw_checkpoint_admits_and_replays_at_zero_and_nonzero_origin() {
        for origin in [0usize, 100] {
            for expr in ["ma:550@(mavp:2,3,1@(1),(2))", "mavp:2,3,1@(ma:550@(1)),(2)"] {
                let full = DataFrame::new(
                    vec!["unused".into()],
                    vec![Column::f64((0..560).map(|i| i as f64).collect())],
                    None,
                ).unwrap().with_origin(origin).unwrap();
                let node = crate::parse(expr).unwrap();
                let expected = crate::execute(&full, &node).unwrap().to_f64_vec().unwrap();

                let cp = checkpoint(&full, &node, None, 520, true).unwrap();
                assert_eq!((cp.at, cp.raw_rows, cp.raw.len()), (origin + 519, 520, 0));
                assert!(admits_checkpoint(&node, &cp));
                assert!(!admits_checkpoint(&node, &Checkpoint::with_raw(origin + 519, 0, vec![])));
                assert!(!admits_checkpoint(&node, &Checkpoint { at: origin + 519, state: Some(vec![1.0].into()), raw_rows: 1, raw: vec![] }));

                let tail = full.slice_data(520, 560).unwrap();
                let (vals, next) = replay(&tail, &node, &cp, tail.height(), origin).unwrap().unwrap();
                assert_eq!(next.at, origin + 559);
                assert!(next.state.is_some() && next.raw_rows == 0 && next.raw.is_empty());
                assert!(vals.to_f64_vec().unwrap().iter().zip(&expected[520..]).all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())));

                let (live_vals, after, before) = replay_live(&tail, &node, &cp, tail.height(), origin).unwrap().unwrap();
                assert!(after.is_some() && before.is_some());
                assert!(live_vals.to_f64_vec().unwrap().iter().zip(&expected[520..]).all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())));

                let (raw_vals, _, _, kept) = replay_raw(&tail, &node, &cp, Some(origin + 555)).unwrap().unwrap();
                assert!(raw_vals.to_f64_vec().unwrap().iter().zip(&expected[520..]).all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())));
                assert_eq!(kept.as_ref().map(|c| c.at), Some(origin + 555));
                assert!(kept.unwrap().state.is_some());

                let (anchor_pt, _) = replay_raw_anchors(&tail, &node, &cp, origin + 555, origin + 559, true).unwrap().unwrap();
                assert_eq!(anchor_pt.at, origin + 555);
                assert!(anchor_pt.state.is_some());

                let (st_after, st_before) = replay_raw_states(&tail, &node, &cp, origin + 559, true).unwrap().unwrap();
                assert!(!st_after.is_empty() && st_before.is_some());
            }
        }
        // Mismatched column length vs raw_rows declines cleanly in join_raw.
        let df = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1.0; 10])], None).unwrap();
        let ema = crate::parse("ema:3").unwrap();
        let bad_cp = Checkpoint::with_raw(4, 5, vec![("close".into(), Column::f64(vec![1.0; 3]))]);
        assert!(replay_raw(&df, &ema, &bad_cp, None).unwrap().is_none());
        assert!(!admits_checkpoint(&ema, &bad_cp));
    }

    #[test]
    fn working_buffers_and_working_bytes_cover_all_ast_forms() {
        let df = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1.0, 2.0])], None).unwrap();
        let bind = |expr: &str| {
            let parsed = crate::parse(expr).unwrap();
            crate::bind_frame_resolved(&parsed, &|n| df.has_column(n).then(|| n.to_string()), expr).unwrap()
        };
        assert_eq!(bind("close").working_buffers(), 1);
        assert_eq!(bind("1").working_buffers(), 1);
        assert_eq!(crate::parse("close").unwrap().working_buffers(), 1);
        assert_eq!(crate::parse("obv").unwrap().working_buffers(), 2);
        assert_eq!(bind("-close").working_buffers(), 2);
        assert_eq!(bind("close + 1").working_buffers(), 3);
        assert_eq!(bind("ma:5").working_buffers(), 1);
        assert_eq!(bind("ma:5@(1)").working_buffers(), 2);
        assert_eq!(bind("ema:5").working_buffers(), 2);
        assert_eq!(bind("ema:5@close").working_buffers(), 2);
        assert_eq!(crate::parse("ema:5@close").unwrap().working_buffers(), 2);
        assert_eq!(crate::parse("ema:5@tr").unwrap().working_buffers(), 3);
        assert_eq!(crate::parse("ema:5@obv").unwrap().working_buffers(), 3);
        assert_eq!(bind("ema:5@(1)").working_buffers(), 3);
        assert_eq!(bind("ema:5@(roc:3)").working_buffers(), 3);
        assert_eq!(bind("ema:5@(ma:3)").working_buffers(), 3);
        assert_eq!(bind("ema:5 > 0").working_buffers(), 4);
        assert_eq!(bind("ma:550@(mavp:2,3,1@(1),(2))").working_buffers(), 4);
        assert_eq!(working_bytes(&bind("ema:5@(1)"), 10), 240);
    }

    #[test]
    fn oversized_raw_warmup_checkpoint_and_unbacked_frame_propagate_memory_error() {
        let host = volas_core::host_memory() as usize;
        // Fits raw_rows * 8 (< host RAM) while 3 * 8 * (over_work - 1) exceeds host RAM.
        let over_work = host / 24 + 16;
        assert!((over_work as u128) * 8 < host as u128);
        let over_raw = host / 8 + 1;

        let ema = crate::parse("ema:5@(1)").unwrap();
        let tail = DataFrame::from_columns(vec![], vec![], 1).unwrap().with_origin(over_work).unwrap();
        let cp = Checkpoint::with_raw(over_work - 1, over_work, vec![]);

        for res in [
            replay_raw(&tail, &ema, &cp, None).map(|_| ()),
            replay(&tail, &ema, &cp, tail.height(), 0).map(|_| ()),
            replay_live(&tail, &ema, &cp, tail.height(), 0).map(|_| ()),
            replay_raw_anchors(&tail, &ema, &cp, over_work, over_work, false).map(|_| ()),
            replay_raw_states(&tail, &ema, &cp, over_work, true).map(|_| ()),
        ] {
            assert!(matches!(res, Err(VolasError::Memory(_))), "{res:?}");
        }

        // Deferred prefix directive over physical memory propagates MemoryError through replay_live and replay_raw_anchors.
        let mavp = crate::parse("ma:550@(mavp:2,3,1@(1),(2))").unwrap();
        let tail_over = DataFrame::from_columns(vec![], vec![], 1).unwrap().with_origin(over_raw).unwrap();
        let cp_over = Checkpoint::with_raw(over_raw - 1, over_raw, vec![]);
        assert!(matches!(replay_live(&tail_over, &mavp, &cp_over, 1, 0), Err(VolasError::Memory(_))));
        assert!(matches!(replay_raw_anchors(&tail_over, &mavp, &cp_over, over_raw, over_raw, true), Err(VolasError::Memory(_))));

        // Unbacked zero-column frame over working-set budget refuses direct execution and state replay without allocating.
        let huge = DataFrame::from_columns(vec![], vec![], over_work).unwrap();
        assert!(matches!(crate::execute(&huge, &ema), Err(VolasError::Memory(_))));
        assert!(matches!(super::super::execute_for_cache(&huge, &ema), Err(VolasError::Memory(_))));
        let small = DataFrame::from_columns(vec![], vec![], 10).unwrap();
        let state = super::super::initial_state(&small, &ema, 1).unwrap();
        assert!(super::super::execute_resume(&huge, &ema, &state, 1, over_work, 0).is_none());
        let state_cp = Checkpoint::with_state(0, state);
        assert!(matches!(replay(&huge, &ema, &state_cp, over_work, 0), Err(VolasError::Memory(_))));

        // Semantic failures in join_raw / replay still decline cleanly as Ok(None).
        let df_f64 = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1.0; 5])], None)
            .unwrap().with_origin(2).unwrap();
        let ema_close = crate::parse("ema:3").unwrap();
        let missing_col_cp = Checkpoint::with_raw(1, 2, vec![("other".into(), Column::f64(vec![1.0; 2]))]);
        assert!(replay_raw(&df_f64, &ema_close, &missing_col_cp, None).unwrap().is_none());
        let bad_dtype_cp = Checkpoint::with_raw(1, 2, vec![("close".into(), Column::datetime(vec![1, 2]))]);
        assert!(replay_raw(&df_f64, &ema_close, &bad_dtype_cp, None).unwrap().is_none());
        let dup_col_cp = Checkpoint::with_raw(1, 2, vec![
            ("close".into(), Column::f64(vec![1.0; 2])),
            ("close".into(), Column::f64(vec![1.0; 2])),
        ]);
        assert!(replay_raw(&df_f64, &ema_close, &dup_col_cp, None).unwrap().is_none());
        // Missing required input column on an otherwise valid zero-column raw checkpoint declines cleanly.
        let no_col_cp = Checkpoint::with_raw(1, 2, vec![]);
        let empty_df = DataFrame::from_columns(vec![], vec![], 3).unwrap().with_origin(2).unwrap();
        assert!(replay_raw(&empty_df, &ema_close, &no_col_cp, None).unwrap().is_none());
        assert!(replay_raw_anchors(&empty_df, &ema_close, &no_col_cp, 4, 4, false).unwrap().is_none());
        assert!(replay_raw_states(&empty_df, &ema_close, &no_col_cp, 4, true).unwrap().is_none());
        assert!(replay(&empty_df, &ema_close, &no_col_cp, 3, 0).unwrap().is_none());
        assert!(replay(&empty_df, &ema_close, &no_col_cp, 0, 0).unwrap().is_none());
    }

    #[test]
    fn replay_raw_anchors_refuses_huge_zero_column_frames_before_allocating_marks() {
        let huge_rows = (1usize << 53) - 10;
        let tail = DataFrame::from_columns(Vec::new(), Vec::new(), huge_rows - 10)
            .unwrap()
            .with_origin(10)
            .unwrap();
        let raw_cp = Checkpoint::with_raw(9, 10, Vec::new());
        let ema = crate::parse("ema:5@(1)").unwrap();
        assert!(matches!(
            replay_raw_anchors(&tail, &ema, &raw_cp, huge_rows - 2, huge_rows - 1, false),
            Err(VolasError::Memory(_))
        ));
        let mavp = crate::parse("mavp:2,6,1@(1),(2)").unwrap();
        assert!(matches!(
            replay_raw_anchors(&tail, &mavp, &raw_cp, huge_rows - 2, huge_rows - 1, true),
            Err(VolasError::Memory(_))
        ));
    }
}
