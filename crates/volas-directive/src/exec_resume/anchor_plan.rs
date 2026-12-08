//! Single owner of anchor and state-word memory planning.
//!
//! Computes exact anchor/state-word budgets once per execution or replay pass so
//! host-memory admission charges every capture arena (`KernelPoints`, `FramedPoints`,
//! `StateWordArena`, chain output rings, and explicit prefix banks) before any
//! snapshot buffer is reserved.

use volas_compute::missing::CompleteRows;
use volas_compute::pass::{KernelCaptureLayout, KernelPoints};
use volas_compute::raw::indicators as ind;
use volas_core::{Checkpoint, StateWords, dataframe::StateWordArena};

use crate::complete::BoundCommand;
use crate::exec::arg_usize;
use crate::operands::Frame;
use crate::spec::History;
use crate::types::{Ast, BoundNode, Continuation, Node};

/// Fixed stack ceiling covering every constant-size kernel state (`ht_trendmode` is 118 words).
pub(super) const KERNEL_STACK_CAP: usize = 128;

/// Conservative per-anchor metadata bytes across mark vectors, row tables, arena ranges,
/// and `Checkpoint` wrappers.
const MARK_METADATA_BYTES: u128 = 256;
// Admission's capacity ledgers and the output's shared header are fixed allocations.
const HEADER_SLACK: u128 = 512;

/// Planned anchor and snapshot storage for one execution or replay pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AnchorPlan {
    pub(crate) mark_count: usize,
    pub(crate) kernel_words: u128,
    pub(crate) framed_words: u128,
    pub(crate) peak_bytes: u128,
    pub(super) uniform_width: Option<usize>,
    complete: bool,
}

/// Upper bound on valid kernel words for `cmd`, shared by external state admission
/// (`state::admits_by`) and anchor memory planning.
pub(super) fn kernel_max_len(cmd: &BoundCommand) -> Option<usize> {
    if let Some(codec) = super::recurrence::codec(cmd.name, cmd.sub, cmd.args) {
        return Some(codec.words());
    }
    if let Some(width) = super::workset::uniform_kernel_words(cmd.name, cmd.sub, cmd.args) {
        return Some(width);
    }
    let p = |i| arg_usize(cmd.args, i);
    match (cmd.name, cmd.sub) {
        ("mavp", _) => Some(super::mavp::Mavp::new(cmd.args).max_state_len()),
        ("adxr", _) => ind::adxr_state_len(p(0)),
        ("mass_index", _) => ind::mass_index_state_len(p(0)),
        ("cmf", _) => Some(ind::CMF_STATE_WORDS),
        ("boll", Some(_)) | ("bbw", _) => Some(ind::BOLL_STATE_WORDS),
        ("linearreg" | "linearreg_slope" | "linearreg_intercept" | "linearreg_angle" | "tsf", _) => Some(ind::LINREG_STATE),
        ("stoch_momentum", _) => ind::stoch_momentum_state_len(p(1), cmd.sub.map(|_| p(2))),
        ("stochrsi", Some(line @ ("k" | "d"))) => {
            ind::stochrsi_state_len(p(1), line == "d", p(2), p(3))
        }
        ("ma", _) => ind::MaStage::new(p(0), p(1)).map(|s| s.state_len()),
        ("trima", _) => ind::MaStage::new(p(0), 5).map(|s| s.state_len()),
        ("stoch", Some("k" | "d")) | ("stochf", Some("d")) => {
            let (stages, k) = super::window::stoch_stages(cmd.name, cmd.sub, cmd.args);
            ind::stoch_state_len_for(&stages[..k])
        }
        ("apo" | "ppo" | "bias" | "dma" | "macdext", _) => {
            super::window::composite_state_len(cmd.name, cmd.sub, cmd.args)
        }
        _ => Some(KERNEL_STACK_CAP),
    }
}

fn kernel_words_bound(cmd: &BoundCommand) -> u128 {
    kernel_max_len(cmd).unwrap_or(usize::MAX) as u128
}

fn publishes_stage_before_seed(cmd: &BoundCommand) -> bool {
    matches!(
        cmd.name,
        "apo" | "ppo" | "macdext" | "stoch" | "stochf" | "stoch_momentum" | "ma" | "trima" | "hma" | "dkx"
    )
}

fn is_composed_batch(cmd: &BoundCommand) -> bool {
    matches!(
        cmd.name,
        "apo"
            | "ppo"
            | "bias"
            | "dma"
            | "macdext"
            | "stoch"
            | "stochf"
            | "stochrsi"
            | "stoch_momentum"
            | "trima"
            | "cmf"
            | "crsi"
            | "mavp"
    )
}

pub(super) fn framed_seeded_words(cmd: &BoundCommand, recursive: bool, kernel_words: u128) -> u128 {
    let slots = cmd.spec.series.len() as u128;
    let reach = super::state::kept_from(cmd, recursive) as u128;
    6u128
        .saturating_add(kernel_words)
        .saturating_add(reach.saturating_mul(2).saturating_add(1).saturating_mul(slots))
}

fn framed_unseeded_words(available: u128, warm_limit: u128, slots: u128) -> u128 {
    let reach = available.saturating_add(1).min(warm_limit);
    6u128.saturating_add(reach.saturating_mul(2).saturating_add(1).saturating_mul(slots))
}

pub(super) fn max_seeded_words(continuation: &Continuation) -> (u128, u128) {
    match continuation {
        Continuation::None => (0, 0),
        Continuation::Own(cmd) => {
            let bc = super::bound(cmd);
            let recursive = bc.spec.history(bc.args) == History::Recursive;
            let kernel = kernel_words_bound(&bc);
            (kernel, framed_seeded_words(&bc, recursive, kernel))
        }
        Continuation::Chain(plan) => {
            let mut words = 1u128;
            let mut kernel = 0u128;
            for own in &plan.nodes {
                let (child_kernel, child_words) = max_seeded_words(own.continuation());
                kernel = kernel.max(child_kernel);
                words = words.saturating_add(1 + plan.span as u128).saturating_add(child_words);
            }
            (kernel, words)
        }
    }
}

/// Two retained endpoints and the transient state needed to produce them.
pub(super) fn terminal_bytes(continuation: &Continuation, rows: usize) -> u128 {
    match continuation {
        Continuation::None => 0,
        Continuation::Own(cmd) => {
            let bc = super::bound(cmd);
            let recursive = bc.spec.history(bc.args) == History::Recursive;
            let reach = super::state::kept_from(&bc, recursive);
            if !recursive && rows < reach { return 0; }
            let slots = bc.spec.series.len() as u128;
            let warm_limit = crate::lookback::warm_span(bc.spec.lookback_of(bc.args));
            let mut words = if recursive {
                framed_unseeded_words(rows as u128, warm_limit as u128, slots)
            } else { 0 };
            let seed = if recursive { (warm_limit / 2).max(reach) } else { reach };
            let kernel = kernel_words_bound(&bc);
            if rows >= seed {
                words = words.max(framed_seeded_words(&bc, recursive, kernel));
            } else {
                // A stage can allocate its fixed-width state before the parent
                // can publish it. StochRSI D can start its smoothing stage
                // before the complete oscillator state exists.
                let stage = if publishes_stage_before_seed(&bc) { kernel } else { stochrsi_d_stage_words(&bc) };
                if (1..=4 * KERNEL_STACK_CAP as u128).contains(&stage) {
                    words = words.max(stage.saturating_add(framed_unseeded_words(
                        rows.min(reach) as u128, warm_limit as u128, slots,
                    )));
                }
            }
            // Framing owns two output states while the pass still holds its
            // unframed terminals. A resumed row instead holds three framed
            // states during publication.
            let producing = words.saturating_add(kernel).saturating_mul(16);
            if rows >= seed {
                words.saturating_mul(24).max(producing)
            } else {
                words.saturating_mul(24)
            }
        }
        Continuation::Chain(chain) => chain.nodes.iter().fold(24u128, |bytes, child| {
            bytes.saturating_add(terminal_bytes(child.continuation(), rows))
                .saturating_add((rows.min(chain.span) as u128 + 1).saturating_mul(24))
        }),
    }
}

fn count_below(first: u128, step: u128, count: u128, limit: u128) -> u128 {
    if count == 0 || first >= limit {
        0
    } else {
        ((limit - 1 - first) / step + 1).min(count)
    }
}

fn sum_grid(first: u128, step: u128, count: u128) -> u128 {
    if count == 0 {
        0
    } else {
        let pairs = count.saturating_mul(count - 1) / 2;
        count.saturating_mul(first).saturating_add(pairs.saturating_mul(step))
    }
}

fn sum_min_cap(first: u128, step: u128, count: u128, cap: u128) -> u128 {
    let below = count_below(first, step, count, cap);
    let at_cap = count - below;
    sum_grid(first, step, below).saturating_add(at_cap.saturating_mul(cap))
}

fn stochrsi_d_stage_words(cmd: &BoundCommand) -> u128 {
    if cmd.name == "stochrsi" && cmd.sub == Some("d") {
        ind::MaStage::new(arg_usize(cmd.args, 2), arg_usize(cmd.args, 3))
            .map_or(0, |s| s.state_len() as u128)
    } else {
        0
    }
}

pub(super) fn direct_inputs(df: Frame<'_>, cmd: &BoundCommand<'_>, accept: impl Fn(&volas_core::Column) -> bool) -> bool {
    cmd.spec.series.iter().enumerate().all(|(slot, default)| {
        let name = match crate::exec::operand(cmd.series, slot) {
            None => *default,
            Some(Node::Data(name)) => name,
            _ => return false,
        };
        df.column(name).is_ok_and(|column| column.as_f64().is_some() && accept(column))
    })
}

pub(super) fn direct_finite_inputs(df: Frame<'_>, cmd: &BoundCommand<'_>) -> bool {
    direct_inputs(df, cmd, |column| !column.has_nonfinite())
}

fn complete_smoothing(df: Frame<'_>, node: &Ast, rows: usize) -> Option<(usize, usize)> {
    let Continuation::Own(cmd) = node.continuation() else { return None; };
    let cmd = super::bound(cmd);
    let super::recurrence::Codec::Smoothing(codec) = super::recurrence::codec(cmd.name, cmd.sub, cmd.args)? else { return None; };
    if rows < crate::lookback::warm_span(crate::lookback::lookback(node)).saturating_add(2) { return None; }
    if !direct_finite_inputs(df, &cmd) { return None; }
    let kernel = codec.layout().snapshot_words;
    Some((kernel, seeded_width(&cmd, kernel)?))
}

pub(super) fn seeded_width(cmd: &BoundCommand<'_>, kernel_words: usize) -> Option<usize> {
    usize::try_from(framed_seeded_words(cmd, true, kernel_words as u128)).ok()
}

pub(super) fn mark_bytes(count: usize) -> u128 {
    (count as u128).saturating_mul(size_of::<usize>() as u128)
}

fn word_bytes(words: usize) -> u128 {
    (words as u128).saturating_mul(size_of::<f64>() as u128)
}

/// Arena live while writing, and peak while sealing or publishing it.
pub(super) fn checkpoint_storage(count: usize, width: usize) -> (u128, u128) {
    let n = count as u128;
    let (open, sealed) = StateWordArena::uniform_bytes(count, width);
    let rows = mark_bytes(count);
    let handles = n.saturating_mul(size_of::<StateWords>() as u128);
    let entries = n.saturating_mul(size_of::<(usize, StateWords)>() as u128);
    let points = n.saturating_mul(size_of::<Checkpoint>() as u128);
    let writing = open.saturating_add(rows);
    let sealing = writing.saturating_add(handles)
        .max(sealed.saturating_add(rows).saturating_add(handles).saturating_add(entries));
    (writing, sealing.max(sealed.saturating_add(entries).saturating_add(points)))
}

fn smoothing_capture_peak(count: usize, kernel: usize, width: usize) -> u128 {
    let n = count as u128;
    let marks = mark_bytes(count);
    let (raw, raw_peak) = KernelPoints::uniform_capture_bytes(count, kernel);
    let terminals = word_bytes(kernel).saturating_mul(2);
    let framed_terminals = word_bytes(width).saturating_mul(2);
    // The arena alone: the kernel marks below already hold its row table.
    let (open, sealed) = StateWordArena::uniform_bytes(count, width);
    let states = n.saturating_mul(size_of::<StateWords>() as u128);
    let entries = n.saturating_mul(size_of::<(usize, StateWords)>() as u128);
    let points = n.saturating_mul(size_of::<Checkpoint>() as u128);
    // Phases share the result values and the original marks; the kernel marks, the
    // open arena directory and the published checkpoint table live shorter.
    let inner_marks = marks.saturating_mul(2);
    let kernel_pass = inner_marks.saturating_add(raw_peak).saturating_add(terminals);
    let framing = inner_marks.saturating_add(raw).saturating_add(terminals).saturating_add(open);
    let sealing = inner_marks.saturating_add(framed_terminals)
        .saturating_add(open.saturating_add(states).max(sealed.saturating_add(states).saturating_add(entries)));
    let publication = framed_terminals.saturating_add(sealed).saturating_add(entries).saturating_add(points);
    marks.saturating_add(kernel_pass.max(framing).max(sealing).max(publication))
}

fn smoothing_chain_plan(df: Frame<'_>, count: usize, chain: &crate::types::ChainPlan) -> Option<AnchorPlan> {
    let [own] = chain.nodes.as_slice() else { return None; };
    let rows = df.height();
    let (kernel, child_width) = complete_smoothing(df, own, rows)?;
    let Node::Binary { left, op, right } = chain.top.as_ref() else { return None; };
    let slot = |node: &BoundNode| matches!(node, Node::Command(cmd) if cmd.args.slot == Some(0));
    let scalar = |node: &BoundNode| matches!(node, Node::Scalar(_));
    if !op.is_arithmetic() || !(slot(left) && scalar(right) || scalar(left) && slot(right)) { return None; }
    let values = word_bytes(rows);
    let marks = mark_bytes(count);
    let width = chain.span.checked_add(child_width)?.checked_add(2)?;
    let endpoints = word_bytes(width).saturating_mul(2);
    let (initial, _) = checkpoint_storage(count, 1);
    let (open, seal) = checkpoint_storage(count, width);
    let (_, child_seal) = checkpoint_storage(count, child_width);
    let (_, child_retained) = StateWordArena::uniform_bytes(count, child_width);
    let entries = (count as u128).saturating_mul(size_of::<(usize, StateWords)>() as u128);
    let child = smoothing_capture_peak(count, kernel, child_width)
        .max(child_seal.saturating_add(word_bytes(child_width).saturating_mul(2)));
    let compose = initial.saturating_add(child_retained).saturating_add(entries).saturating_add(marks)
        .saturating_add(open).saturating_add(endpoints);
    // The full-extent slot shares the child's column. The final expression
    // allocates its literal column and output while that child stays resident.
    let top = values.saturating_mul(2).saturating_add(open).saturating_add(endpoints);
    let peak = values.saturating_add(marks).saturating_add(child.max(compose).max(top).max(seal.saturating_add(endpoints)))
        .saturating_add(size_of::<volas_core::Column>() as u128).saturating_add(HEADER_SLACK);
    Some(AnchorPlan {
        mark_count: count, complete: true, peak_bytes: peak,
        framed_words: (count as u128).saturating_mul(width as u128), ..AnchorPlan::default()
    })
}

fn fallback_prefix_plan(cmd: &BoundCommand<'_>, rows: usize, count: usize, layout: KernelCaptureLayout) -> Option<AnchorPlan> {
    let kernel = layout.kernel_words;
    let width = seeded_width(cmd, kernel)?;
    let (open, seal) = checkpoint_storage(count, width);
    let values = word_bytes(rows);
    let endpoint = word_bytes(width);
    let resize = values.saturating_add(layout.retained_bytes).saturating_add(endpoint);
    let live_states = endpoint.saturating_mul(3);
    let resume = values.saturating_add(open).saturating_add(live_states).saturating_add(word_bytes(kernel));
    let publish = values.saturating_add(seal).saturating_add(live_states);
    let peak = layout.peak_bytes.saturating_add(endpoint).max(resize).max(resume).max(publish);
    Some(AnchorPlan::uniform(count, kernel, width, mark_bytes(count).saturating_add(peak)))
}

fn batch_capture_plan(cmd: &BoundCommand<'_>, rows: usize, count: usize, layout: KernelCaptureLayout) -> Option<AnchorPlan> {
    let kernel = layout.kernel_words;
    let width = seeded_width(cmd, kernel)?;
    let (open, seal) = checkpoint_storage(count, width);
    let values = word_bytes(rows);
    let endpoints = word_bytes(width).saturating_mul(2);
    let framing = layout.retained_bytes.saturating_add(open).saturating_add(endpoints);
    let endpoint_growth = values.saturating_add(open).saturating_add(endpoints).saturating_add(word_bytes(kernel));
    let publish = values.saturating_add(seal).saturating_add(endpoints);
    let peak = layout.peak_bytes.max(framing).max(endpoint_growth).max(publish);
    Some(AnchorPlan::uniform(count, kernel, width, mark_bytes(count).saturating_mul(2).saturating_add(peak)))
}

fn own_plan_from_totals(
    cmd: &BoundCommand,
    mark_count: usize,
    kernel_words: u128,
    framed_words: u128,
) -> AnchorPlan {
    let mult = if is_composed_batch(cmd) { 2u128 } else { 1u128 };
    let peak_words = kernel_words.saturating_mul(mult).saturating_add(framed_words);
    let peak_bytes = peak_words
        .saturating_mul(8)
        .saturating_add((mark_count as u128).saturating_mul(MARK_METADATA_BYTES));
    AnchorPlan { mark_count, kernel_words, framed_words, peak_bytes, ..AnchorPlan::default() }
}

fn mavp_prefix_grid_plan(cmd: &BoundCommand, first: u128, step: u128, count: usize) -> Option<AnchorPlan> {
    if cmd.name != "mavp" {
        return None;
    }
    let mavp = super::mavp::Mavp::new(cmd.args);
    if !mavp.recursive() {
        return None;
    }
    let lookback = ind::generic_ma_lookback(arg_usize(cmd.args, 1), arg_usize(cmd.args, 2)) as u128;
    let max_bank = mavp.max_state_len() as u128;
    let reach = super::state::kept_from(cmd, true) as u128;
    let frame_overhead = 6u128.saturating_add(reach.saturating_mul(2).saturating_add(1).saturating_mul(2));
    let n = count as u128;
    let pre = count_below(first, step, n, lookback);
    let post = n - pre;
    let pre_words = pre
        .saturating_mul(frame_overhead.saturating_add(2))
        .saturating_add(sum_grid(first, step, pre));
    let post_words = post.saturating_mul(frame_overhead.saturating_add(max_bank));
    let framed_words = pre_words.saturating_add(post_words);
    let scratch_words = if post > 0 { max_bank.saturating_mul(2) } else { 0 };
    let peak_bytes = framed_words
        .saturating_add(scratch_words)
        .saturating_mul(8)
        .saturating_add(n.saturating_mul(MARK_METADATA_BYTES));
    Some(AnchorPlan { mark_count: count, framed_words, peak_bytes, ..AnchorPlan::default() })
}

impl AnchorPlan {
    /// Select a complete-input route before building any general capture estimate.
    pub(super) fn for_complete(df: Frame<'_>, node: &Ast, count: usize, first_mark: Option<usize>) -> Option<Self> {
        let rows = df.height();
        if let Some((kernel, width)) = complete_smoothing(df, node, rows) {
            let peak = word_bytes(rows).saturating_add(smoothing_capture_peak(count, kernel, width));
            return Some(Self::uniform(count, kernel, width, peak));
        }
        let cmd = match node.continuation() {
            Continuation::Chain(chain) => return smoothing_chain_plan(df, count, chain),
            Continuation::Own(cmd) => super::bound(cmd),
            Continuation::None => return None,
        };
        let warm_span = crate::lookback::warm_span(crate::lookback::lookback(node));
        if rows < warm_span.saturating_add(2) { return None; }
        if first_mark.is_none_or(|mark| mark >= warm_span) && direct_finite_inputs(df, &cmd) {
            if let Some(kernel) = super::workset::uniform_kernel_words(cmd.name, cmd.sub, cmd.args) {
                let workset = super::workset::kernel_workset(cmd.name, cmd.sub, cmd.args, rows, true)?;
                return batch_capture_plan(&cmd, rows, count, workset.with_capture(count, kernel));
            }
        }
        let p = |i| arg_usize(cmd.args, i);
        let layout = match (cmd.name, cmd.sub) {
            ("adx", None) => {
                let end = super::states::prefix_end(warm_span, first_mark);
                let prefix = super::states::borrowed_prefix(df, &cmd, end)?;
                return fallback_prefix_plan(&cmd, rows, count, ind::adx_fallback_layout(prefix.len()));
            }
            ("apo", None) => return super::batch::apo_capture_plan(df, &cmd, rows, count),
            ("cmf", None) if direct_finite_inputs(df, &cmd) => ind::cmf_capture_layout(rows, count),
            ("stochrsi", Some("k")) if direct_finite_inputs(df, &cmd) => {
                return super::batch::stochrsi_k_capture_plan(&cmd, rows, p(1), count);
            }
            ("stoch_momentum", None) if direct_finite_inputs(df, &cmd) => {
                ind::stoch_momentum_capture_layout(rows, p(0), p(1), count)
            }
            _ => return None,
        };
        batch_capture_plan(&cmd, rows, count, layout)
    }

    pub(super) fn uniform(count: usize, kernel: usize, width: usize, peak_bytes: u128) -> Self {
        let n = count as u128;
        Self {
            mark_count: count,
            kernel_words: n.saturating_mul(kernel as u128),
            framed_words: n.saturating_mul(width as u128),
            peak_bytes: peak_bytes.saturating_add(HEADER_SLACK),
            uniform_width: Some(width),
            complete: true,
        }
    }

    pub(super) fn complete_peak(&self) -> Option<u128> {
        self.complete.then_some(self.peak_bytes)
    }

    /// Every retained periodic point must be seeded. Plan for the widest such
    /// point, including the simultaneous stages of a composition.
    pub(super) fn for_periodic(node: &Ast, count: usize) -> Self {
        let n = count as u128;
        let (kernel, framed) = max_seeded_words(node.continuation());
        let kernel_words = kernel.saturating_mul(n);
        let framed_words = framed.saturating_mul(n);
        let peak_words = match node.continuation() {
            Continuation::None => 0,
            Continuation::Own(cmd) if is_composed_batch(&super::bound(cmd)) => {
                kernel_words.saturating_mul(3).saturating_add(framed_words)
            }
            Continuation::Own(_) => kernel_words.saturating_add(framed_words),
            Continuation::Chain(_) => framed_words.saturating_mul(3).saturating_add(kernel_words),
        };
        Self { mark_count: count, kernel_words, framed_words,
            peak_bytes: peak_words.saturating_mul(8).saturating_add(n.saturating_mul(MARK_METADATA_BYTES)),
            ..Self::default()
        }
    }

    /// Plan anchor storage for `count` regular 512-spaced anchors on a frame at `origin`.
    #[cfg(test)]
    pub(crate) fn for_regular_marks(
        node: &Ast,
        origin: usize,
        mark_count: usize,
        explicit_prefix: bool,
    ) -> Self {
        let spacing = volas_core::dataframe::ANCHOR_SPACING;
        let first = spacing - origin % spacing;
        Self::for_grid(node, first, spacing, mark_count, explicit_prefix)
    }

    /// Plan anchor storage for `count` marks at `first, first + step, ...` on clean inputs.
    pub(crate) fn for_grid(
        node: &Ast,
        first: usize,
        step: usize,
        count: usize,
        explicit_prefix: bool,
    ) -> Self {
        if count == 0 {
            return Self::default();
        }
        let first_u = first as u128;
        let step_u = step.max(1) as u128;
        let count_u = count as u128;
        match node.continuation() {
            Continuation::None => Self {
                mark_count: count,
                peak_bytes: count_u.saturating_mul(std::mem::size_of::<usize>() as u128),
                ..Self::default()
            },
            Continuation::Own(cmd) => {
                let bc = super::bound(cmd);
                if explicit_prefix {
                    if let Some(plan) = mavp_prefix_grid_plan(&bc, first_u, step_u, count) {
                        return plan;
                    }
                }
                let recursive = bc.spec.history(bc.args) == History::Recursive;
                let slots = bc.spec.series.len() as u128;
                let reach = super::state::kept_from(&bc, recursive) as u128;
                let warm_limit = crate::lookback::warm_span(bc.spec.lookback_of(bc.args)) as u128;
                let seed_boundary = warm_limit / 2;
                let k_words = kernel_words_bound(&bc);
                let seeded_frame = framed_seeded_words(&bc, recursive, k_words);
                let (kernel_words, framed_words) = if recursive {
                    if publishes_stage_before_seed(&bc) {
                        let pre = count_below(first_u, step_u, count_u, reach);
                        let post = count_u - pre;
                        let pre_framed = pre
                            .saturating_mul(6u128.saturating_add(3u128.saturating_mul(slots)))
                            .saturating_add(sum_grid(first_u, step_u, pre).saturating_mul(2u128.saturating_mul(slots)));
                        (
                            count_u.saturating_mul(k_words),
                            pre_framed.saturating_add(post.saturating_mul(seeded_frame)),
                        )
                    } else {
                        let unseeded = count_below(first_u, step_u, count_u, seed_boundary);
                        let seeded = count_u - unseeded;
                        let unseeded_framed = unseeded
                            .saturating_mul(6u128.saturating_add(3u128.saturating_mul(slots)))
                            .saturating_add(sum_grid(first_u, step_u, unseeded).saturating_mul(2u128.saturating_mul(slots)));
                        let k_total = seeded
                            .saturating_mul(k_words)
                            .max(count_u.saturating_mul(stochrsi_d_stage_words(&bc)));
                        (k_total, unseeded_framed.saturating_add(seeded.saturating_mul(seeded_frame)))
                    }
                } else {
                    let below = count_below(first_u, step_u, count_u, reach);
                    let kept = count_u - below;
                    (count_u.saturating_mul(k_words), kept.saturating_mul(seeded_frame))
                };
                own_plan_from_totals(&bc, count, kernel_words, framed_words)
            }
            Continuation::Chain(plan) => {
                let ring_words = sum_min_cap(first_u, step_u, count_u, plan.span as u128);
                let mut acc_words = count_u;
                let mut peak_bytes = 0u128;
                let meta = count_u.saturating_mul(MARK_METADATA_BYTES);
                for own in &plan.nodes {
                    let child = Self::for_grid(own, first, step, count, explicit_prefix);
                    let acc_bytes = acc_words.saturating_mul(8).saturating_add(meta);
                    let next_words = acc_words
                        .saturating_add(count_u)
                        .saturating_add(child.framed_words)
                        .saturating_add(ring_words);
                    let next_bytes = next_words.saturating_mul(8).saturating_add(meta);
                    let child_framed_bytes = child.framed_words.saturating_mul(8);
                    peak_bytes = peak_bytes
                        .max(acc_bytes.saturating_add(child.peak_bytes))
                        .max(acc_bytes.saturating_add(child_framed_bytes).saturating_add(next_bytes));
                    acc_words = next_words;
                }
                Self { mark_count: count, framed_words: acc_words, peak_bytes, ..Self::default() }
            }
        }
    }

    /// Plan anchor storage for an explicit slice of mark row counts (clean assumption).
    pub(crate) fn for_marks(node: &Ast, marks: &[usize]) -> Self {
        if marks.is_empty() {
            return Self::default();
        }
        match node.continuation() {
            Continuation::None => Self {
                mark_count: marks.len(),
                peak_bytes: (marks.len() as u128).saturating_mul(std::mem::size_of::<usize>() as u128),
                ..Self::default()
            },
            Continuation::Own(cmd) => {
                let bc = super::bound(cmd);
                let recursive = bc.spec.history(bc.args) == History::Recursive;
                Self::for_command_rows(&bc, recursive, marks, None)
            }
            Continuation::Chain(plan) => {
                let count_u = marks.len() as u128;
                let ring_words: u128 = marks.iter().map(|&end| end.min(plan.span) as u128).sum();
                let mut acc_words = count_u;
                let mut peak_bytes = 0u128;
                let meta = count_u.saturating_mul(MARK_METADATA_BYTES);
                for own in &plan.nodes {
                    let child = Self::for_marks(own, marks);
                    let acc_bytes = acc_words.saturating_mul(8).saturating_add(meta);
                    let next_words = acc_words
                        .saturating_add(count_u)
                        .saturating_add(child.framed_words)
                        .saturating_add(ring_words);
                    let next_bytes = next_words.saturating_mul(8).saturating_add(meta);
                    let child_framed_bytes = child.framed_words.saturating_mul(8);
                    peak_bytes = peak_bytes
                        .max(acc_bytes.saturating_add(child.peak_bytes))
                        .max(acc_bytes.saturating_add(child_framed_bytes).saturating_add(next_bytes));
                    acc_words = next_words;
                }
                Self { mark_count: marks.len(), framed_words: acc_words, peak_bytes, ..Self::default() }
            }
        }
    }

    /// Exact row-aware plan for one command over `marks`, reading actual complete-row
    /// counts from `rows` when present so missing-row stalls are charged before capture.
    pub(super) fn for_command_rows(
        cmd: &BoundCommand,
        recursive: bool,
        marks: &[usize],
        rows: Option<&CompleteRows>,
    ) -> Self {
        if marks.is_empty() {
            return Self::default();
        }
        let slots = cmd.spec.series.len() as u128;
        let reach = super::state::kept_from(cmd, recursive) as u128;
        let warm_limit = crate::lookback::warm_span(cmd.spec.lookback_of(cmd.args)) as u128;
        let seed_boundary = warm_limit / 2;
        let k_words = kernel_words_bound(cmd);
        let seeded_frame = framed_seeded_words(cmd, recursive, k_words);
        let stage_before_seed = publishes_stage_before_seed(cmd);
        let mut kernel_words = 0u128;
        let mut framed_words = 0u128;
        for &end in marks {
            let avail = rows.map_or(end, |r| r.before(end)) as u128;
            if recursive {
                if stage_before_seed {
                    kernel_words = kernel_words.saturating_add(k_words);
                    let framed = if avail < reach {
                        framed_unseeded_words(avail, warm_limit, slots)
                    } else {
                        seeded_frame
                    };
                    framed_words = framed_words.saturating_add(framed);
                } else if avail < seed_boundary {
                    framed_words = framed_words.saturating_add(framed_unseeded_words(avail, warm_limit, slots));
                } else {
                    kernel_words = kernel_words.saturating_add(k_words);
                    framed_words = framed_words.saturating_add(seeded_frame);
                }
            } else {
                kernel_words = kernel_words.saturating_add(k_words);
                if avail >= reach {
                    framed_words = framed_words.saturating_add(seeded_frame);
                }
            }
        }
        if recursive {
            let d_stage = (marks.len() as u128).saturating_mul(stochrsi_d_stage_words(cmd));
            kernel_words = kernel_words.max(d_stage);
        }
        own_plan_from_totals(cmd, marks.len(), kernel_words, framed_words)
    }

    /// Each intermediate stage draws from the same per-command kernel width.
    pub(super) fn kernel_reserve(&self, cmd: &BoundCommand) -> usize {
        let words = if self.complete { self.kernel_words }
            else { (self.mark_count as u128).saturating_mul(kernel_words_bound(cmd)) };
        usize::try_from(words).unwrap_or(usize::MAX)
    }

    /// Planned total `f64` words for `FramedPoints`.
    pub(super) fn framed_reserve(&self) -> usize {
        usize::try_from(self.framed_words).unwrap_or(usize::MAX)
    }


}

#[cfg(test)]
mod tests {
    use super::*;
    use volas_compute::missing::Input;

    #[test]
    fn grid_sums_match_exact_iteration_across_boundaries() {
        assert_eq!(count_below(512, 512, 0, 1000), 0);
        assert_eq!(count_below(512, 512, 3, 512), 0);
        assert_eq!(sum_grid(512, 512, 0), 0);
        for (first, step, count, cap) in [
            (512, 512, 3, 1200),
            (512, 512, 3, 512),
            (512, 512, 3, 513),
            (17, 512, 5, 1000),
            (512, 512, 10, 0),
        ] {
            let expected: u128 = (0..count).map(|k| (first + k * step).min(cap)).sum();
            assert_eq!(sum_min_cap(first, step, count, cap), expected);
        }
    }

    #[test]
    fn kernel_max_len_and_plan_cover_all_command_families_and_stalls() {
        for expr in [
            "close + 1",
            "ema:20",
            "ma:20",
            "trima:20",
            "hma:20",
            "dkx",
            "dkx.ma:10",
            "adxr:14",
            "mass_index:25",
            "stoch_momentum:10,5",
            "stoch_momentum.signal:10,5,3",
            "stochrsi.k:14,14",
            "stochrsi.d:14,14,3,8",
            "stoch.k:14,3,0",
            "stochf.d:14,3,0",
            "apo:2,10,8",
            "ppo:2,10,8",
            "mavp:2,10,1@close,p",
            "mavp:2,10,0@close,p",
            "ema:20 + 1",
            "ma:20@(ema:20 + 1)",
        ] {
            let node = crate::parse(expr).unwrap();
            let grid = AnchorPlan::for_regular_marks(&node, 0, 3, true);
            let marks = vec![512, 1024, 1536];
            let explicit = AnchorPlan::for_marks(&node, &marks);
            assert_eq!(grid.mark_count, 3, "{expr}");
            assert_eq!(explicit.mark_count, 3, "{expr}");
            if expr != "mavp:2,10,1@close,p" {
                assert_eq!(grid, explicit, "{expr}");
            } else {
                assert!(grid.peak_bytes > 0);
                // Early marks before lookback exercise pre-lookback prefix sum.
                let pre_grid = AnchorPlan::for_grid(&node, 2, 2, 2, true);
                assert!(pre_grid.framed_words > 0);
            }
            assert!(AnchorPlan::for_marks(&node, &[]).peak_bytes == 0);
            assert!(AnchorPlan::for_grid(&node, 512, 512, 0, false).peak_bytes == 0);
            if let Continuation::Own(cmd) = node.continuation() {
                let bc = super::super::bound(cmd);
                assert!(kernel_max_len(&bc).unwrap() > 0, "{expr}");
                assert!(grid.kernel_reserve(&bc) > 0 || expr == "mavp:2,10,1@close,p");
                assert_eq!(grid.framed_reserve() as u128, grid.framed_words);
                assert!(AnchorPlan::for_command_rows(&bc, false, &[], None).peak_bytes == 0);
            }
        }

        // Missing-row stall dramatically expands unseeded framed words relative to clean data.
        let node = crate::parse("ema:500").unwrap();
        let Continuation::Own(cmd) = node.continuation() else { panic!("ema") };
        let bc = super::super::bound(cmd);
        let marks = vec![200, 600, 1000, 1400];
        let clean_plan = AnchorPlan::for_command_rows(&bc, true, &marks, None);
        let mut stalled_data = vec![f64::NAN; 1500];
        stalled_data[..450].fill(1.0);
        let rows = CompleteRows::of(&[Input::new(&stalled_data)]);
        let stalled_plan = AnchorPlan::for_command_rows(&bc, true, &marks, Some(&rows));
        assert!(stalled_plan.framed_words > clean_plan.framed_words * 3);

        // Stage-before-seed with pre-reach mark (stoch.k has reach = fastk_period - 1).
        let stoch = crate::parse("stoch.k:20,5,8,3,0").unwrap();
        let Continuation::Own(scmd) = stoch.continuation() else { panic!("stoch") };
        let sbc = super::super::bound(scmd);
        let splan = AnchorPlan::for_command_rows(&sbc, true, &[5, 30], None);
        assert!(splan.framed_words > 0 && splan.kernel_words > 0);
    }
}
