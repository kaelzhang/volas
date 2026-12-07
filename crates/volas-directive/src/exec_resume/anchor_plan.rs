//! Single owner of anchor and state-word memory planning.
//!
//! Computes exact anchor/state-word budgets once per execution or replay pass so
//! host-memory admission charges every capture arena (`KernelPoints`, `FramedPoints`,
//! `StateWordArena`, chain output rings, and explicit prefix banks) before any
//! snapshot buffer is reserved.

use volas_compute::missing::CompleteRows;
use volas_compute::raw::indicators as ind;

use crate::complete::BoundCommand;
use crate::exec::arg_usize;
use crate::spec::History;
use crate::types::{Ast, Continuation};

/// Fixed stack ceiling covering every constant-size kernel state (`ht_trendmode` is 118 words).
pub(super) const KERNEL_STACK_CAP: usize = 128;

/// Conservative per-anchor metadata bytes across mark vectors, row tables, arena ranges,
/// and `Checkpoint` wrappers.
const MARK_METADATA_BYTES: u128 = 256;

/// Planned anchor and snapshot storage for one execution or replay pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AnchorPlan {
    pub(crate) mark_count: usize,
    pub(crate) kernel_words: u128,
    pub(crate) framed_words: u128,
    pub(crate) peak_bytes: u128,
    pub(super) uniform_width: Option<usize>,
}

/// Upper bound on valid kernel words for `cmd`, shared by external state admission
/// (`state::admits_by`) and anchor memory planning.
pub(super) fn kernel_max_len(cmd: &BoundCommand) -> Option<usize> {
    if let Some(codec) = super::recurrence::codec(cmd.name, cmd.sub, cmd.args) {
        return Some(codec.words());
    }
    let p = |i| arg_usize(cmd.args, i);
    match (cmd.name, cmd.sub) {
        ("mavp", _) => Some(super::mavp::Mavp::new(cmd.args).max_state_len()),
        ("adxr", _) => ind::adxr_state_len(p(0)),
        ("mass_index", _) => ind::mass_index_state_len(p(0)),
        ("stoch_momentum", _) => ind::stoch_momentum_state_len(p(1), cmd.sub.map(|_| p(2))),
        ("stochrsi", Some(line @ ("k" | "d"))) => {
            ind::stochrsi_state_len(p(1), line == "d", p(2), p(3))
        }
        ("ma", _) => ind::MaStage::new(p(0), p(1)).map(|s| s.state_len()),
        ("trima", _) => ind::MaStage::new(p(0), 5).map(|s| s.state_len()),
        ("hma", _) => Some(ind::hma_state_len(p(0))),
        ("dkx", _) => Some(ind::dkx_state_len((cmd.sub == Some("ma")).then(|| p(0)))),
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
            | "dkx"
            | "hma"
            | "trima"
            | "bbi"
            | "cmf"
            | "kst"
            | "vr"
            | "relative_vigor"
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
            words.saturating_mul(24)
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
    AnchorPlan { mark_count, kernel_words, framed_words, peak_bytes, uniform_width: None }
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
    Some(AnchorPlan { mark_count: count, kernel_words: 0, framed_words, peak_bytes, uniform_width: None })
}

impl AnchorPlan {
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
        Self { mark_count: count, kernel_words, framed_words, uniform_width: None,
            peak_bytes: peak_words.saturating_mul(8).saturating_add(n.saturating_mul(MARK_METADATA_BYTES)),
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
                kernel_words: 0,
                framed_words: 0,
                uniform_width: None,
                peak_bytes: count_u.saturating_mul(std::mem::size_of::<usize>() as u128),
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
                Self { mark_count: count, kernel_words: 0, framed_words: acc_words, peak_bytes, uniform_width: None }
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
                kernel_words: 0,
                framed_words: 0,
                uniform_width: None,
                peak_bytes: (marks.len() as u128).saturating_mul(std::mem::size_of::<usize>() as u128),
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
                Self { mark_count: marks.len(), kernel_words: 0, framed_words: acc_words, peak_bytes, uniform_width: None }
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
        let words = (self.mark_count as u128).saturating_mul(kernel_words_bound(cmd));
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
