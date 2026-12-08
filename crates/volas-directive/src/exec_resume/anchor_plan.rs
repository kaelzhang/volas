//! Price the directive-owned snapshot wrappers and chain output rings.

use crate::types::{Ast, Continuation};

const MARK_METADATA_BYTES: u128 = 256;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AnchorPlan {
    pub(crate) mark_count: usize,
    pub(crate) framed_words: u128,
    pub(crate) peak_bytes: u128,
}

fn width(node: &Ast) -> Option<u128> {
    let Continuation::Own(cmd) = node.continuation() else { return None; };
    let (codec, _) = super::recurrence::typed_codec(&super::bound(cmd), volas_core::IndicatorOptions::default()).ok()??;
    codec.max_state_words().ok()?.checked_add(1).map(|words| words as u128)
}

fn chain_words(span: usize) -> u128 {
    super::state::chain_output_words(span).map_or(u128::MAX, |words| words as u128 + 2)
}

pub(super) fn max_seeded_words(node: &Ast) -> u128 {
    match node.continuation() {
        Continuation::None => 0,
        Continuation::Own(_) => width(node).unwrap_or(0),
        Continuation::Chain(plan) => plan.nodes.iter().fold(1u128, |words, own| {
            words.saturating_add(max_seeded_words(own)).saturating_add(chain_words(plan.span))
        }),
    }
}

pub(super) fn terminal_bytes(node: &Ast, rows: usize) -> u128 {
    match node.continuation() {
        Continuation::None => 0,
        Continuation::Own(_) => width(node).unwrap_or(0).saturating_mul(24),
        Continuation::Chain(chain) => chain.nodes.iter().fold(24u128, |bytes, child| {
            bytes.saturating_add(terminal_bytes(child, rows))
                .saturating_add(chain_words(rows.min(chain.span)).saturating_mul(24))
        }),
    }
}

impl AnchorPlan {
    pub(crate) fn for_periodic(node: &Ast, count: usize) -> Self {
        Self::for_count(node, count, |span| chain_words(span).saturating_mul(count as u128))
    }

    pub(crate) fn for_marks(node: &Ast, marks: &[usize]) -> Self {
        Self::for_count(node, marks.len(), |span| marks.iter().fold(0u128, |words, &end| {
            words.saturating_add(chain_words(end.min(span)))
        }))
    }

    fn for_count(node: &Ast, count: usize, ring_words: impl Fn(usize) -> u128) -> Self {
        if count == 0 {
            return Self::default();
        }
        let n = count as u128;
        let metadata = n.saturating_mul(MARK_METADATA_BYTES);
        let (framed_words, peak_bytes) = match node.continuation() {
            Continuation::None => (0, metadata),
            Continuation::Own(_) => {
                let words = width(node).unwrap_or(0).saturating_mul(n);
                (words, words.saturating_mul(16).saturating_add(metadata))
            }
            Continuation::Chain(plan) => {
                let rings = ring_words(plan.span);
                let mut words = n;
                let mut peak = metadata;
                for own in &plan.nodes {
                    let child = Self::for_periodic(own, count);
                    let live = words.saturating_mul(8).saturating_add(metadata);
                    words = words.saturating_add(child.framed_words).saturating_add(rings);
                    let next = words.saturating_mul(8).saturating_add(metadata);
                    peak = peak.max(live.saturating_add(child.peak_bytes))
                        .max(live.saturating_add(child.framed_words.saturating_mul(8)).saturating_add(next));
                }
                (words, peak)
            }
        };
        Self { mark_count: count, framed_words, peak_bytes }
    }
}
