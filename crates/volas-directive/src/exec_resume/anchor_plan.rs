//! Price the directive-owned snapshot wrappers and chain output rings.

use crate::live::{Checkpoint, CheckpointBinding};
use crate::types::{Ast, Continuation};

const MARK_METADATA_BYTES: u128 = 256 - size_of::<CheckpointBinding>() as u128;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AnchorPlan {
    pub(crate) mark_count: usize,
    pub(crate) framed_words: u128,
    pub(crate) peak_bytes: u128,
}

fn codec(
    node: &Ast,
    options: volas_compute::IndicatorOptions,
) -> Option<volas_compute::resume::IndicatorCodec> {
    let Continuation::Own(cmd) = node.continuation() else {
        return None;
    };
    super::recurrence::typed_codec(&super::bound(cmd), options)
        .ok()?
        .map(|(codec, _)| codec)
}

fn width(codec: &volas_compute::resume::IndicatorCodec, rows: usize) -> u128 {
    codec
        .state_words_for_prefix(rows)
        .map_or(u128::MAX, |words| words as u128 + 1)
}

fn chain_words(span: usize) -> u128 {
    super::state::chain_output_words(span).map_or(u128::MAX, |words| words as u128 + 2)
}

pub(super) fn max_seeded_words(node: &Ast) -> u128 {
    match node.continuation() {
        Continuation::None => 0,
        Continuation::Own(cmd) => {
            let bound = super::bound(cmd);
            if super::state::obs_window::is_obs_window(&bound) {
                super::state::obs_window::state_words(
                    super::state::obs_window::period(&bound),
                    Default::default(),
                ) as u128
            } else {
                codec(node, Default::default()).map_or(0, |codec| width(&codec, usize::MAX))
            }
        }
        Continuation::Chain(plan) => plan.nodes.iter().fold(1u128, |words, own| {
            words
                .saturating_add(max_seeded_words(own))
                .saturating_add(chain_words(plan.span))
        }),
    }
}

pub(super) fn terminal_bytes(
    node: &Ast,
    rows: usize,
    options: volas_compute::IndicatorOptions,
) -> u128 {
    match node.continuation() {
        Continuation::None => 0,
        Continuation::Own(cmd) => {
            let bound = super::bound(cmd);
            if super::state::obs_window::is_obs_window(&bound) {
                (super::state::obs_window::state_words(
                    super::state::obs_window::period(&bound).min(rows.saturating_add(1)),
                    options,
                ) as u128)
                    .saturating_mul(24)
            } else {
                codec(node, options)
                    .filter(|codec| codec.retention_policy() == volas_compute::resume::RetentionPolicy::Fixed)
                    .map_or(0, |codec| width(&codec, rows).saturating_mul(24))
            }
        }
        Continuation::Chain(chain) => chain.nodes.iter().fold(24u128, |bytes, child| {
            bytes
                .saturating_add(terminal_bytes(child, rows, options))
                .saturating_add(chain_words(rows.min(chain.span)).saturating_mul(24))
        }),
    }
}

impl AnchorPlan {
    pub(super) fn check_mavp_capture(
        quote: &volas_compute::resume::MavpQuote,
        rows: usize,
        count: usize,
        workspace: &volas_core::materialization::AdmittedWorkspace,
    ) -> volas_core::Result<()> {
        let output = volas_core::BufferKind::FixedColumn {
            dtype: volas_core::DType::F64,
            rows,
            spare: 0,
            validity: volas_core::ValiditySpec::Bitmap { rows },
        };
        let output_bytes = output.bytes() + output.vec_column_owner_bytes().expect("MAVP output");
        let endpoints = (quote.after_words as u128 + quote.before_words as u128 + 2) * 8;
        let math_points = volas_compute::resume::KernelPoints::uniform_capture_bytes(count, 0).1
            + quote.point_words as u128 * 8;
        let width = quote.point_words as u128 + count as u128;
        let framed = width * 8 + super::state::FramedPoints::metadata_bytes(count);
        let point_owners = count as u128
            * (volas_compute::StateWords::OWNED_HEADER_BYTES
                + (size_of::<Checkpoint>() + size_of::<(usize, volas_compute::StateWords)>())
                    as u128);
        let publication = framed
            + point_owners
            + Checkpoint::binding_storage_for_batch(count)
            + 2 * volas_compute::StateWords::OWNED_HEADER_BYTES;
        let activity = quote.peak_state_bytes + quote.retained_price_bytes;
        let capture = math_points + activity;
        let framing =
            math_points + framed.max(quote.after_words.max(quote.before_words) as u128 * 8);
        workspace.check(
            rows,
            output_bytes + endpoints + capture.max(framing).max(publication),
        )
    }

    pub(crate) fn for_periodic(node: &Ast, count: usize) -> Self {
        Self::framing(node, count, None, Default::default())
    }

    pub(crate) fn for_marks(
        node: &Ast,
        marks: &[usize],
        options: volas_compute::IndicatorOptions,
    ) -> Self {
        Self::framing(node, marks.len(), Some(marks), options)
    }

    fn framing(
        node: &Ast,
        count: usize,
        marks: Option<&[usize]>,
        options: volas_compute::IndicatorOptions,
    ) -> Self {
        if count == 0 {
            return Self::default();
        }
        let n = count as u128;
        let metadata = n.saturating_mul(MARK_METADATA_BYTES);
        let (framed_words, peak_bytes) = match node.continuation() {
            Continuation::None => (0, metadata),
            Continuation::Own(_) => {
                let words = codec(node, options)
                    .filter(|codec| codec.retention_policy() == volas_compute::resume::RetentionPolicy::Fixed)
                    .map_or(0, |codec| match marks {
                        Some(marks) => marks.iter().fold(0u128, |words, &end| {
                            words.saturating_add(width(&codec, end))
                        }),
                        None => width(&codec, usize::MAX).saturating_mul(n),
                    });
                (words, words.saturating_mul(16).saturating_add(metadata))
            }
            Continuation::Chain(plan) => {
                let rings = marks.map_or_else(
                    || chain_words(plan.span).saturating_mul(n),
                    |marks| {
                        marks.iter().fold(0u128, |words, &end| {
                            words.saturating_add(chain_words(end.min(plan.span)))
                        })
                    },
                );
                let mut words = n;
                let mut peak = metadata;
                for own in &plan.nodes {
                    let child = Self::framing(own, count, marks, options);
                    let live = words.saturating_mul(8).saturating_add(metadata);
                    words = words
                        .saturating_add(child.framed_words)
                        .saturating_add(rings);
                    let next = words.saturating_mul(8).saturating_add(metadata);
                    peak = peak.max(live.saturating_add(child.peak_bytes)).max(
                        live.saturating_add(child.framed_words.saturating_mul(8))
                            .saturating_add(next),
                    );
                }
                (words, peak)
            }
        };
        Self {
            mark_count: count,
            framed_words,
            peak_bytes,
        }
    }
}
