//! Bind compute-owned state words and typed chain output rings to an execution.

use volas_compute::decode_state_count;
use volas_core::IndicatorOptions;
use crate::operands::Frame;

mod points;
pub(super) mod ring;
pub(super) mod inline;
pub(crate) use ring::advance as advance_ring;
pub(super) use points::{FramedBatch, FramedPoints};

pub(super) const TYPED_NODE: f64 = -271.0;

pub(super) fn typed_words(words: &[f64]) -> Option<&[f64]> {
    let tag = *words.first()?;
    if tag != TYPED_NODE { return None; }
    words.get(1..)
}

pub(super) fn wrap_typed(frame: Frame<'_>, math: &[f64]) -> volas_core::Result<Vec<f64>> {
    let len = math.len().checked_add(1)
        .ok_or_else(|| volas_core::VolasError::Memory("directive state words overflow".into()))?;
    let mut words = frame.alloc(len, "directive state words", 0)?;
    words.push(TYPED_NODE);
    words.extend_from_slice(math);
    Ok(words)
}

pub fn validate_state_record_by(
    node: &crate::types::Ast, key: &str, options: IndicatorOptions, since: usize,
    binding: &volas_core::CheckpointBinding, len: usize, word_at: impl Fn(usize) -> f64,
) -> volas_core::Result<()> {
    let invalid = || volas_core::VolasError::Value("invalid directive continuation state".into());
    if binding.key.as_ref() != key || binding.options != options
        || binding.history_start != since || binding.covered.start != since
        || binding.covered.is_empty()
    {
        return Err(invalid());
    }
    validate_words(node, options, since, binding.covered.end, len, &word_at)
}

pub(super) fn validate_words(
    node: &crate::types::Ast, options: IndicatorOptions, since: usize, end: usize,
    len: usize, word_at: &dyn Fn(usize) -> f64,
) -> volas_core::Result<()> {
    use crate::types::Continuation;
    let invalid = || volas_core::VolasError::Value("invalid directive continuation state".into());
    if let Continuation::Own(cmd) = node.continuation() {
        let cmd = super::bound(cmd);
        crate::exec::cycle::validate_clocks(&cmd, options)?;
        if let Some((codec, _)) = super::recurrence::typed_codec(&cmd, options)? {
            if len < 2 || word_at(0) != TYPED_NODE { return Err(invalid()); }
            let cursor = codec.inspect_words(len - 1, |i| word_at(1 + i))?;
            if cmd.name == "mavp" {
                codec.mavp_retained_to(len - 1, |i| word_at(1 + i))?;
            }
            if cursor.history_start != since || cursor.next_row != end { return Err(invalid()); }
            return Ok(());
        }
    }
    if let Continuation::Chain(plan) = node.continuation() {
        let span = (len > 0).then(|| decode_state_count(word_at(0))).flatten()
            .filter(|&span| span == (end - since).min(plan.span) && span > 0)
            .ok_or_else(invalid)?;
        let mut position = 1;
        for own in &plan.nodes {
            let (start, width, stop) = chain_offsets(len, span, position, word_at).ok_or_else(invalid)?;
            let Continuation::Own(cmd) = own.continuation() else { return Err(invalid()); };
            let expected = if cmd.name == "mavp" {
                0
            } else {
                super::recurrence::typed_codec(&super::bound(cmd), options)?
                    .map(|(codec, _)| codec.ring_node_count()).transpose()?.unwrap_or(0)
            };
            if decode_state_count(word_at(start - 1)) != Some(expected) { return Err(invalid()); }
            validate_words(own, options, since, end, width, &|i| word_at(start + i))?;
            validate_chain_output(span, end, &|i| word_at(start + width + i))?;
            position = stop;
        }
        if position != len { return Err(invalid()); }
        return Ok(());
    }
    Err(invalid())
}

fn validate_chain_output(
    span: usize, end: usize, word_at: &dyn Fn(usize) -> f64,
) -> volas_core::Result<()> {
    let invalid = || volas_core::VolasError::Value("invalid chain output rows".into());
    let start = end.checked_sub(span).ok_or_else(invalid)?;
    for (i, expected) in (start..end).enumerate() {
        if decode_state_count(word_at(i)) != Some(expected) || word_at(i).to_bits() != (expected as f64).to_bits() {
            return Err(invalid());
        }
    }
    for index in 0..span.div_ceil(32) {
        let word = word_at(2 * span + index);
        let bits = word as u32;
        let used = (span - index * 32).min(32);
        if f64::from(bits).to_bits() != word.to_bits() || (used < 32 && bits >> used != 0) {
            return Err(invalid());
        }
    }
    Ok(())
}

pub(super) fn configured(node: &crate::types::Ast, words: &[f64], options: IndicatorOptions) -> bool {
    use crate::types::Continuation;
    match node.continuation() {
        Continuation::Own(cmd) => {
            let Some(math) = typed_words(words) else { return false; };
            super::recurrence::typed_codec(&super::bound(cmd), options).is_ok_and(|codec| {
                codec.is_some_and(|(codec, _)| codec.inspect_words(math.len(), |i| math[i]).is_ok())
            })
        }
        Continuation::Chain(plan) => {
            let Some(span) = chain_span(words) else { return false; };
            let mut at = 1;
            plan.nodes.iter().all(|own| {
                chain_node(words, &mut at, span).is_some_and(|(math, _)| configured(own, math, options))
            }) && at == words.len()
        }
        Continuation::None => false,
    }
}

pub(super) fn chain_offsets(
    len: usize, span: usize, position: usize, word_at: impl Fn(usize) -> f64,
) -> Option<(usize, usize, usize)> {
    if position >= len { return None; }
    let width = decode_state_count(word_at(position))?;
    let start = position.checked_add(2)?;
    let end = start.checked_add(width)?.checked_add(chain_output_words(span)?)?;
    (end <= len).then_some((start, width, end))
}


/// Physical positions, payloads, and packed validity of a chain node's output.
pub(super) struct ChainOutput<'a> {
    pub layout: &'a [f64],
    pub positions: &'a [f64],
    pub tail: volas_core::dataframe::RingTail<'a>,
}

pub(super) fn chain_output_words(span: usize) -> Option<usize> {
    span.checked_mul(2)?.checked_add(span.div_ceil(32))
}

pub(super) fn chain_span(chain: &[f64]) -> Option<usize> {
    decode_state_count(*chain.first()?)
}

pub(super) fn chain_node<'a>(
    chain: &'a [f64], at: &mut usize, span: usize,
) -> Option<(&'a [f64], ChainOutput<'a>)> {
    let (start, width, limit) = chain_offsets(chain.len(), span, *at, |i| chain[i])?;
    let (positions, rest) = chain.get(start + width..limit)?.split_at(span);
    let (values, validity) = rest.split_at(span);
    let tail = volas_core::dataframe::RingTail::from_snapshot(values, validity).ok()?;
    *at = limit;
    Some((&chain[start..start + width], ChainOutput { layout: &chain[start - 2..start], positions, tail }))
}
