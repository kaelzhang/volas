//! Map a mathematical checkpoint's stages to the core ring transaction.

use std::ops::Range;

use volas_core::dataframe::{RingLayout, RingNode, RingSeed, RingSnapshot, RingStep, RingTail};

use super::{
    AdmittedWorkspace, Clock, FiniteComposition, IndicatorCursor, Math, Result, SUMMARY,
    Sample, WindowKind, WindowSpec, capacity_error, extrema, invalid_state, read_position, write_payload,
};
use crate::resume::{BINDING, HEADER, IndicatorCodec, SCHEMA, StageSpec, StageSpecs, read_integer};
use crate::resume::borrowed::advance_stage;
use crate::resume::activity::RowInput;
use crate::resume::pipeline::{LOCAL, PipelineSpec, Projection, local_cursor};
use crate::resume::{Words, write_optional_row};
use crate::resume::stochastic_momentum::Momentum;

#[derive(Clone, Copy)]
enum Nodes<'a> {
    Window(WindowSpec, Option<&'a FiniteComposition>),
    Stages(StageSpecs),
    Pipeline(PipelineSpec),
}

#[derive(Clone, Copy)]
enum NodeSpec<'a> {
    Window(WindowSpec, Option<&'a FiniteComposition>),
    Math(StageSpec),
}

impl<'a> NodeSpec<'a> {
    fn stage(spec: StageSpec) -> Self {
        match spec {
            StageSpec::Window(window) => Self::Window(window, None),
            _ => Self::Math(spec),
        }
    }

    fn layout(self, header: usize) -> Result<RingLayout> {
        let (reach, slots, body) = match self {
            Self::Window(spec, composition) => (spec.period, spec.slots as u8, spec.math_width(composition)),
            Self::Math(spec) => (0, 0, spec.word_len()?),
        };
        Ok(RingLayout { reach, slots, kernel_words: header + body })
    }

    fn seed<'w>(self, body: &'w [f64], kernel: &'w [f64]) -> Result<RingSeed<'w>> {
        match self {
            Self::Math(_) => Ok(RingSeed { kernel, ..RingSeed::default() }),
            Self::Window(spec, composition) => {
                let width = spec.math_width(composition);
                let math = Math::from_slice(spec, body).ok_or_else(invalid_state)?;
                let mut tails = [None; 8];
                for (slot, tail) in tails[..spec.slots].iter_mut().enumerate() {
                    let base = spec.payload(width, slot);
                    let bitmap = base + spec.period;
                    *tail = Some(RingTail::from_snapshot(&body[base..base + math.len],
                        &body[bitmap..bitmap + math.len.div_ceil(32)])?);
                }
                Ok(RingSeed { tails, positions: &body[width..width + math.len], kernel })
            }
        }
    }
}

impl<'a> Nodes<'a> {
    fn len(self) -> usize {
        match self { Self::Window(..) => 1, Self::Stages(stages) => stages.len(), Self::Pipeline(spec) => spec.len() }
    }

    fn node(self, index: usize) -> NodeSpec<'a> {
        match self {
            Self::Window(spec, composition) => NodeSpec::Window(spec, composition),
            Self::Stages(stages) => NodeSpec::stage(stages.at(index)),
            Self::Pipeline(spec) => NodeSpec::stage(spec.at(index)),
        }
    }

    fn local(self) -> usize {
        if matches!(self, Self::Pipeline(_)) { LOCAL } else { 0 }
    }

    fn prefix(self, index: usize) -> usize {
        self.local() + if index == 0 { HEADER } else { 0 }
    }

}

impl IndicatorCodec {
    fn nodes(&self) -> Option<Nodes<'_>> {
        if let Some(spec) = self.kernel.window() {
            return Some(Nodes::Window(spec, self.kernel.composition()));
        }
        if let Some(spec) = PipelineSpec::of(&self.kernel) {
            return spec.has_window().then_some(Nodes::Pipeline(spec));
        }
        let stages = self.kernel.stage_specs()?;
        match stages {
            StageSpecs::Mavp { .. } => Some(Nodes::Stages(stages)),
            StageSpecs::Ppo(_) if (0..stages.len()).any(|i| matches!(stages.at(i), StageSpec::Window(_))) =>
                Some(Nodes::Stages(stages)),
            _ => None,
        }
    }

    pub fn ring_node_count(&self) -> Result<usize> {
        self.max_state_words()?;
        Ok(self.nodes().map_or(0, Nodes::len))
    }

    pub fn ring_layouts(&self, out: &mut [RingLayout]) -> Result<()> {
        if out.len() != self.ring_node_count()? { return Err(invalid_state()); }
        if let Some(nodes) = self.nodes() {
            for i in 0..nodes.len() { nodes.node(i).layout(nodes.prefix(i))?.live_bytes()?; }
            for (i, layout) in out.iter_mut().enumerate() { *layout = nodes.node(i).layout(nodes.prefix(i))?; }
        }
        Ok(())
    }

    pub fn seed_ring<'a>(&self, words: &'a [f64], out: &mut [RingSeed<'a>]) -> Result<()> {
        if out.len() != self.ring_node_count()? { return Err(invalid_state()); }
        self.inspect_words(words.len(), |i| words[i])?;
        if let Some(nodes) = self.nodes() {
            let mut offset = HEADER;
            for (i, seed) in out.iter_mut().enumerate() {
                let node = nodes.node(i);
                let (body_width, math_width) = match node {
                    NodeSpec::Window(spec, composition) => (spec.word_len(composition)?, spec.math_width(composition)),
                    NodeSpec::Math(spec) => {
                        let width = spec.word_len()?;
                        (width, width)
                    }
                };
                let start = if i == 0 { 0 } else { offset };
                let math_start = offset + nodes.local();
                *seed = node.seed(&words[math_start..math_start + body_width], &words[start..math_start + math_width])?;
                offset = math_start + body_width;
            }
        }
        Ok(())
    }

    pub fn advance_ring(&self, ring: &mut RingStep<'_>, first_node: usize, absolute: usize,
        values: &[Option<f64>], clock: Clock, workspace: &AdmittedWorkspace,
        resident: u128) -> Result<Option<f64>> {
        self.advance_input_ring(ring, first_node, absolute, RowInput::Values(values), clock, workspace, resident)
    }

    /// Stage a borrowed ring update from native numeric slots.
    pub fn advance_scalar_ring(
        &self, ring: &mut RingStep<'_>, first_node: usize, absolute: usize,
        values: &[volas_core::Scalar], clock: Clock, workspace: &AdmittedWorkspace,
        resident: u128,
    ) -> Result<Option<f64>> {
        self.advance_input_ring(ring, first_node, absolute, RowInput::Scalars(values), clock, workspace, resident)
    }

    fn advance_input_ring(
        &self, ring: &mut RingStep<'_>, first_node: usize, absolute: usize,
        input: RowInput<'_>, clock: Clock, workspace: &AdmittedWorkspace,
        resident: u128,
    ) -> Result<Option<f64>> {
        let nodes = self.nodes().ok_or_else(invalid_state)?;
        let slots = self.kernel.inputs();
        input.check_width(slots)?;
        let mut scratch = 0;
        let end_node = first_node.checked_add(nodes.len()).ok_or_else(invalid_state)?;
        for (i, index) in (first_node..end_node).enumerate() {
            let node = nodes.node(i);
            scratch = scratch.max(match node {
                NodeSpec::Window(..) => (2 * size_of::<Math>() + 2 * size_of::<Sample>()) as u128,
                NodeSpec::Math(spec) => spec.advance_scratch(),
            });
            let layout = node.layout(nodes.prefix(i))?;
            if ring.kernel_len(index) != Some(layout.kernel_words) { return Err(invalid_state()); }
        }
        workspace.check(1, resident.saturating_add(scratch))?;

        if let Nodes::Pipeline(spec) = nodes {
            let mut cursor = None;
            let mut global = None;
            let mut options = self.options;
            options.recursive_clock = clock;
            let (_, value) = spec.advance(input, options, |i, stage, values| {
                let observed = values.iter().all(Option::is_some);
                if i == 0 { global = Some(observed); }
                let (prior, result) = self.advance_node(ring, first_node + i, absolute, global.unwrap_or(false), cursor,
                    NodeSpec::stage(stage), values, clock, options.window_clock, true)?;
                cursor = Some(prior);
                Ok(result)
            })?;
            return Ok(value);
        }
        let values = input.joint(slots, false, self.options.nan_policy)?;
        let values = &values[..slots];
        let observed = values.iter().all(Option::is_some);
        let mut cursor = None;
        let mut step = |index, spec, values: &[Option<f64>], window_clock| {
            let (prior, value) = self.advance_node(ring, first_node + index, absolute, observed, cursor,
                spec, values, clock, window_clock, false)?;
            cursor = Some(prior);
            Ok(value)
        };
        match nodes {
            Nodes::Window(spec, composition) => {
                Ok(step(0, NodeSpec::Window(spec, composition), values, clock)?.map(|projection| projection.value))
            }
            Nodes::Stages(stages) => stages.advance(values, observed, |i, spec, value| {
                step(i, NodeSpec::stage(spec), &[value], self.options.window_clock)
            }),
            Nodes::Pipeline(_) => unreachable!("handled pipeline"),
        }
    }

    fn advance_node(&self, ring: &mut RingStep<'_>, index: usize, absolute: usize, observed: bool,
        cursor: Option<IndicatorCursor>, node: NodeSpec<'_>, values: &[Option<f64>],
        clock: Clock, window_clock: Clock, stage_local: bool) -> Result<(IndicatorCursor, Option<Projection>)> {
        let newest = Sample::new(absolute, values);
        let window_clock = match node {
            NodeSpec::Window(spec, _) => spec.clock(window_clock),
            NodeSpec::Math(_) => window_clock,
        };
        let push = matches!(node, NodeSpec::Window(..))
            && (window_clock == Clock::Positions || values.iter().all(Option::is_some));
        if push { ring.push_row(index, absolute, newest.values)?; }
        else { ring.hold_row(index)?; }
        let deque = match node {
            NodeSpec::Window(spec, _) if spec.kind.has_extrema_queue() => {
                let header = if cursor.is_none() { HEADER } else { 0 };
                let local = if stage_local { LOCAL } else { 0 };
                Some(header + local + spec.auxiliary_offset())
            }
            _ => None,
        };
        let operands = match deque {
            Some(offset) => ring.operands_prefix(index, offset),
            None => ring.operands(index),
        }.ok_or_else(invalid_state)?;
        let (cursor, current, candidate) = if let Some(cursor) = cursor {
            (cursor, operands.prev_kernel, operands.next_kernel)
        } else {
            let (header, current) = operands.prev_kernel.split_at(HEADER);
            let (candidate_header, candidate) = operands.next_kernel.split_at_mut(HEADER);
            if header[..BINDING].iter().zip(self.binding).any(|(a, b)| a.to_bits() != b.to_bits()) {
                return Err(invalid_state());
            }
            let cursor = IndicatorCursor::read(&header[BINDING..]).ok_or_else(invalid_state)?;
            let next_cursor = cursor.candidate(absolute, observed)?;
            next_cursor.write(&mut candidate_header[BINDING..]);
            (cursor, current, candidate)
        };

        let (math_cursor, current, candidate) = if stage_local {
            let (local, current) = current.split_at(LOCAL);
            let (next_local, candidate) = candidate.split_at_mut(LOCAL);
            let math_cursor = local_cursor(cursor, local.try_into().expect("stage cursor width")).ok_or_else(invalid_state)?;
            let last = if values.iter().all(Option::is_some) { Some(absolute) } else { math_cursor.last_observation };
            write_optional_row(last, next_local);
            (math_cursor, current, candidate)
        } else {
            (cursor, current, candidate)
        };

        let value = match node {
            NodeSpec::Math(StageSpec::Momentum(period)) => {
                if values.iter().any(Option::is_none) {
                    candidate.copy_from_slice(current);
                    None
                } else {
                    let at = |i| current[i];
                    let words = Words { at: &at, start: 0, len: current.len() };
                    let mut activity = Momentum::read(period, words, math_cursor).ok_or_else(invalid_state)?;
                    let prices = std::array::from_fn(|i| values[i].expect("joint momentum prices"));
                    let mut options = self.options;
                    options.recursive_clock = clock;
                    let result = activity.advance(absolute, prices, options)?.map(Projection::value);
                    activity.write(candidate);
                    result
                }
            }
            NodeSpec::Math(spec) => advance_stage(spec, math_cursor, absolute, values[0], clock,
                self.options.nan_policy, current, candidate)?,
            NodeSpec::Window(spec, composition) if push => {
                let at = |i| current[i];
                let old = Math::read(spec, Words { at: &at, start: 0, len: current.len() }).ok_or_else(invalid_state)?;
                let start = operands.count.checked_sub(old.len).ok_or_else(invalid_state)?;
                if operands.positions.len() != operands.count + 1 || old.len > spec.period
                    || operands.tails[..spec.slots].iter().any(Option::is_none)
                {
                    return Err(invalid_state());
                }
                let get = |i| borrowed_sample(&operands.tails, operands.positions, start + i, spec.slots)
                    .expect("core ring admits matching position and operand tracks");
                let (math, expired) = spec.advance(old, math_cursor, newest, window_clock, clock, get, true);
                if let Some(offset) = deque {
                    let first = if old.len == expired { newest.row } else { get(expired).row };
                    math.write(spec, candidate);
                    let mut high = extrema::QueueWords::Ring { ring, node: index, offset };
                    if let Some(minimum) = spec.kind.extreme_minimum() {
                        high.advance(spec.period, minimum, first, newest.row, newest.values[0])?;
                        let value = extrema::project(spec, math, newest, window_clock, || first, |word| high.read(word));
                        return Ok((cursor, value.map(Projection::value)));
                    }
                    high.advance(spec.period, false, first, newest.row, newest.values[0])?;
                    let mut low = extrema::QueueWords::Ring { ring, node: index, offset: offset + extrema::words(spec.period) };
                    low.advance(spec.period, true, first, newest.row, newest.values[1])?;
                    let value = extrema::project_pair(spec, math, newest, window_clock, cursor.history_start, first, || {
                        let word = |word| ring.kernel_word(index, offset + word).expect("validated range queue");
                        let high = extrema::front(word);
                        let low = extrema::front(|i| word(extrema::words(spec.period) + i));
                        (high, low)
                    });
                    return Ok((cursor, value));
                }
                let value = if let Some(kernel) = composition {
                    spec.step_composition(kernel, cursor, window_clock, &current[SUMMARY..],
                        &mut candidate[SUMMARY..], math, old, newest, get)?.map(Projection::value)
                } else {
                    let auxiliary = &mut candidate[spec.auxiliary_offset()..spec.math_width(None)];
                    spec.advance_auxiliary(auxiliary, old, expired, newest, get)?;
                    spec.projection(math, newest, window_clock, cursor.history_start, auxiliary, |i| {
                        if i == math.len - 1 { newest } else { get(expired + i) }
                    })
                };
                math.write(spec, candidate);
                value
            }
            NodeSpec::Window(..) => None,
        };
        Ok((cursor, value))
    }
}

fn borrowed_sample(tails: &[Option<RingTail<'_>>; 8], positions: &[f64], index: usize, slots: usize) -> Option<Sample> {
    let row = read_position(*positions.get(index)?)?;
    let mut sample = Sample::new(row, &[]);
    for (slot, value) in sample.values[..slots].iter_mut().enumerate() {
        *value = tails[slot].as_ref()?.get(index)?;
    }
    Some(sample)
}

fn snapshot_window(node: &RingNode<'_>, header: usize) -> Result<(WindowSpec, usize, usize)> {
    let width = node.kernel.len().checked_sub(header).filter(|&width| width >= SUMMARY)
        .ok_or_else(invalid_state)?;
    let spec = WindowSpec::new(node.layout.reach, usize::from(node.layout.slots), WindowKind::Composition);
    let math = Math::from_slice(spec, &node.kernel[header..]).ok_or_else(invalid_state)?;
    let start = node.count.checked_sub(math.len).ok_or_else(invalid_state)?;
    if math.len > spec.period || node.positions.len() != node.count { return Err(invalid_state()); }
    Ok((spec, width, start))
}

pub fn write_ring_state(snapshot: RingSnapshot<'_>, nodes: Range<usize>, words: &mut [f64]) -> Result<()> {
    if nodes.is_empty() || nodes.end > snapshot.len() { return Err(invalid_state()); }
    let first = snapshot.node(nodes.start).ok_or_else(invalid_state)?;
    let binding = first.kernel.get(..BINDING).ok_or_else(invalid_state)?;
    let count = match binding[4] {
        7.0 => 2,
        8.0 => {
            let min = read_integer(&binding[6..8]).ok_or_else(invalid_state)?;
            let max = read_integer(&binding[8..10]).ok_or_else(invalid_state)?;
            max.checked_sub(min).and_then(|span| span.checked_add(1)).ok_or_else(invalid_state)?
        }
        12.0 => if read_integer(&binding[14..16]).ok_or_else(invalid_state)? == 0 { 2 } else { 3 },
        13.0 => {
            let rsi = read_integer(&binding[10..12]).ok_or_else(invalid_state)?;
            let smoothing = read_integer(&binding[12..14]).ok_or_else(invalid_state)?;
            1 + usize::from(rsi != 0) + smoothing
        }
        15.0 => 2 + usize::from(read_integer(&binding[10..12]).ok_or_else(invalid_state)? != 0),
        24.0 => 2 + usize::from(read_integer(&binding[12..14]).ok_or_else(invalid_state)? != 0),
        25.0 => 4,
        35.0 | 39.0 => 2,
        _ => 1,
    };
    let local = if matches!(binding[4], 12.0 | 13.0 | 15.0 | 24.0 | 25.0 | 29.0 | 33.0 | 35.0 | 39.0) { LOCAL } else { 0 };
    if count != nodes.len() { return Err(invalid_state()); }
    let mut expected = 0usize;
    for (i, index) in nodes.clone().enumerate() {
        let node = snapshot.node(index).ok_or_else(invalid_state)?;
        let header = local + if i == 0 { HEADER } else { 0 };
        if node.kernel.len() != node.layout.kernel_words
            || (i == 0 && (node.kernel.len() < HEADER || node.kernel[0].to_bits() != SCHEMA.to_bits()))
        {
            return Err(invalid_state());
        }
        let width = if node.layout.slots == 0 {
            if node.count != 0 || node.layout.reach != 0 { return Err(invalid_state()); }
            node.kernel.len()
        } else {
            let (spec, width, start) = snapshot_window(&node, header)?;
            for j in start..node.count {
                borrowed_sample(&node.tails, node.positions, j, spec.slots).ok_or_else(invalid_state)?;
            }
            spec.word_len(None)?.checked_add(width - SUMMARY + header).ok_or_else(capacity_error)?
        };
        expected = expected.checked_add(width).ok_or_else(capacity_error)?;
    }
    if expected != words.len() { return Err(invalid_state()); }
    let mut remaining = words;
    for (i, index) in nodes.enumerate() {
        let node = snapshot.node(index).expect("validated ring node");
        let header = local + if i == 0 { HEADER } else { 0 };
        let (kernel, tail) = remaining.split_at_mut(node.kernel.len());
        kernel.copy_from_slice(node.kernel);
        remaining = if node.layout.slots == 0 {
            tail
        } else {
            let (spec, _, start) = snapshot_window(&node, header).expect("validated window");
            let payload_width = spec.word_len(None).expect("validated width") - SUMMARY;
            let (payload, tail) = tail.split_at_mut(payload_width);
            write_payload(spec, |i| {
                borrowed_sample(&node.tails, node.positions, start + i, spec.slots).expect("validated ring tracks")
            }, node.count - start, payload);
            tail
        };
    }
    Ok(())
}
