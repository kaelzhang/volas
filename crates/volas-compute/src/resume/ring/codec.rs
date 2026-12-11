//! Map a mathematical checkpoint's stages to the core ring transaction.

use std::ops::Range;

use crate::ring::{RingLayout, RingNode, RingSeed, RingSnapshot, RingStep, RingTail};

use super::{
    AdmittedWorkspace, Clock, FiniteComposition, IndicatorCursor, Math, Result, SUMMARY,
    Rolling, Sample, WindowKind, WindowSpec, capacity_error, extrema, invalid_state, read_position, write_payload,
};
use crate::resume::{
    BINDING, HEADER, IndicatorCodec, SCHEMA, StageSpec, StageSpecs, StepOutcome, StepResult,
    into_step_outcome, kernel, read_u32,
};
use crate::resume::borrowed::advance_stage;
use crate::resume::activity::RowInput;
use crate::resume::direction::Direction;
use crate::resume::pipeline::{LOCAL, PipelineSpec, Projection, local_cursor};
use crate::resume::{DirectionalLine, IndicatorKernel, Words, write_optional_row};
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

    fn layout(self, header: usize, rows: usize) -> Result<RingLayout> {
        let (reach, slots, body) = match self {
            Self::Window(spec, composition) => {
                let compact = spec.for_prefix(rows);
                let derived = if spec.kind.indexed_extrema() && compact.extent == spec.period {
                    spec.auxiliary_width()
                } else { 0 };
                (compact.extent, spec.slots as u8, compact.math_width(composition) + derived)
            }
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
                    let bitmap = base + spec.extent;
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

    fn physical_prefix(self, rows: usize) -> usize {
        if matches!(self, Self::Stages(StageSpecs::Mavp { .. })) { usize::MAX } else { rows }
    }
}

impl IndicatorCodec {
    fn has_ultimate_close(&self) -> bool {
        matches!(self.kernel, IndicatorKernel::UltimateOscillator { .. })
    }

    /// Size emitted by a seeded ring. A MAVP warm-up record has no live ring yet.
    pub fn ring_state_words(&self) -> Result<usize> {
        self.kernel.sizes().map(|(words, _)| words)
    }

    fn rating_period(&self) -> Option<usize> {
        match self.kernel {
            IndicatorKernel::Directional { line: DirectionalLine::Adxr, period } => Some(period),
            _ => None,
        }
    }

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
        Ok(if self.rating_period().is_some() { 2 } else {
            self.nodes().map_or(0, Nodes::len) + usize::from(self.has_ultimate_close())
        })
    }

    pub fn ring_layouts(&self, out: &mut [RingLayout]) -> Result<()> {
        self.ring_layouts_for_prefix(usize::MAX, out)
    }

    /// Admit the ring for a successor with at most `rows` physical rows since
    /// its history start. Re-admit when a successor needs a larger layout.
    pub fn ring_layouts_for_prefix(&self, rows: usize, out: &mut [RingLayout]) -> Result<()> {
        if out.len() != self.ring_node_count()? { return Err(invalid_state()); }
        if let Some(period) = self.rating_period() {
            let layouts = Direction::rating_layouts(period, rows);
            for layout in layouts { layout.live_bytes()?; }
            out.copy_from_slice(&layouts);
        } else if let Some(nodes) = self.nodes() {
            let rows = nodes.physical_prefix(rows);
            for i in 0..nodes.len() { nodes.node(i).layout(nodes.prefix(i), rows)?.live_bytes()?; }
            for (i, layout) in out.iter_mut().take(nodes.len()).enumerate() {
                *layout = nodes.node(i).layout(nodes.prefix(i), rows)?;
            }
            if self.has_ultimate_close() {
                let layout = RingLayout { reach: 0, slots: 0, kernel_words: Rolling::CLOSE_WORDS };
                layout.live_bytes()?;
                out[nodes.len()] = layout;
            }
        }
        Ok(())
    }

    pub fn seed_ring<'a>(&self, words: &'a [f64], out: &mut [RingSeed<'a>]) -> Result<()> {
        if out.len() != self.ring_node_count()?
            || (matches!(self.kernel, IndicatorKernel::Kst) && words.len() != self.ring_state_words()?)
            || words.first().map(|word| word.to_bits()) != Some(SCHEMA.to_bits()) { return Err(invalid_state()); }
        let cursor = self.inspect_words(words.len(), |i| words[i])?;
        if self.rating_period().is_some() {
            return Direction::seed_rating(words, out);
        }
        if let Some(nodes) = self.nodes() {
            let mut offset = HEADER;
            for (i, seed) in out.iter_mut().take(nodes.len()).enumerate() {
                let node = match nodes.node(i) {
                    NodeSpec::Window(spec, composition) => {
                        let compact = spec.for_prefix(nodes.physical_prefix(cursor.range().len()));
                        // Extrema with serialized queues keep fixed offsets in
                        // the live kernel. Other compact windows share its layout.
                        if compact.math_width(composition) != spec.math_width(composition) {
                            return Err(invalid_state());
                        }
                        NodeSpec::Window(compact, composition)
                    }
                    node => node,
                };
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
            if self.has_ultimate_close() {
                let kernel = &words[words.len() - Rolling::CLOSE_WORDS..];
                out[nodes.len()] = RingSeed { kernel, ..RingSeed::default() };
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn advance_ring(&self, ring: &mut RingStep<'_>, first_node: usize, absolute: usize,
        values: &[Option<f64>], clock: Clock, workspace: &AdmittedWorkspace,
        resident: u128) -> Result<StepOutcome> {
        into_step_outcome(self.advance_input_ring(ring, first_node, absolute, RowInput::Values(values), clock, workspace, resident))
    }

    /// Stage a borrowed ring update from native numeric slots.
    #[allow(clippy::too_many_arguments)]
    pub fn advance_scalar_ring(
        &self, ring: &mut RingStep<'_>, first_node: usize, absolute: usize,
        values: &[volas_core::Scalar], clock: Clock, workspace: &AdmittedWorkspace,
        resident: u128,
    ) -> Result<StepOutcome> {
        into_step_outcome(self.advance_input_ring(ring, first_node, absolute, RowInput::Scalars(values), clock, workspace, resident))
    }

    #[allow(clippy::too_many_arguments)]
    fn advance_input_ring(
        &self, ring: &mut RingStep<'_>, first_node: usize, absolute: usize,
        input: RowInput<'_>, clock: Clock, workspace: &AdmittedWorkspace,
        resident: u128,
    ) -> StepResult<Option<f64>> {
        let slots = self.kernel.inputs();
        input.check_width(slots)?;
        if let Some(period) = self.rating_period() {
            workspace.check(1, resident)?;
            let mut options = self.options;
            options.recursive_clock = clock;
            return Ok(Direction::advance_rating(self, ring, first_node, period, absolute, input, options)?);
        }
        let nodes = self.nodes().ok_or_else(invalid_state)?;
        let recovery = workspace.remaining_bytes().map_or(0, |bytes| u128::from(bytes).saturating_sub(resident));
        let end_node = first_node.checked_add(nodes.len()).ok_or_else(invalid_state)?;
        for (i, index) in (first_node..end_node).enumerate() {
            let node = nodes.node(i);
            let layout = node.layout(nodes.prefix(i), usize::MAX)?;
            let active = ring.kernel_len(index).ok_or_else(invalid_state)?;
            let compact_scalar = match node {
                NodeSpec::Window(spec, composition) if spec.kind.indexed_extrema() =>
                    active == nodes.prefix(i) + spec.math_width(composition),
                _ => false,
            };
            if active != layout.kernel_words && !compact_scalar { return Err(invalid_state().into()); }
        }
        workspace.check(1, resident)?;

        if self.has_ultimate_close() {
            let close_node = end_node;
            if ring.kernel_len(close_node) != Some(Rolling::CLOSE_WORDS) { return Err(invalid_state().into()); }
            ring.hold_row(close_node)?;
            let close = ring.operands(close_node).ok_or_else(invalid_state)?;
            let (values, next) = Rolling::ultimate_input(absolute, input, clock, self.options.nan_policy, close.prev_kernel)?;
            close.next_kernel.copy_from_slice(&next);
            let (_, result) = self.advance_node(ring, first_node, absolute, values[0].is_some(),
                None, nodes.node(0), &values, clock, clock, false, workspace, resident, recovery)?;
            return Ok(result.map(|projection| projection.value));
        }
        if let Nodes::Pipeline(spec) = nodes {
            let mut cursor = None;
            let mut global = None;
            let mut options = self.options;
            options.recursive_clock = clock;
            let (_, value) = spec.advance(input, options, |i, stage, values| {
                let observed = values.iter().all(Option::is_some);
                if i == 0 { global = Some(observed); }
                let (prior, result) = self.advance_node(ring, first_node + i, absolute, global.unwrap_or(false), cursor,
                    NodeSpec::stage(stage), values, clock, options.window_clock, true, workspace, resident, recovery)?;
                cursor = Some(prior);
                Ok(result)
            })?;
            return Ok(value);
        }
        let values = if let Some(rolling) = self.kernel.rolling() {
            let has_price = rolling.prior_prices()
                .all(|slot| ring.prior_value(first_node, slot, 0).flatten().is_some());
            rolling.input(input, has_price, clock, self.options.nan_policy)?
        } else {
            input.joint(slots, self.options.nan_policy)?
        };
        let values = &values[..slots];
        let observed = values.iter().all(Option::is_some);
        let mut cursor = None;
        let mut step = |index, spec, values: &[Option<f64>], window_clock| {
            let (prior, value) = self.advance_node(ring, first_node + index, absolute, observed, cursor,
                spec, values, clock, window_clock, false, workspace, resident, recovery)?;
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

    #[allow(clippy::too_many_arguments)]
    fn advance_node(&self, ring: &mut RingStep<'_>, index: usize, absolute: usize, observed: bool,
        cursor: Option<IndicatorCursor>, node: NodeSpec<'_>, values: &[Option<f64>],
        clock: Clock, window_clock: Clock, stage_local: bool, workspace: &AdmittedWorkspace, resident: u128, recovery: u128) -> StepResult<(IndicatorCursor, Option<Projection>)> {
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
                let offset = header + local + spec.auxiliary_offset();
                (ring.kernel_len(index).is_some_and(|len| len > offset)).then_some(offset)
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
                return Err(invalid_state().into());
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
            let observes = match node {
                NodeSpec::Math(stage) => stage.observes(values),
                NodeSpec::Window(..) => values.iter().all(Option::is_some),
            };
            let last = if observes { Some(absolute) } else { math_cursor.last_observation };
            write_optional_row(last, next_local);
            (math_cursor, current, candidate)
        } else {
            (cursor, current, candidate)
        };

        let value = match node {
            NodeSpec::Math(StageSpec::Momentum(period)) => {
                if values[0].is_none() {
                    candidate.copy_from_slice(current);
                    None
                } else {
                    let at = |i| current[i];
                    let words = Words { at: &at, start: 0, len: current.len() };
                    let mut activity = Momentum::read(period, words, math_cursor).ok_or_else(invalid_state)?;
                    let mut options = self.options;
                    options.recursive_clock = clock;
                    let result = activity.advance(absolute, values, options)?.map(Projection::value);
                    activity.write(candidate);
                    result
                }
            }
            NodeSpec::Math(spec) => advance_stage(spec, math_cursor, absolute, values, clock,
                self.options.nan_policy, current, candidate)?,
            NodeSpec::Window(spec, composition) if push => {
                let at = |i| current[i];
                let old = Math::read(spec, Words { at: &at, start: 0, len: current.len() }).ok_or_else(invalid_state)?;
                let start = operands.count.checked_sub(old.len).ok_or_else(invalid_state)?;
                if operands.positions.len() != operands.count + 1 || old.len > spec.period
                    || operands.tails[..spec.slots].iter().any(Option::is_none)
                {
                    return Err(invalid_state().into());
                }
                let get = |i| borrowed_sample(&operands.tails, operands.positions, start + i, spec.slots)
                    .expect("core ring admits matching position and operand tracks");
                let (mut math, expired) = spec.advance(old, math_cursor, newest, window_clock, clock, get, true);
                if let Some(offset) = deque {
                    let first = if old.len == expired { newest.row } else { get(expired).row };
                    math.write(spec, candidate);
                    let mut high = extrema::QueueWords::Ring { ring, node: index, offset };
                    if let Some(minimum) = spec.kind.extreme_minimum() {
                        high.advance(spec.period, minimum, first, newest.row, newest.values[0])?;
                        let value = extrema::project(spec, math, newest, window_clock, || first, |word| high.read(word));
                        return Ok((cursor, value.map(Projection::value)));
                    }
                    let queue_words = spec.queue_words();
                    if spec.kind.indexed_extrema() {
                        let oldest = math.seen - math.len + 1;
                        let read = |queue: &extrema::QueueWords<'_, '_>, id| queue.prior_scalar(old.seen - id);
                        let rebuild = old.len > old.gaps + old.nans && high.read(1) == 0.0;
                        let restore = |queue: &mut extrema::QueueWords<'_, '_>, minimum| -> Result<()> {
                            if rebuild {
                                for back in (0..old.len - expired).rev() {
                                    let value = queue.prior_slot(back);
                                    queue.advance_indexed(spec.period, minimum, oldest, old.seen - back, value, read)?;
                                }
                            }
                            Ok(())
                        };
                        restore(&mut high, false)?;
                        high.advance_indexed(spec.period, false, oldest, math.seen, newest.values[0], read)?;
                        let high_id = (high.read(1) != 0.0).then(|| extrema::indexed_front(|i| high.read(i)));
                        let mut low = extrema::QueueWords::Ring { ring, node: index, offset: offset + queue_words };
                        restore(&mut low, true)?;
                        low.advance_indexed(spec.period, true, oldest, math.seen, newest.values[0], read)?;
                        let value = extrema::project_pair(spec, math, newest, window_clock, cursor.history_start, first, || {
                            let get = |id| {
                                if id == math.seen { newest.values[0].expect("incoming scalar") }
                                else { read(&low, id) }
                            };
                            (get(high_id.expect("full scalar extrema")), get(extrema::indexed_front(|i| low.read(i))))
                        });
                        return Ok((cursor, value));
                    }
                    high.advance(spec.period, false, first, newest.row, newest.values[0])?;
                    let mut low = extrema::QueueWords::Ring { ring, node: index, offset: offset + queue_words };
                    low.advance(spec.period, true, first, newest.row, newest.values[1])?;
                    let value = extrema::project_pair(spec, math, newest, window_clock, cursor.history_start, first, || {
                        let word = |word| ring.kernel_word(index, offset + word).expect("validated range queue");
                        let high = extrema::front(word);
                        let low = extrema::front(|i| word(queue_words + i));
                        (high, low)
                    });
                    return Ok((cursor, value));
                }
                if spec.kind.indexed_extrema() {
                    let value = spec.project_scalar_tail(math, newest, window_clock, cursor.history_start, |i| {
                        if i + 1 == math.len { newest } else { get(expired + i) }
                    });
                    math.write(spec, candidate);
                    return Ok((cursor, value));
                }
                let value = if let Some(kernel) = composition {
                    spec.step_composition(kernel, cursor, window_clock, &current[SUMMARY..],
                        &mut candidate[SUMMARY..], math, old, newest, get)?.map(Projection::value)
                } else if let WindowKind::Rolling(rolling) = spec.kind {
                    rolling.step(spec, old, math, newest, window_clock, cursor.history_start, get,
                        &current[SUMMARY..], &mut candidate[SUMMARY..], Some(workspace), resident)?.map(Projection::value)
                } else if spec.kind.bar_window() {
                    spec.project_bars(math, newest, window_clock, recovery, |i| {
                        if i == math.len - 1 { newest } else { get(expired + i) }
                    })?.map(Projection::value)
                } else if let WindowKind::LinearRegression(line) = spec.kind {
                    let len = math.len;
                    project_linreg_borrowed(spec, line, &mut math, newest, window_clock, recovery, |i| {
                        if i == len - 1 { newest } else { get(expired + i) }
                    })?.map(Projection::value)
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

fn project_linreg_borrowed(
    spec: WindowSpec,
    line: crate::raw::indicators::LinregLine,
    math: &mut Math,
    newest: Sample,
    clock: Clock,
    recovery: u128,
    get: impl Fn(usize) -> Sample,
) -> Result<Option<f64>> {
    use crate::raw::indicators::{linreg_recover_project, linreg_sums_iter, linreg_try_fast_project};
    let memory = || volas_core::VolasError::Memory("cannot reserve linear regression recovery".into());
    let spill = volas_numeric::SpillBudget::new(recovery);
    let mut amort: Option<volas_numeric::window::SlidingLinearState<'_>> = None;
    let window = |j: usize| get(j).values[0].unwrap_or(f64::NAN);
    if math.len == spec.period && !(math.sums[0].is_exact() && math.sums[7].is_exact()) {
        let (sum_y, sum_xy) = linreg_sums_iter(
            (0..spec.period).map(|j| {
                let v = window(j);
                v.is_finite().then_some(v)
            }),
            spec.period,
        );
        math.sums[0] = sum_y;
        math.sums[7] = sum_xy;
        if !(sum_y.is_exact() && sum_xy.is_exact()) {
            let mut state = volas_numeric::window::SlidingLinearState::with_budget(Some(&spill));
            let entering = newest.values[0].unwrap_or(f64::NAN);
            state.try_step_stream(math.seen - 1, spec.period, entering, None, window).map_err(|_| memory())?;
            let (sy, sxy) = state.try_csum_states().map_err(|_| memory())?;
            math.sums[0] = sy;
            math.sums[7] = sxy;
            amort = Some(state);
        }
    }
    if !spec.full_window(*math, newest, clock, || get(0).row) {
        return Ok(None);
    }
    if math.nans != 0 || math.positive != 0 || math.negative != 0 {
        return Ok(Some(f64::NAN));
    }
    let k = math.sums[4].words().0;
    let entering = newest.values[0].expect("full linear regression window");
    let flat = (math.flat == spec.period && spec.period > 1).then_some(entering);
    match linreg_try_fast_project::<false>(spec.period, line, k, &math.sums[0], &math.sums[7], flat) {
        Ok(value) => Ok(Some(value)),
        Err(fit_finite) => {
            let state = match amort.as_ref() {
                Some(state) => state,
                None => {
                    let mut state = volas_numeric::window::SlidingLinearState::with_budget(Some(&spill));
                    state.try_step_stream(math.seen - 1, spec.period, entering, None, window).map_err(|_| memory())?;
                    amort.insert(state)
                }
            };
            let value = linreg_recover_project(state, spec.period, line, k, fit_finite, &spill)
                .map_err(|_| memory())?;
            Ok(Some(value))
        }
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

fn snapshot_window(node: &RingNode<'_>, header: usize, prefix: usize, scalar_extrema: bool) -> Result<(WindowSpec, usize, usize)> {
    let kernel_width = if scalar_extrema { header + SUMMARY } else { node.kernel.len() };
    let width = kernel_width.checked_sub(header).filter(|&width| width >= SUMMARY)
        .ok_or_else(invalid_state)?;
    let spec = WindowSpec::new(node.layout.reach, usize::from(node.layout.slots), WindowKind::Composition).for_prefix(prefix);
    let math = Math::from_slice(spec, &node.kernel[header..]).ok_or_else(invalid_state)?;
    let start = node.count.checked_sub(math.len).ok_or_else(invalid_state)?;
    if math.len > spec.extent || node.positions.len() != node.count { return Err(invalid_state()); }
    Ok((spec, width, start))
}

pub fn write_ring_state(snapshot: RingSnapshot<'_>, nodes: Range<usize>, words: &mut [f64]) -> Result<()> {
    if nodes.is_empty() || nodes.end > snapshot.len() { return Err(invalid_state()); }
    let first = snapshot.node(nodes.start).ok_or_else(invalid_state)?;
    let binding = first.kernel.get(..BINDING).ok_or_else(invalid_state)?;
    let tag = read_u32(binding[4]).ok_or_else(invalid_state)?;
    if tag == kernel::TAG_DIRECTIONAL && kernel::binding_arg(binding, 0) == Some(DirectionalLine::Adxr.tag()) {
        if nodes.len() != 2 || binding[0].to_bits() != SCHEMA.to_bits() { return Err(invalid_state()); }
        let period = kernel::binding_arg(binding, 1).filter(|&period| period != 0).ok_or_else(invalid_state)?;
        let lag = snapshot.node(nodes.start + 1).ok_or_else(invalid_state)?;
        return Direction::snapshot_rating(first, lag, period, words);
    }
    let family = kernel::ring_family_descriptor(tag);
    let count = match family.nodes {
        kernel::RingNodeCount::Fixed(count) => count,
        kernel::RingNodeCount::MavpSpan => {
            let min = kernel::binding_arg(binding, 0).ok_or_else(invalid_state)?;
            let max = kernel::binding_arg(binding, 1).ok_or_else(invalid_state)?;
            max.checked_sub(min).and_then(|span| span.checked_add(1)).ok_or_else(invalid_state)?
        }
        kernel::RingNodeCount::OptionalArg { arg, base } => {
            base + usize::from(kernel::binding_arg(binding, arg).ok_or_else(invalid_state)? != 0)
        }
        kernel::RingNodeCount::Stochastic => {
            let rsi = kernel::binding_arg(binding, 2).ok_or_else(invalid_state)?;
            let smoothing = kernel::binding_arg(binding, 3).ok_or_else(invalid_state)?;
            1 + usize::from(rsi != 0) + smoothing
        }
    };
    let local = if family.has_local { LOCAL } else { 0 };
    if count != nodes.len() { return Err(invalid_state()); }
    let cursor = IndicatorCursor::read(first.kernel.get(BINDING..HEADER).ok_or_else(invalid_state)?)
        .ok_or_else(invalid_state)?;
    let prefix = if family.unbounded_prefix { usize::MAX } else { cursor.range().len() };
    let scalar_window = (family.has_scalar_window && kernel::binding_arg(binding, 1) == Some(1))
        .then(|| usize::from(kernel::binding_arg(binding, 2).is_some_and(|period| period != 0)));
    let mut expected = 0usize;
    for (i, index) in nodes.clone().enumerate() {
        let node = snapshot.node(index).ok_or_else(invalid_state)?;
        let header = local + if i == 0 { HEADER } else { 0 };
        let kernel_width = if scalar_window == Some(i) { header + SUMMARY } else { node.layout.kernel_words };
        if (node.kernel.len() != node.layout.kernel_words && node.kernel.len() != kernel_width)
            || (i == 0 && (node.kernel.len() < HEADER || node.kernel[0].to_bits() != SCHEMA.to_bits()))
        {
            return Err(invalid_state());
        }
        let width = if node.layout.slots == 0 {
            if node.count != 0 || node.layout.reach != 0 || scalar_window == Some(i) {
                return Err(invalid_state());
            }
            node.kernel.len()
        } else {
            let (spec, width, start) = snapshot_window(&node, header, prefix, scalar_window == Some(i))?;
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
        let node = snapshot.node(index).ok_or_else(invalid_state)?;
        let header = local + if i == 0 { HEADER } else { 0 };
        let scalar_extrema = scalar_window == Some(i);
        let kernel_width = if scalar_extrema { header + SUMMARY } else { node.kernel.len() };
        let (kernel, tail) = remaining.split_at_mut(kernel_width);
        kernel.copy_from_slice(&node.kernel[..kernel_width]);
        remaining = if node.layout.slots == 0 {
            tail
        } else {
            let (spec, _, start) = snapshot_window(&node, header, prefix, scalar_extrema)?;
            let payload_width = spec.word_len(None)?.checked_sub(SUMMARY).ok_or_else(invalid_state)?;
            let (payload, tail) = tail.split_at_mut(payload_width);
            write_payload(spec, |i| {
                borrowed_sample(&node.tails, node.positions, start + i, spec.slots).unwrap_or_else(|| Sample::new(0, &[]))
            }, node.count - start, payload);
            tail
        };
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raw::indicators::RecursivePpo;
    use volas_core::{Column, MaterializationPlan, MemoryBudget};

    #[test]
    fn ppo_kama_open_and_seed_use_the_reachable_physical_prefix() {
        let codec = IndicatorCodec::new(
            IndicatorKernel::RecursivePpo(RecursivePpo::new(100_000_000, 5, 6).unwrap()),
            Default::default(),
        ).unwrap();
        let mut plan = MaterializationPlan::new("compact PPO KAMA state", 11);
        let slot = plan.push_workspace(0, 64 * 1024);
        let mut _b = MemoryBudget::host_default(); let mut _s = _b.scope();
        let mut storage = plan.admit(&mut _s).unwrap();
        let workspace = storage.workspace(slot).unwrap();
        storage.finish(); _s.commit();

        let prices = Column::f64((0..10).map(|row| 100.0 + row as f64).collect());
        let pass = codec.capture_pass(&[&prices], 40, 0..10, &[], &workspace).unwrap();
        assert_eq!(pass.values.null_count(), 10);
        assert_eq!(pass.after.len(), codec.state_words_for_prefix(10).unwrap());
        assert!(codec.peak_state_bytes_for_prefix(11).unwrap() < 64 * 1024);

        let mut layouts = [RingLayout::default(); 2];
        codec.ring_layouts_for_prefix(11, &mut layouts).unwrap();
        assert_eq!(layouts.map(|layout| layout.reach), [6, 11]);
        let mut seeds = [RingSeed::default(); 2];
        codec.seed_ring(&pass.after, &mut seeds).unwrap();
        assert_eq!(seeds[0].positions, &[44.0, 45.0, 46.0, 47.0, 48.0, 49.0]);
        assert_eq!(seeds[1].positions, &[40.0, 41.0, 42.0, 43.0, 44.0, 45.0, 46.0, 47.0, 48.0, 49.0]);

        let mut state = codec.restore(&pass.after, &workspace).unwrap();
        assert_eq!(codec.advance_row(&mut state, 50, &[Some(110.0)], codec.clock(), &workspace).unwrap(), StepOutcome::Value(None));
        assert_eq!(state.word_len(), codec.state_words_for_prefix(11).unwrap());
    }
}
