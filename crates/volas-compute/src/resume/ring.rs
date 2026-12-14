//! The typed finite state and its borrowed-ring projection.

use std::collections::VecDeque;
use std::ops::Range;

use volas_core::materialization::AdmittedWorkspace;
use volas_core::{Reduction, Result};
use crate::Clock;
use volas_numeric::exact::{Csum, square_terms};
use volas_numeric::wide::Wide;

use super::{
    IndicatorCursor, Words, capacity_error,
    invalid_state, read_integer, read_position, read_u32, write_integer,
};
use crate::window::classify::{SampleClass as Class, classify_sample};
use crate::raw::indicators::{BollLine, FiniteComposition, FiniteKind, MaKind, PowerSums};

use crate::raw::exact_average::{DispersionMoments, Numerator};

mod checkpoint;
mod codec;
mod extrema;
mod kama;
mod projection;
mod rolling;
mod update;
pub(super) use rolling::Rolling;
use checkpoint::write_payload;
use kama::Kama;
pub use codec::write_ring_state;

const COUNTS: usize = 14;
const SUMS: usize = 8;
const SUMMARY: usize = COUNTS + 3 * SUMS;

pub(super) fn bank_sizes(first: usize, last: usize, kind: MaKind) -> Result<(u128, u128)> {
    let count = (last - first + 1) as u128;
    let identity = u128::from(first == 1);
    let (first_span, last_span, extra) = if kind.is_kama() {
        if last == 1 { return bank_sizes(1, 1, MaKind::Finite(FiniteKind::Sma)); }
        let last_span = last.checked_add(1).ok_or_else(capacity_error)?;
        (first.max(2) + 1, last_span, Kama::WORDS)
    } else {
        (first.max(2), last, kind.finite().expect("finite average").numerators() * Numerator::WORDS)
    };
    let windows = count - identity;
    let spans = windows.checked_mul(first_span as u128 + last_span as u128)
        .ok_or_else(capacity_error)? / 2 + identity;
    let bitmap_prefix = |period: usize| {
        let blocks = (period / 32) as u128;
        blocks * (blocks + 1) * 16 + (period % 32) as u128 * (blocks + 1)
    };
    let bitmap = if windows == 0 { identity }
        else { bitmap_prefix(last_span) - bitmap_prefix(first_span - 1) + identity };
    let words = spans.checked_mul(2)
        .and_then(|words| words.checked_add(bitmap + count * SUMMARY as u128 + windows * extra as u128))
        .ok_or_else(capacity_error)?;
    let bytes = spans.checked_mul(row_bytes(1)).ok_or_else(capacity_error)?;
    Ok((words, bytes))
}

fn row_bytes(slots: usize) -> u128 {
    (size_of::<usize>() + slots * size_of::<Option<f64>>()) as u128
}

pub(super) fn reduction_parameters(reduction: Reduction) -> Option<(usize, usize)> {
    Some(match reduction {
        Reduction::Sum => (0, 0),
        Reduction::Mean => (1, 0),
        Reduction::Min => (2, 0),
        Reduction::Max => (3, 0),
        Reduction::Var { ddof } => (4, ddof),
        Reduction::Std { ddof } => (5, ddof),
        Reduction::Sem { ddof } => (6, ddof),
        Reduction::Skew => (7, 0),
        Reduction::Kurt => (8, 0),
        Reduction::Corr => (9, 0),
        Reduction::Cov { ddof } => (10, ddof),
        _ => return None,
    })
}

#[derive(Clone, Copy)]
pub(super) enum WindowKind {
    Average(FiniteKind),
    Kama,
    Boll(f64, BollLine),
    Reduction(Reduction),
    Composition,
    Extrema,
    ScalarExtrema,
    PartialExtrema,
    ConnorsRank,
    ExtremeIndex(bool),
    Correlation,
    StandardDeviation { multiplier: f64, ddof: usize },
    LaggedPair,
    CenterOfGravity,
    LinearRegression(crate::raw::indicators::LinregLine),
    VolumeWeightedAverage,
    CommodityChannel,
    RelativeVigor { period: usize, signal: bool },
    Rolling(Rolling),
}

impl WindowKind {
    fn bar_window(self) -> bool {
        matches!(self, Self::CommodityChannel | Self::RelativeVigor { .. })
    }
}

#[derive(Clone, Copy)]
pub(super) struct WindowSpec {
    pub(super) period: usize,
    slots: usize,
    pub(super) kind: WindowKind,
    exact_width: usize,
    extent: usize,
}

#[derive(Clone, Copy)]
struct Sample {
    row: usize,
    values: [Option<f64>; 8],
}

impl Sample {
    fn new(row: usize, values: &[Option<f64>]) -> Self {
        let mut payload = [None; 8];
        payload[..values.len()].copy_from_slice(values);
        Self { row, values: payload }
    }

    fn class(self, slots: usize) -> Class {
        classify_sample(&self.values[..slots])
    }
}

#[derive(Clone, Copy)]
struct Math {
    len: usize,
    seen: usize,
    gaps: usize,
    nans: usize,
    positive: usize,
    negative: usize,
    flat: usize,
    sums: [Csum; SUMS],
    exact: [Numerator; 4],
    kama: Kama,
    dispersion: DispersionMoments,
}

impl Default for Math {
    fn default() -> Self {
        Self { len: 0, seen: 0, gaps: 0, nans: 0, positive: 0, negative: 0, flat: 0, sums: [Csum::default(); SUMS], exact: [Numerator::default(); 4], kama: Kama::default(), dispersion: DispersionMoments::default() }
    }
}

impl Math {
    fn account(&mut self, sample: Sample, spec: WindowSpec, entering: bool) {
        volas_numeric::fma_dispatch! {
        #[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
        fn account(this: &mut Math, sample: Sample, spec: WindowSpec, entering: bool) {
            let update = |count: &mut usize| {
                if entering { *count += 1; } else { *count -= 1; }
            };
            match sample.class(spec.slots) {
                Class::Gap => update(&mut this.gaps),
                Class::Nan => update(&mut this.nans),
                Class::Positive => update(&mut this.positive),
                Class::Negative => update(&mut this.negative),
                Class::Mixed => { update(&mut this.positive); update(&mut this.negative); }
                Class::Finite if spec.kind.has_extrema_queue() || spec.kind.bar_window()
                    || matches!(spec.kind, WindowKind::LaggedPair | WindowKind::Rolling(_) | WindowKind::LinearRegression(_)) => {}
                Class::Finite if matches!(spec.kind, WindowKind::VolumeWeightedAverage) => {
                    let price = sample.values[0].expect("finite price");
                    let volume = sample.values[1].expect("finite volume");
                    let sign = if entering { 1.0 } else { -1.0 };
                    this.sums[2].add(sign * volume);
                    let product = volas_numeric::algebra::checked_product(price, volume);
                    if product.is_finite() {
                        this.sums[4].add(sign * product);
                    } else {
                        this.sums[6].add(sign);
                    }
                }
                Class::Finite if spec.signal_terms() && spec.exact_width != 0 => {
                    let sign = if entering { 1.0 } else { -1.0 };
                    spec.add_exact(&mut this.exact[0], sample, sign, 1);
                }
                Class::Finite => {
                    let sign = if entering { 1.0 } else { -1.0 };
                    let x = sample.values[0].expect("finite input");
                    if spec.kind.has_dispersion_moments() {
                        this.dispersion.update(x, entering);
                    }
                    this.sums[0].add(sign * x);
                    if spec.exact_width != 0 { this.exact[0].add_product(sign * x, 1); }
                    if !matches!(spec.kind, WindowKind::Average(_) | WindowKind::Extrema | WindowKind::ScalarExtrema | WindowKind::PartialExtrema | WindowKind::ConnorsRank | WindowKind::ExtremeIndex(_) | WindowKind::CenterOfGravity | WindowKind::LinearRegression(_) | WindowKind::Kama | WindowKind::Reduction(Reduction::Sum | Reduction::Mean | Reduction::Min | Reduction::Max | Reduction::Skew | Reduction::Kurt) | WindowKind::Composition) {
                        let [_, square, residual] = square_terms(x);
                        this.sums[1].add(sign * square);
                        this.sums[5].add(sign * residual);
                    }
                    if spec.slots == 2 {
                        let y = sample.values[1].expect("finite pair");
                        this.sums[2].add(sign * y);
                        if matches!(
                            spec.kind,
                            WindowKind::Correlation
                                | WindowKind::Reduction(Reduction::Corr | Reduction::Cov { .. })
                        ) {
                            let [_, square, residual] = square_terms(y);
                            let product = x * y;
                            this.sums[3].add(sign * square);
                            this.sums[6].add(sign * residual);
                            this.sums[4].add(sign * product);
                            this.sums[7].add(sign * x.mul_add(y, -product));
                        } else {
                            this.sums[3].add_prod(sign * y, y);
                            this.sums[4].add_prod(sign * x, y);
                        }
                    }

                }
            }
        }
        }
        account(self, sample, spec, entering)
    }
}

#[derive(Clone, Copy)]
pub(super) struct WindowUpdate {
    math: Math,
    expired: usize,
    newest: Sample,
}

struct Rows {
    positions: VecDeque<usize>,
    values: RowValues,
    slots: usize,
}

enum RowValues {
    Optional(VecDeque<Option<f64>>),
    Packed { payload: Vec<f64>, validity: Vec<u64>, head: usize, len: usize },
}

impl RowValues {
    fn get(&self, index: usize) -> Option<f64> {
        match self {
            Self::Optional(values) => values[index],
            Self::Packed { payload, validity, head, len } => {
                debug_assert!(index < *len);
                let at = (head + index) % payload.len();
                (validity[at / 64] & (1 << (at % 64)) != 0).then(|| payload[at])
            }
        }
    }

    fn push(&mut self, value: Option<f64>) {
        match self {
            Self::Optional(values) => values.push_back(value),
            Self::Packed { payload, validity, head, len } => {
                debug_assert!(*len < payload.len());
                let at = (*head + *len) % payload.len();
                let bit = 1 << (at % 64);
                payload[at] = value.unwrap_or_default();
                let flags = &mut validity[at / 64];
                *flags = (*flags & !bit) | if value.is_some() { bit } else { 0 };
                *len += 1;
            }
        }
    }

    fn discard(&mut self, count: usize) {
        if count == 0 { return; }
        match self {
            Self::Optional(values) => drop(values.drain(..count)),
            Self::Packed { payload, head, len, .. } => {
                *head = (*head + count) % payload.len();
                *len -= count;
            }
        }
    }

    fn allocated_bytes(&self) -> u128 {
        match self {
            Self::Optional(values) => values.capacity() as u128 * size_of::<Option<f64>>() as u128,
            Self::Packed { payload, validity, .. } => (payload.capacity() + validity.capacity()) as u128 * 8,
        }
    }
}

enum Auxiliary {
    Fixed(Vec<f64>),
    ScalarCapture([Vec<f64>; 2]),
}

impl Auxiliary {
    fn fixed(&self) -> &[f64] {
        let Self::Fixed(words) = self else { unreachable!("fixed window auxiliary") };
        words
    }

    fn fixed_mut(&mut self) -> &mut Vec<f64> {
        let Self::Fixed(words) = self else { unreachable!("fixed window auxiliary") };
        words
    }

    fn pair(&self, width: usize) -> (&[f64], &[f64]) {
        match self {
            Self::Fixed(words) => words.split_at(width),
            Self::ScalarCapture([high, low]) => (high, low),
        }
    }

    fn pair_mut(&mut self, width: usize) -> [extrema::QueueWords<'_, '_>; 2] {
        match self {
            Self::Fixed(words) => {
                let (high, low) = words.split_at_mut(width);
                [extrema::QueueWords::Slice(high), extrema::QueueWords::Slice(low)]
            }
            Self::ScalarCapture([high, low]) => {
                [extrema::QueueWords::Growing(high), extrema::QueueWords::Growing(low)]
            }
        }
    }

    fn allocated_bytes(&self) -> u128 {
        let words = match self {
            Self::Fixed(words) => words.capacity(),
            Self::ScalarCapture([high, low]) => high.capacity() + low.capacity(),
        };
        words as u128 * size_of::<f64>() as u128
    }
}

pub(super) struct Window {
    rows: Rows,
    math: Math,
    auxiliary: Auxiliary,
    composition: Vec<f64>,
    width: usize,
    extent: usize,
    prior_close: [f64; Rolling::CLOSE_WORDS],
}

impl WindowSpec {
    pub(super) fn new(period: usize, slots: usize, kind: WindowKind) -> Self {
        let exact_width = if matches!(kind, WindowKind::LinearRegression(_)) { 2 * Numerator::WORDS } else { 0 };
        Self { period, slots, kind, exact_width, extent: period }
    }

    pub(super) fn for_prefix(self, rows: usize) -> Self {
        Self { extent: self.period.min(rows), ..self }
    }

    pub(super) fn bank_average(mut self) -> Self {
        if let WindowKind::Average(kind) = self.kind {
            if self.period > 1 { self.exact_width = kind.numerators() * Numerator::WORDS; }
        }
        self
    }

    fn signal_terms(self) -> bool {
        self.slots == 6 && matches!(self.kind, WindowKind::Average(_) | WindowKind::Kama)
    }

    fn add_exact(self, sum: &mut Numerator, sample: Sample, sign: f64, weight: usize) {
        if let Some(value) = sample.values[0].filter(|value| value.is_finite()) {
            if self.signal_terms() {
                for term in Self::signal(sample).expect("admitted signal") {
                    sum.add_wide_product(term * sign, weight);
                }
            } else {
                sum.add_product(sign * value, weight);
            }
        }
    }

    fn signal(sample: Sample) -> Option<[Wide; 2]> {
        let [Some(head), Some(head_lo), Some(head_hi), Some(tail), Some(tail_lo), Some(tail_hi), ..] = sample.values else { return None; };
        let head = Wide::from_state_words([head, head_lo, head_hi])?;
        let tail = Wide::from_state_words([tail, tail_lo, tail_hi])?;
        let bounded = |term: Wide| term.exponent().is_none_or(|power| power <= 1040);
        (tail.is_finite() && (head.is_finite() || tail.is_zero()) && bounded(head) && bounded(tail)).then_some([head, tail])
    }

    pub(super) fn clock(self, clock: Clock) -> Clock {
        if matches!(self.kind, WindowKind::Kama) { Clock::Observations } else { clock }
    }

    fn summary_words(self) -> usize {
        COUNTS + 3 * self.sum_indices().len()
    }

    fn auxiliary_offset(self) -> usize {
        let extra = match self.kind {
            WindowKind::Kama => Kama::WORDS,
            kind if kind.has_dispersion_moments() => DispersionMoments::WORDS,
            _ => self.exact_width,
        };
        self.summary_words() + extra
    }

    fn auxiliary_width(self) -> usize {
        match self.kind {
            kind if kind.has_extrema_pair() => self.queue_words().saturating_mul(2),
            kind if kind.extreme_minimum().is_some() => self.queue_words(),
            WindowKind::Reduction(Reduction::Skew) => PowerSums::word_len(false),
            WindowKind::Reduction(Reduction::Kurt) => PowerSums::word_len(true),
            WindowKind::Rolling(rolling) => rolling.words(),
            _ => 0,
        }
    }

    fn queue_words(self) -> usize { extrema::words(self.extent, self.kind.indexed_extrema()) }

    pub(super) fn finish_scalar(
        self, cursor: IndicatorCursor, absolute: usize, value: Option<f64>,
        clock: Clock, (current, next): (Words<'_>, &mut [f64]), workspace: &AdmittedWorkspace,
    ) -> Result<Option<super::pipeline::Projection>> {
        let prior = self.for_prefix(cursor.range().len());
        let spec = self.for_prefix(absolute + 1 - cursor.history_start);
        let old = Math::read(prior, current).expect("owned scalar checkpoint");
        let get = |i| prior.read_sample(current, SUMMARY, i);
        let newest = Sample::new(absolute, &[value]);
        let push = clock == Clock::Positions || value.is_some();
        let spill = crate::admission::admit_wide_spill(1, workspace, 0)?;
        let (math, expired) = spec.advance(old, cursor, newest, clock, clock, get, push, &spill)
            .map_err(|_| crate::admission::spill_error(workspace, "window recovery"))?;
        let retained = |i| if push && i + 1 == math.len { newest } else { get(expired + i) };
        math.write(spec, next);
        write_payload(spec, retained, math.len, &mut next[SUMMARY..]);
        if !push { return Ok(None); }
        Ok(spec.project_scalar_tail(math, newest, clock, cursor.history_start, retained))
    }

    fn math_width(self, composition: Option<&FiniteComposition>) -> usize {
        let stored = if self.kind.indexed_extrema() { 0 } else { self.auxiliary_width() };
        self.auxiliary_offset().saturating_add(stored)
            .saturating_add(composition.map_or(0, FiniteComposition::state_words))
    }

    fn advance_auxiliary(
        self, auxiliary: &mut [f64], old: Math, expired: usize, newest: Sample,
        get: impl Fn(usize) -> Sample,
    ) -> Result<()> {
        if self.kind.has_extrema_queue() {
            let first = if old.len == expired { newest.row } else { get(expired).row };
            if let Some(minimum) = self.kind.extreme_minimum() {
                return extrema::QueueWords::Slice(auxiliary)
                    .advance(self.extent, minimum, first, newest.row, newest.values[0]);
            }
            let (high, low) = auxiliary.split_at_mut(self.queue_words());
            if self.kind.indexed_extrema() {
                return self.advance_scalar_queues(
                    [extrema::QueueWords::Slice(high), extrema::QueueWords::Slice(low)],
                    old, expired, newest, get,
                );
            }
            extrema::QueueWords::Slice(high)
                .advance(self.extent, false, first, newest.row, newest.values[0])?;
            return extrema::QueueWords::Slice(low)
                .advance(self.extent, true, first, newest.row, newest.values[1]);
        }
        if let WindowKind::Reduction(reduction @ (Reduction::Skew | Reduction::Kurt)) = self.kind {
            let kurtosis = reduction == Reduction::Kurt;
            let mut powers = if expired == old.len { PowerSums::default() } else {
                let at = |i| auxiliary[i];
                PowerSums::read(Words { at: &at, start: 0, len: auxiliary.len() }, kurtosis)
                    .expect("validated running powers")
            };
            if expired != old.len {
                for i in 0..expired {
                    if let Some(value) = get(i).values[0].filter(|x| x.is_finite()) {
                        powers.update(value, false, kurtosis);
                    }
                }
            }
            if let Some(value) = newest.values[0].filter(|x| x.is_finite()) {
                powers.update(value, true, kurtosis);
            }
            powers.write(auxiliary, kurtosis);
        }
        Ok(())
    }

    fn advance_scalar_queues(
        self, [mut high, mut low]: [extrema::QueueWords<'_, '_>; 2],
        old: Math, expired: usize, newest: Sample, get: impl Fn(usize) -> Sample,
    ) -> Result<()> {
        // IDs count all pushed slots, including gaps. The monotone queues
        // reference the single retained scalar track.
        let oldest = old.seen - old.len + 1;
        let first = oldest + expired;
        let row = old.seen + 1;
        let read = |_: &extrema::QueueWords<'_, '_>, id| {
            get(id - oldest).values[0].expect("retained scalar")
        };
        high.advance_indexed(self.extent, false, first, row, newest.values[0], read)?;
        low.advance_indexed(self.extent, true, first, row, newest.values[0], read)
    }

    pub(super) fn word_len(self, composition: Option<&FiniteComposition>) -> Result<usize> {
        self.extent.checked_add(self.extent.div_ceil(32))
            .and_then(|span| span.checked_mul(self.slots))
            .and_then(|tails| tails.checked_add(self.extent))
            .and_then(|tails| tails.checked_add(self.math_width(composition)))
            .and_then(|width| width.checked_add(self.close_words()))
            .ok_or_else(capacity_error)
    }

    fn close_words(self) -> usize {
        if matches!(self.kind, WindowKind::Rolling(Rolling::UltimateOscillator(_))) {
            Rolling::CLOSE_WORDS
        } else {
            0
        }
    }

    pub(super) fn live_bytes(self, composition: Option<&FiniteComposition>) -> u128 {
        self.extent as u128 * row_bytes(self.slots)
            + self.auxiliary_width() as u128 * size_of::<f64>() as u128
            + composition.map_or(0, |kernel| kernel.state_words() as u128 * size_of::<f64>() as u128)
    }

    fn payload(self, math_width: usize, slot: usize) -> usize {
        math_width + self.extent + slot * (self.extent + self.extent.div_ceil(32))
    }

}

fn previous_position(math: Math, get: impl Fn(usize) -> Sample) -> Option<usize> {
    math.len.checked_sub(1).map(|i| get(i).row)
}

impl Rows {
    fn sample(&self, index: usize) -> Sample {
        let mut sample = Sample::new(self.positions[index], &[]);
        for (slot, value) in sample.values[..self.slots].iter_mut().enumerate() {
            *value = self.values.get(index * self.slots + slot);
        }
        sample
    }

    fn push(&mut self, sample: Sample) {
        self.positions.push_back(sample.row);
        let payload = &sample.values[..self.slots];
        match &mut self.values {
            RowValues::Optional(values) => values.extend(payload),
            packed => {
                for &value in payload { packed.push(value); }
            }
        }
    }
}

pub(super) struct WindowGrowth {
    extent: usize,
    positions: Option<VecDeque<usize>>,
    values: Option<VecDeque<Option<f64>>>,
    auxiliary: Option<Vec<f64>>,
    bytes: u128,
}

impl WindowGrowth {
    pub(super) fn allocated_bytes(&self) -> u128 { self.bytes }
}

fn allocate_deque<T>(count: usize, workspace: &AdmittedWorkspace, live: u128) -> Result<VecDeque<T>> {
    use volas_core::materialization::reservation_error;
    let layout = std::alloc::Layout::array::<T>(count).map_err(|_| capacity_error())?;
    workspace.check(count, live + layout.size() as u128)?;
    let mut deque = VecDeque::new();
    deque.try_reserve_exact(count).map_err(|_| reservation_error(count, "window entries"))?;
    workspace.check(count, live + deque.capacity() as u128 * size_of::<T>() as u128)?;
    Ok(deque)
}

impl Window {
    pub(super) fn discard_derived_queues(&mut self) {
        self.auxiliary = Auxiliary::Fixed(Vec::new());
    }

    pub(super) fn new(spec: WindowSpec, composition: Option<&FiniteComposition>, workspace: &AdmittedWorkspace) -> Result<Self> {
        Self::allocate(spec, composition, workspace, false)
    }

    pub(super) fn scalar_capture(spec: WindowSpec, workspace: &AdmittedWorkspace) -> Result<Self> {
        debug_assert!(matches!(spec.kind, WindowKind::ScalarExtrema));
        Self::allocate(spec, None, workspace, true)
    }

    fn allocate(spec: WindowSpec, composition: Option<&FiniteComposition>, workspace: &AdmittedWorkspace,
        packed: bool,
    ) -> Result<Self> {
        workspace.check(spec.extent, spec.live_bytes(composition))?;
        let payload = spec.extent.checked_mul(spec.slots).ok_or_else(capacity_error)?;
        let positions = allocate_deque::<usize>(spec.extent, workspace, 0)?;
        let position_bytes = positions.capacity() as u128 * size_of::<usize>() as u128;
        let values = if packed {
            let mut data = workspace.alloc_vec(payload, position_bytes)?;
            let mut validity = workspace.alloc_vec(payload.div_ceil(64), position_bytes + data.capacity() as u128 * 8)?;
            data.resize(payload, 0.0);
            validity.resize(payload.div_ceil(64), 0);
            RowValues::Packed { payload: data, validity, head: 0, len: 0 }
        } else {
            RowValues::Optional(allocate_deque(payload, workspace, position_bytes)?)
        };
        let width = composition.map_or(0, FiniteComposition::state_words);
        let resident = position_bytes + values.allocated_bytes();
        let auxiliary = if packed {
            // Reserve each derived queue's worst case. Only its head, length,
            // and slots reached during capture need to be initialized.
            let width = spec.queue_words();
            let mut high = workspace.alloc_vec(width, resident)?;
            let mut low = workspace.alloc_vec(width, resident + high.capacity() as u128 * 8)?;
            high.extend([0.0; 2]);
            low.extend([0.0; 2]);
            Auxiliary::ScalarCapture([high, low])
        } else {
            let mut words = workspace.alloc_vec(spec.auxiliary_width(), resident)?;
            words.resize(spec.auxiliary_width(), 0.0);
            Auxiliary::Fixed(words)
        };
        let resident = resident + auxiliary.allocated_bytes();
        let mut composition = workspace.alloc_vec(width, resident)?;
        composition.resize(width, 0.0);
        let rows = Rows { positions, values, slots: spec.slots };
        Ok(Self { rows, math: Math::default(), auxiliary, composition, width, extent: spec.extent,
            prior_close: [0.0; Rolling::CLOSE_WORDS] })
    }

    pub(super) fn allocated_bytes(&self) -> u128 {
        self.rows.positions.capacity() as u128 * size_of::<usize>() as u128
            + self.rows.values.allocated_bytes()
            + self.auxiliary.allocated_bytes()
            + self.composition.capacity() as u128 * size_of::<f64>() as u128
    }

    pub(super) fn stage_extent(
        &self, spec: WindowSpec, workspace: &AdmittedWorkspace, resident: u128,
    ) -> Result<Option<WindowGrowth>> {
        if spec.extent <= self.extent { return Ok(None); }
        let RowValues::Optional(values) = &self.rows.values else {
            unreachable!("scalar capture reserves the entire input extent before the pass")
        };
        let payload = spec.extent.checked_mul(spec.slots).ok_or_else(capacity_error)?;
        let mut growth = WindowGrowth { extent: spec.extent, positions: None, values: None, auxiliary: None, bytes: 0 };
        if spec.extent > self.rows.positions.capacity() {
            let mut next = allocate_deque::<usize>(spec.extent, workspace, resident)?;
            next.extend(self.rows.positions.iter().copied());
            growth.bytes += next.capacity() as u128 * size_of::<usize>() as u128;
            growth.positions = Some(next);
        }
        if payload > values.capacity() {
            let mut next = allocate_deque::<Option<f64>>(payload, workspace, resident + growth.bytes)?;
            next.extend(values.iter().copied());
            growth.bytes += next.capacity() as u128 * size_of::<Option<f64>>() as u128;
            growth.values = Some(next);
        }
        let current = self.auxiliary.fixed();
        let words = spec.auxiliary_width();
        if words > current.len() {
            std::alloc::Layout::array::<f64>(words).map_err(|_| capacity_error())?;
            let mut next = workspace.alloc_vec(words, resident + growth.bytes)?;
            growth.bytes += next.capacity() as u128 * size_of::<f64>() as u128;
            workspace.check(words, resident + growth.bytes)?;
            next.resize(words, 0.0);
            if spec.kind.has_extrema_pair() {
                let half = current.len() / 2;
                next[..half].copy_from_slice(&current[..half]);
                next[words / 2..words / 2 + half].copy_from_slice(&current[half..]);
            } else {
                next[..current.len()].copy_from_slice(current);
            }
            growth.auxiliary = Some(next);
        }
        Ok(Some(growth))
    }

    pub(super) fn install_extent(&mut self, growth: Option<WindowGrowth>) {
        let Some(growth) = growth else { return; };
        if let Some(positions) = growth.positions { self.rows.positions = positions; }
        if let Some(values) = growth.values { self.rows.values = RowValues::Optional(values); }
        if let Some(auxiliary) = growth.auxiliary { self.auxiliary = Auxiliary::Fixed(auxiliary); }
        self.extent = growth.extent;
    }

    pub(super) fn storage_spec(&self, spec: WindowSpec) -> WindowSpec { spec.for_prefix(self.extent) }

    pub(super) fn needs_extent(&self, spec: WindowSpec) -> bool { spec.extent > self.extent }

    pub(super) fn advance_flat_scalar(
        &mut self, spec: WindowSpec, origin: usize, row: usize, value: Option<f64>, clock: Clock,
    ) -> Option<Option<super::pipeline::Projection>> {
        let price = value?;
        if !price.is_finite() || self.math.len == 0 || self.math.flat != self.math.len
            || self.rows.values.get(self.math.len - 1) != value
            || self.needs_extent(spec.for_prefix(row + 1 - origin))
            || (clock == Clock::Positions && self.rows.positions.back().is_none_or(|&last| last + 1 != row))
        {
            return None;
        }
        let retained = self.math.len.min(spec.period - 1);
        if retained < self.math.len {
            self.rows.positions.pop_front();
            self.rows.values.discard(1);
        }
        let newest = Sample::new(row, &[value]);
        self.rows.push(newest);
        self.math.len = retained + 1;
        self.math.flat = self.math.len;
        self.math.seen += 1;
        // Both monotone queues of a finite constant window contain only its
        // latest entry. Their physical head is derived from the retained tail.
        for mut queue in self.auxiliary.pair_mut(extrema::words(self.extent, true)) {
            queue.replace_single_index(self.math.seen);
        }
        let first = *self.rows.positions.front().expect("nonempty scalar window");
        Some(extrema::project_pair(spec, self.math, newest, clock, origin, first, || (price, price)))
    }

    pub(super) fn has_price(&self, prices: Range<usize>) -> bool {
        self.math.len.checked_sub(1).is_some_and(|last| {
            self.rows.sample(last).values[prices].iter().all(Option::is_some)
        })
    }

    pub(super) fn advance_ultimate(
        &mut self, spec: WindowSpec, cursor: IndicatorCursor, absolute: usize,
        input: super::activity::RowInput<'_>, options: crate::IndicatorOptions,
        workspace: &AdmittedWorkspace,
    ) -> Result<(IndicatorCursor, Option<f64>)> {
        cursor.candidate(absolute, false)?;
        let clock = options.window_clock;
        let (values, close) = Rolling::ultimate_input(absolute, input, clock, options.nan_policy, &self.prior_close)?;
        let next = cursor.candidate(absolute, values[0].is_some())?;
        let result = self.advance(spec, None, cursor, absolute, &values, clock, clock, workspace)?;
        self.prior_close = close;
        Ok((next, result))
    }

    pub(super) fn is_full_flat_pair(&self, spec: WindowSpec, row: usize, [high, low]: [f64; 2], clock: Clock) -> bool {
        self.math.len == spec.period && self.math.flat == self.math.len
            && self.math.gaps + self.math.nans + self.math.positive + self.math.negative == 0
            && self.rows.values.get(2 * self.math.len - 2) == Some(high)
            && self.rows.values.get(2 * self.math.len - 1) == Some(low)
            && read_position(row as f64) == Some(row)
            && (clock == Clock::Observations || self.rows.positions.back().is_some_and(|&last| last + 1 == row))
    }

    pub(super) fn advance_full_flat_pair(&mut self, row: usize, [high, low]: [f64; 2]) {
        self.rows.positions.pop_front();
        self.rows.values.discard(2);
        self.rows.push(Sample::new(row, &[Some(high), Some(low)]));
        self.math.seen += 1;
        for (queue, value) in self.auxiliary.fixed_mut().chunks_exact_mut(extrema::words(self.extent, false)).zip([high, low]) {
            debug_assert_eq!(queue[1], 1.0);
            let head = 2 + 2 * queue[0] as usize;
            queue[head..head + 2].copy_from_slice(&[row as f64, value]);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn preview(
        &self, spec: WindowSpec, cursor: IndicatorCursor, absolute: usize, values: &[Option<f64>],
        clock: Clock, recursive_clock: Clock, budget: &volas_numeric::SpillBudget,
        workspace: &AdmittedWorkspace,
    ) -> Result<Option<WindowUpdate>> {
        let clock = spec.clock(clock);
        if clock == Clock::Observations && values.iter().any(Option::is_none) { return Ok(None); }
        if read_position(absolute as f64) != Some(absolute) { return Err(invalid_state()); }
        let newest = Sample::new(absolute, values);
        let (math, expired) = spec.advance(self.math, cursor, newest, clock, recursive_clock, |i| self.rows.sample(i), true, budget)
            .map_err(|_| crate::admission::spill_error(workspace, "window recovery"))?;
        Ok(Some(WindowUpdate { math, expired, newest }))
    }

    pub(super) fn project_update(
        &self, spec: WindowSpec, update: &WindowUpdate, clock: Clock, history_start: usize,
        budget: &volas_numeric::SpillBudget, workspace: &AdmittedWorkspace,
    ) -> Result<Option<super::pipeline::Projection>> {
        let WindowUpdate { math, expired, newest } = *update;
        spec.projection(math, newest, spec.clock(clock), history_start, self.auxiliary.fixed(), budget, workspace, |i| {
            if i == math.len - 1 { newest } else { self.rows.sample(expired + i) }
        })
    }

    pub(super) fn project_pending(
        &self, spec: WindowSpec, update: &WindowUpdate, clock: Clock, history_start: usize,
        budget: &volas_numeric::SpillBudget, workspace: &AdmittedWorkspace,
    ) -> Result<Option<super::pipeline::Projection>> {
        if !spec.kind.has_extrema_pair() {
            return self.project_update(spec, update, clock, history_start, budget, workspace);
        }
        let WindowUpdate { math, expired, newest } = *update;
        let first = self.rows.positions.get(expired).copied().unwrap_or(newest.row);
        let oldest = math.seen - math.len + 1;
        let indexed = spec.kind.indexed_extrema();
        if math.flat == math.len {
            return Ok(extrema::project_pair(spec, math, newest, spec.clock(clock), history_start, first, || {
                let high = newest.values[0].expect("complete flat extrema window");
                let low = newest.values[usize::from(!indexed)].expect("complete flat extrema window");
                (high, low)
            }));
        }
        let (high, low) = self.auxiliary.pair(spec.queue_words());
        let read = indexed.then_some(|id| {
            self.rows.sample(expired + (id - oldest)).values[0].expect("retained scalar")
        });
        let queue_first = if indexed { oldest } else { first };
        Ok(extrema::project_pair(spec, math, newest, spec.clock(clock), history_start, first, || {
            let high = extrema::preview_front(high, spec.extent, queue_first, newest.values[0].unwrap(), false, read);
            let low_slot = usize::from(!indexed);
            let low = extrema::preview_front(low, spec.extent, queue_first, newest.values[low_slot].unwrap(), true, read);
            (high, low)
        }))
    }

    pub(super) fn commit_pending(&mut self, spec: WindowSpec, update: WindowUpdate) {
        let spec = self.storage_spec(spec);
        let get = |i| self.rows.sample(i);
        let result = if spec.kind.indexed_extrema() {
            spec.advance_scalar_queues(self.auxiliary.pair_mut(spec.queue_words()), self.math, update.expired, update.newest, get)
        } else {
            spec.advance_auxiliary(self.auxiliary.fixed_mut(), self.math, update.expired, update.newest, get)
        };
        result.expect("owned auxiliary storage is already reserved");
        self.commit(update);
    }

    pub(super) fn commit(&mut self, WindowUpdate { math, expired, newest }: WindowUpdate) {
        drop(self.rows.positions.drain(..expired));
        self.rows.values.discard(expired * self.rows.slots);
        self.rows.push(newest);
        self.math = math;
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn advance(&mut self, spec: WindowSpec, kernel: Option<&FiniteComposition>, cursor: IndicatorCursor,
        absolute: usize, values: &[Option<f64>], clock: Clock, recursive_clock: Clock,
        workspace: &AdmittedWorkspace,
    ) -> Result<Option<f64>> {
        let resident = self.allocated_bytes();
        let spill = crate::admission::admit_wide_spill(spec.period, workspace, resident)?;
        let Some(update) = self.preview(spec, cursor, absolute, values, clock, recursive_clock, &spill, workspace)? else {
            return Ok(None);
        };
        let mut growth = self.stage_extent(spec.for_prefix(absolute + 1 - cursor.history_start), workspace, resident)?;
        let storage = spec.for_prefix(growth.as_ref().map_or(self.extent, |growth| growth.extent));
        let resident = resident + growth.as_ref().map_or(0, WindowGrowth::allocated_bytes);
        spill.set_limit(workspace.remaining_for(spec.period, resident)?)
            .map_err(|_| crate::admission::spill_error(workspace, "window recovery"))?;
        let value = if let Some(kernel) = kernel {
            let mut candidate = [0.0; FiniteComposition::MAX_WORDS];
            let candidate = &mut candidate[..self.width];
            let value = spec.step_composition(kernel, cursor, spec.clock(clock), &self.composition, candidate,
                update.math, self.math, update.newest, |i| self.rows.sample(i))?;
            self.composition.copy_from_slice(candidate);
            value
        } else if let WindowKind::Rolling(rolling) = spec.kind {
            let mut next = [0.0; Rolling::MAX_WORDS];
            let next = &mut next[..rolling.words()];
            let value = rolling.step(spec, self.math, update.math, update.newest, clock, cursor.history_start,
                |i| self.rows.sample(i), self.auxiliary.fixed(), next, workspace, resident)?;
            self.auxiliary.fixed_mut().copy_from_slice(next);
            value
        } else if spec.kind.bar_window() {
            spec.project_bars(update.math, update.newest, clock, &spill, workspace, |i| {
                if i == update.math.len - 1 { update.newest } else { self.rows.sample(update.expired + i) }
            })?
        } else {
            let auxiliary = growth.as_mut().and_then(|growth| growth.auxiliary.as_mut())
                .unwrap_or_else(|| self.auxiliary.fixed_mut());
            storage.advance_auxiliary(auxiliary, self.math, update.expired, update.newest, |i| self.rows.sample(i))?;
            storage.projection(update.math, update.newest, spec.clock(clock), cursor.history_start, auxiliary, &spill, workspace, |i| {
                if i == update.math.len - 1 { update.newest } else { self.rows.sample(update.expired + i) }
            })?.map(|output| output.value)
        };
        self.install_extent(growth);
        self.commit(update);
        Ok(value)
    }
}
