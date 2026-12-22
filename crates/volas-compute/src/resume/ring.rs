//! The typed finite state and its borrowed-ring projection.

use volas_numeric::state_words::decode_unsigned;
use std::collections::VecDeque;
use std::ops::Range;

use volas_core::budget::{MemoryHold, MemoryReservation, OwnerDescriptor, OwnerId};
use volas_core::{Reduction, Result};
use crate::buf::{HeldDeque, HeldVec};
use crate::Clock;
use volas_numeric::exact::Csum;
use volas_numeric::wide::Wide;

use super::{
    IndicatorCursor, Words, capacity_error,
    invalid_state, read_integer, read_u32, write_integer,
};
use volas_core::missing::{CellFact, JointCellFact, joint_cell_fact};
use crate::raw::indicators::{BollLine, FiniteComposition, FiniteKind, MaKind};

use crate::raw::exact_average::Numerator;
use volas_numeric::moments::{FixedVariance, FixedPairMoments, FixedPowerSums};

mod checkpoint;
mod extrema;
mod kama;
mod projection;
pub(crate) mod rolling;
mod specification;
mod update;
pub(super) use rolling::Rolling;
use kama::Kama;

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

    fn class(self, slots: usize) -> JointCellFact {
        joint_cell_fact(self.values[..slots].iter().copied().map(CellFact::of_f64))
    }
}

#[derive(Clone, Copy, Default)]
#[expect(clippy::large_enum_variant, reason = "each reversible summary is fixed-width and must avoid heap spills")]
enum ExactMath {
    #[default]
    None,
    Numerators([Numerator; 4]),
    Kama(Kama),
    Dispersion(FixedVariance),
    Pair(FixedPairMoments),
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
    exact: ExactMath,
}

impl Default for Math {
    fn default() -> Self {
        Self { len: 0, seen: 0, gaps: 0, nans: 0, positive: 0, negative: 0, flat: 0, sums: [Csum::default(); SUMS], exact: ExactMath::None }
    }
}

impl Math {
    fn numerators(&self) -> &[Numerator; 4] {
        let ExactMath::Numerators(words) = &self.exact else { unreachable!("window numerators") };
        words
    }

    fn numerators_mut(&mut self) -> &mut [Numerator; 4] {
        let ExactMath::Numerators(words) = &mut self.exact else { unreachable!("window numerators") };
        words
    }

    fn kama(&self) -> &Kama {
        let ExactMath::Kama(kama) = &self.exact else { unreachable!("KAMA window") };
        kama
    }

    fn kama_mut(&mut self) -> &mut Kama {
        let ExactMath::Kama(kama) = &mut self.exact else { unreachable!("KAMA window") };
        kama
    }

    fn pair_moments(&self) -> &FixedPairMoments {
        match &self.exact {
            ExactMath::Pair(moments) => moments,
            _ => unreachable!("admitted pair moments"),
        }
    }

    fn dispersion(&self) -> &FixedVariance {
        let ExactMath::Dispersion(moments) = &self.exact else { unreachable!("dispersion window") };
        moments
    }


}

#[derive(Clone, Copy)]
pub(super) struct WindowUpdate {
    math: Math,
    expired: usize,
    newest: Sample,
}

struct Rows {
    // Field drop order is load-bearing (AR7 §5.2): `positions` drops before `_positions_hold`.
    positions: VecDeque<usize>,
    _positions_hold: MemoryHold,
    positions_owner_id: OwnerId,
    values: RowValues,
    slots: usize,
}

enum RowValues {
    Optional { values: VecDeque<Option<f64>>, _hold: MemoryHold, owner_id: OwnerId },
    Packed {
        payload: Vec<f64>,
        validity: Vec<u64>,
        head: usize,
        len: usize,
        _holds: [MemoryHold; 2],
        owner_ids: [OwnerId; 2],
    },
}

impl RowValues {
    fn get(&self, index: usize) -> Option<f64> {
        match self {
            Self::Optional { values, .. } => values[index],
            Self::Packed { payload, validity, head, len, .. } => {
                debug_assert!(index < *len);
                let at = (head + index) % payload.len();
                (validity[at / 64] & (1 << (at % 64)) != 0).then(|| payload[at])
            }
        }
    }

    fn push(&mut self, value: Option<f64>) {
        match self {
            Self::Optional { values, .. } => values.push_back(value),
            Self::Packed { payload, validity, head, len, .. } => {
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
            Self::Optional { values, .. } => drop(values.drain(..count)),
            Self::Packed { payload, head, len, .. } => {
                *head = (*head + count) % payload.len();
                *len -= count;
            }
        }
    }

    fn allocated_bytes(&self) -> u128 {
        match self {
            Self::Optional { values, .. } => values.capacity() as u128 * size_of::<Option<f64>>() as u128,
            Self::Packed { payload, validity, .. } => (payload.capacity() + validity.capacity()) as u128 * 8,
        }
    }
}

enum Auxiliary {
    Fixed { words: Vec<f64>, _hold: MemoryHold, owner_id: OwnerId },
    ScalarCapture { queues: [Vec<f64>; 2], _holds: [MemoryHold; 2], owner_ids: [OwnerId; 2] },
}

impl Auxiliary {
    fn fixed(&self) -> &[f64] {
        let Self::Fixed { words, .. } = self else { unreachable!("fixed window auxiliary") };
        words
    }

    fn fixed_mut(&mut self) -> &mut Vec<f64> {
        let Self::Fixed { words, .. } = self else { unreachable!("fixed window auxiliary") };
        words
    }

    fn pair(&self, width: usize) -> (&[f64], &[f64]) {
        match self {
            Self::Fixed { words, .. } => words.split_at(width),
            Self::ScalarCapture { queues: [high, low], .. } => (high, low),
        }
    }

    fn pair_mut(&mut self, width: usize) -> [extrema::QueueWords<'_>; 2] {
        match self {
            Self::Fixed { words, .. } => {
                let (high, low) = words.split_at_mut(width);
                [extrema::QueueWords::Slice(high), extrema::QueueWords::Slice(low)]
            }
            Self::ScalarCapture { queues: [high, low], .. } => {
                [extrema::QueueWords::Growing(high), extrema::QueueWords::Growing(low)]
            }
        }
    }

    fn allocated_bytes(&self) -> u128 {
        let words = match self {
            Self::Fixed { words, .. } => words.capacity(),
            Self::ScalarCapture { queues: [high, low], .. } => high.capacity() + low.capacity(),
        };
        words as u128 * size_of::<f64>() as u128
    }
}

pub(super) struct Window {
    owner_id: OwnerId,
    rows: Rows,
    math: Math,
    auxiliary: Auxiliary,
    composition: Vec<f64>,
    _composition_hold: MemoryHold,
    composition_owner_id: OwnerId,
    width: usize,
    extent: usize,
    prior_close: [f64; Rolling::CLOSE_WORDS],
}

impl Window {
    pub(super) fn collect_owners(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        fn push<'a>(
            parts: &mut [Option<(OwnerId, &'a MemoryHold, u64)>; 6],
            n: &mut usize,
            id: OwnerId,
            hold: &'a MemoryHold,
            bytes: u64,
        ) {
            if bytes > 0 {
                parts[*n] = Some((id, hold, bytes));
                *n += 1;
            }
        }
        let mut parts: [Option<(OwnerId, &MemoryHold, u64)>; 6] = [None; 6];
        let mut n = 0;
        push(
            &mut parts,
            &mut n,
            self.rows.positions_owner_id,
            &self.rows._positions_hold,
            crate::buf::exact_array_bytes::<usize>(self.rows.positions.capacity()),
        );
        match &self.rows.values {
            RowValues::Optional { values, _hold, owner_id } => push(
                &mut parts,
                &mut n,
                *owner_id,
                _hold,
                crate::buf::exact_array_bytes::<Option<f64>>(values.capacity()),
            ),
            RowValues::Packed { payload, validity, _holds, owner_ids, .. } => {
                push(&mut parts, &mut n, owner_ids[0], &_holds[0], crate::buf::exact_array_bytes::<f64>(payload.capacity()));
                push(&mut parts, &mut n, owner_ids[1], &_holds[1], crate::buf::exact_array_bytes::<u64>(validity.capacity()));
            }
        }
        match &self.auxiliary {
            Auxiliary::Fixed { words, _hold, owner_id } => {
                push(&mut parts, &mut n, *owner_id, _hold, crate::buf::exact_array_bytes::<f64>(words.capacity()));
            }
            Auxiliary::ScalarCapture { queues: [high, low], _holds, owner_ids } => {
                push(&mut parts, &mut n, owner_ids[0], &_holds[0], crate::buf::exact_array_bytes::<f64>(high.capacity()));
                push(&mut parts, &mut n, owner_ids[1], &_holds[1], crate::buf::exact_array_bytes::<f64>(low.capacity()));
            }
        }
        push(
            &mut parts,
            &mut n,
            self.composition_owner_id,
            &self._composition_hold,
            crate::buf::exact_array_bytes::<f64>(self.composition.capacity()),
        );
        let active = &parts[..n];
        let Some(&(_, first_hold, _)) = active.first().and_then(Option::as_ref) else {
            return Ok(());
        };
        let ledger = first_hold.ledger_id();
        if active.iter().flatten().all(|&(_, hold, _)| hold.ledger_id() == ledger) {
            let total = active.iter().flatten().fold(0u64, |acc, &(_, _, b)| acc.saturating_add(b));
            return crate::buf::collect_hold_owner(self.owner_id, first_hold, total, out);
        }
        for &(id, hold, bytes) in active.iter().flatten() {
            crate::buf::collect_hold_owner(id, hold, bytes, out)?;
        }
        Ok(())
    }

    pub(super) fn can_copy_from(&self, src: &Self) -> bool {
        if self.rows.positions.capacity() < src.extent
            || self.rows.positions.capacity() < src.rows.positions.len()
            || self.composition.capacity() < src.composition.len()
        {
            return false;
        }
        let values_ok = match (&self.rows.values, &src.rows.values) {
            (RowValues::Optional { values: d, .. }, RowValues::Optional { values: s, .. }) => {
                d.capacity() >= src.extent.saturating_mul(src.rows.slots)
                    && d.capacity() >= s.len()
            }
            (
                RowValues::Packed { payload: dp, validity: dv, .. },
                RowValues::Packed { payload: sp, validity: sv, .. },
            ) => dp.capacity() >= sp.len() && dv.capacity() >= sv.len(),
            _ => false,
        };
        if !values_ok {
            return false;
        }
        match (&self.auxiliary, &src.auxiliary) {
            (Auxiliary::Fixed { words: d, .. }, Auxiliary::Fixed { words: s, .. }) => {
                d.capacity() >= s.len()
            }
            (
                Auxiliary::ScalarCapture { queues: [dh, dl], .. },
                Auxiliary::ScalarCapture { queues: [sh, sl], .. },
            ) => {
                let needed = extrema::words(src.extent, true);
                dh.capacity() >= sh.len().max(needed) && dl.capacity() >= sl.len().max(needed)
            }
            _ => false,
        }
    }

    pub(super) fn copy_from(&mut self, src: &Self) -> bool {
        if !self.can_copy_from(src) {
            return false;
        }
        match (&mut self.rows.values, &src.rows.values) {
            (RowValues::Optional { values: d, .. }, RowValues::Optional { values: s, .. }) => {
                d.clear();
                d.extend(s.iter().copied());
            }
            (
                RowValues::Packed { payload: dp, validity: dv, head: dh, len: dl, .. },
                RowValues::Packed { payload: sp, validity: sv, head: sh, len: sl, .. },
            ) => {
                dp.clear();
                dp.extend_from_slice(sp);
                dv.clear();
                dv.extend_from_slice(sv);
                *dh = *sh;
                *dl = *sl;
            }
            _ => unreachable!("checked by can_copy_from"),
        }
        match (&mut self.auxiliary, &src.auxiliary) {
            (Auxiliary::Fixed { words: d, .. }, Auxiliary::Fixed { words: s, .. }) => {
                d.clear();
                d.extend_from_slice(s);
            }
            (Auxiliary::ScalarCapture { queues: [dh, dl], .. }, Auxiliary::ScalarCapture { queues: [sh, sl], .. }) => {
                dh.clear();
                dh.extend_from_slice(sh);
                dl.clear();
                dl.extend_from_slice(sl);
            }
            _ => unreachable!("checked by can_copy_from"),
        }
        self.rows.positions.clear();
        self.rows.positions.extend(src.rows.positions.iter().copied());
        self.rows.slots = src.rows.slots;
        self.math = src.math;
        self.composition.clear();
        self.composition.extend_from_slice(&src.composition);
        self.width = src.width;
        self.extent = src.extent;
        self.prior_close = src.prior_close;
        true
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
            RowValues::Optional { values, .. } => values.extend(payload),
            packed => {
                for &value in payload { packed.push(value); }
            }
        }
    }
}

pub(super) struct WindowGrowth {
    extent: usize,
    positions: Option<(VecDeque<usize>, MemoryHold, OwnerId)>,
    values: Option<RowValues>,
    auxiliary: Option<Auxiliary>,
    bytes: u128,
    _resident_hold: Option<MemoryReservation>,
}

impl WindowGrowth {
    pub(super) fn allocated_bytes(&self) -> u128 { self.bytes }
}

impl Window {
    pub(super) fn new(spec: WindowSpec, composition: Option<&FiniteComposition>, res: &mut MemoryReservation) -> Result<Self> {
        Self::allocate(spec, composition, res, false)
    }

    pub(super) fn scalar_capture(spec: WindowSpec, res: &mut MemoryReservation) -> Result<Self> {
        debug_assert!(matches!(spec.kind, WindowKind::ScalarExtrema));
        Self::allocate(spec, None, res, true)
    }

    fn allocate(spec: WindowSpec, composition: Option<&FiniteComposition>, res: &mut MemoryReservation,
        packed: bool,
    ) -> Result<Self> {
        let payload = spec.extent.checked_mul(spec.slots).ok_or_else(capacity_error)?;
        let positions = HeldDeque::<usize>::try_alloc(spec.extent, res, "window entries")?;
        let values = if packed {
            let data = HeldVec::try_alloc(payload, res, "window entries")?;
            let validity = HeldVec::try_alloc(payload.div_ceil(64), res, "window entries")?;
            let (mut data, data_hold) = data.into_parts();
            let (mut validity, validity_hold) = validity.into_parts();
            data.resize(payload, 0.0);
            validity.resize(payload.div_ceil(64), 0);
            RowValues::Packed {
                payload: data,
                validity,
                head: 0,
                len: 0,
                _holds: [data_hold, validity_hold],
                owner_ids: [OwnerId::next(), OwnerId::next()],
            }
        } else {
            let (vals, vals_hold) = crate::buf::alloc_deque(payload, res)?;
            RowValues::Optional { values: vals, _hold: vals_hold, owner_id: OwnerId::next() }
        };
        let width = composition.map_or(0, FiniteComposition::state_words);
        let auxiliary = if packed {
            let width = spec.queue_words();
            let high = HeldVec::try_alloc(width, res, "window auxiliary")?;
            let low = HeldVec::try_alloc(width, res, "window auxiliary")?;
            let (mut high, high_hold) = high.into_parts();
            let (mut low, low_hold) = low.into_parts();
            high.extend([0.0; 2]);
            low.extend([0.0; 2]);
            Auxiliary::ScalarCapture {
                queues: [high, low],
                _holds: [high_hold, low_hold],
                owner_ids: [OwnerId::next(), OwnerId::next()],
            }
        } else {
            let (mut words, words_hold) =
                HeldVec::try_alloc(spec.auxiliary_width(), res, "window auxiliary")?.into_parts();
            words.resize(spec.auxiliary_width(), 0.0);
            Auxiliary::Fixed { words, _hold: words_hold, owner_id: OwnerId::next() }
        };
        let (mut composition, _composition_hold) =
            HeldVec::try_alloc(width, res, "window composition")?.into_parts();
        composition.resize(width, 0.0);
        let (positions, _positions_hold) = positions.into_parts();
        let rows = Rows {
            positions,
            _positions_hold,
            positions_owner_id: OwnerId::next(),
            values,
            slots: spec.slots,
        };
        Ok(Self {
            owner_id: OwnerId::next(),
            rows,
            math: Math { exact: ExactMath::for_window(spec), ..Math::default() },
            auxiliary,
            composition,
            _composition_hold,
            composition_owner_id: OwnerId::next(),
            width,
            extent: spec.extent,
            prior_close: [0.0; Rolling::CLOSE_WORDS],
        })
    }

    pub(super) fn allocated_bytes(&self) -> u128 {
        self.rows.positions.capacity() as u128 * size_of::<usize>() as u128
            + self.rows.values.allocated_bytes()
            + self.auxiliary.allocated_bytes()
            + self.composition.capacity() as u128 * size_of::<f64>() as u128
    }

    pub(super) fn stage_extent(
        &self, spec: WindowSpec, res: &mut MemoryReservation, resident: u128,
    ) -> Result<Option<WindowGrowth>> {
        if spec.extent <= self.extent { return Ok(None); }
        let resident_hold = if resident > 0 && self.rows._positions_hold.ledger_id() != res.ledger_id() {
            let budget = res
                .budget()
                .ok_or_else(|| volas_core::VolasError::allocator_failure(1, "window extent"))?;
            Some(budget.try_reserve(resident, "window extent")?)
        } else {
            None
        };
        let payload = spec.extent.checked_mul(spec.slots).ok_or_else(capacity_error)?;
        let mut growth = WindowGrowth {
            extent: spec.extent,
            positions: None,
            values: None,
            auxiliary: None,
            bytes: 0,
            _resident_hold: resident_hold,
        };
        if spec.extent > self.rows.positions.capacity() {
            let (mut next, hold) = crate::buf::alloc_deque::<usize>(spec.extent, res)?;
            next.extend(self.rows.positions.iter().copied());
            growth.bytes += next.capacity() as u128 * size_of::<usize>() as u128;
            growth.positions = Some((next, hold, OwnerId::next()));
        }
        match &self.rows.values {
            RowValues::Optional { values, .. } => {
                if payload > values.capacity() {
                    let (mut next, hold) = crate::buf::alloc_deque::<Option<f64>>(payload, res)?;
                    next.extend(values.iter().copied());
                    growth.bytes += next.capacity() as u128 * size_of::<Option<f64>>() as u128;
                    growth.values = Some(RowValues::Optional { values: next, _hold: hold, owner_id: OwnerId::next() });
                }
            }
            RowValues::Packed { len, .. } => {
                let next_payload = HeldVec::try_alloc(payload, res, "window entries")?;
                let validity_words = payload.div_ceil(64);
                let next_validity = HeldVec::try_alloc(validity_words, res, "window entries")?;
                let (mut next_payload, p_hold) = next_payload.into_parts();
                let (mut next_validity, v_hold) = next_validity.into_parts();
                let payload_bytes = next_payload.capacity() as u128 * size_of::<f64>() as u128;
                let validity_bytes = next_validity.capacity() as u128 * size_of::<u64>() as u128;
                growth.bytes += payload_bytes + validity_bytes;
                next_payload.resize(payload, 0.0);
                next_validity.resize(validity_words, 0);
                for i in 0..*len {
                    if let Some(value) = self.rows.values.get(i) {
                        next_payload[i] = value;
                        next_validity[i / 64] |= 1u64 << (i % 64);
                    }
                }
                growth.values = Some(RowValues::Packed {
                    payload: next_payload,
                    validity: next_validity,
                    head: 0,
                    len: *len,
                    _holds: [p_hold, v_hold],
                    owner_ids: [OwnerId::next(), OwnerId::next()],
                });
            }
        }
        match &self.auxiliary {
            Auxiliary::Fixed { words: current, .. } => {
                let words = spec.auxiliary_width();
                if words > current.len() {
                    std::alloc::Layout::array::<f64>(words).map_err(|_| capacity_error())?;
                    let (mut next, hold) = HeldVec::try_alloc(words, res, "window auxiliary")?.into_parts();
                    growth.bytes += next.capacity() as u128 * size_of::<f64>() as u128;
                    next.resize(words, 0.0);
                    if spec.kind.has_extrema_pair() {
                        let half = current.len() / 2;
                        let indexed = spec.kind.indexed_extrema();
                        extrema::unwrap_queue(&mut next[..words / 2], &current[..half], self.extent, indexed);
                        extrema::unwrap_queue(&mut next[words / 2..], &current[half..], self.extent, indexed);
                    } else if spec.kind.has_extrema_queue() {
                        extrema::unwrap_queue(&mut next, current, self.extent, false);
                    } else {
                        next[..current.len()].copy_from_slice(current);
                    }
                    growth.auxiliary = Some(Auxiliary::Fixed { words: next, _hold: hold, owner_id: OwnerId::next() });
                }
            }
            Auxiliary::ScalarCapture { queues: [high, low], .. } => {
                let queue_words = spec.queue_words();
                std::alloc::Layout::array::<f64>(queue_words).map_err(|_| capacity_error())?;
                let (mut next_high, h_hold) = HeldVec::try_alloc(queue_words, res, "window auxiliary")?.into_parts();
                let (mut next_low, l_hold) = HeldVec::try_alloc(queue_words, res, "window auxiliary")?.into_parts();
                growth.bytes += (next_high.capacity() + next_low.capacity()) as u128 * size_of::<f64>() as u128;
                extrema::unwrap_scalar_queue(&mut next_high, high, self.extent);
                extrema::unwrap_scalar_queue(&mut next_low, low, self.extent);
                growth.auxiliary = Some(Auxiliary::ScalarCapture {
                    queues: [next_high, next_low],
                    _holds: [h_hold, l_hold],
                    owner_ids: [OwnerId::next(), OwnerId::next()],
                });
            }
        }
        Ok(Some(growth))
    }

    pub(super) fn install_extent(&mut self, growth: Option<WindowGrowth>) {
        let Some(growth) = growth else { return; };
        let WindowGrowth { extent, positions, values, auxiliary, bytes: _, _resident_hold } = growth;
        let mut replaced = false;
        if let Some((positions, hold, owner_id)) = positions {
            // Drop old positions storage strictly before refunding its old MemoryHold (AR7 §5.2).
            self.rows.positions = positions;
            self.rows._positions_hold = hold;
            self.rows.positions_owner_id = owner_id;
            replaced = true;
        }
        if let Some(values) = values { self.rows.values = values; replaced = true; }
        if let Some(auxiliary) = auxiliary { self.auxiliary = auxiliary; replaced = true; }
        if replaced { self.owner_id = OwnerId::next(); }
        self.extent = extent;
        drop(_resident_hold);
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
        res: &mut MemoryReservation,
    ) -> Result<(IndicatorCursor, Option<f64>)> {
        cursor.candidate(absolute, false)?;
        let clock = options.window_clock;
        let (values, close) = Rolling::ultimate_input(absolute, input, clock, options.nan_policy, &self.prior_close)?;
        let next = cursor.candidate(absolute, values[0].is_some())?;
        let result = self.advance(spec, None, cursor, absolute, &values, clock, clock, res)?;
        self.prior_close = close;
        Ok((next, result))
    }

    pub(super) fn is_full_flat_pair(&self, spec: WindowSpec, row: usize, [high, low]: [f64; 2], clock: Clock) -> bool {
        self.math.len == spec.period && self.math.flat == self.math.len
            && self.math.gaps + self.math.nans + self.math.positive + self.math.negative == 0
            && self.rows.values.get(2 * self.math.len - 2) == Some(high)
            && self.rows.values.get(2 * self.math.len - 1) == Some(low)
            && decode_unsigned(row as f64) == Some(row)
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
        res: &mut MemoryReservation,
    ) -> Result<Option<WindowUpdate>> {
        let clock = spec.clock(clock);
        if clock == Clock::Observations && values.iter().any(Option::is_none) { return Ok(None); }
        if decode_unsigned(absolute as f64) != Some(absolute) { return Err(invalid_state()); }
        let newest = Sample::new(absolute, values);
        let (math, expired) = spec.advance(self.math, cursor, newest, clock, recursive_clock, |i| self.rows.sample(i), true, budget)
            .map_err(|_| res.spill_refusal_error("window recovery"))?;
        Ok(Some(WindowUpdate { math, expired, newest }))
    }

    pub(super) fn project_update(
        &self, spec: WindowSpec, update: &WindowUpdate, clock: Clock, history_start: usize,
        budget: &volas_numeric::SpillBudget, res: &mut MemoryReservation,
    ) -> Result<Option<super::pipeline::Projection>> {
        let WindowUpdate { math, expired, newest } = *update;
        spec.projection(math, newest, spec.clock(clock), history_start, self.auxiliary.fixed(), budget, res, |i| {
            if i == math.len - 1 { newest } else { self.rows.sample(expired + i) }
        })
    }

    pub(super) fn project_pending(
        &self, spec: WindowSpec, update: &WindowUpdate, clock: Clock, history_start: usize,
        budget: &volas_numeric::SpillBudget, res: &mut MemoryReservation,
    ) -> Result<Option<super::pipeline::Projection>> {
        if !spec.kind.has_extrema_pair() {
            return self.project_update(spec, update, clock, history_start, budget, res);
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
        res: &mut MemoryReservation,
    ) -> Result<Option<f64>> {
        let resident = self.allocated_bytes();
        let inline_spill = volas_numeric::SpillBudget::new(0);
        let mut spill = None;
        let update = match self.preview(spec, cursor, absolute, values, clock, recursive_clock, &inline_spill, res) {
            Ok(Some(update)) => update,
            Ok(None) => return Ok(None),
            Err(volas_core::VolasError::Memory(_)) if inline_spill.report().refusal_count > 0 => {
                let admitted = spill.insert(crate::buf::dynamic_spill(res, "window recovery")?);
                let Some(update) = self.preview(spec, cursor, absolute, values, clock, recursive_clock, admitted, res)? else {
                    return Ok(None);
                };
                update
            }
            Err(err) => return Err(err),
        };
        let mut growth = self.stage_extent(spec.for_prefix(absolute + 1 - cursor.history_start), res, resident)?;
        let storage = spec.for_prefix(growth.as_ref().map_or(self.extent, |growth| growth.extent));
        let resident = resident + growth.as_ref().map_or(0, WindowGrowth::allocated_bytes);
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
                |i| self.rows.sample(i), self.auxiliary.fixed(), next, res, resident)?;
            self.auxiliary.fixed_mut().copy_from_slice(next);
            value
        } else if spec.kind.bar_window() {
            let run = |budget: &volas_numeric::SpillBudget, res: &mut MemoryReservation| {
                spec.project_bars(update.math, update.newest, clock, budget, res, |i| {
                    if i == update.math.len - 1 { update.newest } else { self.rows.sample(update.expired + i) }
                })
            };
            match run(spill.as_ref().unwrap_or(&inline_spill), res) {
                Err(volas_core::VolasError::Memory(_))
                    if spill.is_none() && inline_spill.report().refusal_count > 0 =>
                {
                    let admitted = spill.insert(crate::buf::dynamic_spill(res, "window recovery")?);
                    run(admitted, res)?
                }
                other => other?,
            }
        } else {
            let mut staged_powers = [0.0; checkpoint::POWER_WORDS_CAP];
            let use_staged = growth.as_ref().is_none_or(|g| g.auxiliary.is_none())
                && matches!(spec.kind, WindowKind::Reduction(Reduction::Skew | Reduction::Kurt));
            let auxiliary: &mut [f64] = if use_staged {
                let dst = &mut staged_powers[..self.auxiliary.fixed().len()];
                dst.copy_from_slice(self.auxiliary.fixed());
                dst
            } else {
                growth.as_mut().and_then(|growth| growth.auxiliary.as_mut().map(Auxiliary::fixed_mut))
                    .unwrap_or_else(|| self.auxiliary.fixed_mut())
                    .as_mut_slice()
            };
            storage.advance_auxiliary(auxiliary, self.math, update.expired, update.newest, |i| self.rows.sample(i))?;
            let run = |budget: &volas_numeric::SpillBudget, res: &mut MemoryReservation| {
                storage.projection(update.math, update.newest, spec.clock(clock), cursor.history_start, auxiliary, budget, res, |i| {
                    if i == update.math.len - 1 { update.newest } else { self.rows.sample(update.expired + i) }
                })
            };
            let out = match run(spill.as_ref().unwrap_or(&inline_spill), res) {
                Err(volas_core::VolasError::Memory(_))
                    if spill.is_none() && inline_spill.report().refusal_count > 0 =>
                {
                    let admitted = spill.insert(crate::buf::dynamic_spill(res, "window recovery")?);
                    run(admitted, res)?
                }
                other => other?,
            }
            .map(|output| output.value);
            if use_staged {
                let len = self.auxiliary.fixed().len();
                self.auxiliary.fixed_mut().copy_from_slice(&staged_powers[..len]);
            }
            out
        };
        self.install_extent(growth);
        self.commit(update);
        Ok(value)
    }
}

#[cfg(test)]
mod candidate_storage_tests {
    use super::*;

    #[test]
    fn window_update_uses_space_for_only_one_exact_payload() {
        let largest = [
            size_of::<[Numerator; 4]>(),
            size_of::<Kama>(),
            size_of::<FixedVariance>(),
            size_of::<FixedPairMoments>(),
        ].into_iter().max().unwrap();
        let payload = size_of::<ExactMath>();
        assert!(payload >= largest);
        assert!(payload - largest <= align_of::<ExactMath>());
        assert_eq!(payload % align_of::<ExactMath>(), 0);
    }
}
