//! The monotone deque stored with a rolling minimum or maximum checkpoint.

use volas_numeric::state_words::decode_unsigned;

use super::{Clock, Math, Reduction, Result, Sample, WindowKind, WindowSpec, Words};

impl WindowKind {
    pub(super) fn has_extrema_pair(self) -> bool {
        matches!(self, Self::Extrema | Self::PartialExtrema | Self::ScalarExtrema)
    }

    pub(super) fn has_extrema_queue(self) -> bool {
        self.has_extrema_pair() || self.extreme_minimum().is_some()
    }

    pub(super) fn indexed_extrema(self) -> bool {
        matches!(self, Self::ScalarExtrema)
    }

    pub(super) fn extreme_minimum(self) -> Option<bool> {
        match self {
            Self::Reduction(Reduction::Min) => Some(true),
            Self::Reduction(Reduction::Max) => Some(false),
            Self::ExtremeIndex(maximum) => Some(!maximum),
            _ => None,
        }
    }
}

pub(super) enum QueueWords<'a> {
    Slice(&'a mut [f64]),
    Growing(&'a mut Vec<f64>),
}

impl QueueWords<'_> {
    pub(super) fn read(&self, word: usize) -> f64 {
        match self {
            Self::Slice(words) => words[word],
            Self::Growing(words) => words[word],
        }
    }

    fn write(&mut self, word: usize, value: f64) -> Result<()> {
        match self {
            Self::Slice(words) => {
                words[word] = value;
                Ok(())
            }
            Self::Growing(words) => {
                // The queue can reach one new physical slot at a time.
                if word == words.len() {
                    debug_assert!(word < words.capacity());
                    words.push(value);
                } else {
                    words[word] = value;
                }
                Ok(())
            }
        }
    }

    fn write_slot(&mut self, width: usize, at: usize, row: f64, value: f64) -> Result<()> {
        self.write(at, row)?;
        if width == 2 { self.write(at + 1, value)?; }
        Ok(())
    }

    pub(super) fn advance(&mut self, period: usize, minimum: bool, first: usize, row: usize, value: Option<f64>) -> Result<()> {
        self.advance_entries(2, period, minimum, first, row, value, |queue, at| queue.read(at + 1))
    }

    pub(super) fn advance_indexed(&mut self, period: usize, minimum: bool, first: usize, row: usize,
        value: Option<f64>, read: impl Fn(&Self, usize) -> f64,
    ) -> Result<()> {
        self.advance_entries(1, period, minimum, first, row, value, |queue, at| read(queue, queue.read(at) as usize))
    }

    pub(super) fn replace_single_index(&mut self, row: usize) {
        debug_assert_eq!(self.read(1), 1.0);
        self.write(2 + self.read(0) as usize, row as f64).expect("owned scalar queue");
    }

    #[allow(clippy::too_many_arguments)]
    fn advance_entries(&mut self, width: usize, period: usize, minimum: bool, first: usize,
        row: usize, value: Option<f64>, read: impl Fn(&Self, usize) -> f64,
    ) -> Result<()> {
        let mut head = decode_unsigned(self.read(0))
            .filter(|&head| head < period.max(1))
            .ok_or_else(super::super::invalid_state)?;
        let mut len = decode_unsigned(self.read(1))
            .filter(|&len| len <= period)
            .ok_or_else(super::super::invalid_state)?;
        while len != 0 {
            let at = index(width, period, head, 0);
            let pos = decode_unsigned(self.read(at)).ok_or_else(super::super::invalid_state)?;
            if pos >= first { break; }
            self.write_slot(width, at, 0.0, 0.0)?;
            head = (head + 1) % period;
            len -= 1;
        }
        if let Some(value) = value.filter(|x| !x.is_nan()) {
            while len != 0 {
                let at = index(width, period, head, len - 1);
                if !better(value, read(self, at), minimum) { break; }
                self.write_slot(width, at, 0.0, 0.0)?;
                len -= 1;
            }
            if len >= period { return Err(super::super::invalid_state()); }
            self.write_slot(width, index(width, period, head, len), row as f64, value)?;
            len += 1;
        }
        self.write(0, head as f64)?;
        self.write(1, len as f64)
    }
}

pub(super) fn words(period: usize, indexed: bool) -> usize {
    period.saturating_mul(entry_width(indexed)).saturating_add(2)
}

/// Linearize a circular extrema queue stored with modulus `old_extent` into
/// `dst` (already zeroed for a larger modulus) starting at `head = 0`.
pub(super) fn unwrap_queue(dst: &mut [f64], src: &[f64], old_extent: usize, indexed: bool) {
    let width = entry_width(indexed);
    let head = decode_unsigned(src[0]).unwrap_or(0);
    let len = decode_unsigned(src[1]).unwrap_or(0);
    dst[0] = 0.0;
    dst[1] = len as f64;
    if old_extent == 0 {
        return;
    }
    for offset in 0..len {
        let src_at = 2 + width * ((head + offset) % old_extent);
        let dst_at = 2 + width * offset;
        dst[dst_at..dst_at + width].copy_from_slice(&src[src_at..src_at + width]);
    }
}

/// Linearize an indexed scalar capture queue into an empty `Vec` starting at `head = 0`.
pub(super) fn unwrap_scalar_queue(dst: &mut Vec<f64>, src: &[f64], old_extent: usize) {
    let head = decode_unsigned(src[0]).unwrap_or(0);
    let len = decode_unsigned(src[1]).unwrap_or(0);
    dst.extend([0.0, len as f64]);
    for offset in 0..len {
        dst.push(src[2 + (head + offset) % old_extent]);
    }
}

fn entry_width(indexed: bool) -> usize { if indexed { 1 } else { 2 } }

fn index(width: usize, period: usize, head: usize, offset: usize) -> usize {
    2 + width * ((head + offset) % period)
}

fn better(incoming: f64, previous: f64, minimum: bool) -> bool {
    if minimum { incoming <= previous } else { incoming >= previous }
}

pub(super) fn project(
    spec: WindowSpec, math: Math, newest: Sample, clock: Clock,
    first: impl FnOnce() -> usize, word: impl Fn(usize) -> f64,
) -> Option<f64> {
    if !spec.full_window(math, newest, clock, first) { return None; }
    if math.nans != 0 { return Some(f64::NAN); }
    let field = if matches!(spec.kind, WindowKind::ExtremeIndex(_)) { 2 } else { 3 };
    debug_assert!(word(1) > 0.0);
    debug_assert!(decode_unsigned(word(0)).is_some_and(|head| head < spec.period.max(1)));
    let value = word(field + 2 * word(0) as usize);
    Some(if field == 2 { value } else { crate::raw::kernels::canonical_zero(value) })
}

pub(super) fn inspect(
    words: Words<'_>, period: usize, minimum: bool, count: usize, slot: usize,
    get: impl Fn(usize) -> Sample,
) -> bool {
    let Some(head) = decode_unsigned(words.get(0)).filter(|&head| head < period.max(1)) else { return false; };
    let Some(mut len) = decode_unsigned(words.get(1)).filter(|&len| len <= count) else { return false; };
    for offset in len..period {
        if !words.sub(index(2, period, head, offset), 2).is_zero() { return false; }
    }
    let mut best = None;
    for i in (0..count).rev() {
        let sample = get(i);
        let Some(value) = sample.values[slot].filter(|x| !x.is_nan()) else { continue; };
        if best.is_some_and(|old| better(old, value, minimum)) { continue; }
        let Some(last) = len.checked_sub(1) else { return false; };
        let at = index(2, period, head, last);
        if decode_unsigned(words.get(at)) != Some(sample.row) || words.get(at + 1).to_bits() != value.to_bits() {
            return false;
        }
        len = last;
        best = Some(value);
    }
    len == 0
}

/// Read a price range from its two checkpoint queues.
pub(super) fn project_pair(
    spec: WindowSpec, math: Math, newest: Sample, clock: Clock, history_start: usize,
    first: usize, project: impl FnOnce() -> (f64, f64),
) -> Option<super::super::pipeline::Projection> {
    use super::super::pipeline::Projection;
    let partial = matches!(spec.kind, WindowKind::PartialExtrema);
    let required = if partial {
        (newest.row - history_start + 1).min(spec.period)
    } else {
        spec.period
    };
    if newest.values[..spec.slots].iter().any(Option::is_none) || math.gaps != 0
        || (!partial && math.len != spec.period)
        || (clock == Clock::Positions && (math.len != required || newest.row - first != required - 1))
    {
        return None;
    }
    if math.nans != 0 {
        return Some(Projection::extremes(f64::NAN, f64::NAN));
    }
    let (high, low) = project();
    let zero = crate::raw::kernels::canonical_zero;
    Some(Projection::extremes(zero(high), zero(low)))
}

pub(super) fn front(word: impl Fn(usize) -> f64) -> f64 {
    debug_assert!(word(1) > 0.0);
    debug_assert!(decode_unsigned(word(0)).is_some());
    word(3 + 2 * word(0) as usize)
}

pub(super) fn indexed_front(word: impl Fn(usize) -> f64) -> usize {
    debug_assert!(word(1) > 0.0);
    debug_assert!(decode_unsigned(word(0)).is_some());
    word(2 + word(0) as usize) as usize
}

pub(super) fn preview_front(words: &[f64], period: usize, first: usize, incoming: f64, minimum: bool,
    indexed_value: Option<impl Fn(usize) -> f64>,
) -> f64 {
    let width = entry_width(indexed_value.is_some());
    let Some(head) = decode_unsigned(words[0]).filter(|&head| head < period.max(1)) else {
        return incoming;
    };
    let Some(len) = decode_unsigned(words[1]).filter(|&len| len <= period) else {
        return incoming;
    };
    for offset in 0..len {
        let at = index(width, period, head, offset);
        let Some(position) = decode_unsigned(words[at]) else { return incoming; };
        if position >= first {
            let old = indexed_value.as_ref().map_or_else(|| words[at + 1], |value| value(position));
            return if better(incoming, old, minimum) { incoming } else { old };
        }
    }
    incoming
}
