//! The monotone deque stored with a rolling minimum or maximum checkpoint.

use volas_core::dataframe::RingStep;

use super::{Clock, Math, Reduction, Result, Sample, WindowKind, WindowSpec, Words, read_position};

impl WindowKind {
    pub(super) fn has_extrema_pair(self) -> bool {
        matches!(self, Self::Extrema | Self::PartialExtrema)
    }

    pub(super) fn has_extrema_queue(self) -> bool {
        self.has_extrema_pair() || self.extreme_minimum().is_some()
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

pub(super) enum QueueWords<'a, 'ring> {
    Slice(&'a mut [f64]),
    Ring { ring: &'a mut RingStep<'ring>, node: usize, offset: usize },
}

impl QueueWords<'_, '_> {
    pub(super) fn read(&self, word: usize) -> f64 {
        match self {
            Self::Slice(words) => words[word],
            Self::Ring { ring, node, offset } => ring.kernel_word(*node, *offset + word)
                .expect("validated extrema kernel layout and staged row"),
        }
    }

    fn write(&mut self, word: usize, value: f64) -> Result<()> {
        match self {
            Self::Slice(words) => {
                words[word] = value;
                Ok(())
            }
            Self::Ring { ring, node, offset } => ring.set_kernel_word(*node, *offset + word, value),
        }
    }

    fn write_slot(&mut self, at: usize, row: f64, value: f64) -> Result<()> {
        self.write(at, row)?;
        self.write(at + 1, value)
    }

    pub(super) fn advance(&mut self, period: usize, minimum: bool, first: usize, row: usize, value: Option<f64>) -> Result<()> {
        let mut head = self.read(0) as usize;
        let mut len = self.read(1) as usize;
        while len != 0 && (self.read(index(period, head, 0)) as usize) < first {
            self.write_slot(index(period, head, 0), 0.0, 0.0)?;
            head = (head + 1) % period;
            len -= 1;
        }
        if let Some(value) = value.filter(|x| !x.is_nan()) {
            while len != 0 {
                let at = index(period, head, len - 1);
                if !better(value, self.read(at + 1), minimum) { break; }
                self.write_slot(at, 0.0, 0.0)?;
                len -= 1;
            }
            self.write_slot(index(period, head, len), row as f64, value)?;
            len += 1;
        }
        self.write(0, head as f64)?;
        self.write(1, len as f64)
    }
}

pub(super) fn words(period: usize) -> usize {
    period.saturating_mul(2).saturating_add(2)
}

fn index(period: usize, head: usize, offset: usize) -> usize {
    2 + 2 * ((head + offset) % period)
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
    Some(word(field + 2 * word(0) as usize))
}

pub(super) fn inspect(
    words: Words<'_>, period: usize, minimum: bool, count: usize, slot: usize, get: impl Fn(usize) -> Sample,
) -> bool {
    let Some(head) = read_position(words.get(0)).filter(|&head| head < period) else { return false; };
    let Some(mut len) = read_position(words.get(1)).filter(|&len| len <= count) else { return false; };
    for offset in len..period {
        if !words.sub(index(period, head, offset), 2).is_zero() { return false; }
    }
    let mut best = None;
    for i in (0..count).rev() {
        let sample = get(i);
        let Some(value) = sample.values[slot].filter(|x| !x.is_nan()) else { continue; };
        if best.is_some_and(|old| better(old, value, minimum)) { continue; }
        let Some(last) = len.checked_sub(1) else { return false; };
        let at = index(period, head, last);
        if read_position(words.get(at)) != Some(sample.row) || words.get(at + 1).to_bits() != value.to_bits() {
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
    if newest.values[..2].iter().any(Option::is_none) || math.gaps != 0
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
    word(3 + 2 * word(0) as usize)
}

pub(super) fn preview_front(words: &[f64], period: usize, first: usize, incoming: f64, minimum: bool) -> f64 {
    let head = words[0] as usize;
    let len = words[1] as usize;
    for offset in 0..len {
        let at = index(period, head, offset);
        if words[at] as usize >= first {
            let old = words[at + 1];
            return if better(incoming, old, minimum) { incoming } else { old };
        }
    }
    incoming
}
