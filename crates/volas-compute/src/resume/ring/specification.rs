//! Window kinds, extents, and storage layout.
#![allow(dead_code)]

use super::{
    AdmittedWorkspace, Clock, COUNTS, FixedVariance, FiniteComposition, IndicatorCursor,
    ExactMath, Kama, Math, Numerator, FixedPairMoments, FixedPowerSums, Reduction, Result, Rolling, SUMMARY, Sample, Wide, WindowKind,
    WindowSpec, Words, capacity_error, extrema, row_bytes, write_payload,
};

use super::checkpoint::{VARIANCE_WORDS, PAIR_MOMENT_WORDS, read_powers, write_powers,
    write_variance, write_pair_moments};

impl WindowSpec {
    pub(in crate::resume) fn new(period: usize, slots: usize, kind: WindowKind) -> Self {
        let exact_width = if matches!(kind, WindowKind::LinearRegression(_)) { 2 * Numerator::WORDS } else { 0 };
        Self { period, slots, kind, exact_width, extent: period }
    }

    pub(in crate::resume) fn for_prefix(self, rows: usize) -> Self {
        Self { extent: self.period.min(rows), ..self }
    }

    pub(in crate::resume) fn bank_average(mut self) -> Self {
        if let WindowKind::Average(kind) = self.kind {
            if self.period > 1 { self.exact_width = kind.numerators() * Numerator::WORDS; }
        }
        self
    }

    pub(super) fn signal_terms(self) -> bool {
        self.slots == 6 && matches!(self.kind, WindowKind::Average(_) | WindowKind::Kama)
    }

    pub(super) fn add_exact(self, sum: &mut Numerator, sample: Sample, sign: f64, weight: usize) {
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

    pub(super) fn signal(sample: Sample) -> Option<[Wide; 2]> {
        let [Some(head), Some(head_lo), Some(head_hi), Some(tail), Some(tail_lo), Some(tail_hi), ..] = sample.values else { return None; };
        let head = Wide::from_state_words([head, head_lo, head_hi])?;
        let tail = Wide::from_state_words([tail, tail_lo, tail_hi])?;
        let bounded = |term: Wide| term.exponent().is_none_or(|power| power <= 1040);
        (tail.is_finite() && (head.is_finite() || tail.is_zero()) && bounded(head) && bounded(tail)).then_some([head, tail])
    }

    pub(in crate::resume) fn clock(self, clock: Clock) -> Clock {
        if matches!(self.kind, WindowKind::Kama) { Clock::Observations } else { clock }
    }

    pub(super) fn summary_words(self) -> usize {
        COUNTS + 3 * self.sum_indices().len()
    }

    pub(super) fn auxiliary_offset(self) -> usize {
        let extra = match self.kind {
            WindowKind::Kama => Kama::WORDS,
            kind if kind.has_dispersion_moments() => VARIANCE_WORDS,
            _ => self.exact_width,
        };
        self.summary_words() + extra
    }

    pub(super) fn auxiliary_width(self) -> usize {
        match self.kind {
            kind if kind.has_extrema_pair() => self.queue_words().saturating_mul(2),
            kind if kind.extreme_minimum().is_some() => self.queue_words(),
            WindowKind::Reduction(Reduction::Skew) => FixedPowerSums::encoded_len(false).div_ceil(4),
            WindowKind::Reduction(Reduction::Kurt) => FixedPowerSums::encoded_len(true).div_ceil(4),
            WindowKind::Rolling(rolling) => rolling.words(),
            _ => 0,
        }
    }

    pub(super) fn queue_words(self) -> usize { extrema::words(self.extent, self.kind.indexed_extrema()) }

    pub(in crate::resume) fn finish_scalar(
        self, cursor: IndicatorCursor, absolute: usize, value: Option<f64>,
        clock: Clock, (current, next): (Words<'_>, &mut [f64]), workspace: &AdmittedWorkspace,
    ) -> Result<Option<super::super::pipeline::Projection>> {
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
        write_payload(spec.extent, spec.slots, retained, math.len, &mut next[SUMMARY..]);
        if !push { return Ok(None); }
        Ok(spec.project_scalar_tail(math, newest, clock, cursor.history_start, retained))
    }

    pub(super) fn math_width(self, composition: Option<&FiniteComposition>) -> usize {
        let stored = if self.kind.indexed_extrema() { 0 } else { self.auxiliary_width() };
        self.auxiliary_offset().saturating_add(stored)
            .saturating_add(composition.map_or(0, FiniteComposition::state_words))
    }

    pub(super) fn advance_auxiliary(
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
            let mut powers = if expired == old.len { FixedPowerSums::new(kurtosis) } else {
                let at = |i| auxiliary[i];
                read_powers(Words { at: &at, start: 0, len: auxiliary.len() }, kurtosis)
                    .expect("validated running powers")
            };
            if expired != old.len {
                for i in 0..expired {
                    if let Some(value) = get(i).values[0].filter(|x| x.is_finite()) {
                        powers.update(value, false);
                    }
                }
            }
            if let Some(value) = newest.values[0].filter(|x| x.is_finite()) {
                powers.update(value, true);
            }
            write_powers(&powers, auxiliary, kurtosis);
        }
        Ok(())
    }

    pub(super) fn advance_scalar_queues(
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

    pub(in crate::resume) fn word_len(self, composition: Option<&FiniteComposition>) -> Result<usize> {
        Self::payload_words(self.extent, self.slots)?
            .checked_add(self.math_width(composition))
            .and_then(|width| width.checked_add(self.close_words()))
            .ok_or_else(capacity_error)
    }

    pub(super) fn close_words(self) -> usize {
        if matches!(self.kind, WindowKind::Rolling(Rolling::UltimateOscillator(_))) {
            Rolling::CLOSE_WORDS
        } else {
            0
        }
    }

    pub(in crate::resume) fn live_bytes(self, composition: Option<&FiniteComposition>) -> u128 {
        self.extent as u128 * row_bytes(self.slots)
            + self.auxiliary_width() as u128 * size_of::<f64>() as u128
            + composition.map_or(0, |kernel| kernel.state_words() as u128 * size_of::<f64>() as u128)
    }

    pub(super) fn payload_words(extent: usize, slots: usize) -> Result<usize> {
        extent.checked_add(extent.div_ceil(32))
            .and_then(|span| span.checked_mul(slots))
            .and_then(|tails| tails.checked_add(extent))
            .ok_or_else(capacity_error)
    }

    pub(super) fn payload_start(extent: usize, slot: usize) -> usize {
        extent + slot * (extent + extent.div_ceil(32))
    }

    pub(super) fn payload(self, math_width: usize, slot: usize) -> usize {
        math_width + Self::payload_start(self.extent, slot)
    }

}


impl ExactMath {
    pub(super) fn borrowed_words(kind: WindowKind) -> usize {
        if kind.has_univariate_reduction() {
            VARIANCE_WORDS
        } else if kind.has_pair_reduction() {
            PAIR_MOMENT_WORDS
        } else {
            0
        }
    }

    pub(super) fn write_borrowed(&self, suffix: &mut [f64]) {
        if suffix.is_empty() { return; }
        match self {
            Self::Dispersion(moments) => write_variance(moments, suffix),
            Self::Pair(moments) => write_pair_moments(moments, suffix),
            _ => unreachable!("admitted moment suffix"),
        }
    }


    pub(super) fn for_window(spec: WindowSpec) -> Self {
        if spec.exact_width != 0 {
            Self::Numerators([Numerator::default(); 4])
        } else if matches!(spec.kind, WindowKind::Kama) {
            Self::Kama(Kama::default())
        } else if spec.kind.has_dispersion_moments() || spec.kind.has_univariate_reduction() {
            Self::Dispersion(FixedVariance::new())
        } else if spec.kind.has_pair_reduction() {
            Self::Pair(FixedPairMoments::new())
        } else {
            Self::None
        }
    }

    pub(super) fn account(&mut self, sample: Sample, entering: bool) {
        match self {
            Self::Dispersion(moments) => moments.update(sample.values[0].expect("finite price"), entering),
            Self::Pair(moments) => {
                moments.update([sample.values[0].expect("finite pair"), sample.values[1].expect("finite pair")], entering);
            }
            _ => {}
        }
    }
}
