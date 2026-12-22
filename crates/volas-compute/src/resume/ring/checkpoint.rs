//! Encoding, validation, and restoration of finite window checkpoints.

use volas_numeric::state_words::decode_unsigned;
use super::{COUNTS, SUMMARY, SUMS, JointCellFact, Csum, FixedVariance, ExactMath, FiniteComposition, IndicatorCursor, Kama,
    Math, Numerator, FixedPowerSums, Reduction, Rolling, Sample, Window, WindowKind, WindowSpec, Words, extrema,
    read_integer, read_u32, write_integer};

// Each link word holds four bytes of the Numeric payload exactly.
pub(super) const VARIANCE_WORDS: usize = FixedVariance::ENCODED_LEN.div_ceil(4);
const POWER_PAYLOAD_CAPACITY: usize = 4096;
pub(super) const POWER_WORDS_CAP: usize = POWER_PAYLOAD_CAPACITY.div_ceil(4);

fn write_payload_bytes(bytes: &[u8], words: &mut [f64]) {
    debug_assert_eq!(words.len(), bytes.len().div_ceil(4));
    for (word, chunk) in words.iter_mut().zip(bytes.chunks(4)) {
        let mut part = [0; 4];
        part[..chunk.len()].copy_from_slice(chunk);
        *word = f64::from(u32::from_le_bytes(part));
    }
}

fn read_payload_bytes(words: Words<'_>, bytes: &mut [u8]) -> Option<()> {
    if words.len != bytes.len().div_ceil(4) { return None; }
    for (i, chunk) in bytes.chunks_mut(4).enumerate() {
        let part = read_u32(words.get(i))?.to_le_bytes();
        if part[chunk.len()..].iter().any(|&byte| byte != 0) { return None; }
        chunk.copy_from_slice(&part[..chunk.len()]);
    }
    Some(())
}

pub(super) fn write_variance(moments: &FixedVariance, words: &mut [f64]) {
    let mut bytes = [0; FixedVariance::ENCODED_LEN];
    assert!(moments.encode(&mut bytes));
    write_payload_bytes(&bytes, words);
}

fn read_variance(words: Words<'_>) -> Option<FixedVariance> {
    let mut bytes = [0; FixedVariance::ENCODED_LEN];
    read_payload_bytes(words, &mut bytes)?;
    FixedVariance::decode(&bytes)
}

pub(super) fn read_powers(words: Words<'_>, kurtosis: bool) -> Option<FixedPowerSums> {
    let mut storage = [0; POWER_PAYLOAD_CAPACITY];
    let bytes = storage.get_mut(..FixedPowerSums::encoded_len(kurtosis))?;
    read_payload_bytes(words, bytes)?;
    FixedPowerSums::decode(bytes, kurtosis)
}

pub(super) fn write_powers(powers: &FixedPowerSums, words: &mut [f64], kurtosis: bool) {
    let mut storage = [0; POWER_PAYLOAD_CAPACITY];
    let bytes = &mut storage[..FixedPowerSums::encoded_len(kurtosis)];
    assert!(powers.encode(bytes));
    write_payload_bytes(bytes, words);
}

impl Math {
    pub(super) fn write(self, spec: WindowSpec, words: &mut [f64]) {
        for (count, target) in [self.len, self.seen, self.gaps, self.nans, self.positive, self.negative, self.flat]
            .into_iter().zip(words[..COUNTS].chunks_exact_mut(2))
        {
            write_integer(count, target);
        }
        let summary = spec.summary_words();
        for (&index, target) in spec.sum_indices().iter().zip(words[COUNTS..summary].chunks_exact_mut(3)) {
            let sum = self.sums[index];
            let sum = sum.canonical();
            if sum.is_exact() {
                let (hi, lo) = sum.words();
                target.copy_from_slice(&[hi, lo, 1.0]);
            } else {
                target.copy_from_slice(&[f64::NAN, 0.0, 0.0]);
            }
        }
        if let ExactMath::Numerators(exact) = self.exact {
            for (sum, words) in exact.into_iter().zip(words[summary..summary + spec.exact_width].chunks_exact_mut(Numerator::WORDS)) {
                sum.write(words);
            }
        }
        if matches!(spec.kind, WindowKind::Kama) {
            self.kama().write(&mut words[SUMMARY..SUMMARY + Kama::WORDS]);
        }
        if spec.kind.has_dispersion_moments() {
            write_variance(self.dispersion(), &mut words[SUMMARY..SUMMARY + VARIANCE_WORDS]);
        }
    }

    pub(super) fn read(spec: WindowSpec, words: Words<'_>) -> Option<Self> {
        let [len, seen, gaps, nans, positive, negative, flat] = Self::read_counts(words)?;
        let mut sums = [Csum::default(); SUMS];
        for (i, &index) in spec.sum_indices().iter().enumerate() {
            sums[index] = Self::read_narrow(words.array::<3>(COUNTS + 3 * i))?;
        }
        let mut exact = ExactMath::for_window(spec);
        match &mut exact {
            ExactMath::Numerators(numerators) => {
                for (i, sum) in numerators.iter_mut().take(spec.exact_width / Numerator::WORDS).enumerate() {
                    *sum = Numerator::read(words.sub(spec.summary_words() + i * Numerator::WORDS, Numerator::WORDS))?;
                }
            }
            ExactMath::Kama(kama) => *kama = Kama::read(words.sub(SUMMARY, Kama::WORDS))?,
            ExactMath::Dispersion(dispersion) if spec.kind.has_dispersion_moments() => {
                *dispersion = read_variance(words.sub(SUMMARY, VARIANCE_WORDS))?;
            }
            _ => {}
        }
        Some(Self { len, seen, gaps, nans, positive, negative, flat, sums, exact })
    }

    pub(super) fn read_counts(words: Words<'_>) -> Option<[usize; 7]> {
        if words.len < COUNTS { return None; }
        let mut counts = [0; 7];
        for (i, count) in counts.iter_mut().enumerate() {
            *count = read_integer(&words.array::<2>(2 * i))?;
        }
        let [len, seen, gaps, nans, positive, negative, flat] = counts;
        (len <= seen && gaps.checked_add(nans)? <= len && positive <= len && negative <= len && flat <= len)
            .then_some(counts)
    }

    pub(super) fn read_narrow([hi, lo, exact]: [f64; 3]) -> Option<Csum> {
        let exact = match read_u32(exact)? {
            0 if hi.to_bits() == f64::NAN.to_bits() && lo.to_bits() == 0 => false,
            1 if hi.is_finite() && lo.is_finite() => true,
            _ => return None,
        };
        Some(Csum::from_parts(hi, lo, exact))
    }
}

impl WindowSpec {
    pub(super) fn sum_indices(self) -> &'static [usize] {
        if matches!(self.kind, WindowKind::LinearRegression(_)) {
            &[]
        } else {
            &[0, 1, 2, 3, 4, 5, 6, 7]
        }
    }

    pub(in crate::resume) fn inspect(self, words: Words<'_>, cursor: IndicatorCursor, composition: Option<&FiniteComposition>, clock: super::Clock) -> bool {
        let Some(math) = Math::read(self, words) else { return false; };
        let Some(physical) = cursor.next_row.checked_sub(cursor.history_start) else { return false; };
        if math.len > self.extent || math.seen > physical || (math.len == 0 && math.seen != 0) { return false; }
        let width = self.math_width(composition);
        let positions = words.sub(width, self.extent);
        let mut last = None;
        for i in 0..math.len {
            let Some(row) = decode_unsigned(positions.get(i)) else { return false; };
            if !cursor.range().contains(&row) || last.is_some_and(|prior| prior >= row) { return false; }
            last = Some(row);
        }
        if !positions.sub(math.len, self.extent - math.len).is_zero() { return false; }
        for slot in 0..self.slots {
            let base = self.payload(width, slot);
            let validity = words.sub(base + self.extent, self.extent.div_ceil(32));
            for i in 0..validity.len {
                let Some(bits) = read_u32(validity.get(i)) else { return false; };
                let used = math.len.saturating_sub(i * 32).min(32);
                if used < 32 && bits >> used != 0 { return false; }
            }
            for i in 0..self.extent {
                let bits = validity.get(i / 32) as u32;
                if bits & (1 << (i % 32)) == 0 && words.get(base + i).to_bits() != 0 { return false; }
            }
        }
        let mut classes = [0; 4];
        let mut exact = [Numerator::default(); 4];
        let mut dispersion = FixedVariance::new();
        let mut narrow = [Numerator::default(); SUMS];
        let narrow_indices = self.narrow_indices();
        let triangle = matches!(self.kind, WindowKind::Average(crate::raw::indicators::FiniteKind::Trima))
            && !self.signal_terms();
        let mut inner = Numerator::default();
        let mut latest = None;
        let mut flat = 0;
        let mut prev = None;
        for i in 0..math.len {
            let Some(sample) = self.try_read_sample(words, width, i) else { return false; };
            if matches!(self.kind, WindowKind::LaggedPair)
                && (sample.values[0].is_some() || sample.values[1].is_some())
                && Self::deferred(sample).is_none()
            {
                return false;
            }
            let class = sample.class(self.slots);
            if self.signal_terms() && sample.values[..self.slots].iter().any(Option::is_some)
                && Self::signal(sample).is_none() {
                return false;
            }
            if self.exact_width != 0 && matches!(class, JointCellFact::Finite) {
                self.inspect_numerators(&mut exact, sample, i, math.len);
            }
            match class {
                JointCellFact::Na => classes[0] += 1,
                JointCellFact::Nan => classes[1] += 1,
                JointCellFact::PositiveInfinity => classes[2] += 1,
                JointCellFact::NegativeInfinity => classes[3] += 1,
                JointCellFact::MixedInfinity => { classes[2] += 1; classes[3] += 1; }
                JointCellFact::Finite => {
                    if self.kind.has_dispersion_moments() {
                        let value = sample.values[0].expect("finite dispersion price");
                        dispersion.update(value, true);
                    }
                }
            }
            if triangle {
                let half = self.period.div_ceil(2);
                let x = sample.values[0].filter(|x| x.is_finite()).unwrap_or_default();
                narrow[0].add_product(x, 1);
                if i >= math.len.saturating_sub(half) { narrow[1].add_product(x, 1); }
                if i < half {
                    narrow[2].add_product(x, 1);
                    narrow[5].add_product(x, 1);
                }
                if i >= self.period - (half - 1) { narrow[6].add_product(x, 1); }
                narrow[7].add_product(x, (i + 1).min(self.period - i));
                if math.sums[3].is_exact() {
                    inner.add_product(x, 1);
                    if i + 1 >= half {
                        narrow[3].add_product(inner.mean([half, 1]), 1);
                        let oldest = self.read_sample(words, width, i + 1 - half);
                        inner.add_product(-oldest.values[0].filter(|x| x.is_finite()).unwrap_or_default(), 1);
                    }
                }
            } else if class == JointCellFact::Finite && !narrow_indices.is_empty() {
                let terms = self.narrow_terms(sample);
                for &index in narrow_indices {
                    if !math.sums[index].is_exact() { continue; }
                    let term = if index == 7 && matches!(self.kind,
                        WindowKind::Average(crate::raw::indicators::FiniteKind::Wma) | WindowKind::CenterOfGravity)
                    {
                        narrow[index].add_product(terms[0], i + 1);
                        continue;
                    } else { terms[index] };
                    if !term.is_finite() { return false; }
                    narrow[index].add_product(term, 1);
                }
            }
            if !matches!(class, JointCellFact::Na) { latest = Some(sample.row); }
            flat = if prev.is_some_and(|previous| self.same(previous, sample)) { flat + 1 } else { 1 };
            prev = Some(sample);
        }
        if !narrow_indices.iter().all(|&index| narrow[index].matches_sum(math.sums[index])) {
            return false;
        }
        if classes != [math.gaps, math.nans, math.positive, math.negative]
            || matches!(math.exact, ExactMath::Numerators(numerators) if exact != numerators)
            || (self.kind.has_dispersion_moments() && dispersion != *math.dispersion())
            || math.flat > flat || (math.len > 0 && math.flat == 0)
            || latest.is_some_and(|latest| Some(latest) != cursor.last_observation)
            || cursor.last_observation.zip(last).is_some_and(|(observed, last)| observed > last)
            || (latest.is_none() && math.len != 0
                && cursor.last_observation.zip(decode_unsigned(positions.get(0))).is_some_and(|(observed, first)| observed >= first))
            || (math.len == 0 && cursor.last_observation.is_some())
        {
            return false;
        }
        let auxiliary = words.sub(self.auxiliary_offset(), if self.kind.indexed_extrema() { 0 } else { self.auxiliary_width() });
        match self.kind {
            WindowKind::Rolling(rolling) => {
                if !rolling.inspect(auxiliary, math, cursor, clock, |i| self.read_sample(words, width, i)) { return false; }
                if matches!(rolling, Rolling::UltimateOscillator(_))
                    && !Rolling::inspect_close(
                        words.array(words.len - Rolling::CLOSE_WORDS), cursor, clock,
                        math.len, |i| self.read_sample(words, width, i),
                    )
                {
                    return false;
                }
            }
            kind if kind.has_extrema_pair() && !kind.indexed_extrema() => {
                let get = |i| self.read_sample(words, width, i);
                let queue = self.queue_words();
                if !extrema::inspect(auxiliary.sub(0, queue), self.extent, false, math.len, 0, get)
                    || !extrema::inspect(auxiliary.sub(queue, queue), self.extent, true, math.len, 1, get)
                {
                    return false;
                }
            }
            kind if kind.extreme_minimum().is_some() => {
                let Some(minimum) = kind.extreme_minimum() else { return false; };
                let get = |i| self.read_sample(words, width, i);
                if !extrema::inspect(auxiliary, self.extent, minimum, math.len, 0, get) {
                    return false;
                }
            }
            WindowKind::Reduction(reduction @ (Reduction::Skew | Reduction::Kurt)) => {
                let kurtosis = reduction == Reduction::Kurt;
                let Some(current) = read_powers(auxiliary, kurtosis) else { return false; };
                let mut expected = FixedPowerSums::new(kurtosis);
                for value in (0..math.len).filter_map(|i| self.read_sample(words, width, i).values[0])
                    .filter(|x| x.is_finite())
                {
                    expected.update(value, true);
                }
                if current != expected { return false; }
            }
            _ => {}
        }
        if matches!(self.kind, WindowKind::Kama) {
            let samples = (0..math.len).map(|i| self.read_sample(words, width, i));
            let valid = if self.signal_terms() {
                math.kama().inspect_signal(self.period, samples.map(Self::signal))
            } else {
                math.kama().inspect(self.period, samples.map(|sample| sample.values[0]))
            };
            if !valid { return false; }
        }
        if let Some(composition) = composition {
            let mut live = [0.0; FiniteComposition::MAX_WORDS];
            let live = &mut live[..composition.state_words()];
            words.sub(SUMMARY, live.len()).copy(live);
            if math.seen == 0 { return crate::resume::zero(live); }
            let (row, at) = Self::composition_source(
                cursor, clock, math.seen, math.len, |i| self.read_sample(words, width, i),
            );
            if !composition.admits(row, at, live) { return false; }
        }
        true
    }

    fn narrow_indices(self) -> &'static [usize] {
        use crate::raw::indicators::FiniteKind::{Sma, Trima, Wma};
        match self.kind {
            kind if kind.has_dispersion_moments() || kind.has_univariate_reduction() => &[0, 1, 5],
            kind if kind.has_pair_reduction() => &[0, 1, 2, 3, 4, 5, 6, 7],
            WindowKind::VolumeWeightedAverage => &[2, 4, 6],
            WindowKind::Average(Wma) | WindowKind::CenterOfGravity if !self.signal_terms() => &[0, 7],
            WindowKind::Average(Sma) if !self.signal_terms() => &[0],
            WindowKind::Average(Trima) if !self.signal_terms() => &[0, 1, 2, 3, 5, 6, 7],
            WindowKind::Reduction(Reduction::Sum | Reduction::Mean) => &[0],
            _ => &[],
        }
    }

    fn inspect_numerators(self, exact: &mut [Numerator; 4], sample: Sample, index: usize, len: usize) {
        self.add_exact(&mut exact[0], sample, 1.0, 1);
        match self.kind {
            WindowKind::LinearRegression(_) => {
                self.add_exact(&mut exact[1], sample, 1.0, len - 1 - index);
            }
            WindowKind::Average(crate::raw::indicators::FiniteKind::Wma) => self.add_exact(&mut exact[1], sample, 1.0, index + 1),
            WindowKind::Average(crate::raw::indicators::FiniteKind::Trima) => {
                let half = self.period.div_ceil(2);
                self.add_exact(&mut exact[1], sample, 1.0, (index + 1).min(self.period - index));
                if index < half { self.add_exact(&mut exact[2], sample, 1.0, 1); }
                if index >= self.period - (half - 1) { self.add_exact(&mut exact[3], sample, 1.0, 1); }
            }
            _ => {}
        }
    }

    pub(in crate::resume) fn canonicalize_beta(
        self, cursor: IndicatorCursor, clock: super::Clock, words: &mut [f64],
    ) -> super::Result<()> {
        let WindowKind::Rolling(Rolling::Beta(period)) = self.kind else { return Ok(()); };
        let at = |i| words[i];
        let reader = Words { at: &at, start: 0, len: words.len() };
        let [retained, seen, ..] = Math::read_counts(reader).ok_or_else(super::invalid_state)?;
        if retained > self.extent || (retained == 0 && seen != 0) || words.len() != self.word_len(None)? {
            return Err(super::invalid_state());
        }
        let width = self.math_width(None);
        let first = seen.checked_sub(retained).ok_or_else(super::invalid_state)?;
        let peak = crate::raw::indicators::beta_checkpoint_peak(
            period, seen, retained, cursor.history_start, clock, |row| {
                let sample = self.read_sample(reader, width, row - first);
                let [x, y, ..] = sample.values.map(|value| value.unwrap_or(f64::NAN));
                (sample.row, [x, y])
            },
        );
        words[width - 1] = peak;
        Ok(())
    }

    pub(super) fn try_read_sample(self, words: Words<'_>, width: usize, i: usize) -> Option<Sample> {
        let row = decode_unsigned(words.get(width + i))?;
        let mut sample = Sample::new(row, &[]);
        for (slot, target) in sample.values[..self.slots].iter_mut().enumerate() {
            let base = self.payload(width, slot);
            let bits = words.get(base + self.extent + i / 32) as u32;
            if bits & (1 << (i % 32)) != 0 { *target = Some(words.get(base + i)); }
        }
        Some(sample)
    }

    pub(super) fn read_sample(self, words: Words<'_>, width: usize, i: usize) -> Sample {
        self.try_read_sample(words, width, i).unwrap_or_else(|| Sample::new(0, &[]))
    }
}

impl Window {
    pub(in crate::resume) fn write(&self, spec: WindowSpec, words: &mut [f64]) {
        let width = spec.math_width(None) + self.width;
        self.math.write(spec, words);
        let auxiliary = &mut words[spec.auxiliary_offset()..spec.math_width(None)];
        let copy = |output: &mut [f64], input: &[f64]| {
            let used = output.len().min(input.len());
            output[..used].copy_from_slice(&input[..used]);
            output[used..].fill(0.0);
        };
        if spec.kind.has_extrema_pair() && !spec.kind.indexed_extrema() {
            let half = auxiliary.len() / 2;
            let (high, low) = auxiliary.split_at_mut(half);
            let (high_state, low_state) = self.auxiliary.pair(extrema::words(self.extent, false));
            copy(high, high_state);
            copy(low, low_state);
        } else if !spec.kind.indexed_extrema() {
            copy(auxiliary, self.auxiliary.fixed());
        }
        words[spec.math_width(None)..width].copy_from_slice(&self.composition);
        let payload_width = words.len() - width - spec.close_words();
        let (payload, close) = words[width..].split_at_mut(payload_width);
        write_payload(spec.extent, spec.slots, |i| self.rows.sample(i), self.rows.positions.len(), payload);
        if !close.is_empty() { close.copy_from_slice(&self.prior_close); }
    }

    pub(in crate::resume) fn decode(
        spec: WindowSpec,
        composition: Option<&FiniteComposition>,
        words: Words<'_>,
        cursor: IndicatorCursor,
        clock: super::Clock,
        res: &mut volas_core::budget::MemoryReservation,
    ) -> super::Result<Self> {
        if !spec.inspect(words, cursor, composition, clock) {
            return Err(super::invalid_state());
        }
        let mut window = Self::new(spec, composition, res)?;
        window.math = Math::read(spec, words).ok_or_else(super::invalid_state)?;
        let summary = spec.math_width(None);
        if !spec.kind.indexed_extrema() {
            words.sub(spec.auxiliary_offset(), spec.auxiliary_width()).copy(window.auxiliary.fixed_mut());
        }
        words.sub(summary, window.width).copy(&mut window.composition);
        for i in 0..window.math.len {
            window.rows.push(spec.try_read_sample(words, summary + window.width, i).ok_or_else(super::invalid_state)?);
        }
        if spec.kind.has_univariate_reduction() || spec.kind.has_pair_reduction() {
            let mut exact = ExactMath::for_window(spec);
            for i in 0..window.math.len {
                let sample = window.rows.sample(i);
                if matches!(sample.class(spec.slots), JointCellFact::Finite) {
                    exact.account(sample, true);
                }
            }
            window.math.exact = exact;
        }
        if spec.close_words() != 0 {
            window.prior_close = words.array(words.len - Rolling::CLOSE_WORDS);
        }
        if spec.kind.indexed_extrema() {
            let [mut high, mut low] = window.auxiliary.pair_mut(spec.queue_words());
            let first = window.math.seen.checked_sub(window.math.len)
                .and_then(|start| start.checked_add(1))
                .ok_or_else(super::invalid_state)?;
            let read = |_: &extrema::QueueWords<'_>, id| {
                window.rows.sample(id - first).values[0].unwrap_or(f64::NAN)
            };
            for i in 0..window.math.len {
                let value = window.rows.sample(i).values[0];
                high.advance_indexed(spec.extent, false, first, first + i, value, read)
                    .map_err(|_| super::invalid_state())?;
                low.advance_indexed(spec.extent, true, first, first + i, value, read)
                    .map_err(|_| super::invalid_state())?;
            }
        }
        Ok(window)
    }

    /// Update the retained observation counter after stepping only a dense tail.
    pub(in crate::resume) fn set_dense_tail_seen(&mut self, total_observed: usize) {
        debug_assert!(total_observed >= self.math.len);
        let delta = total_observed.saturating_sub(self.math.seen);
        self.math.seen = total_observed;
        if delta != 0 {
            if let super::Auxiliary::ScalarCapture { queues, .. } = &mut self.auxiliary {
                for queue in queues {
                    shift_indexed_queue(queue, self.extent, delta);
                }
            }
        }
    }
}

impl crate::resume::IndicatorState {
    /// Adjust a dense finite-window state that was stepped over only its trailing
    /// rows back to the full capture's `history_start` and `total_observed` count,
    /// keeping `WindowSpec::inspect` and subsequent steps bit-identical to full replay.
    pub(in crate::resume) fn adjust_dense_tail_history(
        &mut self,
        history_start: usize,
        total_observed: usize,
    ) {
        debug_assert!(history_start <= self.cursor.history_start);
        self.cursor.history_start = history_start;
        match &mut self.body {
            crate::resume::Body::Window(window) => window.set_dense_tail_seen(total_observed),
            crate::resume::Body::Stage(stage) => {
                if let crate::resume::StageState::Window(window) = &mut **stage {
                    window.set_dense_tail_seen(total_observed);
                }
            }
            _ => {}
        }
    }
}

fn shift_indexed_queue(queue: &mut [f64], extent: usize, delta: usize) {
    if extent == 0 || queue.len() < 2 {
        return;
    }
    let Some(head) = decode_unsigned(queue[0]) else {
        return;
    };
    let Some(len) = decode_unsigned(queue[1]) else {
        return;
    };
    for offset in 0..len {
        let slot = 2 + (head + offset) % extent;
        if let Some(id) = queue.get(slot).and_then(|&word| decode_unsigned(word)) {
            queue[slot] = (id + delta) as f64;
        }
    }
}

pub(super) fn write_payload(extent: usize, slots: usize, get: impl Fn(usize) -> Sample, count: usize, words: &mut [f64]) {
    words.fill(0.0);
    for i in 0..count {
        let sample = get(i);
        words[i] = sample.row as f64;
        for (slot, value) in sample.values[..slots].iter().enumerate() {
            if let Some(value) = value {
                let base = WindowSpec::payload_start(extent, slot);
                words[base + i] = *value;
                let word = &mut words[base + extent + i / 32];
                *word = f64::from((*word as u32) | (1 << (i % 32)));
            }
        }
    }
}
