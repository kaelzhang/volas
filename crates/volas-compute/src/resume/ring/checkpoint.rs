//! Encoding, validation, and restoration of finite window checkpoints.

use super::{COUNTS, SUMMARY, SUMS, Class, Csum, DispersionMoments, ExactMath, FiniteComposition, IndicatorCursor, Kama,
    Math, Numerator, PairMoments, PowerSums, Reduction, Rolling, Sample, Window, WindowKind, WindowSpec, Words, extrema,
    read_integer, read_position, read_u32, write_integer};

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
            self.dispersion().write(&mut words[SUMMARY..SUMMARY + DispersionMoments::WORDS]);
        }
    }

    pub(super) fn read(spec: WindowSpec, words: Words<'_>) -> Option<Self> {
        let len = read_integer(&words.array::<2>(0))?;
        let seen = read_integer(&words.array::<2>(2))?;
        let gaps = read_integer(&words.array::<2>(4))?;
        let nans = read_integer(&words.array::<2>(6))?;
        let positive = read_integer(&words.array::<2>(8))?;
        let negative = read_integer(&words.array::<2>(10))?;
        let flat = read_integer(&words.array::<2>(12))?;
        let mut sums = [Csum::default(); SUMS];
        for (i, &index) in spec.sum_indices().iter().enumerate() {
            let [hi, lo, exact] = words.array::<3>(COUNTS + 3 * i);
            let exact = match read_u32(exact)? {
                0 if hi.to_bits() == f64::NAN.to_bits() && lo.to_bits() == 0 => false,
                1 if hi.is_finite() && lo.is_finite() => true,
                _ => return None,
            };
            sums[index] = Csum::from_parts(hi, lo, exact);
        }
        let mut exact = ExactMath::for_window(spec, false);
        match &mut exact {
            ExactMath::Numerators(numerators) => {
                for (i, sum) in numerators.iter_mut().take(spec.exact_width / Numerator::WORDS).enumerate() {
                    *sum = Numerator::read(words.sub(spec.summary_words() + i * Numerator::WORDS, Numerator::WORDS))?;
                }
            }
            ExactMath::Kama(kama) => *kama = Kama::read(words.sub(SUMMARY, Kama::WORDS))?,
            ExactMath::Dispersion(dispersion) => {
                *dispersion = DispersionMoments::read(words.sub(SUMMARY, DispersionMoments::WORDS))?;
            }
            _ => {}
        }
        (len <= seen && gaps.checked_add(nans)? <= len && positive <= len && negative <= len && flat <= len)
            .then_some(Self { len, seen, gaps, nans, positive, negative, flat, sums, exact })
    }

    pub(super) fn from_ring(spec: WindowSpec, width: usize, words: &[f64]) -> Option<Self> {
        let summary = words.get(..width)?;
        if summary.len() < spec.auxiliary_offset() { return None; }
        let at = |i| summary[i];
        let mut math = Self::read(spec, Words { at: &at, start: 0, len: width })?;
        let at = |i| words[width + i];
        let suffix = Words { at: &at, start: 0, len: words.len() - width };
        if suffix.len != ExactMath::borrowed_words(spec.kind) { return None; }
        if spec.kind.has_univariate_reduction() {
            math.exact = ExactMath::Dispersion(DispersionMoments::read(suffix)?);
        } else if spec.kind.has_pair_reduction() {
            math.exact = ExactMath::Pair(PairMoments::read(suffix)?);
        }
        Some(math)
    }

    pub(super) fn from_slice(spec: WindowSpec, words: &[f64]) -> Option<Self> {
        if words.len() < spec.math_width(None) { return None; }
        let at = |i| words[i];
        Self::read(spec, Words { at: &at, start: 0, len: words.len() })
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

    pub(in crate::resume) fn inspect(self, words: Words<'_>, cursor: IndicatorCursor, composition: Option<&FiniteComposition>) -> bool {
        let Some(math) = Math::read(self, words) else { return false; };
        let Some(physical) = cursor.next_row.checked_sub(cursor.history_start) else { return false; };
        if math.len > self.extent || math.seen > physical || (math.len == 0 && math.seen != 0) { return false; }
        let width = self.math_width(composition);
        let positions = words.sub(width, self.extent);
        let mut last = None;
        for i in 0..math.len {
            let Some(row) = read_position(positions.get(i)) else { return false; };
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
        let mut dispersion = DispersionMoments::default();
        let mut narrow_dispersion = [Numerator::default(); 3];
        let dispersion_indices = [0, 1, 5];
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
            if self.exact_width != 0 && matches!(class, Class::Finite) {
                self.inspect_numerators(&mut exact, sample, i, math.len);
            }
            match class {
                Class::Gap => classes[0] += 1,
                Class::Nan => classes[1] += 1,
                Class::Positive => classes[2] += 1,
                Class::Negative => classes[3] += 1,
                Class::Mixed => { classes[2] += 1; classes[3] += 1; }
                Class::Finite => {
                    if self.kind.has_dispersion_moments() {
                        let value = sample.values[0].expect("finite dispersion price");
                        dispersion.update(value, true);
                        for ((total, index), term) in narrow_dispersion.iter_mut()
                            .zip(dispersion_indices).zip(volas_numeric::exact::square_terms(value))
                        {
                            if math.sums[index].is_exact() {
                                if !term.is_finite() { return false; }
                                total.add_product(term, 1);
                            }
                        }
                    }
                }
            }
            if !matches!(class, Class::Gap) { latest = Some(sample.row); }
            flat = if prev.is_some_and(|previous| self.same(previous, sample)) { flat + 1 } else { 1 };
            prev = Some(sample);
        }
        if self.kind.has_dispersion_moments() {
            for (expected, index) in narrow_dispersion.into_iter().zip(dispersion_indices) {
                let sum = math.sums[index];
                if sum.is_exact() {
                    let (high, low) = sum.words();
                    if !high.is_finite() || !low.is_finite() { return false; }
                    let mut claimed = Numerator::default();
                    claimed.add_product(high, 1);
                    claimed.add_product(low, 1);
                    if claimed != expected { return false; }
                }
            }
        }
        if classes != [math.gaps, math.nans, math.positive, math.negative]
            || matches!(math.exact, ExactMath::Numerators(numerators) if exact != numerators)
            || matches!(math.exact, ExactMath::Dispersion(moments) if dispersion != moments)
            || math.flat > flat || (math.len > 0 && math.flat == 0)
            || latest.is_some_and(|latest| Some(latest) != cursor.last_observation)
            || cursor.last_observation.zip(last).is_some_and(|(observed, last)| observed > last)
            || (latest.is_none() && math.len != 0
                && cursor.last_observation.zip(read_position(positions.get(0))).is_some_and(|(observed, first)| observed >= first))
            || (math.len == 0 && cursor.last_observation.is_some())
        {
            return false;
        }
        let auxiliary = words.sub(self.auxiliary_offset(), if self.kind.indexed_extrema() { 0 } else { self.auxiliary_width() });
        match self.kind {
            WindowKind::Rolling(rolling) => {
                if !rolling.inspect(auxiliary, math) { return false; }
                if matches!(rolling, Rolling::UltimateOscillator(_))
                    && !Rolling::inspect_close(words.array(words.len - Rolling::CLOSE_WORDS), cursor)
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
                let Some(current) = PowerSums::read(auxiliary, kurtosis) else { return false; };
                let mut expected = PowerSums::default();
                for value in (0..math.len).filter_map(|i| self.read_sample(words, width, i).values[0])
                    .filter(|x| x.is_finite())
                {
                    expected.update(value, true, kurtosis);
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
            if !composition.admits(live) { return false; }
        }
        true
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

    pub(super) fn try_read_sample(self, words: Words<'_>, width: usize, i: usize) -> Option<Sample> {
        let row = read_position(words.get(width + i))?;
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
        write_payload(spec, |i| self.rows.sample(i), self.rows.positions.len(), payload);
        if !close.is_empty() { close.copy_from_slice(&self.prior_close); }
    }

    pub(in crate::resume) fn decode(
        spec: WindowSpec,
        composition: Option<&FiniteComposition>,
        words: Words<'_>,
        cursor: IndicatorCursor,
        workspace: &super::AdmittedWorkspace,
    ) -> super::Result<Self> {
        if !spec.inspect(words, cursor, composition) {
            return Err(super::invalid_state());
        }
        let mut window = Self::new(spec, composition, workspace)?;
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
            let mut exact = ExactMath::for_window(spec, true);
            for i in 0..window.math.len {
                let sample = window.rows.sample(i);
                if matches!(sample.class(spec.slots), Class::Finite) {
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
            let read = |_: &extrema::QueueWords<'_, '_>, id| {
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
}

pub(super) fn write_payload(spec: WindowSpec, get: impl Fn(usize) -> Sample, count: usize, words: &mut [f64]) {
    words.fill(0.0);
    for i in 0..count {
        let sample = get(i);
        words[i] = sample.row as f64;
        for (slot, value) in sample.values[..spec.slots].iter().enumerate() {
            if let Some(value) = value {
                let base = spec.payload(0, slot);
                words[base + i] = *value;
                let word = &mut words[base + spec.extent + i / 32];
                *word = f64::from((*word as u32) | (1 << (i % 32)));
            }
        }
    }
}
