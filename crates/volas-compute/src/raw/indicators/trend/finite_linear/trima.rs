use super::{
    Checkpoint, Coeff, Divisor, Dyadic, HEADER, Sums, WIDE_WORDS,
    count_work, read_count, trima_windows, write_count,
};
use volas_numeric::exact::Csum;

impl Checkpoint {
    // Every triangular boundary has weight one or minus one. Taking the
    // sign from the value avoids a product in the generic coefficient path.
    #[inline(always)]
    fn add_trima_term(&mut self, index: usize, value: f64) {
        if value == 0.0 { return; }
        if let Sums::Narrow(sums) = &mut self.sums {
            let mut sum = sums[index];
            sum.add(value);
            if sum.is_exact() && sum.is_finite() {
                sums[index] = sum;
                return;
            }
            let previous = *sums;
            self.promote(previous);
        }
        if let Sums::Wide(sums) = &mut self.sums {
            sums[index].add_product(value, &Coeff::ONE);
        }
    }
}

/// The unrounded triangular numerator and its first forward difference.
/// Missing terms contribute zero to the recurrence and are counted separately.
pub(in crate::raw::indicators::trend) struct TrimaNumerator(Checkpoint);

impl TrimaNumerator {
    const ORDER: usize = 2;
    const COMPACT: f64 = 3.0;
    pub(in crate::raw::indicators::trend) const WORDS: usize = HEADER + Self::ORDER * WIDE_WORDS;

    pub(in crate::raw::indicators::trend) fn new() -> Self { Self(Checkpoint::empty()) }

    pub(in crate::raw::indicators::trend) fn read(words: &[f64], period: usize) -> Option<Self> {
        let state = if Self::is_compact(words) {
            let end = usize::try_from(read_count(&words[1..3])?).ok()?;
            let bad = usize::try_from(read_count(&words[3..HEADER])?).ok()?;
            let mut state = Checkpoint::empty();
            let sum = Csum::from_state(&words[HEADER..HEADER + Csum::STATE])?.canonical();
            if end == 0 || bad > end || !sum.is_exact() {
                return None;
            }
            state.sums = Sums::Narrow([sum, Csum::default(), Csum::default(), Csum::default()]);
            state.bad = bad;
            state.end = end;
            state
        } else if matches!(words[0], 0.0 | 2.0) {
            Checkpoint::read(words, Self::ORDER, period - 1)?
        } else {
            return None;
        };
        (state.end <= period).then_some(Self(state))
    }

    #[inline(always)]
    pub(in crate::raw::indicators::trend) fn is_compact(words: &[f64]) -> bool {
        words[0] == Self::COMPACT
    }

    #[inline(always)]
    pub(in crate::raw::indicators::trend) fn clean_words(period: usize, previous: &[f64]) -> Option<[f64; 2]> {
        (previous[..HEADER] == [Self::COMPACT, period as u32 as f64, (period as u64 >> 32) as f64, 0.0, 0.0])
            .then(|| [previous[HEADER], previous[HEADER + 1]])
    }

    // The first difference is implicit while both companion slides carry
    // exact sums: inner minus its oldest term minus the lagging inner.
    pub(in crate::raw::indicators::trend) fn restore_difference(&mut self, inner: Csum, lag: Csum, leaving: f64) -> Option<()> {
        if !inner.is_exact() || !lag.is_exact() || !inner.is_finite() || !lag.is_finite() { return None; }
        let (ih, il) = inner.words();
        let (lh, ll) = lag.words();
        for term in [ih, il, -leaving, -lh, -ll] {
            self.0.add_trima_term(1, term);
        }
        Some(())
    }

    pub(in crate::raw::indicators::trend) fn advance(&mut self, period: usize, row: usize, term: impl Fn(usize) -> f64) -> Option<()> {
        let checkpoint = &mut self.0;
        // After warm-up the same support can be presented at a different
        // local row, for example when MAVP restarts on a retained window.
        if row.min(period) != checkpoint.end { return None; }
        checkpoint.end = row.checked_add(1)?.min(period);
        let (a, b) = trima_windows(period);
        let read = |j| {
            count_work(1, 0, 0);
            term(j)
        };
        let incoming = read(row);
        checkpoint.shift(Self::ORDER);
        if incoming.is_finite() {
            checkpoint.add_trima_term(0, incoming);
            if a != 1 { checkpoint.add_trima_term(1, incoming); }
        } else {
            checkpoint.bad += 1;
        }
        // The next numerator grows by the entering value plus this difference.
        // Its two falling edges remove one value each from the difference.
        for lag in [a - 1, b - 1].into_iter().filter(|&lag| lag != 0) {
            if let Some(j) = row.checked_sub(lag) {
                let value = read(j);
                if value.is_finite() { checkpoint.add_trima_term(1, -value); }
            }
        }
        if let Some(j) = row.checked_sub(period) {
            let leaving = read(j);
            if leaving.is_finite() {
                checkpoint.add_trima_term(1, leaving);
            } else {
                checkpoint.bad = checkpoint.bad.checked_sub(1)?;
            }
        }
        if incoming.abs() <= f64::MAX / 2.0 && matches!(checkpoint.sums, Sums::Wide(_)) {
            checkpoint.demote(Self::ORDER);
        }
        Some(())
    }

    pub(in crate::raw::indicators::trend) fn project_rows(
        &mut self, data: &[f64], period: usize, rows: std::ops::Range<usize>, values: &mut [f64],
    ) {
        let (a, b) = trima_windows(period);
        for row in rows {
            self.advance(period, row, |index| data[index]).expect("consecutive TRIMA rows");
            values[row] = self.correct(values[row], a, b);
        }
    }

    pub(in crate::raw::indicators::trend) fn correct(&self, rounded: f64, a: usize, b: usize) -> f64 {
        if self.0.bad != 0 || rounded.abs() > f64::MIN_POSITIVE || rounded.is_nan() {
            return rounded;
        }
        let candidate = match &self.0.sums {
            Sums::Narrow(sums) => return Self::correct_narrow(sums[0], rounded, a, b),
            Sums::Wide(sums) => sums[0].round(&Divisor::from_double_word(a as u128 * b as u128)),
        };
        if candidate.abs() <= f64::MIN_POSITIVE { candidate } else { rounded }
    }

    #[cold]
    #[inline(never)]
    pub(in crate::raw::indicators::trend) fn correct_narrow(sum: Csum, rounded: f64, a: usize, b: usize) -> f64 {
        let (hi, lo) = sum.words();
        if hi == 0.0 { return 0.0; }
        let divisor = Divisor::from_double_word(a as u128 * b as u128);
        let value = if let (0.0, Some(divisor)) = (lo, divisor.narrow()) {
            hi / divisor
        } else {
            Dyadic::from_sum(sum).round(&divisor)
        };
        if value.abs() <= f64::MIN_POSITIVE { value } else { rounded }
    }

    pub(in crate::raw::indicators::trend) fn append_narrow(words: &mut Vec<f64>, end: usize, numerator: Csum) {
        let start = words.len();
        words.resize(start + Self::WORDS, 0.0);
        Self::write_narrow_words(&mut words[start..], end, numerator.state());
    }

    #[inline(always)]
    pub(in crate::raw::indicators::trend) fn write_narrow_words(words: &mut [f64], end: usize, numerator: [f64; 2]) {
        Self::write_compact(words, end, 0, numerator);
    }

    #[inline(always)]
    fn write_compact(words: &mut [f64], end: usize, bad: usize, numerator: [f64; 2]) {
        const ACTIVE: usize = HEADER + Csum::STATE;
        count_work(0, 0, ACTIVE);
        // The slice reserves space for a promotion. In compact mode only
        // the prefix is state. Clear a former wide payload on demotion so
        // ordinary publications have a canonical zero-filled tail.
        if !Self::is_compact(words) {
            words[ACTIVE..].fill(0.0);
        }
        words[0] = Self::COMPACT;
        write_count(&mut words[1..3], end as u64);
        write_count(&mut words[3..HEADER], bad as u64);
        words[HEADER..ACTIVE].copy_from_slice(&numerator);
    }

    pub(in crate::raw::indicators::trend) fn write(&self, words: &mut [f64], recoverable: bool) {
        let compact = if recoverable {
            match &self.0.sums {
                Sums::Narrow(sums) => Some(sums[0]),
                Sums::Wide(sums) => sums[0].try_csum(),
            }
        } else {
            None
        };
        if let Some(sum) = compact {
            Self::write_compact(words, self.0.end, self.0.bad, sum.state());
        } else if let Sums::Narrow(sums) = self.0.sums {
            let mut wide = Checkpoint { sums: Sums::Narrow(sums), bad: self.0.bad, end: self.0.end };
            wide.promote(sums);
            wide.write(words, Self::ORDER);
        } else {
            self.0.write(words, Self::ORDER);
        }
    }

    pub(in crate::raw::indicators::trend) fn append(&self, words: &mut Vec<f64>, recoverable: bool) {
        let start = words.len();
        words.resize(start + Self::WORDS, 0.0);
        self.write(&mut words[start..], recoverable);
    }
}
