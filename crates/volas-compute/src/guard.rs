//! Window locality for sliding-window kernels.
//!
//! A sliding kernel keeps running sums — add the entering row, subtract the leaving
//! one. A non-finite row breaks that: `inf − inf` and `NaN − NaN` are NaN, so once a
//! bad row has entered, the running sum stays NaN for the rest of the series even
//! though every later window is clean.
//!
//! The careful form keeps the running sums over **finite rows only** and counts the
//! non-finite rows the current window holds. A clean window reads the sums. A window
//! holding a bad row emits NaN. Once the row leaves, the clean window reads only
//! its finite running sums and recovers exactly.
//!
//! Every running sum is an exact one ([`Csum`] — see [`volas_numeric::exact`]), so a window's
//! sums are its own: the fast pass, the careful pass and a resume step agree bit for
//! bit, and a bad row stops mattering once it has left the window.

use volas_numeric::exact::Csum;

/// How a sliding kernel orders one row's update of its running sums. Each kernel keeps
/// its own order (its parity tests pin the fast loop's), and every path of the kernel —
/// the fast pass, the careful pass, the resume step — follows it, so a value never
/// depends on which path computed it or on rows after it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Order {
    /// Add the entering row, drop the leaving one, then read the window.
    AddDrop,
    /// Drop the leaving row, add the entering one, then read the window.
    DropAdd,
    /// Add the entering row, read the window, then drop the row the next window loses.
    AddReadDrop,
}

/// The window ending at a row, as a [`Slide`] reads it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Window<const K: usize> {
    /// Not full yet.
    Partial,
    /// Full and clean: its sums are the running ones.
    Sums([Csum; K]),
    /// Full and holding a non-finite row: the kernel emits NaN.
    Bad,
}

/// Largest absolute position representable without rounding in an `f64` state word (`2^53`).
pub(crate) const EXACT_POS_LIMIT: usize = if (volas_core::numeric::F64_EXACT_INT as u128) > (usize::MAX as u128) {
    usize::MAX
} else {
    volas_core::numeric::F64_EXACT_INT as usize
};

/// Whether every position `origin..=origin+len` fits in exact `f64` state words.
#[inline]
pub(crate) fn origin_in_range(origin: usize, len: usize) -> bool {
    origin.checked_add(len).is_some_and(|end| end <= EXACT_POS_LIMIT)
}

/// The careful slide of `K` running sums of per-row terms (see the module docs): the
/// sums — exact, [`Csum`] — hold finite rows only, and the window's non-finite rows are
/// counted. Its state — the sums, that count and the absolute position of the next row
/// (for re-anchoring) — is everything a resume needs; the rows are read again.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Slide<const K: usize> {
    sums: [Csum; K],
    bad: usize,
    pos: usize,
}

impl<const K: usize> Slide<K> {
    /// The length of a slide's state: each sum's `[sum, comp]`, the count, the position.
    pub(crate) const STATE: usize = K * Csum::STATE + 2;

    /// An empty slide whose first row is at absolute position `origin`.
    pub(crate) fn at(origin: usize) -> Self {
        Slide { sums: [Csum::default(); K], bad: 0, pos: origin }
    }

    /// The state of an empty slide whose first row is at absolute position `origin`.
    pub(crate) fn initial(origin: usize) -> Vec<f64> {
        let mut v = vec![0.0; Self::STATE];
        Self::at(origin).write_state(&mut v);
        v
    }

    /// A slide from its state (`[sum, comp, …, count, position]`); `None` for a
    /// malformed one: another length, a count above the position, or a count or position
    /// rejected by [`decode_state_count`].
    pub(crate) fn from_state(state: &[f64]) -> Option<Self> {
        if state.len() != Self::STATE {
            return None;
        }
        let bad = decode_state_count(state[K * Csum::STATE])?;
        let pos = decode_state_count(state[K * Csum::STATE + 1])?;
        if bad > pos {
            return None;
        }
        let mut sums = [Csum::default(); K];
        for (k, s) in sums.iter_mut().enumerate() {
            *s = Csum::from_state(&state[k * Csum::STATE..(k + 1) * Csum::STATE])?;
        }
        Some(Slide { sums, bad, pos })
    }

    /// A slide admitted for a `period`-row window under `order`: `bad` cannot exceed the
    /// rows held by the slide between steps (`period` for `AddDrop`/`DropAdd`, `period - 1`
    /// for `AddReadDrop`).
    pub(crate) fn from_state_for(order: Order, period: usize, state: &[f64]) -> Option<Self> {
        let slide = Self::from_state(state)?;
        (period > 0 && slide.bad <= Self::max_bad(order, period)).then_some(slide)
    }

    #[inline(always)]
    fn max_bad(order: Order, period: usize) -> usize {
        match order {
            Order::AddDrop | Order::DropAdd => period,
            Order::AddReadDrop => period.saturating_sub(1),
        }
    }

    /// Write the state into `out` (`[sum, comp, …, count, position]`).
    pub(crate) fn write_state(&self, out: &mut [f64]) {
        for (k, s) in self.sums.iter().enumerate() {
            let start = k * Csum::STATE;
            out[start..start + Csum::STATE].copy_from_slice(&s.state());
        }
        out[K * Csum::STATE] = self.bad as f64;
        out[K * Csum::STATE + 1] = self.pos as f64;
    }

    /// This carried slide, if its count of non-finite rows agrees with the window
    /// capacity and the row its next step retires — the step over row `i` of
    /// `period`-row windows in `order`, `finite` the kernel's own test of a row.
    pub(crate) fn counting(self, order: Order, period: usize, i: usize, finite: impl Fn(usize) -> bool) -> Option<Self> {
        if period == 0 || self.pos >= EXACT_POS_LIMIT {
            return None;
        }
        let leaving = match order {
            Order::AddDrop | Order::DropAdd => i.checked_sub(period),
            Order::AddReadDrop => (i + 1).checked_sub(period),
        };
        let held = i.min(Self::max_bad(order, period));
        // a one-row window retires the row it has just admitted (and counted)
        (self.bad <= held && (self.bad > 0 || leaving.is_none_or(|j| j == i || finite(j)))).then_some(self)
    }

    /// The absolute position of the next row to slide.
    #[inline(always)]
    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    /// Recompute the sums from the window's own rows `rows`, oldest first (the
    /// re-anchoring of [`volas_numeric::exact`]); the count of bad rows is unchanged.
    fn reanchor(
        rows: std::ops::RangeInclusive<usize>,
        term: &impl Fn(usize) -> ([f64; K], bool),
        budget: &volas_numeric::SpillBudget,
    ) -> Result<[Csum; K], volas_numeric::SpillExhausted> {
        Csum::try_of_rows(
            rows.filter_map(|j| {
                let (t, finite) = term(j);
                finite.then_some(t)
            }),
            budget,
        )
    }

    /// Admit a row: its terms join the sums when `finite`, else it is counted.
    #[inline]
    pub(crate) fn enter(&mut self, (t, finite): ([f64; K], bool)) {
        if finite {
            for (s, v) in self.sums.iter_mut().zip(t) {
                s.add(v);
            }
        } else {
            self.bad += 1;
        }
    }

    /// Retire a row admitted earlier with the same terms.
    #[inline]
    pub(crate) fn leave(&mut self, (t, finite): ([f64; K], bool)) {
        if finite {
            for (s, v) in self.sums.iter_mut().zip(t) {
                s.sub(v);
            }
        } else {
            self.bad -= 1;
        }
    }

    /// Whether every running sum is exact (see [`Csum::is_exact`]).
    fn exact(&self) -> bool {
        self.sums.iter().all(Csum::is_exact)
    }

    /// The sums of the full window `rows` slid last, or `None` while it holds a
    /// non-finite row. Re-sums from `rows` if a carried sum is inexact (e.g.
    /// deserialized with `comp = NaN`), matching [`Self::row`].
    #[inline]
    pub(crate) fn window(
        &self,
        rows: std::ops::RangeInclusive<usize>,
        term: impl Fn(usize) -> [f64; K],
        budget: &volas_numeric::SpillBudget,
    ) -> Result<Option<[Csum; K]>, volas_numeric::SpillExhausted> {
        if self.bad != 0 {
            return Ok(None);
        }
        Ok(Some(if self.exact() {
            self.sums
        } else {
            Csum::try_of_rows(rows.map(&term), budget)?
        }))
    }

    fn read(&self) -> Window<K> {
        if self.bad == 0 {
            Window::Sums(self.sums)
        } else {
            Window::Bad
        }
    }

    /// Advance over row `i` (rows `0..i` already slid): the window of `period` rows
    /// ending at `i`. `term(j)` is row `j`'s terms and whether they belong in the
    /// running sums (the kernel's own finiteness test, of the row itself). A full window
    /// whose sums went inexact is re-summed from its own rows before it is read — the one
    /// re-sum a first-moment slide needs (its values are exact sums, see
    /// [`volas_numeric::exact`]).
    #[inline]
    pub(crate) fn row(
        &mut self,
        order: Order,
        period: usize,
        i: usize,
        term: impl Fn(usize) -> ([f64; K], bool),
        budget: &volas_numeric::SpillBudget,
    ) -> Result<Window<K>, volas_numeric::SpillExhausted> {
        self.try_slide(order, period, i, &term, |rows| Self::reanchor(rows, &term, budget))
    }

    /// Slide unshifted terms with an external bounded recovery for inexact sums.
    #[inline]
    pub(crate) fn row_with_recovery(
        &mut self,
        order: Order,
        period: usize,
        i: usize,
        term: impl Fn(usize) -> ([f64; K], bool),
        recover: impl FnOnce(std::ops::RangeInclusive<usize>) -> [Csum; K],
    ) -> Window<K> {
        let Ok(window) = self.try_slide(order, period, i, &term, |rows| {
            Ok::<_, std::convert::Infallible>(recover(rows))
        });
        window
    }

    #[inline(always)]
    fn try_slide<E>(
        &mut self,
        order: Order,
        period: usize,
        i: usize,
        term: &impl Fn(usize) -> ([f64; K], bool),
        recover: impl FnOnce(std::ops::RangeInclusive<usize>) -> Result<[Csum; K], E>,
    ) -> Result<Window<K>, E> {
        let full = i + 1 >= period;
        self.pos += 1;
        let rows = (i + 1).saturating_sub(period)..=i;
        match order {
            Order::AddDrop | Order::DropAdd => {
                if order == Order::DropAdd && i >= period {
                    self.leave(term(i - period));
                }
                self.enter(term(i));
                if order == Order::AddDrop && i >= period {
                    self.leave(term(i - period));
                }
                if full && !self.exact() {
                    self.sums = recover(rows)?;
                }
                Ok(if full { self.read() } else { Window::Partial })
            }
            Order::AddReadDrop => {
                self.enter(term(i));
                if full && !self.exact() {
                    self.sums = recover(rows)?;
                }
                if !full {
                    return Ok(Window::Partial);
                }
                let w = self.read();
                self.leave(term(i + 1 - period));
                Ok(w)
            }
        }
    }
}

/// Inspect or rebuild a slide from its retained rows in the kernel's clock.
pub(crate) enum SlideRecord<'a> {
    Inspect(&'a [f64]),
    Rebuild(&'a mut [f64]),
}

impl<'a> SlideRecord<'a> {
    pub(crate) fn sub(&mut self, range: std::ops::Range<usize>) -> SlideRecord<'_> {
        match self {
            Self::Inspect(words) => SlideRecord::Inspect(&words[range]),
            Self::Rebuild(words) => SlideRecord::Rebuild(&mut words[range]),
        }
    }

    pub(crate) fn scalar(&mut self, index: usize, value: f64) -> bool {
        match self {
            Self::Inspect(words) => words[index].to_bits() == value.to_bits(),
            Self::Rebuild(words) => {
                words[index] = value;
                true
            }
        }
    }

    pub(crate) fn check<const K: usize>(
        self, order: Order, period: usize, seen: usize, term: impl Fn(usize) -> [f64; K],
    ) -> bool {
        self.check_fallible(order, period, seen, |row| Some(term(row)))
    }

    pub(crate) fn check_fallible<const K: usize>(
        self, order: Order, period: usize, seen: usize, mut term: impl FnMut(usize) -> Option<[f64; K]>,
    ) -> bool {
        let held = Slide::<K>::max_bad(order, period);
        let rows = seen.saturating_sub(held)..seen;
        if let Self::Inspect(words) = &self {
            if Slide::<K>::from_state_for(order, period, words).is_none()
                || decode_state_count(words[K * Csum::STATE + 1]) != Some(seen)
            {
                return false;
            }
        }
        let mut totals = [volas_numeric::moments::FixedNumerator::default(); K];
        let mut bad = 0;
        for row in rows {
            let Some(values) = term(row) else { return false; };
            if values.iter().all(|value| value.is_finite()) {
                for (total, value) in totals.iter_mut().zip(values) {
                    total.add_product(value, 1);
                }
            } else {
                bad += 1;
            }
        }
        match self {
            Self::Inspect(words) => {
                decode_state_count(words[K * Csum::STATE]) == Some(bad)
                    && totals.iter().zip(words.chunks_exact(Csum::STATE)).all(|(total, words)| {
                        total.matches_sum(Csum::from_state(words).expect("validated slide channel"))
                    })
            }
            Self::Rebuild(words) => {
                let slide = Slide { sums: totals.map(|sum| sum.csum()), bad, pos: seen };
                slide.write_state(words);
                true
            }
        }
    }

}

/// Decode a carried-state count word, such as a row count, a length or a position.
/// Returns `None` unless `word` is a canonical unsigned integer in `0..=2⁵³`
/// (rejecting `-0.0`, NaN, infinities, negative and fractional values).
#[inline]
pub fn decode_state_count(word: f64) -> Option<usize> {
    volas_numeric::state_words::decode_unsigned(word)
}

/// Whether a frame holds the rows a carried window state reads at `row` (the frame's
/// row): a state that has seen `seen` rows of a `period`-row window reads the window's
/// rows up to `row`, and — once full — the row leaving it, `row - period`. A state carried
/// into a frame that does not hold them (a resume too close to the frame's row 0) is
/// declined, never read below row 0.
#[inline]
pub(crate) fn holds_window(row: usize, seen: usize, period: usize) -> bool {
    row + 1 > seen.min(period)
}

/// `term`'s values with the default finiteness test: every term finite.
#[inline]
pub(crate) fn all_finite<const K: usize>(t: [f64; K]) -> ([f64; K], bool) {
    (t, t.iter().all(|value| value.is_finite()))
}

/// Rebuild the first moment using a removable window after the fast sum
/// loses exactness. Rows excluded by the slide guard contribute zero.
#[cold]
#[inline(never)]
pub(crate) fn try_recover_slide_sums<'a, const K: usize>(
    wide: &mut Option<volas_numeric::window::SlidingWideSums<'a, K>>,
    period: usize,
    row: usize,
    budget: &'a volas_numeric::SpillBudget,
    term: impl Fn(usize) -> ([f64; K], bool),
) -> Result<[Csum; K], volas_numeric::SpillExhausted> {
    let wide = wide.get_or_insert_with(|| volas_numeric::window::SlidingWideSums::with_budget(period, budget));
    wide.try_step_values(row, |i| {
        let (terms, admitted) = term(i);
        if admitted { terms } else { [0.0; K] }
    })?;
    wide.try_csum_states()
}

/// Sum internal arithmetic terms in row order. Input admission belongs to the
/// term owner; an arithmetic infinity here retains IEEE propagation.
#[cold]
#[inline(never)]
pub(crate) fn own_sums<const K: usize>(
    rows: std::ops::RangeInclusive<usize>,
    mut term: impl FnMut(usize) -> [f64; K],
) -> [f64; K] {
    let mut own = [0.0; K];
    for j in rows {
        let values = term(j);
        for (o, v) in own.iter_mut().zip(values) { *o += v; }
        if own.iter().all(|value| value.is_nan()) { break; }
    }
    own
}


/// Shift a ring of the last `ring.len()` values of a stage's output by one row: drop the
/// oldest, append `newest` (the ring as of the next row, written into `next`).
#[inline]
pub(crate) fn ring_push(ring: &[f64], newest: f64, next: &mut [f64]) {
    let shifted = ring.iter().skip(1).chain(std::iter::once(&newest));
    for (slot, &v) in next.iter_mut().zip(shifted) {
        *slot = v;
    }
}

/// A batch of plain mean read-outs is valid only if every complete window
/// produced a finite mean. Exact accumulator words can overflow when joined,
/// then become finite again when a large term leaves. Check the written means
/// together to keep the per-row arithmetic free of that guard.
#[inline(never)]
pub(crate) fn finite_means(out: &[f64], first: usize) -> bool {
    !volas_core::missing::any_nonfinite(&out[first.min(out.len())..])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn window_sums_pass<const K: usize>(
        n: usize, period: usize, order: Order, origin: usize,
        term: impl Fn(usize) -> [f64; K], mut emit: impl FnMut(usize, [f64; K]),
    ) {
        if period == 0 || period > n {
            return;
        }
        let mut slide = Slide::<K>::at(origin);
        for i in 0..n {
            match slide.row(order, period, i, |j| all_finite(term(j)), &volas_numeric::SpillBudget::new(1 << 20)).unwrap() {
                Window::Partial => {}
                Window::Sums(s) => emit(i, s.map(|c| c.value())),
                Window::Bad => emit(i, own_sums(i + 1 - period..=i, &term)),
            }
        }
    }

    #[test]
    fn carried_state_count_accepts_the_exact_boundary() {
        let limit = 1u64 << 53;
        let boundary = limit as f64;
        let expected = Some(usize::try_from(limit).unwrap_or(usize::MAX));
        assert_eq!(decode_state_count(boundary), expected);
        assert_eq!(decode_state_count(0.0), Some(0));

        // 2^53 + 1 rounds to the inclusive boundary. The next f64 is 2^53 + 2.
        assert_eq!((limit + 1) as f64, boundary);
        assert_eq!(decode_state_count((limit + 1) as f64), expected);
        for invalid in [boundary.next_up(), -1.0, 0.5, f64::NAN, f64::INFINITY] {
            assert_eq!(decode_state_count(invalid), None, "{invalid}");
        }
    }

    #[test]
    fn own_window_sums_preserve_internal_ieee_terms() {
        assert_eq!(own_sums(0..=1, |_| [f64::MAX]), [f64::INFINITY]);
        for inf in [f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(own_sums(0..=1, |j| [if j == 0 { 1.0 } else { inf }]), [inf]);
        }
        assert_eq!(own_sums(0..=1, |j| [j as f64 + 1.0]), [3.0]);
        let independent = own_sums(0..=1, |_| [f64::NAN, 1.0]);
        assert!(independent[0].is_nan());
        assert_eq!(independent[1].to_bits(), 2.0f64.to_bits());
        assert!(own_sums(0..=1, |j| [if j == 0 { 1.0 } else { f64::NAN }])[0].is_nan());
    }

    #[test]
    fn dense_wma_reads_every_row_and_recovers_when_a_nan_expires() {
        let budget = volas_core::test_support::ar7_tracked_budget();
        let mut res = budget.try_reserve(0, "weighted window").unwrap();
        let values = crate::raw::indicators::wma_pass(&[2.0, f64::NAN, 4.0, 7.0], 2, &mut res).unwrap();
        assert!(values[..3].iter().all(|value| value.is_nan()));
        assert_eq!(values[3].to_bits(), 6.0_f64.to_bits());
        crate::buf::drop_vec(values, &mut res);
        drop(res);
        volas_core::test_support::assert_ar7_reclaimed(&budget, 0);
    }

    #[test]
    fn slide_counts_bad_terms_until_each_expires() {
        let terms = [1.0, f64::NAN, f64::INFINITY, 2.0, 3.0, 4.0];
        let mut slide = Slide::<1>::at(0);
        let budget = volas_numeric::SpillBudget::new(0);
        let mut step = |i| slide.row(Order::DropAdd, 2, i, |j| all_finite([terms[j]]), &budget).unwrap();
        assert_eq!(step(0), Window::Partial);
        for i in 1..=3 {
            assert_eq!(step(i), Window::Bad);
        }
        let Window::Sums([sum]) = step(4) else { panic!("expired bad terms"); };
        assert_eq!(sum.value(), 5.0);
        let Window::Sums([sum]) = step(5) else { panic!("clean window"); };
        assert_eq!(sum.value(), 7.0);
    }

    fn sums(xs: &[f64], period: usize) -> Vec<(usize, f64)> {
        let mut out = Vec::new();
        window_sums_pass(xs.len(), period, Order::AddDrop, 0, |i| [crate::missing::term(&[xs[i]], xs[i])], |i, [s]| out.push((i, s)));
        out
    }

    #[test]
    fn window_sums_confine_a_bad_term_to_its_windows() {
        let got = sums(&[1.0, 2.0, f64::INFINITY, 4.0, 5.0], 2);
        assert_eq!(got[0], (1, 3.0));
        assert_eq!(got[1], (2, f64::INFINITY));
        assert_eq!(got[2], (3, f64::INFINITY));
        assert_eq!(got[3], (4, 9.0));
        let got = sums(&[1.0, f64::NAN, 3.0, 4.0], 2);
        assert!(got[0].1.is_nan() && got[1].1.is_nan());
        assert_eq!(got[2], (3, 7.0));
    }

    /// A spike that entered and left leaves no trace in a compensated sum; a plain
    /// running sum loses every later window to it.
    #[test]
    fn a_window_sum_forgets_a_spike() {
        let got = sums(&[1e20, 1.0, 2.0, 3.0, 4.0, 5.0], 2);
        let want = [1e20, 3.0, 5.0, 7.0, 9.0];
        assert_eq!(got.iter().map(|g| g.1).collect::<Vec<_>>(), want);
    }

    /// Past an anchor, a slide's sums are the window's own: a series that differs only
    /// before the anchor's window reads the same bits, whatever its origin's phase.
    #[test]
    fn an_anchor_forgets_the_rows_before_its_window() {
        let a: Vec<f64> = (0..40).map(|i| (i as f64 * 0.37).sin() * 1e3 + 1e-7 * i as f64).collect();
        let mut b = a.clone();
        b[3] = 1e25; // inexact even compensated: the low bits do not fit beside it
        b[5] = f64::NAN;
        for origin in [0, 1, 4] {
            let run = |xs: &[f64]| {
                let mut out = Vec::new();
                window_sums_pass(xs.len(), 4, Order::AddReadDrop, origin, |i| [xs[i]], |i, [s]| out.push((i, s)));
                out
            };
            let (ra, rb) = (run(&a), run(&b));
            // rows from the first anchor whose window starts after row 5
            let first = (9..40).find(|&i| (origin + i) % 4 == 0).unwrap();
            assert_eq!(ra[first - 3..], rb[first - 3..], "origin {origin}");
        }
    }

    #[test]
    fn a_slide_state_round_trips_and_rejects_a_malformed_one() {
        let mut slide = Slide::<2>::at(7);
        slide.enter(([1.0, 2.0], true));
        slide.enter(([0.0, 0.0], false));
        let mut st = [0.0; Slide::<2>::STATE];
        slide.write_state(&mut st);
        assert_eq!(Slide::<2>::from_state(&st), Some(slide));
        assert_eq!(Slide::<2>::initial(3), vec![0.0, 0.0, 0.0, 0.0, 0.0, 3.0]);
        assert_eq!(Slide::<2>::from_state(&st[1..]), None);
        for bad in [0.5, -1.0] {
            let mut s = st;
            s[4] = bad;
            assert_eq!(Slide::<2>::from_state(&s), None);
            let mut s = st;
            s[5] = bad;
            assert_eq!(Slide::<2>::from_state(&s), None);
        }
    }

    #[test]
    fn window_sums_emit_nothing_for_an_impossible_window() {
        assert!(sums(&[1.0, 2.0], 3).is_empty());
        assert!(sums(&[1.0, 2.0], 0).is_empty());
    }

    #[test]
    fn slide_window_resums_deserialized_inexact_sum_and_returns_none_when_bad() {
        let win5 = [
            f64::from_bits(0x4358_0000_0000_0000),
            f64::from_bits(0x3ff0_0000_0000_0001),
            f64::from_bits(0xbc30_0000_0000_0000),
            -1.5,
            -3.0,
        ];
        // Clean exact slide returns carried sum directly.
        let mut exact_slide = Slide::<1>::at(0);
        for x in [1.0, 2.0] {
            exact_slide.enter(([x], true));
        }
        assert_eq!(exact_slide.window(0..=1, |_| [f64::NAN], &volas_numeric::SpillBudget::new(1 << 20)).unwrap().unwrap()[0].value(), 3.0);

        // Deserialized inexact sum (comp = NaN) re-sums from the window's rows.
        let expected = Csum::try_of(win5, &volas_numeric::SpillBudget::new(1 << 20)).unwrap();
        assert!(!expected.is_exact());
        let mut raw = [0.0; Slide::<1>::STATE];
        Slide { sums: [expected], bad: 0, pos: 5 }.write_state(&mut raw);
        assert!(raw[1].is_nan());
        let restored = Slide::<1>::from_state(&raw).unwrap();
        let [got] = restored.window(0..=4, |k| [win5[k]], &volas_numeric::SpillBudget::new(1 << 20)).unwrap().unwrap();
        assert_eq!(got.mean(5.0).to_bits(), expected.mean(5.0).to_bits());

        // Slide holding a non-finite row returns None.
        let mut bad_slide = Slide::<1>::at(0);
        bad_slide.enter(([0.0], false));
        assert!(bad_slide.window(0..=0, |_| [0.0], &volas_numeric::SpillBudget::new(1 << 20)).unwrap().is_none());
    }
}
