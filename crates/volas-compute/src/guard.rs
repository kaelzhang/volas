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
//! A kernel writes its loop **once**, generic over [`RowGuard`], and runs it twice at
//! most: first with [`Unguarded`] — every guard call is a constant, so it compiles to
//! the plain sliding loop with no per-row branch — and only if a running sum ended
//! non-finite again with [`NonFiniteRows`]. That check is exact: NaN is absorbing, and
//! an infinity turns into `inf − inf = NaN` when it leaves, so a sum that ever absorbed
//! a bad row is non-finite at the end. Clean data therefore costs nothing extra and is
//! bit-identical to the unguarded loop.
//!
//! Every running sum is an exact one ([`Csum`] — see [`volas_numeric::exact`]), so a window's
//! sums are its own: the fast pass, the careful pass and a resume step agree bit for
//! bit, and a bad row stops mattering once it has left the window.

use volas_numeric::exact::{anchors_at, Csum};

/// How a sliding kernel treats each row entering and leaving its window.
pub(crate) trait RowGuard: Default {
    /// Admit a row entering the window. `true` when it belongs in the running sums.
    fn enter(&mut self, finite: bool) -> bool;
    /// Retire a row leaving the window. `true` when it was in the running sums.
    fn leave(&mut self, finite: bool) -> bool;
    /// Whether the current window holds no bad row, so the running sums are its value.
    fn clean(&self) -> bool;
    /// Whether a row belongs in the running sums, without admitting it — for
    /// re-anchoring the sums from the window's own rows.
    fn counts(&self, finite: bool) -> bool;
    /// Number of non-finite rows retained by the guard.
    fn bad(&self) -> usize;
}

/// Trust every row — the fast pass. Compiles to the plain sliding loop.
#[derive(Default)]
pub(crate) struct Unguarded;

impl RowGuard for Unguarded {
    #[inline(always)]
    fn bad(&self) -> usize { 0 }
    #[inline(always)]
    fn enter(&mut self, _finite: bool) -> bool {
        true
    }
    #[inline(always)]
    fn leave(&mut self, _finite: bool) -> bool {
        true
    }
    #[inline(always)]
    fn clean(&self) -> bool {
        true
    }
    #[inline(always)]
    fn counts(&self, _finite: bool) -> bool {
        true
    }
}

/// Keep non-finite rows out of the running sums and count those inside the window.
#[derive(Default)]
pub(crate) struct NonFiniteRows(usize);

impl RowGuard for NonFiniteRows {
    #[inline]
    fn bad(&self) -> usize { self.0 }
    #[inline]
    fn enter(&mut self, finite: bool) -> bool {
        if !finite {
            self.0 += 1;
        }
        finite
    }
    #[inline]
    fn leave(&mut self, finite: bool) -> bool {
        if !finite {
            self.0 -= 1;
        }
        finite
    }
    #[inline]
    fn clean(&self) -> bool {
        self.0 == 0
    }
    #[inline]
    fn counts(&self, finite: bool) -> bool {
        finite
    }
}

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

    /// Construct a `Slide` for a `len`-row unshifted pass: value-only passes
    /// start at `0`, while state-capturing passes require `origin + len` to
    /// fit in `usize`.
    #[inline]
    pub(crate) fn for_unshifted<S: crate::pass::StateSink>(origin: usize, len: usize) -> Option<Self> {
        if S::CAPTURE {
            origin.checked_add(len)?;
            Some(Self::at(origin))
        } else {
            Some(Self::at(0))
        }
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

    /// Append a publication to the kernel sink's existing buffer.
    pub(crate) fn append_state(&self, out: &mut Vec<f64>) {
        let at = out.len();
        out.resize(at + Self::STATE, 0.0);
        self.write_state(&mut out[at..]);
    }

    /// Append the batch loop's running components in this owner's wire layout.
    pub(crate) fn append_components(out: &mut Vec<f64>, sums: [Csum; K], bad: usize, pos: usize) {
        Self { sums, bad, pos }.append_state(out);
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
    fn reanchor(rows: std::ops::RangeInclusive<usize>, term: &impl Fn(usize) -> ([f64; K], bool)) -> [Csum; K] {
        Csum::of_rows(rows.filter_map(|j| {
            let (t, finite) = term(j);
            finite.then_some(t)
        }))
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
    ) -> Option<[Csum; K]> {
        if self.bad != 0 {
            return None;
        }
        Some(if self.exact() { self.sums } else { Csum::of_rows(rows.map(&term)) })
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
    ) -> Window<K> {
        self.slide(order, period, i, false, &term, |rows| Self::reanchor(rows, &term))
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
        self.slide(order, period, i, false, &term, recover)
    }

    /// [`row`](Self::row) for a shifted second moment: its window is also re-summed at
    /// every anchor position (full or still filling), where its shift changes (see
    /// [`volas_numeric::exact::shift_row`]).
    #[inline]
    pub(crate) fn row_shifted(
        &mut self,
        order: Order,
        period: usize,
        i: usize,
        term: impl Fn(usize) -> ([f64; K], bool),
    ) -> Window<K> {
        self.slide(order, period, i, true, &term, |rows| Self::reanchor(rows, &term))
    }

    #[inline(always)]
    fn slide(
        &mut self,
        order: Order,
        period: usize,
        i: usize,
        shifted: bool,
        term: &impl Fn(usize) -> ([f64; K], bool),
        recover: impl FnOnce(std::ops::RangeInclusive<usize>) -> [Csum; K],
    ) -> Window<K> {
        let full = i + 1 >= period;
        let anchor = shifted && anchors_at(self.pos, period);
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
                if anchor || (full && !self.exact()) {
                    self.sums = recover(rows);
                }
                if full { self.read() } else { Window::Partial }
            }
            Order::AddReadDrop => {
                self.enter(term(i));
                if anchor || (full && !self.exact()) {
                    self.sums = recover(rows);
                }
                if !full {
                    return Window::Partial;
                }
                let w = self.read();
                self.leave(term(i + 1 - period));
                w
            }
        }
    }
}

/// Decode a carried-state count word, such as a row count, a length or a position.
/// Returns `None` unless `word` is a whole number in `0..=2⁵³`.
///
/// This checks the stored `f64` value. If the original integer was rounded to `f64`
/// before decoding, the original value cannot be recovered. On targets with a
/// narrower `usize`, the decoded count saturates at `usize::MAX`.
#[inline]
pub fn decode_state_count(word: f64) -> Option<usize> {
    ((0.0..=volas_core::numeric::F64_EXACT_INT as f64).contains(&word) && word.fract() == 0.0).then_some(word as usize)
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
pub(crate) fn recover_slide_sums<const K: usize>(
    wide: &mut Option<volas_numeric::window::SlidingWideSums<K>>, period: usize, row: usize,
    term: impl Fn(usize) -> ([f64; K], bool),
) -> [Csum; K] {
    let wide = wide.get_or_insert_with(|| volas_numeric::window::SlidingWideSums::new(period));
    wide.step_values(row, |i| {
        let (terms, admitted) = term(i);
        if admitted { terms } else { [0.0; K] }
    });
    wide.csum_states()
}

/// The careful path of a kernel built on trailing sums of `K` per-row terms (row 0 at
/// absolute position `origin`): slide the running sums over finite rows only, and hand `emit` each full window's sums — the
/// running ones for a clean window, the window's own sums when it holds a row with a
/// non-finite term. A non-finite term therefore reaches exactly the windows holding it.
/// `emit` is called for every `i` in `period-1..n`, in order, after `order`'s update.
#[cold]
#[inline(never)]
pub(crate) fn window_sums_pass<const K: usize>(
    n: usize, period: usize, order: Order, origin: usize,
    term: impl Fn(usize) -> [f64; K], mut emit: impl FnMut(usize, [f64; K]),
    states: &mut impl crate::pass::StateSink,
) {
    if period == 0 || period > n {
        return;
    }
    let mut slide = Slide::<K>::at(origin);
    for i in 0..n {
        match slide.row(order, period, i, |j| all_finite(term(j))) {
            Window::Partial => {}
            Window::Sums(s) => emit(i, s.map(|c| c.value())),
            Window::Bad => emit(i, own_sums(i + 1 - period..=i, &term)),
        }
        states.record(i, n, |out| slide.append_state(out));
    }
}

/// Sum internal arithmetic terms in row order. Input admission belongs to the
/// term owner; an arithmetic infinity here retains IEEE propagation.
#[cold]
#[inline(never)]
pub(crate) fn own_sums<const K: usize>(
    rows: std::ops::RangeInclusive<usize>,
    term: impl Fn(usize) -> [f64; K],
) -> [f64; K] {
    let mut own = [0.0; K];
    for j in rows {
        let values = term(j);
        for (o, v) in own.iter_mut().zip(values) { *o += v; }
        if own.iter().all(|value| value.is_nan()) { break; }
    }
    own
}

/// The state after resuming `step` over rows `0..n` from `init` — the resumable form of
/// a full computation, built from the very step that continues it. `None` if a step
/// declines.
pub(crate) fn state_after(
    init: Vec<f64>,
    n: usize,
    mut step: impl FnMut(usize, &[f64], &mut [f64]) -> Option<f64>,
) -> Option<Vec<f64>> {
    try_state_after(init, n, |row, prev, next| Ok::<_, std::convert::Infallible>(step(row, prev, next)))
        .unwrap_or_else(|err| match err {})
}

pub(crate) fn try_state_after<E>(
    init: Vec<f64>,
    n: usize,
    mut step: impl FnMut(usize, &[f64], &mut [f64]) -> Result<Option<f64>, E>,
) -> Result<Option<Vec<f64>>, E> {
    let mut prev = init;
    let mut next = prev.clone();
    for row in 0..n {
        if step(row, &prev, &mut next)?.is_none() { return Ok(None); }
        std::mem::swap(&mut prev, &mut next);
    }
    Ok(Some(prev))
}

/// Walk a carried state over new rows. A refused step rolls back the entire append.
macro_rules! append_state_rows {
    ($state:expr, $out:ident, $item:pat in $rows:expr, |$prev:ident, $next:ident| $step:expr, $finish:expr) => {{
        let mut $prev = $state;
        let mut $next = $prev.clone();
        let at = $out.len();
        for $item in $rows {
            let Some(value) = $step else {
                $out.truncate(at);
                return None;
            };
            $out.push(value);
            std::mem::swap(&mut $prev, &mut $next);
        }
        $finish
    }};
}
pub(crate) use append_state_rows;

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
    fn unguarded_trusts_every_row() {
        let mut g = Unguarded;
        assert!(g.enter(false) && g.leave(false) && g.clean() && g.counts(false));
        assert!(!NonFiniteRows::default().counts(false));
    }

    #[test]
    fn non_finite_rows_counts_what_the_window_holds() {
        let mut g = NonFiniteRows::default();
        assert!(g.enter(true) && g.clean());
        assert!(!g.enter(false) && !g.clean());
        assert!(!g.enter(false));
        assert!(!g.leave(false) && !g.clean());
        assert!(!g.leave(false) && g.clean());
        assert!(g.leave(true) && g.clean());
    }

    fn sums(xs: &[f64], period: usize) -> Vec<(usize, f64)> {
        let mut out = Vec::new();
        window_sums_pass(xs.len(), period, Order::AddDrop, 0, |i| [crate::missing::term(&[xs[i]], xs[i])], |i, [s]| out.push((i, s)), &mut ());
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
                window_sums_pass(xs.len(), 4, Order::AddReadDrop, origin, |i| [xs[i]], |i, [s]| out.push((i, s)), &mut ());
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
        assert_eq!(exact_slide.window(0..=1, |_| [f64::NAN]).unwrap()[0].value(), 3.0);

        // Deserialized inexact sum (comp = NaN) re-sums from the window's rows.
        let expected = Csum::of(win5);
        assert!(!expected.is_exact());
        let mut raw = [0.0; Slide::<1>::STATE];
        Slide { sums: [expected], bad: 0, pos: 5 }.write_state(&mut raw);
        assert!(raw[1].is_nan());
        let restored = Slide::<1>::from_state(&raw).unwrap();
        let [got] = restored.window(0..=4, |k| [win5[k]]).unwrap();
        assert_eq!(got.mean(5.0).to_bits(), expected.mean(5.0).to_bits());

        // Slide holding a non-finite row returns None.
        let mut bad_slide = Slide::<1>::at(0);
        bad_slide.enter(([0.0], false));
        assert!(bad_slide.window(0..=0, |_| [0.0]).is_none());
    }
}
